// The image encoder's kernels. Rules for every one of them: no atomics, and no reduction whose order depends on
// the launch (grid, tile, number of heads or output columns). An output element is computed the same way
// whatever slice of the matrix it sits in, which is what lets four ranks give an unsplit run's bytes.
#include <chrono>
#include <cmath>
#include <cstdio>

#include <chrono>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/pa_common.cuh"
#include "vision/vit.h"
#include "vision/vit_overlap.h"

namespace vit {
namespace {

using dsk::pa::cp16;
using dsk::pa::cp_commit;
using dsk::pa::cp_wait;
using dsk::pdl_launch_dependents;
using dsk::pdl_wait;

__device__ __forceinline__ float b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) { return dsk::pack_bf16x2(lo, hi); }
__device__ __forceinline__ void mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                      uint32_t b0, uint32_t b1) {
  dsk::mma_bf16(d, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// ldmatrix: four 8 x 8 matrices of 16-bit values, row addresses from the lanes; a lane gets the registers of
// an mma.m16n8k16 operand from a row-major tile. cp.async: 16 bytes global -> shared, zero-filled when !pred.
__device__ __forceinline__ void cp16s(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

template <class P>
__device__ __forceinline__ P at(const ViewT<P>& v, int r, int c) {
  return v.p + (size_t)(c / v.cb) * v.blk + (size_t)r * v.ld + (c % v.cb);
}

// ------------------------------------------------------------------------------------------------ gemm
// A stage is [128 + 64 rows][64 k] of bf16 with 16-byte chunks XOR-swizzled (c ^ (r & 7)), so cp.async writes
// and ldmatrix reads hit 32 different banks. Two stages are 49,152 bytes: two CTAs an SM. -DVIT_GEMM_STAGES=3
// or 4: one CTA, deeper pipeline.
#ifndef VIT_GEMM_STAGES
#define VIT_GEMM_STAGES 2
#endif
constexpr int kBM = 128, kBN = 64, kBK = 64, kSK = kBK + 8, kStages = VIT_GEMM_STAGES, kGemmThreads = 256;
constexpr int kGemmMinBlocks = kStages == 2 ? 2 : 1;
constexpr int kGemmSmem = kStages * (kBM + kBN) * kBK * 2;
static_assert(kStages >= 2 && kStages <= 4, "VIT_GEMM_STAGES 2 to 4");
static_assert((kBM + kBN) * kSK * 2 <= 49152 && kBM * kSK * 2 <= kGemmSmem, "the output tile's staging fits the stages' shared memory");

// What the kernel does with the output tile; the arithmetic is that of the kernels it replaces.
constexpr int kEpiPlain = 0;  // out = bf16(acc + bias)
constexpr int kEpiAdd = 1;
constexpr int kEpiRope = 3;
constexpr int kEpiSwiglu = 2;  // w1: gate and up rows in one tile

struct GemmArgs {
  View a;
  const bf16* w;
  const bf16* bias;
  OutView out;
  int M, N, K;
  const bf16* resid = nullptr;
  int ldr = 0;
  const float *cs = nullptr, *sn = nullptr;
  int rope_cols = 0;
};

// k_rope_apply's arithmetic on 8 pairs: separate multiplies, one add or subtract, one rounding
__device__ __forceinline__ void rope8(const uint4& x1, const uint4& x2, const float4 (&c)[2], const float4 (&s)[2], uint4& o1, uint4& o2) {
  const uint32_t a1[4] = {x1.x, x1.y, x1.z, x1.w}, a2[4] = {x2.x, x2.y, x2.z, x2.w};
  const float cv[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
  const float sv[8] = {s[0].x, s[0].y, s[0].z, s[0].w, s[1].x, s[1].y, s[1].z, s[1].w};
  uint32_t r1[4], r2[4];
#pragma unroll
  for (int e = 0; e < 4; e++) {
    float lo1, hi1, lo2, hi2;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float xa = h ? dsk::bf16_hi(a1[e]) : dsk::bf16_lo(a1[e]), xb = h ? dsk::bf16_hi(a2[e]) : dsk::bf16_lo(a2[e]);
      const float cc = cv[2 * e + h], ss = sv[2 * e + h];
      const float u = __fsub_rn(__fmul_rn(xa, cc), __fmul_rn(xb, ss)), v = __fadd_rn(__fmul_rn(xb, cc), __fmul_rn(xa, ss));
      if (h) hi1 = u, hi2 = v;
      else lo1 = u, lo2 = v;
    }
    r1[e] = pack2(lo1, hi1);
    r2[e] = pack2(lo2, hi2);
  }
  o1 = make_uint4(r1[0], r1[1], r1[2], r1[3]);
  o2 = make_uint4(r2[0], r2[1], r2[2], r2[3]);
}

__device__ __forceinline__ float rn_bf16(float v) { return b2f(f2b(v)); }

// k_swiglu's arithmetic on one element, from the bf16 values gemm() would have stored
__device__ __forceinline__ float swiglu_elem(float gate, float up) {
  const float g = rn_bf16(gate + 0.f), u = rn_bf16(up + 0.f);
  return rn_bf16(g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint4 add8(const uint4& x, const uint4& y) {
  uint4 o;
  o.x = pack2(dsk::bf16_lo(x.x) + dsk::bf16_lo(y.x), dsk::bf16_hi(x.x) + dsk::bf16_hi(y.x));
  o.y = pack2(dsk::bf16_lo(x.y) + dsk::bf16_lo(y.y), dsk::bf16_hi(x.y) + dsk::bf16_hi(y.y));
  o.z = pack2(dsk::bf16_lo(x.z) + dsk::bf16_lo(y.z), dsk::bf16_hi(x.z) + dsk::bf16_hi(y.z));
  o.w = pack2(dsk::bf16_lo(x.w) + dsk::bf16_lo(y.w), dsk::bf16_hi(x.w) + dsk::bf16_hi(y.w));
  return o;
}

// 128 x 64 tile, 8 warps of 32 x 32, stages of 64 k, two stages in flight. Each output element is one chain
// of m16n8k16 products over k in order; nothing about the tile changes that chain.
//
// Fragments come from ldmatrix: the same register values and mma order as 32-bit loads.
template <int EPI>
__global__ void __launch_bounds__(kGemmThreads, kGemmMinBlocks) k_gemm(GemmArgs a) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr uint32_t kStageBytes = (kBM + kBN) * kBK * 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;
  const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;
  const int KT = a.K / kBK;

  const int crow = tid >> 3, cchunk = tid & 7;
  const bf16* asrc[4];
  bool aok[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int row = m0 + crow + 32 * j;
    aok[j] = row < a.M;
    asrc[j] = a.a.p + (size_t)(aok[j] ? row : 0) * a.a.ld + cchunk * 8;
  }
  const bf16* wsrc[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    // kEpiSwiglu: a warp's 32 rows are 16 gate rows and the same columns' 16 up rows (rows [N/2, N) of w).
    const int r = crow + 32 * j;
    const int wrow = EPI == kEpiSwiglu ? ((r & 31) < 16 ? blockIdx.x * 32 + (r >> 5) * 16 + (r & 31) : (a.N >> 1) + blockIdx.x * 32 + (r >> 5) * 16 + (r & 31) - 16)
                                       : n0 + r;
    wsrc[j] = a.w + (size_t)wrow * a.K + cchunk * 8;
  }
  const uint32_t smem0 = smem_u32(smem);
  const uint32_t cdst = (uint32_t)(crow * 128 + ((cchunk ^ (crow & 7)) << 4));
  size_t acol = 0;
  int arem = 0;
  auto load = [&](int kt, uint32_t buf) {
    const uint32_t da = smem0 + buf * kStageBytes + cdst, db = da + kBM * 128;
    const size_t k0 = (size_t)kt * kBK;
#pragma unroll
    for (int j = 0; j < 4; j++) cp16s(da + j * 32 * 128, asrc[j] + acol, aok[j]);
#pragma unroll
    for (int j = 0; j < 2; j++) cp16s(db + j * 32 * 128, wsrc[j] + k0, true);
    arem += kBK;
    acol += kBK;
    if (arem == a.a.cb) arem = 0, acol += a.a.blk - (size_t)a.a.cb;
  };

  // ldmatrix row addresses of this lane for each k16 step of the stage.
  uint32_t a_off[4], b_off[4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) {
    a_off[ks] = (uint32_t)((wm * 32 + (lane & 15)) * 128 + (((2 * ks + (lane >> 4)) ^ (lane & 7)) << 4));
    b_off[ks] = (uint32_t)((kBM + wn * 32 + (lane & 7) + ((lane >> 4) << 3)) * 128 + (((2 * ks + ((lane >> 3) & 1)) ^ (lane & 7)) << 4));
  }

  float bias[4][2];
#pragma unroll
  for (int ni = 0; ni < 4; ni++) {
    const int col = n0 + wn * 32 + ni * 8 + 2 * t;
    bias[ni][0] = a.bias ? b2f(a.bias[col]) : 0.f;
    bias[ni][1] = a.bias ? b2f(a.bias[col + 1]) : 0.f;
  }

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; mi++)
#pragma unroll
    for (int ni = 0; ni < 4; ni++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.f;

  uint32_t wbuf = 0, rbuf = 0;
  // The weight tiles are loading before the wait for the previous kernel (programmatic dependent launch).
  pdl_launch_dependents();
#pragma unroll
  for (int s = 0; s < kStages - 1; s++)
    if (s < KT) {
#pragma unroll
      for (int j = 0; j < 2; j++) cp16s(smem0 + s * kStageBytes + cdst + kBM * 128 + j * 32 * 128, wsrc[j] + (size_t)s * kBK, true);
    }
  pdl_wait();
#pragma unroll
  for (int s = 0; s < kStages - 1; s++) {
    if (s < KT) {
      const uint32_t da = smem0 + wbuf * kStageBytes + cdst;
#pragma unroll
      for (int j = 0; j < 4; j++) cp16s(da + j * 32 * 128, asrc[j] + acol, aok[j]);
      arem += kBK;
      acol += kBK;
      if (arem == a.a.cb) arem = 0, acol += a.a.blk - (size_t)a.a.cb;
    }
    cp_commit();
    wbuf = wbuf == kStages - 1 ? 0 : wbuf + 1;
  }
  auto frag_load = [&](uint32_t (&af)[2][4], uint32_t (&bf)[2][4], uint32_t sa, int ks) {
#pragma unroll
    for (int mi = 0; mi < 2; mi++) ldsm_x4(af[mi], sa + a_off[ks] + mi * 16 * 128);
#pragma unroll
    for (int np = 0; np < 2; np++) ldsm_x4(bf[np], sa + b_off[ks] + np * 16 * 128);
  };
  auto mma_step = [&](const uint32_t (&af)[2][4], const uint32_t (&bf)[2][4]) {
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
      for (int ni = 0; ni < 4; ni++)
        mma16(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni >> 1][2 * (ni & 1)], bf[ni >> 1][2 * (ni & 1) + 1]);
  };
  if constexpr (kStages == 2) {
    for (int kt = 0; kt < KT; kt++) {
      cp_wait<kStages - 2>();
      __syncthreads();
      if (kt + kStages - 1 < KT) load(kt + kStages - 1, wbuf);
      cp_commit();
      wbuf = wbuf == kStages - 1 ? 0 : wbuf + 1;
      const uint32_t sa = smem0 + rbuf * kStageBytes;
      rbuf = rbuf == kStages - 1 ? 0 : rbuf + 1;
#pragma unroll
      for (int ks = 0; ks < kBK / 16; ks++) {
        uint32_t af[2][4], bfr[2][4];
        frag_load(af, bfr, sa, ks);
        mma_step(af, bfr);
      }
    }
  } else {
    // Three or more stages: the next k16 step's fragments are loaded before this step's products; the barrier
    // that frees the stage the next load overwrites sits before the last step of stage kt.
    uint32_t af[2][2][4], bfr[2][2][4];
    cp_wait<kStages - 2>();
    __syncthreads();
    frag_load(af[0], bfr[0], smem0, 0);
    for (int kt = 0; kt < KT; kt++) {
      const uint32_t sa = smem0 + rbuf * kStageBytes, sn = smem0 + (rbuf == kStages - 1 ? 0 : rbuf + 1) * kStageBytes;
#pragma unroll
      for (int ks = 0; ks < kBK / 16; ks++) {
        const int p = ks & 1;
        if (ks < 3) {
          frag_load(af[p ^ 1], bfr[p ^ 1], sa, ks + 1);
        } else if (kt + 1 < KT) {
          cp_wait<kStages - 3>();
          __syncthreads();
          if (kt + kStages - 1 < KT) load(kt + kStages - 1, wbuf);
          cp_commit();
          wbuf = wbuf == kStages - 1 ? 0 : wbuf + 1;
          frag_load(af[0], bfr[0], sn, 0);
        }
        mma_step(af[p], bfr[p]);
      }
      rbuf = rbuf == kStages - 1 ? 0 : rbuf + 1;
    }
  }
  cp_wait<0>();
  uint4 rv[4];
  if constexpr (EPI == kEpiAdd) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = m0 + (tid >> 3) + 32 * j;
      if (row < a.M) rv[j] = *reinterpret_cast<const uint4*>(a.resid + (size_t)row * a.ldr + n0 + (tid & 7) * 8);
    }
  }
  float4 cv[2][2], sv[2][2];
  if constexpr (EPI == kEpiRope) {
    if (n0 < a.rope_cols) {
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int row = m0 + ((tid + 256 * jj) >> 2), jc = (tid + 256 * jj) & 3;
        if (row < a.M) {
          const float4* pc = reinterpret_cast<const float4*>(a.cs + (size_t)row * 32 + jc * 8);
          const float4* ps = reinterpret_cast<const float4*>(a.sn + (size_t)row * 32 + jc * 8);
          cv[jj][0] = pc[0], cv[jj][1] = pc[1], sv[jj][0] = ps[0], sv[jj][1] = ps[1];
        }
      }
    }
  }
  __syncthreads();

  // The output tile goes through shared memory (144-byte rows, no bank conflicts) and out as 16-byte stores.
  bf16* const cs = reinterpret_cast<bf16*>(smem);
  if constexpr (EPI == kEpiSwiglu) {
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
      for (int np = 0; np < 2; np++)
#pragma unroll
        for (int h = 0; h < 2; h++)
          *reinterpret_cast<uint32_t*>(cs + (wm * 32 + mi * 16 + g + h * 8) * kSK + wn * 16 + np * 8 + 2 * t) =
              pack2(swiglu_elem(acc[mi][np][2 * h], acc[mi][np + 2][2 * h]), swiglu_elem(acc[mi][np][2 * h + 1], acc[mi][np + 2][2 * h + 1]));
    __syncthreads();
    const int c0 = blockIdx.x * 32;
    bf16* const ob = a.out.p + (size_t)(c0 / a.out.cb) * a.out.blk + (size_t)(c0 % a.out.cb);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int r = (tid >> 2) + 64 * j, c = tid & 3, row = m0 + r;
      if (row < a.M) *reinterpret_cast<uint4*>(ob + (size_t)row * a.out.ld + c * 8) = *reinterpret_cast<const uint4*>(cs + r * kSK + c * 8);
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
      for (int ni = 0; ni < 4; ni++)
#pragma unroll
        for (int h = 0; h < 2; h++)
          *reinterpret_cast<uint32_t*>(cs + (wm * 32 + mi * 16 + g + h * 8) * kSK + wn * 32 + ni * 8 + 2 * t) =
              pack2(acc[mi][ni][2 * h] + bias[ni][0], acc[mi][ni][2 * h + 1] + bias[ni][1]);
    __syncthreads();
    bf16* const ob = a.out.p + (size_t)(n0 / a.out.cb) * a.out.blk + (size_t)(n0 % a.out.cb);
    if constexpr (EPI == kEpiRope) {
      if (n0 < a.rope_cols) {
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const int r = (tid + 256 * jj) >> 2, jc = (tid + 256 * jj) & 3, row = m0 + r;
          if (row >= a.M) continue;
          uint4 o1, o2;
          rope8(*reinterpret_cast<const uint4*>(cs + r * kSK + jc * 8), *reinterpret_cast<const uint4*>(cs + r * kSK + 32 + jc * 8), cv[jj], sv[jj], o1, o2);
          *reinterpret_cast<uint4*>(ob + (size_t)row * a.out.ld + jc * 8) = o1;
          *reinterpret_cast<uint4*>(ob + (size_t)row * a.out.ld + 32 + jc * 8) = o2;
        }
        return;
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = (tid >> 3) + 32 * j, c = tid & 7, row = m0 + r;
      if (row >= a.M) continue;
      uint4 v = *reinterpret_cast<const uint4*>(cs + r * kSK + c * 8);
      if constexpr (EPI == kEpiAdd) v = add8(rv[j], v);
      *reinterpret_cast<uint4*>(ob + (size_t)row * a.out.ld + c * 8) = v;
    }
  }
}

// ------------------------------------------------------------------------------------------- attention
constexpr int kAQ = 64, kAK = 64, kAThreads = 128;
constexpr float kScaleLog2 = 0.125f * 1.44269504088896340736f;

// 2^x by the bare instruction: equal to exp2f for x >= -126; below that exp2f keeps denormals, this flushes.
__device__ __forceinline__ float ex2_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// One CTA: 64 queries of one head against all keys, 64 at a time. Warp w owns query rows 16w..16w+15.
// Scores are fp32; p = 2^(s - m) with a running maximum m; the row sum l and the output are rescaled by
// 2^(m_old - m_new) per tile; p is rounded to bf16 for the value product and the output is o / l.
//
// The key and value tiles, [64 keys][64 columns] of the head, are copied by cp.async (zero-filled past the last key) into two buffers:
// tile t + 1 is on its way while tile t is computed, and there is one barrier a tile. Both are row-major with 128-byte rows, the
// 16-byte chunk c of row r stored at chunk c ^ (r & 7): a warp's cp.async writes (4 rows x 8 chunks) and ldmatrix's reads (8 rows of one
// chunk column) each touch 32 different banks. K's fragments (the B operand of S = Q K^T) come from ldmatrix as stored, V's (the B
// operand of O += P V, which wants the keys along its k) from ldmatrix.trans: the registers are the ones the former 32-bit shared loads
// of a transposed copy of V gave, so every product and its order are unchanged.
__global__ void __launch_bounds__(kAThreads) k_attn(const bf16* q, int ldq, const bf16* k, int ldk, const bf16* v, int ldv, bf16* o, int ldo, int n) {
  __shared__ __align__(128) uint8_t tiles[2][2][kAK * 128];  // [buffer][0: K, 1: V]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_wait();  // q, k and v are the output of the kernel before (programmatic dependent launch; a no-op in a plain launch)
  const int head = blockIdx.y, q0 = blockIdx.x * kAQ + warp * 16;
  const int r0 = q0 + g, r1 = q0 + g + 8;

  uint32_t qa[4][4];
#pragma unroll
  for (int ks_ = 0; ks_ < 4; ks_++) {
    const int c = head * 64 + ks_ * 16 + 2 * t;
    qa[ks_][0] = r0 < n ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * ldq + c) : 0u;
    qa[ks_][1] = r1 < n ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * ldq + c) : 0u;
    qa[ks_][2] = r0 < n ? *reinterpret_cast<const uint32_t*>(q + (size_t)r0 * ldq + c + 8) : 0u;
    qa[ks_][3] = r1 < n ? *reinterpret_cast<const uint32_t*>(q + (size_t)r1 * ldq + c + 8) : 0u;
  }
  float oacc[8][4];
#pragma unroll
  for (int d = 0; d < 8; d++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[d][e] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  const int lrow = tid >> 3, lchunk = tid & 7;
  const uint32_t copy_off = (uint32_t)(lrow * 128 + 16 * (lchunk ^ (lrow & 7)));
  uint8_t* const tile_base = &tiles[0][0][0];
  auto load_tile = [&](int kb, int buf) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int key = kb + lrow + 16 * j;
      const bool ok = key < n;
      const size_t row = (size_t)(ok ? key : 0);
      cp16(tile_base + (size_t)buf * 2 * kAK * 128 + copy_off + j * 2048, k + row * ldk + head * 64 + lchunk * 8, ok);
      cp16(tile_base + (size_t)buf * 2 * kAK * 128 + kAK * 128 + copy_off + j * 2048, v + row * ldv + head * 64 + lchunk * 8, ok);
    }
  };
  uint32_t k_lane[2];
#pragma unroll
  for (int pair = 0; pair < 2; pair++) k_lane[pair] = (uint32_t)((lane & 7) * 128 + 16 * (((lane >> 3) + 4 * pair) ^ (lane & 7)));
  uint32_t v_lane[4];
#pragma unroll
  for (int dp = 0; dp < 4; dp++) v_lane[dp] = (uint32_t)(((lane >> 3) & 1) * 1024 + (lane & 7) * 128 + 16 * ((2 * dp + (lane >> 4)) ^ (lane & 7)));

  load_tile(0, 0);
  cp_commit();
  for (int kb = 0, it = 0; kb < n; kb += kAK, it++) {
    cp_wait<0>();
    __syncthreads();
    if (kb + kAK < n) load_tile(kb + kAK, (it + 1) & 1);
    cp_commit();
    const uint32_t kbase = smem_u32(tile_base + (size_t)(it & 1) * 2 * kAK * 128), vbase = kbase + kAK * 128;

    float s[8][4];
#pragma unroll
    for (int nj = 0; nj < 8; nj++) {
#pragma unroll
      for (int e = 0; e < 4; e++) s[nj][e] = 0.f;
      uint32_t kf[2][4];
      ldsm_x4(kf[0], kbase + nj * 1024 + k_lane[0]);
      ldsm_x4(kf[1], kbase + nj * 1024 + k_lane[1]);
#pragma unroll
      for (int ks_ = 0; ks_ < 4; ks_++)
        mma16(s[nj], qa[ks_][0], qa[ks_][1], qa[ks_][2], qa[ks_][3], kf[ks_ >> 1][2 * (ks_ & 1)], kf[ks_ >> 1][2 * (ks_ & 1) + 1]);
    }
    // A full tile (64 keys, warp-uniform) needs no mask; its probabilities are exp2(x), x <= 0.
    // When every score the thread holds is within 126 of the row maximum the bare instruction
    // replaces exp2f: the same bits.
    const bool full = kb + kAK <= n;
    float mx0 = -INFINITY, mx1 = -INFINITY, mn0 = INFINITY, mn1 = INFINITY;
    if (full) {
#pragma unroll
      for (int nj = 0; nj < 8; nj++) {
#pragma unroll
        for (int e = 0; e < 4; e++) s[nj][e] *= kScaleLog2;
        mx0 = fmaxf(mx0, fmaxf(s[nj][0], s[nj][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nj][2], s[nj][3]));
        mn0 = fminf(mn0, fminf(s[nj][0], s[nj][1]));
        mn1 = fminf(mn1, fminf(s[nj][2], s[nj][3]));
      }
    } else {
#pragma unroll
      for (int nj = 0; nj < 8; nj++) {
        const int key = kb + nj * 8 + 2 * t;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const bool ok = key + (e & 1) < n;
          s[nj][e] = ok ? s[nj][e] * kScaleLog2 : -INFINITY;
        }
        mx0 = fmaxf(mx0, fmaxf(s[nj][0], s[nj][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nj][2], s[nj][3]));
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
    }
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
    m0 = n0, m1 = n1;
    if (full && mn0 - n0 >= -126.0f && mn1 - n1 >= -126.0f) {
#pragma unroll
      for (int nj = 0; nj < 8; nj++) {
        s[nj][0] = ex2_ftz(s[nj][0] - n0), s[nj][1] = ex2_ftz(s[nj][1] - n0);
        s[nj][2] = ex2_ftz(s[nj][2] - n1), s[nj][3] = ex2_ftz(s[nj][3] - n1);
      }
    } else {
#pragma unroll
      for (int nj = 0; nj < 8; nj++) {
        s[nj][0] = exp2f(s[nj][0] - n0), s[nj][1] = exp2f(s[nj][1] - n0);
        s[nj][2] = exp2f(s[nj][2] - n1), s[nj][3] = exp2f(s[nj][3] - n1);
      }
    }
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int nj = 0; nj < 8; nj++) {
      ps0 += s[nj][0], ps0 += s[nj][1];
      ps1 += s[nj][2], ps1 += s[nj][3];
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, off);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, off);
    }
    l0 = l0 * c0 + ps0, l1 = l1 * c1 + ps1;
#pragma unroll
    for (int d = 0; d < 8; d++) {
      oacc[d][0] *= c0, oacc[d][1] *= c0, oacc[d][2] *= c1, oacc[d][3] *= c1;
    }
#pragma unroll
    for (int kc = 0; kc < 4; kc++) {  // 16 keys at a time
      const uint32_t a0 = pack2(s[2 * kc][0], s[2 * kc][1]), a1 = pack2(s[2 * kc][2], s[2 * kc][3]);
      const uint32_t a2 = pack2(s[2 * kc + 1][0], s[2 * kc + 1][1]), a3 = pack2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
#pragma unroll
      for (int dp = 0; dp < 4; dp++) {
        uint32_t vf[4];
        ldsm_x4_t(vf, vbase + kc * 2048 + v_lane[dp]);
        mma16(oacc[2 * dp], a0, a1, a2, a3, vf[0], vf[1]);
        mma16(oacc[2 * dp + 1], a0, a1, a2, a3, vf[2], vf[3]);
      }
    }
  }
#pragma unroll
  for (int d = 0; d < 8; d++) {
    const int c = head * 64 + d * 8 + 2 * t;
    if (r0 < n) *reinterpret_cast<uint32_t*>(o + (size_t)r0 * ldo + c) = pack2(oacc[d][0] / l0, oacc[d][1] / l0);
    if (r1 < n) *reinterpret_cast<uint32_t*>(o + (size_t)r1 * ldo + c) = pack2(oacc[d][2] / l1, oacc[d][3] / l1);
  }
}

// ------------------------------------------------------------------------------------------------ rope
struct InvFreq {
  float f[16];
};

__global__ void k_rope_table(int nh, int nw, InvFreq inv, float* cs, float* sn, bool swap_axes) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t total = (size_t)nh * nw * 32;
  if (i >= total) return;
  const int p = (int)(i / 32), j = (int)(i % 32), ph = p / nw, pw = p % nw;
  int pos = j < 16 ? ph : pw;
  if (swap_axes) pos = j < 16 ? pw : ph;
  const float f = (float)pos * inv.f[j & 15];
  cs[i] = cosf(f), sn[i] = sinf(f);
}

// Separate multiplies and one add or subtract each: no fused multiply-add, as the reference's elementwise ops.
__global__ void k_rope_apply(bf16* q, bf16* k, int ld, int n, int heads, const float* cs, const float* sn) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n * heads * 32) return;
  const int j = (int)(i % 32), h = (int)((i / 32) % heads), r = (int)(i / (32 * heads));
  const float c = cs[(size_t)r * 32 + j], s = sn[(size_t)r * 32 + j];
  bf16* const bufs[2] = {q, k};
#pragma unroll
  for (int b = 0; b < 2; b++) {
    bf16* p = bufs[b] + (size_t)r * ld + h * 64 + j;
    const float x1 = b2f(p[0]), x2 = b2f(p[32]);
    p[0] = f2b(__fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s)));
    p[32] = f2b(__fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s)));
  }
}

// ---------------------------------------------------------------------------------------------- rmsnorm
// A warp a row. Lane l sums columns 128 j + 4 l .. +3 for j = 0..7 in order, then the lanes add by a fixed
// butterfly: the order is the same for contiguous rows and column blocks. Loads are all issued first.
__global__ void k_rmsnorm(View x, const bf16* w, bf16* out, int n) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  uint2 wu[8], u[8];
  pdl_launch_dependents();
#pragma unroll
  for (int j = 0; j < 8; j++) wu[j] = *reinterpret_cast<const uint2*>(w + j * 128 + lane * 4);
  pdl_wait();
  if (row >= n) return;
  const bf16* const xr = x.p + (size_t)row * x.ld + lane * 4;
  size_t off = 0;
  int rem = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    u[j] = *reinterpret_cast<const uint2*>(xr + off + rem);
    rem += 128;
    if (rem == x.cb) rem = 0, off += x.blk;
  }
  float v[8][4];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    v[j][0] = dsk::bf16_lo(u[j].x), v[j][1] = dsk::bf16_hi(u[j].x), v[j][2] = dsk::bf16_lo(u[j].y), v[j][3] = dsk::bf16_hi(u[j].y);
#pragma unroll
    for (int e = 0; e < 4; e++) ss += v[j][e] * v[j][e];
  }
#pragma unroll
  for (int off2 = 16; off2 > 0; off2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off2);
  const float r = rsqrtf(ss / 1024.0f + 1e-6f);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float wv[4] = {dsk::bf16_lo(wu[j].x), dsk::bf16_hi(wu[j].x), dsk::bf16_lo(wu[j].y), dsk::bf16_hi(wu[j].y)};
    uint2 o;
    o.x = pack2(wv[0] * (v[j][0] * r), wv[1] * (v[j][1] * r));
    o.y = pack2(wv[2] * (v[j][2] * r), wv[3] * (v[j][3] * r));
    *reinterpret_cast<uint2*>(out + (size_t)row * 1024 + j * 128 + lane * 4) = o;
  }
}

// ------------------------------------------------------------------------------------------- pointwise
__global__ void k_add(const bf16* a, int lda, const bf16* b, int ldb, bf16* out, int ldo, int rows, int cols) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int half = cols / 2;
  if (i >= (size_t)rows * half) return;
  const int r = (int)(i / half), c = (int)(i % half) * 2;
  const uint32_t x = *reinterpret_cast<const uint32_t*>(a + (size_t)r * lda + c);
  const uint32_t y = *reinterpret_cast<const uint32_t*>(b + (size_t)r * ldb + c);
  *reinterpret_cast<uint32_t*>(out + (size_t)r * ldo + c) =
      pack2(dsk::bf16_lo(x) + dsk::bf16_lo(y), dsk::bf16_hi(x) + dsk::bf16_hi(y));
}

__global__ void k_swiglu(const bf16* gu, int ldg, int width, bf16* out, int ldo, int rows) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int half = width / 2;
  if (i >= (size_t)rows * half) return;
  const int r = (int)(i / half), c = (int)(i % half) * 2;
  const uint32_t gt = *reinterpret_cast<const uint32_t*>(gu + (size_t)r * ldg + c);
  const uint32_t up = *reinterpret_cast<const uint32_t*>(gu + (size_t)r * ldg + width + c);
  const float g0 = dsk::bf16_lo(gt), g1 = dsk::bf16_hi(gt);
  const float s0 = rn_bf16(g0 / (1.0f + expf(-g0))), s1 = rn_bf16(g1 / (1.0f + expf(-g1)));
  *reinterpret_cast<uint32_t*>(out + (size_t)r * ldo + c) = pack2(s0 * dsk::bf16_lo(up), s1 * dsk::bf16_hi(up));
}

__global__ void k_gelu(const bf16* x, int ldx, bf16* out, int ldo, int rows, int cols) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int half = cols / 2;
  if (i >= (size_t)rows * half) return;
  const int r = (int)(i / half), c = (int)(i % half) * 2;
  const uint32_t u = *reinterpret_cast<const uint32_t*>(x + (size_t)r * ldx + c);
  const float a = dsk::bf16_lo(u), b = dsk::bf16_hi(u);
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  *reinterpret_cast<uint32_t*>(out + (size_t)r * ldo + c) =
      pack2(a * 0.5f * (1.0f + erff(a * kInvSqrt2)), b * 0.5f * (1.0f + erff(b * kInvSqrt2)));
}

// ----------------------------------------------------------------------------------------- copy kernels
__global__ void k_patchify(const uint8_t* px, int nh, int nw, const bf16* table, bf16* out) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)nh * nw * kPatchKPad) return;
  const int p = (int)(i / kPatchKPad), k = (int)(i % kPatchKPad);
  bf16 v = f2b(0.f);
  if (k < kPatchK) {
    const int c = k / 196, rem = k % 196, py = rem / 14, pxx = rem % 14;
    const int y = (p / nw) * 14 + py, x = (p % nw) * 14 + pxx;
    v = table[px[((size_t)y * nw * 14 + x) * 3 + c]];
  }
  out[i] = v;
}

__global__ void k_unfold3(const bf16* x, int nh, int nw, bf16* u, int variant) {
  const int lw = (nw + 2) / 3, lh = (nh + 2) / 3;
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)lh * lw * kMergeIn) return;
  const int l = (int)(i / kMergeIn), col = (int)(i % kMergeIn);
  int c, w9;
  if (variant == 1) c = col % kDim, w9 = col / kDim;
  else c = col / 9, w9 = col % 9;
  const int bh = variant == 2 ? l % lh : l / lw, bw = variant == 2 ? l / lh : l % lw;
  const int y = 3 * bh + w9 / 3, xx = 3 * bw + w9 % 3;
  u[i] = (y < nh && xx < nw) ? x[((size_t)y * nw + xx) * kDim + c] : (variant == 3 ? f2b(1.0f) : f2b(0.f));
}

__global__ void k_span(View g, const bf16* start, const bf16* nl, const bf16* end, int lh, int lw, int first,
                       int count, bf16* dst) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  constexpr int kChunks = kLm / 8;
  if (i >= (size_t)count * kChunks) return;
  const int r = first + (int)(i / kChunks), c = (int)(i % kChunks) * 8;
  const int total = lh * (lw + 1) + 2;
  const bf16* src;
  if (r == 0) src = start + c;
  else if (r == total - 1) src = end + c;
  else {
    const int q = r - 1, ri = q / (lw + 1), ci = q % (lw + 1);
    src = ci == lw ? nl + c : at(g, ri * lw + ci, c);
  }
  *reinterpret_cast<uint4*>(dst + (size_t)(i / kChunks) * kLm + c) = *reinterpret_cast<const uint4*>(src);
}

// k_span for columns [col0, col0 + width) of each row (g's column 0 is span column col0; the delimiters are whole rows).
__global__ void k_span_cols(View g, const bf16* start, const bf16* nl, const bf16* end, int lh, int lw, int first,
                            int count, int col0, int width, bf16* dst) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int chunks = width / 8;
  if (i >= (size_t)count * chunks) return;
  const int r = first + (int)(i / chunks), c = (int)(i % chunks) * 8;
  const int total = lh * (lw + 1) + 2;
  const bf16* src;
  if (r == 0) src = start + col0 + c;
  else if (r == total - 1) src = end + col0 + c;
  else {
    const int q = r - 1, ri = q / (lw + 1), ci = q % (lw + 1);
    src = ci == lw ? nl + col0 + c : at(g, ri * lw + ci, c);
  }
  *reinterpret_cast<uint4*>(dst + (size_t)(i / chunks) * width + c) = *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 33, x *= 0xff51afd7ed558ccdull, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ull, x ^= x >> 33;
  return x;
}

// A block covers 16 rows; the partial is a sum of per-element mixes, so no order matters.
__global__ void k_digest(View x, int rows, int cols, uint64_t* part) {
  uint64_t h = 0;
  for (int e = threadIdx.x; e < 16 * cols; e += blockDim.x) {
    const int r = blockIdx.x * 16 + e / cols, c = e % cols;
    if (r >= rows) break;
    const uint16_t v = *reinterpret_cast<const uint16_t*>(at(x, r, c));
    h += mix64(((uint64_t)r * cols + c) * 0x9E3779B97F4A7C15ull ^ v);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) h += __shfl_xor_sync(0xffffffffu, h, off);
  __shared__ uint64_t w[32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x / 32] = h;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t s = 0;
    for (int i = 0; i < (int)blockDim.x / 32; i++) s += w[i];
    part[blockIdx.x] = s;
  }
}

// The sum of k_digest's partials, on the device (one block).
__global__ void k_digest_sum(const uint64_t* part, int n, uint64_t* out) {
  uint64_t h = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) h += part[i];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) h += __shfl_xor_sync(0xffffffffu, h, off);
  __shared__ uint64_t w[32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x / 32] = h;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t s = 0;
    for (int i = 0; i < (int)blockDim.x / 32; i++) s += w[i];
    *out = s;
  }
}

constexpr int kT = 256;
inline unsigned blocks_for(size_t n) { return (unsigned)((n + kT - 1) / kT); }

}  // namespace

namespace {
bool g_pdl = true;

// A kernel that waits (griddepcontrol.wait) before reading what the previous kernel wrote may start while
// that one finishes; k_gemm, k_attn and k_rmsnorm do, and write nothing before the wait.
template <class... KArgs, class... Args>
void launch_dep(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = g_pdl ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

template <int EPI>
void launch_gemm(const GemmArgs& args, cudaStream_t st) {
  static const bool once = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem));
    return true;
  }();
  (void)once;
  launch_dep(k_gemm<EPI>, dim3(args.N / kBN, (args.M + kBM - 1) / kBM), dim3(kGemmThreads), kGemmSmem, st, args);
}

void check_gemm(const char* who, const View& a, const OutView& out, int N, int K) {
  if (N % kBN || K % kBK || a.cb % kBK) die("vit::%s: N %d, K %d, block %d are not multiples of 64", who, N, K, a.cb);
  if (out.cb % kBN || out.ld % 8) die("vit::%s: the output's block width %d is not a multiple of 64 or its row stride %d of 8", who, out.cb, out.ld);
}
}  // namespace

void gemm(const View& a, const bf16* w, const bf16* bias, const OutView& out, int M, int N, int K,
          cudaStream_t st) {
  check_gemm("gemm", a, out, N, K);
  launch_gemm<kEpiPlain>(GemmArgs{a, w, bias, out, M, N, K}, st);
}

void gemm_add(const View& a, const bf16* w, const bf16* bias, const bf16* resid, int ldr, const OutView& out, int M, int N, int K,
              cudaStream_t st) {
  check_gemm("gemm_add", a, out, N, K);
  if (ldr % 8 || (reinterpret_cast<uintptr_t>(resid) & 15)) die("vit::gemm_add: the residual's row stride %d is not a multiple of 8 or its pointer is not 16-byte aligned", ldr);
  launch_gemm<kEpiAdd>(GemmArgs{a, w, bias, out, M, N, K, resid, ldr}, st);
}

void gemm_rope(const View& a, const bf16* w, const bf16* bias, const OutView& out, int M, int N, int K, int rope_cols, const float* cos,
               const float* sin, cudaStream_t st) {
  check_gemm("gemm_rope", a, out, N, K);
  if (rope_cols % kBN || rope_cols < 0 || rope_cols > N) die("vit::gemm_rope: rope_cols %d is not a multiple of 64 within N %d", rope_cols, N);
  if ((reinterpret_cast<uintptr_t>(cos) | reinterpret_cast<uintptr_t>(sin)) & 15) die("vit::gemm_rope: the cos / sin tables are not 16-byte aligned");
  launch_gemm<kEpiRope>(GemmArgs{a, w, bias, out, M, N, K, nullptr, 0, cos, sin, rope_cols}, st);
}

void set_pdl(bool on) { g_pdl = on; }

void gemm_swiglu(const View& a, const bf16* w, const OutView& out, int M, int width, int K, cudaStream_t st) {
  if (width % 32 || K % kBK || a.cb % kBK) die("vit::gemm_swiglu: width %d, K %d, block %d are not multiples of 32, 64 and 64", width, K, a.cb);
  if (out.cb % 32 || out.ld % 8) die("vit::gemm_swiglu: the output's block width %d is not a multiple of 32 or its row stride %d of 8", out.cb, out.ld);
  launch_gemm<kEpiSwiglu>(GemmArgs{a, w, nullptr, out, M, 2 * width, K}, st);
}

void attention(const bf16* q, int ldq, const bf16* k, int ldk, const bf16* v, int ldv, bf16* o, int ldo, int n,
               int heads, cudaStream_t st) {
  launch_dep(k_attn, dim3((n + kAQ - 1) / kAQ, heads), dim3(kAThreads), 0, st, q, ldq, k, ldk, v, ldv, o, ldo, n);
}

void rope_table(int nh, int nw, const float* inv_freq16, float* cos, float* sin, bool swap_axes, cudaStream_t st) {
  InvFreq f;
  for (int i = 0; i < 16; i++) f.f[i] = inv_freq16[i];
  k_rope_table<<<blocks_for((size_t)nh * nw * 32), kT, 0, st>>>(nh, nw, f, cos, sin, swap_axes);
  CUDA_CHECK(cudaGetLastError());
}

void rope_apply(bf16* q, bf16* k, int ld, int n, int heads, const float* cos, const float* sin, cudaStream_t st) {
  k_rope_apply<<<blocks_for((size_t)n * heads * 32), kT, 0, st>>>(q, k, ld, n, heads, cos, sin);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const View& x, const bf16* w, bf16* out, int n, cudaStream_t st) {
  if (x.cb % 128) die("vit::rmsnorm: block width %d is not a multiple of 128", x.cb);
  launch_dep(k_rmsnorm, dim3((n + 7) / 8), dim3(256), 0, st, x, w, out, n);
}

void add(const bf16* a, int lda, const bf16* b, int ldb, bf16* out, int ldo, int rows, int cols, cudaStream_t st) {
  k_add<<<blocks_for((size_t)rows * cols / 2), kT, 0, st>>>(a, lda, b, ldb, out, ldo, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const bf16* gu, int ldg, int width, bf16* out, int ldo, int rows, cudaStream_t st) {
  k_swiglu<<<blocks_for((size_t)rows * width / 2), kT, 0, st>>>(gu, ldg, width, out, ldo, rows);
  CUDA_CHECK(cudaGetLastError());
}

void gelu(const bf16* x, int ldx, bf16* out, int ldo, int rows, int cols, cudaStream_t st) {
  k_gelu<<<blocks_for((size_t)rows * cols / 2), kT, 0, st>>>(x, ldx, out, ldo, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void patchify(const uint8_t* pixels, int nh, int nw, const bf16* table256, bf16* out, cudaStream_t st) {
  k_patchify<<<blocks_for((size_t)nh * nw * kPatchKPad), kT, 0, st>>>(pixels, nh, nw, table256, out);
  CUDA_CHECK(cudaGetLastError());
}

void unfold3(const bf16* x, int nh, int nw, bf16* u, int variant, cudaStream_t st) {
  const Grid g = make_grid(nh, nw);
  k_unfold3<<<blocks_for((size_t)g.merged() * kMergeIn), kT, 0, st>>>(x, nh, nw, u, variant);
  CUDA_CHECK(cudaGetLastError());
}

void span_rows(const View& g, const bf16* start, const bf16* newline, const bf16* end, int lh, int lw, int first,
               int count, bf16* dst, cudaStream_t st) {
  if (g.cb % 8) die("vit::span_rows: block width %d", g.cb);
  const int rows = lh * (lw + 1) + 2;
  if (first < 0 || count < 0 || first + count > rows) die("vit::span_rows: rows [%d, %d) of a span of %d", first, first + count, rows);
  if (count == 0) return;
  k_span<<<blocks_for((size_t)count * (kLm / 8)), kT, 0, st>>>(g, start, newline, end, lh, lw, first, count, dst);
  CUDA_CHECK(cudaGetLastError());
}

void span_rows_cols(const View& g, const bf16* start, const bf16* newline, const bf16* end, int lh, int lw, int first,
                    int count, int col0, int width, bf16* dst, cudaStream_t st) {
  if (g.cb % 8 || col0 % 8 || width % 8 || width < 8 || col0 < 0 || col0 + width > kLm)
    die("vit::span_rows_cols: block width %d, columns [%d, %d)", g.cb, col0, col0 + width);
  const int rows = lh * (lw + 1) + 2;
  if (first < 0 || count < 0 || first + count > rows)
    die("vit::span_rows_cols: rows [%d, %d) of a span of %d", first, first + count, rows);
  if (count == 0) return;
  k_span_cols<<<blocks_for((size_t)count * (width / 8)), kT, 0, st>>>(g, start, newline, end, lh, lw, first, count, col0,
                                                                      width, dst);
  CUDA_CHECK(cudaGetLastError());
}

void digest_to(const View& x, int rows, int cols, uint64_t* scratch_dev, uint64_t* out_dev, cudaStream_t st) {
  const int nb = (rows + 15) / 16;
  k_digest<<<nb, 256, 0, st>>>(x, rows, cols, scratch_dev);
  CUDA_CHECK(cudaGetLastError());
  k_digest_sum<<<1, 256, 0, st>>>(scratch_dev, nb, out_dev);
  CUDA_CHECK(cudaGetLastError());
}

size_t digest_scratch_bytes(int rows) { return (size_t)((rows + 15) / 16) * 8; }

uint64_t digest(const View& x, int rows, int cols, uint64_t* scratch_dev, cudaStream_t st) {
  const int nb = (rows + 15) / 16;
  k_digest<<<nb, 256, 0, st>>>(x, rows, cols, scratch_dev);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint64_t> h(nb);
  // the stream first, then the copy: a copy into pageable memory queued behind the encoder's run waits for it inside the driver,
  // holding the driver's lock for the whole run, and every other thread's CUDA call waits as long
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpyAsync(h.data(), scratch_dev, (size_t)nb * 8, cudaMemcpyDeviceToHost, st));  // the stream is idle: done at once
  uint64_t s = 0;
  for (uint64_t v : h) s += v;
  return s;
}

int load_kernels(double* ms) {  // in the current context, each call: a green context loads its own (the encoder beside decode)
  const auto t0 = std::chrono::steady_clock::now();
  cudaFuncAttributes a;
  const void* const ks[] = {(const void*)k_gemm<kEpiPlain>, (const void*)k_gemm<kEpiAdd>, (const void*)k_gemm<kEpiSwiglu>, (const void*)k_gemm<kEpiRope>,
                            (const void*)k_attn,    (const void*)k_rope_table,
                            (const void*)k_rope_apply, (const void*)k_rmsnorm, (const void*)k_add,
                            (const void*)k_swiglu,   (const void*)k_gelu,    (const void*)k_patchify,
                            (const void*)k_unfold3,  (const void*)k_span,    (const void*)k_span_cols,
                            (const void*)k_digest,   (const void*)k_digest_sum};
  for (const void* k : ks) CUDA_CHECK(cudaFuncGetAttributes(&a, k));
  CUDA_CHECK(cudaFuncSetAttribute(k_gemm<kEpiPlain>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_gemm<kEpiAdd>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_gemm<kEpiSwiglu>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem));
  CUDA_CHECK(cudaFuncSetAttribute(k_gemm<kEpiRope>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem));
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return (int)(sizeof ks / sizeof ks[0]);
}

}  // namespace vit
