// The indexer for prefill chunks (M5): attn::index_score's dense scores for thousands of rows, and the
// top-k selection in L2-sized batches of rows.
//
// The O(n^2) part of prefill: every row scores every compressed position before it (32 heads x 128 dims of
// e2m1 with ue8m0 per 32, the mxf4nvf4 MMA). attn's kernel stages 8 rows of q and reloads the keys for every
// 8 rows; here a CTA keeps 256 positions of keys in registers as the MMA's A operand (16 positions per
// tile, two tiles per warp) and streams q through shared memory for all of its rows, so keys are read once
// per CTA and q once per position block. The epilogue is attn's in the same order (bf16 rounding of each
// head's dot product, relu, times the head weight, rounded, fp32 sum over heads in head order, then over
// the lane quad), with the relu-multiply-round done two heads at a time in bf16x2: keys are bit-identical.
#include <algorithm>
#include <vector>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/deepselect_rule.h"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kIdxHeads;

constexpr int kSThreads = 256, kSWarps = kSThreads / 32, kSTiles = 2;
constexpr int kSPos = kSWarps * kSTiles * 16;  // positions per CTA
constexpr int kSRows = 8;                      // rows of q per shared-memory stage
static_assert(kSPos % attn::kScoreAlign == 0 || attn::kScoreAlign % kSPos == 0, "keys_stride padding");

struct SArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio, rows_per_cta;
  const uint8_t* k;
  const uint32_t* ksc;
  uint16_t* keys;
  int keys_stride;
  uint16_t* bkeys;
  int bkeys_stride;
  const uint32_t* list;  // the session's chunk list (attn.h Compressed)
};

__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) { return (b & 0x8000) ? (~b & 0xFFFF) : (b | 0x8000); }
// (lo, hi) -> bf16x2, round to nearest even
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// bf16(max(x, 0) * w) for two bf16 pairs (the product of two bf16 values is exact before the rounding)
__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}

struct SSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
};

template <bool POOL>
__global__ void __launch_bounds__(kSThreads) score_p_kernel(SArgs a) {
  __shared__ __align__(16) SSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;  // the dense scan: the last row's length
  const int base = blockIdx.x * kSPos;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  auto stage = [&](int rc, int st) {  // rows rc.. of q, scales, weights and lengths into stage st
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  };
  stage(r0, 0);
  pa::cp_commit();

  // this warp's keys: tile j holds positions i0 + g (MMA rows g) and i0 + 8 + g (rows g + 8)
  uint4 k0[kSTiles], k1[kSTiles];
  uint32_t sa[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {
    const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      const size_t e = attn::pool_ent(a.list, (uint32_t)p0);
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
      s0 = __ldg(a.ksc + e);
    }
    if (p1 < n) {
      const size_t e = attn::pool_ent(a.list, (uint32_t)p1);
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
      s1 = __ldg(a.ksc + e);
    }
    sa[j] = (t & 1) ? s1 : s0;  // a lane supplies the scales of MMA row g + 8(t&1)
  }
  // output words: lane L < 16 writes positions 2m, 2m+1 (m = L & 7) of tile L >> 3, gathered from the
  // lanes holding them (t = 0: positions g, t = 1: positions 8 + g)
  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;

  for (int rc = r0, it = 0; rc < r1; rc += kSRows, ++it) {
    const int st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + kSRows < r1) stage(rc + kSRows, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      uint32_t kv[kSTiles], bk0[kSTiles], bk1[kSTiles];
      if (base < len) {  // CTA-uniform: all tiles computed, positions past len masked
        float d[kSTiles][4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
            pa::mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
            pa::mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
          }
        }
        uint32_t wpk[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
        }
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const int i0 = base + (warp * kSTiles + j) * 16;
          float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
            acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
            acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
            acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
            acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
          }
          acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
          acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
          acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
          acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
          const uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(acc0)) : 0u;
          const uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(acc1)) : 0u;
          kv[j] = t == 0 ? key0 : key1;
          bk0[j] = key0;
          bk1[j] = key1;
        }
      } else {
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) kv[j] = bk0[j] = bk1[j] = 0;
      }
      const int r = rc + rr;
      uint32_t wd = 0;
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        const uint32_t lo = __shfl_sync(0xffffffffu, kv[j], src_lo), hi = __shfl_sync(0xffffffffu, kv[j], src_hi);
        if ((lane >> 3) == j) wd = lo | hi << 16;
      }
      if (lane < 8 * kSTiles)
        reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + base + warp * kSTiles * 16)[lane] = wd;
      if constexpr (POOL) {  // block maxima over g: blocks i0/8 and i0/8 + 1 of each tile
        const int pin = len > 0 ? (len - 1) >> 3 : -1;
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {
            bk0[j] = max(bk0[j], __shfl_xor_sync(0xffffffffu, bk0[j], o));
            bk1[j] = max(bk1[j], __shfl_xor_sync(0xffffffffu, bk1[j], o));
          }
          if (lane == 0) {
            const int b = (base + (warp * kSTiles + j) * 16) >> 3;
            uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
            brow[b] = b == pin ? 0xFFFF : (uint16_t)bk0[j];
            brow[b + 1] = b + 1 == pin ? 0xFFFF : (uint16_t)bk1[j];
          }
        }
      }
    }
  }
}

}  // namespace

void index_score_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n,
                   uint16_t* keys, int keys_stride, uint16_t* bkeys, int bkeys_stride, cudaStream_t s) {
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  if (rows <= 0 || max_n <= 0) return;
  const int nblk = (max_n + kSPos - 1) / kSPos;
  if (keys_stride < nblk * kSPos || (bkeys && bkeys_stride < nblk * kSPos / 8))
    die("index_score_p: strides %d/%d for %d positions", keys_stride, bkeys_stride, max_n);
  // enough CTAs for ~8 per SM: split the rows when the positions alone give too few
  const int rchunks = (rows + kSRows - 1) / kSRows;
  const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));
  const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * kSRows;
  if (ik.slot) die("index_score_p: one session (no slot table)");
  attn::check_slots(ik, "index_score_p");
  SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
          keys, keys_stride, bkeys, bkeys_stride, ik.list};
  dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
  if (bkeys)
    score_p_kernel<true><<<grid, kSThreads, 0, s>>>(a);
  else
    score_p_kernel<false><<<grid, kSThreads, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

// ---- DeepSelect ----------------------------------------------------------------------------------------------------
// The top-512 of every row's scores without writing the scores (adapted from tu95/tu95-dgx-ds4.1, MIT: the waves, the candidate
// compaction and the idea of the exact fallback). The blocks of 256 positions are scored in waves, in a pseudo-random order, so
// that the first wave samples the whole range. A position is kept only if it beats the 512th best of the positions seen before it
// (a higher key, or an equal one at a lower position: the order attn::index_topk selects by), which almost none do; after each wave
// one CTA per row keeps the exact best 512 of what it holds and publishes the new 512th best. The scores are computed by the code of
// score_p_kernel, so a key is the key attn::index_score gives; the picks are attn::index_topk's: the keys above the threshold key
// and the first `need` equal to it by position, in ascending position, as pool entries, -1 padded. A row whose survivors outgrow its
// candidate room (a block of equal maxima) is selected by ds_fallback_kernel, exactly, from its own three passes over the scores.
// The candidates live in the caller's score buffer (batch x keys_stride keys, which a pass without DeepSelect fills with scores),
// as many rows at a time as the room holds.
constexpr int kDsK = 512;                    // the selection's size
constexpr int kDsMinCap = 5120;              // the minimum candidate room of a row (wave 0 holds 2,048; the first threshold keeps 512)
constexpr int kDsFirstWave = 8;              // blocks of the first wave (2,048 positions)

struct DsSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
  uint64_t thr[2][kSRows];
};

struct DsArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio, rows_per_cta;
  const uint8_t* k;
  const uint32_t* ksc;
  const uint32_t* list;
  int nblk, blk_start, blk_count, perm;  // the scan's blocks, and this wave's; step blk_start + i visits block (step * perm) % nblk
  const uint64_t* thr;                   // [rows]: (key << 32) | ~position of the row's 512th best so far; 0 means fewer than 512
  uint16_t* cand_key;                    // [rows][cap]
  int* cand_idx;
  uint32_t* cand_cnt;                    // [rows]: the number of entries held
  int cap;
  uint32_t* overflow;                    // [rows]: set when a wave's survivors do not fit
};

__global__ void ds_fill_kernel(uint32_t* p, int n, uint32_t v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

// a position as the pool entry attention reads it (attn::index_topk's xlt)
__device__ __forceinline__ int ds_pool_pos(const uint32_t* list, int p) {
  if (!list || p < 0) return p;
  const uint32_t e = (uint32_t)p;
  return (int)((__ldg(list + (e >> attn::kChunkShift)) << attn::kChunkShift) | (e & (attn::kChunkEntries - 1)));
}

// Wave 0 (!THR) keeps every key of its blocks, in slots by position; later waves keep what beats the row's threshold.
template <bool THR>
__global__ void __launch_bounds__(kSThreads) ds_wave_kernel(DsArgs a) {
  __shared__ __align__(16) DsSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int w_idx = blockIdx.x;
  const int blk = (int)(((uint64_t)(a.blk_start + w_idx) * (uint32_t)a.perm) % (uint32_t)a.nblk);
  const int base = blk * kSPos;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;  // the scan length, which is the last row's length
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (r0 >= r1) return;
  const int loc = t * 8 + g;  // for lanes t < 2, the slot of position i0 + loc within a tile
  if (base >= n) {
    if (!THR && t < 2)
      for (int r = r0; r < r1; ++r) {
        uint16_t* ck = a.cand_key + (size_t)r * a.cap + w_idx * kSPos + warp * kSTiles * 16;
        for (int j = 0; j < kSTiles; ++j) ck[16 * j + loc] = 0;
      }
    return;
  }

  auto stage = [&](int rc, int st) {  // loads rows rc.. of q, scales, weights, lengths and thresholds into stage st
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) {
      sm.len[st][tid] = min((__ldg(a.pos + rc + tid) + 1) / a.ratio, n);  // no key past the scan, as in the batches' scores
      sm.thr[st][tid] = THR ? __ldg(a.thr + rc + tid) : 0ull;
    }
  };
  stage(r0, 0);
  pa::cp_commit();

  // this warp's keys: tile j holds positions i0 + g (MMA rows g) and i0 + 8 + g (rows g + 8), as in score_p_kernel
  uint4 k0[kSTiles], k1[kSTiles];
  uint32_t sa[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {
    const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      const size_t e = attn::pool_ent(a.list, (uint32_t)p0);
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
      s0 = __ldg(a.ksc + e);
    }
    if (p1 < n) {
      const size_t e = attn::pool_ent(a.list, (uint32_t)p1);
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
      s1 = __ldg(a.ksc + e);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  for (int rc = r0, it = 0; rc < r1; rc += kSRows, ++it) {
    const int st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + kSRows < r1) stage(rc + kSRows, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr], r = rc + rr;
      uint32_t kv[kSTiles];  // for lanes t < 2, the key of position i0 + loc of tile j (0 means past the row's length)
      if (base < len) {      // CTA-uniform: all tiles computed, positions past len masked (score_p_kernel's arithmetic)
        float d[kSTiles][4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
            pa::mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
            pa::mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
          }
        }
        uint32_t wpk[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
        }
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const int i0 = base + (warp * kSTiles + j) * 16;
          float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
            acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
            acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
            acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
            acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
          }
          acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
          acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
          acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
          acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
          const uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(acc0)) : 0u;
          const uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(acc1)) : 0u;
          kv[j] = t == 0 ? key0 : key1;
        }
      } else {
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) kv[j] = 0;
      }
      uint16_t* ck = a.cand_key + (size_t)r * a.cap;
      int* ci = a.cand_idx + (size_t)r * a.cap;
      if constexpr (!THR) {
        if (t < 2)
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            const int slot = w_idx * kSPos + (warp * kSTiles + j) * 16 + loc;
            ck[slot] = (uint16_t)kv[j];
            ci[slot] = base + (warp * kSTiles + j) * 16 + loc;
          }
      } else {
        const uint64_t th = sm.thr[st][rr];
        const uint32_t thr_k = (uint32_t)(th >> 32), thr_inv = (uint32_t)th;
        uint32_t hit = 0;
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const int p = base + (warp * kSTiles + j) * 16 + loc;
          if (t < 2 && (kv[j] > thr_k || (kv[j] != 0u && kv[j] == thr_k && (uint32_t)(~p) > thr_inv))) hit |= 1u << j;
        }
        if (__any_sync(0xffffffffu, hit != 0)) {
          uint32_t m[kSTiles], tot = 0, pre = 0;
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            m[j] = __ballot_sync(0xffffffffu, (hit >> j) & 1u);
            tot += __popc(m[j]);
          }
          uint32_t wb = 0;
          if (lane == 0) wb = atomicAdd(&a.cand_cnt[r], tot);
          wb = __shfl_sync(0xffffffffu, wb, 0);
          if (wb + tot > (uint32_t)a.cap) {
            if (lane == 0) a.overflow[r] = 1u;
          } else {
            const uint32_t below = (1u << lane) - 1u;
#pragma unroll
            for (int j = 0; j < kSTiles; ++j) {
              if ((hit >> j) & 1u) {
                const uint32_t o = wb + pre + __popc(m[j] & below);
                __stcs(ck + o, (uint16_t)kv[j]);
                __stcs(ci + o, base + (warp * kSTiles + j) * 16 + loc);
              }
              pre += __popc(m[j]);
            }
          }
        }
      }
    }
  }
}

// exclusive prefix sum over 256 threads; *total receives the total. wtmp holds 16 words.
__device__ __forceinline__ uint32_t ds_scan256(uint32_t v, uint32_t* wtmp, uint32_t* total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wtmp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t s = lane < 8 ? wtmp[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    if (lane < 8) wtmp[8 + lane] = s;
  }
  __syncthreads();
  *total = wtmp[15];
  return (warp ? wtmp[8 + warp - 1] : 0u) + x - v;
}

// One CTA per row: the exact best 512 of the row's candidates (by key, then by lower position), and the threshold they make. In a wave that is not the last,
// the 512 are kept at the front of the room, and their count and the 512th best (0 while there are fewer) are published. In the last wave,
// the picks are written in ascending position as pool entries, -1 padded. A row whose room overflowed is left to ds_fallback_kernel.
template <bool FINAL>
__global__ void __launch_bounds__(256) ds_compact_kernel(uint16_t* cand_key, int* cand_idx, uint32_t* cand_cnt, int cap,
                                                         uint64_t* g_thr, const uint32_t* overflow, int* out_pos,
                                                         uint16_t* out_key, const uint32_t* list) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (overflow[r]) return;
  const uint32_t n = cand_cnt[r];
  uint16_t* ck = cand_key + (size_t)r * cap;
  int* ci = cand_idx + (size_t)r * cap;
  __shared__ uint32_t h[256], wtmp[16], s_info[6];
  __shared__ uint16_t sk[kDsK];
  __shared__ int si[kDsK];

  h[tid] = 0;
  __syncthreads();
  for (uint32_t i = tid; i < n; i += 256) {
    const uint32_t v = ck[i];
    if (v) atomicAdd(&h[v >> 8], 1u);
  }
  __syncthreads();
  const uint32_t c_hi = h[255 - tid];
  uint32_t tot_hi;
  const uint32_t pre_hi = ds_scan256(c_hi, wtmp, &tot_hi);
  const uint32_t K = min((uint32_t)kDsK, tot_hi);
  if (K == 0) {
    if constexpr (!FINAL) {
      if (tid == 0) cand_cnt[r] = 0, g_thr[r] = 0ull;
    } else {
      for (int i = tid; i < kDsK; i += 256) out_pos[(size_t)r * kDsK + i] = -1, out_key[(size_t)r * kDsK + i] = 0;
    }
    return;
  }

  if (tot_hi <= (uint32_t)kDsK) {  // all of them are among the best 512
    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      const uint32_t v = ck[i];
      if (v) {
        const uint32_t o = atomicAdd(&s_info[0], 1u);
        sk[o] = (uint16_t)v, si[o] = ci[i];
      }
    }
    __syncthreads();
    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) ck[i] = sk[i], ci[i] = si[i];
      if (tid == 0) {
        cand_cnt[r] = K;
        uint64_t mn = ~0ull;  // the 512th best, once there are 512
        if (K == (uint32_t)kDsK)
          for (int i = 0; i < kDsK; ++i) mn = min(mn, ((uint64_t)sk[i] << 32) | (uint32_t)(~si[i]));
        g_thr[r] = K == (uint32_t)kDsK ? mn : 0ull;
      }
      return;
    }
  } else {
    if (pre_hi < K && K <= pre_hi + c_hi) s_info[0] = 255 - tid, s_info[1] = pre_hi;
    __syncthreads();
    const uint32_t b_hi = s_info[0], above_hi = s_info[1];
    h[tid] = 0;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      const uint32_t v = ck[i];
      if (v && (v >> 8) == b_hi) atomicAdd(&h[v & 255], 1u);
    }
    __syncthreads();
    const uint32_t c_lo = h[255 - tid];
    uint32_t tot_lo;
    const uint32_t pre_lo = ds_scan256(c_lo, wtmp, &tot_lo);
    if (above_hi + pre_lo < K && K <= above_hi + pre_lo + c_lo) s_info[2] = (b_hi << 8) | (255 - tid), s_info[3] = K - (above_hi + pre_lo), s_info[4] = c_lo;
    __syncthreads();
    const uint32_t theta = s_info[2], need = s_info[3], n_ties = s_info[4];
    uint32_t idx_thr;  // the keys equal to theta that are taken: the `need` lowest positions among them
    if (n_ties > need) {
      uint32_t prefix = 0, rem = need;
      for (int sh = 16; sh >= 0; sh -= 8) {  // the position's three bytes, high to low
        h[tid] = 0;
        __syncthreads();
        const uint32_t mask = sh == 16 ? 0u : ~((1u << (sh + 8)) - 1u);
        for (uint32_t i = tid; i < n; i += 256)
          if (ck[i] == theta) {
            const uint32_t id = (uint32_t)ci[i];
            if ((id & mask) == prefix) atomicAdd(&h[(id >> sh) & 255u], 1u);
          }
        __syncthreads();
        const uint32_t c_id = h[tid];
        uint32_t tot_id;
        const uint32_t pre_id = ds_scan256(c_id, wtmp, &tot_id);
        if (pre_id < rem && rem <= pre_id + c_id) s_info[5] = tid, s_info[0] = pre_id;
        __syncthreads();
        prefix |= s_info[5] << sh;
        rem -= s_info[0];
        __syncthreads();
      }
      idx_thr = prefix;
    } else {  // all of them are taken
      if (tid == 0) s_info[5] = 0u;
      __syncthreads();
      uint32_t mx = 0u;
      for (uint32_t i = tid; i < n; i += 256)
        if (ck[i] == theta) mx = max(mx, (uint32_t)ci[i]);
      atomicMax(&s_info[5], mx);
      __syncthreads();
      idx_thr = s_info[5];
    }
    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      const uint32_t v = ck[i];
      const int id = ci[i];
      if (v > theta || (v == theta && (uint32_t)id <= idx_thr)) {
        const uint32_t o = atomicAdd(&s_info[0], 1u);
        sk[o] = (uint16_t)v, si[o] = id;
      }
    }
    __syncthreads();
    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) ck[i] = sk[i], ci[i] = si[i];
      if (tid == 0) {
        cand_cnt[r] = K;
        g_thr[r] = ((uint64_t)theta << 32) | (uint32_t)(~idx_thr);
      }
      return;
    }
  }

  // the picks, by ascending position (a bitonic sort of the K, padded past them)
  for (uint32_t i = K + tid; i < (uint32_t)kDsK; i += 256) si[i] = 0x7fffffff, sk[i] = 0;
  __syncthreads();
  for (int size = 2; size <= kDsK; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int p = 2 * tid - (tid & (stride - 1)), partner = p ^ stride;
      const bool asc = (p & size) == 0;
      const int a_id = si[p], b_id = si[partner];
      if ((a_id > b_id) == asc) {
        si[p] = b_id, si[partner] = a_id;
        const uint16_t tk = sk[p];
        sk[p] = sk[partner], sk[partner] = tk;
      }
      __syncthreads();
    }
  for (int i = tid; i < kDsK; i += 256) {
    out_pos[(size_t)r * kDsK + i] = i < (int)K ? ds_pool_pos(list, si[i]) : -1;
    out_key[(size_t)r * kDsK + i] = i < (int)K ? sk[i] : 0;
  }
}

struct DsFbArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio;
  const uint8_t* k;
  const uint32_t* ksc;
  const uint32_t* list;
  const uint32_t* overflow;
  int* out_pos;
  uint16_t* out_key;
};

// One CTA per row that overflowed: attn::index_topk's selection from scores computed three times (the 256-bin histogram of the keys' high
// byte, the low byte's histogram inside the bin of the 512th, and the ordered pass): a block's 256 keys go through shared memory so that the
// pass takes them by ascending position, the first `need` keys equal to the threshold included.
__global__ void __launch_bounds__(256) ds_fallback_kernel(DsFbArgs a) {
  const int r = blockIdx.x;
  if (!a.overflow[r]) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int len = min((__ldg(a.pos + r) + 1) / a.ratio, n);
  __shared__ __align__(16) uint8_t sq[kIdxHeads][64];
  __shared__ uint32_t ssc[kIdxHeads], wtmp[16], s_info[6];
  __shared__ float sw[kIdxHeads];
  __shared__ uint32_t h[256];
  __shared__ uint16_t skey[kSPos];
  for (int i = tid; i < kIdxHeads * 4; i += 256)
    reinterpret_cast<uint4*>(&sq[0][0])[i] = reinterpret_cast<const uint4*>(a.q + (size_t)r * kIdxHeads * 64)[i];
  if (tid < kIdxHeads) ssc[tid] = a.qsc[(size_t)r * kIdxHeads + tid], sw[tid] = a.w[(size_t)r * kIdxHeads + tid];
  __syncthreads();

  // the keys of positions base .. base + 255 into skey[position - base] (score_p_kernel's arithmetic, one row)
  auto score_block = [&](int base) {
    uint4 k0[kSTiles], k1[kSTiles];
    uint32_t sa[kSTiles];
#pragma unroll
    for (int j = 0; j < kSTiles; ++j) {
      const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
      k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
      uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
      if (p0 < n) {
        const size_t e = attn::pool_ent(a.list, (uint32_t)p0);
        k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
        s0 = __ldg(a.ksc + e);
      }
      if (p1 < n) {
        const size_t e = attn::pool_ent(a.list, (uint32_t)p1);
        k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + e * 64) + t);
        s1 = __ldg(a.ksc + e);
      }
      sa[j] = (t & 1) ? s1 : s0;
    }
    float d[kSTiles][4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int h8 = nt * 8 + g;
      const uint4 qv = *reinterpret_cast<const uint4*>(&sq[h8][16 * t]);
      const uint32_t qs = ssc[h8];
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
        pa::mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
        pa::mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
      }
    }
    uint32_t wpk[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 ww = *reinterpret_cast<const float2*>(&sw[nt * 8 + 2 * t]);
      wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    }
#pragma unroll
    for (int j = 0; j < kSTiles; ++j) {
      const int i0 = base + (warp * kSTiles + j) * 16;
      float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
        const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
        acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
        acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
        acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
        acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
      }
      acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
      acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
      acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
      acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
      const uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(acc0)) : 0u;
      const uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(acc1)) : 0u;
      if (t < 2) skey[(warp * kSTiles + j) * 16 + t * 8 + g] = (uint16_t)(t == 0 ? key0 : key1);
    }
    __syncthreads();
  };

  // pass 1: the histogram of the keys' high byte
  h[tid] = 0;
  __syncthreads();
  for (int base = 0; base < len; base += kSPos) {
    score_block(base);
    if (const uint32_t k = skey[tid]) atomicAdd(&h[k >> 8], 1u);
    __syncthreads();
  }
  const uint32_t c_hi = h[255 - tid];
  uint32_t tot_hi;
  const uint32_t pre_hi = ds_scan256(c_hi, wtmp, &tot_hi);
  const uint32_t K = min((uint32_t)kDsK, tot_hi);
  int* op = a.out_pos + (size_t)r * kDsK;
  uint16_t* ok = a.out_key + (size_t)r * kDsK;
  if (K == 0) {
    for (int i = tid; i < kDsK; i += 256) op[i] = -1, ok[i] = 0;
    return;
  }
  if (pre_hi < K && K <= pre_hi + c_hi) s_info[0] = 255 - tid, s_info[1] = pre_hi;
  __syncthreads();
  const uint32_t b_hi = s_info[0], above_hi = s_info[1];
  // pass 2: the low byte's histogram inside that bin
  h[tid] = 0;
  __syncthreads();
  for (int base = 0; base < len; base += kSPos) {
    score_block(base);
    if (const uint32_t k = skey[tid]) {
      if ((k >> 8) == b_hi) atomicAdd(&h[k & 255], 1u);
    }
    __syncthreads();
  }
  const uint32_t c_lo = h[255 - tid];
  uint32_t tot_lo;
  const uint32_t pre_lo = ds_scan256(c_lo, wtmp, &tot_lo);
  if (above_hi + pre_lo < K && K <= above_hi + pre_lo + c_lo) s_info[2] = (b_hi << 8) | (255 - tid), s_info[3] = K - (above_hi + pre_lo);
  if (tid == 0) s_info[4] = 0u, s_info[5] = 0u;  // taken so far, keys equal to theta seen so far
  __syncthreads();
  const uint32_t theta = s_info[2], need = s_info[3];
  // pass 3: by ascending position, the keys above theta and the first `need` equal to it
  for (int base = 0; base < len; base += kSPos) {
    score_block(base);
    const uint32_t k = skey[tid];
    const bool eq = k == theta, gt = k > theta;
    uint32_t tot_eq, tot_tk;
    const uint32_t pre_eq = ds_scan256(eq ? 1u : 0u, wtmp, &tot_eq);
    const bool take = gt || (eq && s_info[5] + pre_eq < need);
    const uint32_t pre_tk = ds_scan256(take ? 1u : 0u, wtmp, &tot_tk);
    if (take) {
      const uint32_t o = s_info[4] + pre_tk;
      if (o < (uint32_t)kDsK) op[o] = ds_pool_pos(a.list, base + tid), ok[o] = (uint16_t)k;
    }
    __syncthreads();
    if (tid == 0) s_info[4] += tot_tk, s_info[5] += tot_eq;
    __syncthreads();
  }
  for (uint32_t i = K + tid; i < (uint32_t)kDsK; i += 256) op[i] = -1, ok[i] = 0;
}

// the candidate room in the caller's score buffer: [g_thr nr u64][cand_cnt nr][overflow nr][cand_key nr cap u16][cand_idx nr cap i32]
inline size_t ds_a256(size_t b) { return (b + 255u) & ~(size_t)255u; }
struct DsLayout {
  size_t thr, cnt, ovf, ckey, cidx, bytes;
};
inline DsLayout ds_layout(int nr, int cap) {
  DsLayout l{};
  size_t off = 0;
  l.thr = off, off += ds_a256((size_t)nr * 8u);
  l.cnt = off, off += ds_a256((size_t)nr * 4u);
  l.ovf = off, off += ds_a256((size_t)nr * 4u);
  l.ckey = off, off += ds_a256((size_t)nr * cap * 2u);
  l.cidx = off, off += ds_a256((size_t)nr * cap * 4u);
  l.bytes = off;
  return l;
}

int g_ds_mode = 0;  // DSGB10_PF_DEEPSELECT, set once at the start (index_deepselect)

int ds_gcd(int a, int b) {
  while (b) {
    const int t = a % b;
    a = b, b = t;
  }
  return a;
}
// a step that visits every block once, in an order that spreads the first waves over the whole scan: about the golden ratio of n
int ds_coprime(int n) {
  if (n <= 2) return 1;
  int p = std::max(1, (int)(n * 0.6180339887498949));
  while (ds_gcd(p, n) != 1) ++p;
  return p;
}

// The number of rows DeepSelect takes at a time and their candidate room (a chunk of 0 means not at all); the room is the score buffer of `batch` rows.
struct DsPlan {
  int chunk = 0, cap = 0;
};
DsPlan ds_plan(int rows, int batch, int keys_stride) {
  const size_t avail = (size_t)batch * (size_t)keys_stride * sizeof(uint16_t);
  auto cap_for = [&](int nr) -> int {
    const size_t mb = ds_layout(nr, 0).bytes + 512u;
    if (avail <= mb) return 0;
    return std::min<int>(16384, (int)((avail - mb) / ((size_t)nr * 6u)) & ~255);
  };
  DsPlan p;
  p.chunk = rows, p.cap = cap_for(rows);
  if (p.cap < kDsMinCap) {  // fewer rows at a time, each with room for 6,144
    const size_t per_row = (size_t)6144 * 6u + 32u;
    const int most = avail > 1024u ? (int)std::min<size_t>(rows, (avail - 1024u) / per_row) : 0;
    p.chunk = most / kSRows * kSRows, p.cap = p.chunk > 0 ? cap_for(p.chunk) : 0;
  }
  if (p.cap < kDsMinCap || p.chunk < std::min(rows, 128)) p = DsPlan{};
  return p;
}

}  // namespace

void index_deepselect(int mode) { g_ds_mode = mode; }

int index_deepselect_overflow_rows(const uint16_t* keys, int rows, int batch, int keys_stride, cudaStream_t s) {
  const DsPlan pl = ds_plan(rows, batch, keys_stride);
  if (pl.chunk <= 0) return -1;
  const DsLayout lay = ds_layout(pl.chunk, pl.cap);
  std::vector<uint32_t> h(pl.chunk);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), reinterpret_cast<const uint8_t*>(keys) + lay.ovf, (size_t)pl.chunk * 4u, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  int n = 0;
  for (uint32_t v : h) n += v != 0;
  return n;
}

namespace {

// DeepSelect over rows [0, rows) in chunks of the plan's size; the picks are written to out_pos / out_key [rows][512]
void ds_run(const attn::IndexQ& q, const int* pos, int rows, int ratio, const attn::IndexKeys& ik, int max_n, uint16_t* keys,
            const DsPlan& pl, int* out_pos, uint16_t* out_key, cudaStream_t s) {
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  const int nblk = (max_n + kSPos - 1) / kSPos, perm = ds_coprime(nblk);
  std::vector<int> cuts;  // the blocks visited by the end of each wave
  if (nblk <= 2 * kDsFirstWave) {
    cuts.push_back(nblk);
  } else {
    for (int w = kDsFirstWave; w < nblk; w *= 4) cuts.push_back(w);
    cuts.push_back(nblk);
  }
  for (int r0 = 0; r0 < rows; r0 += pl.chunk) {
    const int nr = std::min(pl.chunk, rows - r0);
    const DsLayout lay = ds_layout(nr, pl.cap);
    uint8_t* b = reinterpret_cast<uint8_t*>(keys);
    uint64_t* g_thr = reinterpret_cast<uint64_t*>(b + lay.thr);
    uint32_t* cnt = reinterpret_cast<uint32_t*>(b + lay.cnt);
    uint32_t* ovf = reinterpret_cast<uint32_t*>(b + lay.ovf);
    uint16_t* ckey = reinterpret_cast<uint16_t*>(b + lay.ckey);
    int* cidx = reinterpret_cast<int*>(b + lay.cidx);
    const uint8_t* qb = q.q + (size_t)r0 * kIdxHeads * 64;
    const uint32_t* qsc = q.sc + (size_t)r0 * kIdxHeads;
    const float* wb = q.w + (size_t)r0 * kIdxHeads;
    const int* posb = pos + r0;
    int* opb = out_pos + (size_t)r0 * kDsK;
    uint16_t* okb = out_key + (size_t)r0 * kDsK;
    ds_fill_kernel<<<(nr + 255) / 256, 256, 0, s>>>(cnt, nr, (uint32_t)(cuts[0] * kSPos));  // wave 0 holds all its keys
    CUDA_CHECK(cudaMemsetAsync(ovf, 0, (size_t)nr * 4u, s));
    int start = 0;
    for (size_t wi = 0; wi < cuts.size(); ++wi) {
      const int cn = cuts[wi] - start;
      const int rchunks = (nr + kSRows - 1) / kSRows;
      const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + cn - 1) / cn));  // about 8 CTAs per SM
      const int rpc = (rchunks + ysplit - 1) / ysplit * kSRows;
      const DsArgs a{qb, qsc, wb, posb, nr, ratio, rpc, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), ik.list,
                     nblk, start, cn, perm, g_thr, ckey, cidx, cnt, pl.cap, ovf};
      const dim3 grid(cn, (nr + rpc - 1) / rpc);
      if (wi == 0) ds_wave_kernel<false><<<grid, kSThreads, 0, s>>>(a);
      else ds_wave_kernel<true><<<grid, kSThreads, 0, s>>>(a);
      if (wi + 1 == cuts.size()) ds_compact_kernel<true><<<nr, 256, 0, s>>>(ckey, cidx, cnt, pl.cap, g_thr, ovf, opb, okb, ik.list);
      else ds_compact_kernel<false><<<nr, 256, 0, s>>>(ckey, cidx, cnt, pl.cap, g_thr, ovf, opb, okb, ik.list);
      start = cuts[wi];
    }
    const DsFbArgs fb{qb, qsc, wb, posb, nr, ratio, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), ik.list, ovf, opb, okb};
    ds_fallback_kernel<<<nr, 256, 0, s>>>(fb);  // a row that overflowed (almost always there is none: the CTAs leave at once)
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace

void index_topk_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n, int batch,
                  uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key, uint16_t* bkeys,
                  int pool_k, int* pool_pos, uint16_t* pool_key, cudaStream_t s) {
  // DeepSelect: a long dense scan's top-512, with no scores written (the same picks, bit for bit)
  if (g_ds_mode > 0 && !bkeys && kmax == kDsK && rows > 0 && !ik.slot &&
      max_n >= (g_ds_mode == 2 ? deepselect::kMinPositionsAny : deepselect::kMinPositions) && max_n <= deepselect::kMaxPositions) {
    const DsPlan pl = ds_plan(rows, batch, keys_stride);
    if (pl.chunk > 0) {
      attn::check_slots(ik, "index_topk_p");
      ds_run(q, pos, rows, ratio, ik, max_n, keys, pl, out_pos, out_key, s);
      return;
    }
  }
  for (int r0 = 0; r0 < rows; r0 += batch) {
    const int nr = std::min(batch, rows - r0);
    const attn::IndexQ qb{q.q + (size_t)r0 * kIdxHeads * 64, q.sc + (size_t)r0 * kIdxHeads, q.w + (size_t)r0 * kIdxHeads};
    index_score_p(qb, pos + r0, nr, ratio, ik, max_n, keys, keys_stride, bkeys, keys_stride / 8, s);
    attn::index_topk(keys, keys_stride, pos + r0, nr, ratio, attn::IndexScan{}, max_n, false, kmax,
                     out_pos + (size_t)r0 * kmax, out_key + (size_t)r0 * kmax, kmax, s, ik.list, ik.list_stride);
    if (bkeys)
      attn::index_topk(bkeys, keys_stride / 8, pos + r0, nr, ratio, attn::IndexScan{}, max_n, true, pool_k,
                       pool_pos + (size_t)r0 * pool_k, pool_key + (size_t)r0 * pool_k, pool_k, s);
  }
}

}  // namespace dsk
