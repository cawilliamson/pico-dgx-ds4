// The image encoder on the GPU: every kernel and the tower, four ranks against the unsplit run, in bytes.
//   vit_test [--kernels] [--tower] [--repeat] [--lockstep] [--pair] [--quarter] [--hooks] [--chunks]
//            [--wrong NAME|all] [--model DIR] [--blocks N] [--grid HxW ...]
// With no selection it runs the eight parts kernels, tower, repeat, lockstep (a rank's phase machine, vit::RankRun,
// stepped four at a time on this one GPU), pair, quarter, hooks and wrong. The weights are the checkpoint's under --model DIR, else a
// reproducible random set. --blocks N runs the first N blocks only (default 4; 32 is the whole tower).
// --wrong runs the split tower with one deliberate error: it must give other bytes than the unsplit run.
// --lockstep: four RankRuns with the copy gather give run_split's bytes (spans, x after every block, the number of
// gathers), also run as two calls with every buffer but x and the rotary table poisoned between them; a driver that skips
// one gather and the swap-shard weights must give other bytes.
// --pair: images through vit::run_overlapped (two in flight, each on its own stream, every gather on one comm stream):
// each image's span rows equal the image alone's, bytes, small + large, large + small, one in flight, a sequence of five of
// mixed sizes, a split image's second range beside the next image; the gathers in the turn order; and a control: rank 1's
// runs exchanged between two images of one grid (what the ring does when one rank takes the turns the other way round)
// must put the other image's span on rank 1.
// --quarter: RankRun's quarter output (no aligner gather, each rank its 1280 columns of every span row) at 1,521 / 3,025 /
// 5,625 / 8,649 / 9,189 patches: the four quarters side by side equal the whole span, bytes; write_span_rows_quarter after the
// run writes the same; one gather fewer; ranks 1 and 2's quarters swapped must give other bytes (control).
// --pair also checks the driver's and the span writers' guards (a named work area past image 0; rows past a span's end).
// --hooks: the engine's way through run_overlapped (quarter output; pixels by on_image_enter with pixels_staged; rows by
// on_image_done; g1_sum; slot_of), two in flight and one: the rows equal the whole spans, every rank's g1_sum the unsplit run's
// merger 1 digest; controls: an image's pixels skipped, the rows written after the run, rank 2 missing a block of a "g" gather.
// Run it with the engine stopped (it takes about 2 GiB of device memory and the whole GPU).
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/check.h"
#include "kernels/tests/ctx_probe.h"
#include "vision/vit.h"
#include "vision/vit_chunk.h"
#include "vision/vit_overlap.h"
#include "vision/vit_rank.h"
#include "vision/vit_ref.h"

using namespace vit;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) fails++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
}

struct Rng {
  uint64_t s = 88172645463325252ull;
  explicit Rng(uint64_t seed) { s ^= seed * 0x9E3779B97F4A7C15ull; }
  float uniform() {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (float)(int32_t)(s >> 32) * (1.0f / 2147483648.0f);
  }
};

std::vector<u16> rand_bf16(Rng& g, size_t n, float scale, float offset = 0.f) {
  std::vector<u16> v(n);
  for (auto& x : v) x = to_bf16(offset + scale * g.uniform());
  return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
bf16* devb(const std::vector<u16>& h) { return reinterpret_cast<bf16*>(dev(h)); }

std::vector<u16> down(const bf16* p, size_t n) {
  std::vector<u16> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  return h;
}

// rows x cols row-major -> four column blocks, each [rows][cols/4], one after another
std::vector<u16> to_blocks(const std::vector<u16>& m, int rows, int cols) {
  const int cb = cols / 4;
  std::vector<u16> o(m.size());
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < cols; c++) o[(size_t)(c / cb) * rows * cb + (size_t)r * cb + c % cb] = m[(size_t)r * cols + c];
  return o;
}

// within a relative part of the wanted value plus a part of the typical size of the values
bool close_to(double got, double want, double rms, double rel = 0.01, double absf = 3e-3) {
  return std::fabs(got - want) <= rel * std::fabs(want) + absf * rms;
}

cudaStream_t st = 0;

// ------------------------------------------------------------------------------------------------ kernels

void test_gemm() {
  Rng g(1);
  const int M = 300;  // not a multiple of the tile
  // shapes: whole N, K, slice N
  const struct { const char* name; int N, K, ns, nseg; } shapes[] = {
      {"wqkv", 3072, 1024, 768, 3}, {"wo", 1024, 1024, 256, 1}, {"w1", 5632, 1024, 1408, 2},
      {"w2", 1024, 2816, 256, 1},   {"aligner1", 5120, 9216, 1280, 1}, {"aligner2", 5120, 5120, 1280, 1}};
  for (auto& s : shapes) {
    const float sc = std::sqrt(3.0f / s.K);
    const std::vector<u16> a = rand_bf16(g, (size_t)M * s.K, 1.0f), w = rand_bf16(g, (size_t)s.N * s.K, sc),
                           b = rand_bf16(g, s.N, 0.05f);
    bf16 *da = devb(a), *dw = devb(w), *db = devb(b), *dout;
    CUDA_CHECK(cudaMalloc(&dout, (size_t)M * s.N * 2));
    gemm(rows_view(da, s.K), dw, db, rows_out(dout, s.N), M, s.N, s.K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> out = down(dout, (size_t)M * s.N);
    // against the definition on a sample
    int bad = 0;
    double rms = 0;
    int count = 0;
    for (int r = 0; r < M; r += 7)
      for (int c = 0; c < s.N; c += 61) {
        const double want = ref::dot(&a[(size_t)r * s.K], &w[(size_t)c * s.K], s.K) + from_bf16(b[c]);
        rms += want * want, count++;
      }
    rms = std::sqrt(rms / count);
    for (int r = 0; r < M; r += 7)
      for (int c = 0; c < s.N; c += 61) {
        const double want = ref::dot(&a[(size_t)r * s.K], &w[(size_t)c * s.K], s.K) + from_bf16(b[c]);
        bad += !close_to(from_bf16(out[(size_t)r * s.N + c]), want, rms);
      }
    expect(bad == 0, std::string("gemm ") + s.name + ": sample against the definition (bad " + std::to_string(bad) + ")");
    // each rank's slice against the whole matrix, in bytes; input as contiguous rows and as four column blocks
    bool same = true, same_blocks = true;
    const int seg = s.N / s.nseg, sn = s.ns / s.nseg;
    bf16* dblk = devb(to_blocks(a, M, s.K));
    for (int r = 0; r < 4; r++) {
      std::vector<u16> ws, bs;
      for (int k = 0; k < s.nseg; k++)
        for (int j = 0; j < sn; j++) {
          const int row = k * seg + sn * r + j;
          ws.insert(ws.end(), w.begin() + (size_t)row * s.K, w.begin() + (size_t)(row + 1) * s.K);
          bs.push_back(b[row]);
        }
      bf16 *dws = devb(ws), *dbs = devb(bs), *douts;
      CUDA_CHECK(cudaMalloc(&douts, (size_t)M * s.ns * 2));
      gemm(rows_view(da, s.K), dws, dbs, rows_out(douts, s.ns), M, s.ns, s.K, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<u16> o1 = down(douts, (size_t)M * s.ns);
      gemm(blocks_view(dblk, M, s.K / 4), dws, dbs, rows_out(douts, s.ns), M, s.ns, s.K, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<u16> o2 = down(douts, (size_t)M * s.ns);
      for (int row = 0; row < M; row++)
        for (int k = 0; k < s.nseg; k++)
          for (int j = 0; j < sn; j++) {
            const u16 want = out[(size_t)row * s.N + k * seg + sn * r + j];
            same &= o1[(size_t)row * s.ns + k * sn + j] == want;
            same_blocks &= o2[(size_t)row * s.ns + k * sn + j] == want;
          }
      cudaFree(dws), cudaFree(dbs), cudaFree(douts);
    }
    expect(same, std::string("gemm ") + s.name + ": four slices equal the whole matrix, bytes");
    expect(same_blocks, std::string("gemm ") + s.name + ": input in four column blocks equals contiguous rows, bytes");
    // an output written as column blocks holds the same elements
    cudaFree(da), cudaFree(dw), cudaFree(db), cudaFree(dout), cudaFree(dblk);
  }
  // the patch embedding: K = 640 with a zero tail
  {
    const int K = 640, N = 1024;
    std::vector<u16> a = rand_bf16(g, (size_t)M * K, 1.0f), w = rand_bf16(g, (size_t)N * K, 0.1f);
    for (int r = 0; r < M; r++) std::fill(a.begin() + (size_t)r * K + 588, a.begin() + (size_t)(r + 1) * K, 0);
    bf16 *da = devb(a), *dw = devb(w), *dout;
    CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 2));
    gemm(rows_view(da, K), dw, nullptr, rows_out(dout, N), M, N, K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> out = down(dout, (size_t)M * N);
    int bad = 0;
    for (int r = 0; r < M; r += 5)
      for (int c = 0; c < N; c += 37) bad += !close_to(from_bf16(out[(size_t)r * N + c]), ref::dot(&a[(size_t)r * K], &w[(size_t)c * K], K), 0.5);
    expect(bad == 0, "gemm patch embedding shape (K = 640, no bias)");
    cudaFree(da), cudaFree(dw), cudaFree(dout);
  }
}

void test_attention() {
  Rng g(2);
  for (int n : {200, 1521, 3025, 9189}) {
    const int ld = 3 * kDim;
    std::vector<u16> qkv = rand_bf16(g, (size_t)n * ld, 1.5f);
    bf16* dq = devb(qkv);
    bf16 *dout16, *dout4;
    CUDA_CHECK(cudaMalloc(&dout16, (size_t)n * kDim * 2));
    CUDA_CHECK(cudaMalloc(&dout4, (size_t)n * 256 * 2));
    attention(dq, ld, dq + kDim, ld, dq + 2 * kDim, ld, dout16, kDim, n, kHeads, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> o16 = down(dout16, (size_t)n * kDim);
    bool same = true;
    for (int r = 0; r < 4; r++) {  // rank r: heads 4r..4r+3 of q, k, v as a [n][768] buffer
      std::vector<u16> part((size_t)n * 768);
      for (int row = 0; row < n; row++)
        for (int seg = 0; seg < 3; seg++)
          std::memcpy(&part[(size_t)row * 768 + seg * 256], &qkv[(size_t)row * ld + seg * kDim + 256 * r], 256 * 2);
      bf16* dp = devb(part);
      attention(dp, 768, dp + 256, 768, dp + 512, 768, dout4, 256, n, 4, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const std::vector<u16> o4 = down(dout4, (size_t)n * 256);
      for (int row = 0; row < n; row++)
        same &= std::memcmp(&o4[(size_t)row * 256], &o16[(size_t)row * kDim + 256 * r], 256 * 2) == 0;
      cudaFree(dp);
    }
    expect(same, "attention n = " + std::to_string(n) + ": 4 heads a rank equal 16 heads in one launch, bytes");
    if (n <= 1521) {  // against softmax in double on sampled rows and heads
      int bad = 0;
      double rms = 0;
      std::vector<std::vector<double>> want;
      std::vector<std::pair<int, int>> at;
      for (int row = 0; row < n; row += n / 9 + 1)
        for (int h = 0; h < kHeads; h += 5) {
          want.push_back(ref::attention_row(&qkv[0], &qkv[kDim], &qkv[2 * kDim], ld, n, h, row));
          at.push_back({row, h});
          for (double x : want.back()) rms += x * x;
        }
      rms = std::sqrt(rms / (want.size() * 64));
      for (size_t i = 0; i < want.size(); i++)
        for (int d = 0; d < 64; d++)
          bad += !close_to(from_bf16(o16[(size_t)at[i].first * kDim + at[i].second * 64 + d]), want[i][d], rms, 0.03, 0.03);
      expect(bad == 0, "attention n = " + std::to_string(n) + ": sample against softmax in double (bad " + std::to_string(bad) + ")");
    }
    cudaFree(dq), cudaFree(dout16), cudaFree(dout4);
  }
}

void test_norm_pointwise() {
  Rng g(3);
  const int n = 333;
  const std::vector<u16> x = rand_bf16(g, (size_t)n * kDim, 2.0f, 0.3f), w = rand_bf16(g, kDim, 0.3f, 1.0f);
  bf16 *dx = devb(x), *dxb = devb(to_blocks(x, n, kDim)), *dw = devb(w), *d1, *d2;
  CUDA_CHECK(cudaMalloc(&d1, (size_t)n * kDim * 2));
  CUDA_CHECK(cudaMalloc(&d2, (size_t)n * kDim * 2));
  rmsnorm(rows_view(dx, kDim), dw, d1, n, st);
  rmsnorm(blocks_view(dxb, n, 256), dw, d2, n, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const std::vector<u16> o1 = down(d1, (size_t)n * kDim), o2 = down(d2, (size_t)n * kDim);
  expect(o1 == o2, "rmsnorm: four column blocks equal contiguous rows, bytes");
  int bad = 0;
  for (int r = 0; r < n; r += 11) {
    const std::vector<double> want = ref::rmsnorm_row(&x[(size_t)r * kDim], w.data());
    for (int c = 0; c < kDim; c++) bad += !close_to(from_bf16(o1[(size_t)r * kDim + c]), want[c], 1.0, 0.01);
  }
  expect(bad == 0, "rmsnorm: sample against the definition in double");
  // add: exact
  const std::vector<u16> y = rand_bf16(g, (size_t)n * kDim, 1.0f);
  bf16* dy = devb(y);
  add(dx, kDim, dy, kDim, d1, kDim, n, kDim, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const std::vector<u16> s = down(d1, (size_t)n * kDim);
  bool ok = true;
  for (size_t i = 0; i < s.size(); i++) ok &= s[i] == to_bf16(from_bf16(x[i]) + from_bf16(y[i]));
  expect(ok, "add: bf16(a + b), bytes");
  // swiglu and gelu against the formulas (fp32 libm, within a bf16 step or two)
  const int W = 704;
  std::vector<u16> gu = rand_bf16(g, (size_t)n * 2 * W, 3.0f);
  bf16 *dgu = devb(gu), *dh;
  CUDA_CHECK(cudaMalloc(&dh, (size_t)n * W * 2));
  swiglu(dgu, 2 * W, W, dh, W, n, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const std::vector<u16> h = down(dh, (size_t)n * W);
  bad = 0;
  for (int r = 0; r < n; r++)
    for (int c = 0; c < W; c++) {
      const double gt = from_bf16(gu[(size_t)r * 2 * W + c]), up = from_bf16(gu[(size_t)r * 2 * W + W + c]);
      const double want = from_bf16(to_bf16((float)(gt / (1.0 + std::exp(-gt))))) * up;
      bad += !close_to(from_bf16(h[(size_t)r * W + c]), want, 1.0, 0.02);
    }
  expect(bad == 0, "swiglu against the formula");
  gelu(dgu, 2 * W, dh, W, n, W, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const std::vector<u16> ge = down(dh, (size_t)n * W);
  bad = 0;
  for (int r = 0; r < n; r++)
    for (int c = 0; c < W; c++) {
      const double v = from_bf16(gu[(size_t)r * 2 * W + c]);
      bad += !close_to(from_bf16(ge[(size_t)r * W + c]), 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))), 1.0, 0.02);
    }
  expect(bad == 0, "gelu against the exact formula");
  cudaFree(dx), cudaFree(dxb), cudaFree(dw), cudaFree(d1), cudaFree(d2), cudaFree(dy), cudaFree(dgu), cudaFree(dh);
}

void test_rope() {
  Rng g(4);
  const int nh = 7, nw = 11, n = nh * nw;
  const std::vector<float> inv = rope_inv_freq();
  float *dc, *ds;
  CUDA_CHECK(cudaMalloc(&dc, (size_t)n * 128));
  CUDA_CHECK(cudaMalloc(&ds, (size_t)n * 128));
  rope_table(nh, nw, inv.data(), dc, ds, false, st);  // host memory: the kernel takes the 16 values by value
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> c(n * 32), s(n * 32);
  CUDA_CHECK(cudaMemcpy(c.data(), dc, n * 128, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(s.data(), ds, n * 128, cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int p = 0; p < n; p++)
    for (int j = 0; j < 32; j++) {
      const double pos = j < 16 ? p / nw : p % nw, f = (double)(float)(pos * inv[j & 15]);
      bad += std::fabs(c[p * 32 + j] - std::cos(f)) > 2e-6 || std::fabs(s[p * 32 + j] - std::sin(f)) > 2e-6;
    }
  expect(bad == 0, "rope table: row positions first, then column positions, against the definition");
  // rotation: the same fp32 operations on the host, from the device's table, bytes
  const int heads = 3, ld = 3 * 64 + 5 * 8;  // a row stride larger than the data
  std::vector<u16> q = rand_bf16(g, (size_t)n * ld, 2.0f), k = rand_bf16(g, (size_t)n * ld, 2.0f);
  bf16 *dq = devb(q), *dk = devb(k);
  rope_apply(dq, dk, ld, n, heads, dc, ds, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const std::vector<u16> q2 = down(dq, q.size()), k2 = down(dk, k.size());
  bool ok = true;
  for (int pass = 0; pass < 2; pass++) {
    const std::vector<u16>& in = pass ? k : q;
    const std::vector<u16>& got = pass ? k2 : q2;
    for (int r = 0; r < n; r++)
      for (int h = 0; h < heads; h++)
        for (int j = 0; j < 32; j++) {
          const float x1 = from_bf16(in[(size_t)r * ld + h * 64 + j]), x2 = from_bf16(in[(size_t)r * ld + h * 64 + 32 + j]);
          const float cc = c[r * 32 + j], ss = s[r * 32 + j];
          const volatile float a = x1 * cc, b = x2 * ss, c2 = x2 * cc, d = x1 * ss;  // no fused multiply-add
          ok &= got[(size_t)r * ld + h * 64 + j] == to_bf16(a - b) && got[(size_t)r * ld + h * 64 + 32 + j] == to_bf16(c2 + d);
        }
    // columns beyond the heads are untouched
    for (int r = 0; r < n; r++)
      for (int cidx = heads * 64; cidx < ld; cidx++) ok &= got[(size_t)r * ld + cidx] == in[(size_t)r * ld + cidx];
  }
  expect(ok, "rope rotation: bytes equal the same fp32 operations; other columns untouched");
  rope_table(nh, nw, inv.data(), dc, ds, true, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> c2(n * 32);
  CUDA_CHECK(cudaMemcpy(c2.data(), dc, n * 128, cudaMemcpyDeviceToHost));
  expect(c2 != c, "rope table with swapped axes differs (for the wrong-build test)");
  cudaFree(dc), cudaFree(ds), cudaFree(dq), cudaFree(dk);
}

void test_copies() {
  Rng g(5);
  // patchify
  const std::vector<std::pair<int, int>> pgrids = {{3, 5}, {39, 39}};
  for (auto hw : pgrids) {
    const int nh = hw.first, nw = hw.second;
    std::vector<uint8_t> px((size_t)nh * nw * 14 * 14 * 3);
    for (auto& v : px) v = (uint8_t)(g.uniform() * 127 + 128);
    const std::vector<u16> tab = pixel_table();
    uint8_t* dpx = dev(px);
    bf16 *dt = devb(tab), *dout;
    CUDA_CHECK(cudaMalloc(&dout, (size_t)nh * nw * 640 * 2));
    patchify(dpx, nh, nw, dt, dout, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    expect(down(dout, (size_t)nh * nw * 640) == ref::patchify(px, nh, nw, tab),
           "patchify " + std::to_string(nh) + "x" + std::to_string(nw) + ": bytes equal the reference");
    cudaFree(dpx), cudaFree(dt), cudaFree(dout);
  }
  // unfold and span on grids with one or both axes not a multiple of 3 and on the strip
  const std::vector<std::pair<int, int>> ugrids = {{4, 5}, {6, 6}, {49, 65}, {55, 73}, {3, 3063}};
  for (auto hw : ugrids) {
    const int nh = hw.first, nw = hw.second;
    const Grid gr = make_grid(nh, nw);
    const std::vector<u16> x = rand_bf16(g, (size_t)nh * nw * kDim, 1.0f);
    bf16 *dx = devb(x), *du;
    CUDA_CHECK(cudaMalloc(&du, (size_t)gr.merged() * kMergeIn * 2));
    unfold3(dx, nh, nw, du, 0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    expect(down(du, (size_t)gr.merged() * kMergeIn) == ref::unfold3(x, nh, nw),
           "unfold " + std::to_string(nh) + "x" + std::to_string(nw) + ": bytes equal the reference");
    cudaFree(dx), cudaFree(du);
    Weights d;
    d.start = rand_bf16(g, kLm, 1), d.newline = rand_bf16(g, kLm, 1), d.end = rand_bf16(g, kLm, 1);
    const std::vector<u16> g5 = rand_bf16(g, (size_t)gr.merged() * kLm, 1.0f);
    bf16 *dg = devb(g5), *ds = devb(d.start), *dn = devb(d.newline), *de = devb(d.end), *dst_;
    CUDA_CHECK(cudaMalloc(&dst_, (size_t)gr.rows() * kLm * 2));
    span_rows(rows_view(dg, kLm), ds, dn, de, gr.lh, gr.lw, 0, gr.rows(), dst_, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> want = ref::span(g5, d, gr.lh, gr.lw);
    expect(down(dst_, want.size()) == want, "span " + std::to_string(gr.lh) + "x" + std::to_string(gr.lw) + ": bytes equal the reference");
    // a run of rows from the middle, and the aligner output as four column blocks
    const int first = gr.rows() / 3, count = gr.rows() - first - 1;
    span_rows(blocks_view(devb(to_blocks(g5, gr.merged(), kLm)), gr.merged(), kLm / 4), ds, dn, de, gr.lh, gr.lw,
              first, count, dst_, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> part(want.begin() + (size_t)first * kLm, want.begin() + (size_t)(first + count) * kLm);
    expect(down(dst_, part.size()) == part, "span run of rows from four column blocks equals the same rows");
    cudaFree(dg), cudaFree(ds), cudaFree(dn), cudaFree(de), cudaFree(dst_);
  }
  // the wrong unfold variants really change the bytes
  {
    const int nh = 49, nw = 65;
    const Grid gr = make_grid(nh, nw);
    const std::vector<u16> x = rand_bf16(g, (size_t)nh * nw * kDim, 1.0f);
    bf16 *dx = devb(x), *du;
    CUDA_CHECK(cudaMalloc(&du, (size_t)gr.merged() * kMergeIn * 2));
    unfold3(dx, nh, nw, du, 0, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<u16> good = down(du, (size_t)gr.merged() * kMergeIn);
    for (int v = 1; v <= 3; v++) {
      unfold3(dx, nh, nw, du, v, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      expect(down(du, good.size()) != good, "unfold variant " + std::to_string(v) + " differs from the correct one");
    }
    cudaFree(dx), cudaFree(du);
  }
  // the digest: layout independent, and sensitive to one element
  {
    const int n = 100;
    const std::vector<u16> x = rand_bf16(g, (size_t)n * kDim, 1.0f);
    bf16 *d1 = devb(x), *d2 = devb(to_blocks(x, n, kDim));
    uint64_t* scratch;
    CUDA_CHECK(cudaMalloc(&scratch, digest_scratch_bytes(n)));
    const uint64_t a = digest(rows_view(d1, kDim), n, kDim, scratch, st), b = digest(blocks_view(d2, n, 256), n, kDim, scratch, st);
    std::vector<u16> y = x;
    y[(size_t)57 * kDim + 900] ^= 1;
    bf16* d3 = devb(y);
    expect(a == b, "digest: column blocks and contiguous rows give the same value");
    expect(digest(rows_view(d3, kDim), n, kDim, scratch, st) != a, "digest changes with one flipped bit");
    uint64_t* out;
    CUDA_CHECK(cudaMalloc(&out, 16));
    digest_to(blocks_view(d2, n, 256), n, kDim, scratch, out, st);  // the column blocks
    digest_to(rows_view(d3, kDim), n, kDim, scratch, out + 1, st);    // the flipped bit
    uint64_t h[2];
    CUDA_CHECK(cudaMemcpyAsync(h, out, 16, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    expect(h[0] == a, "digest_to: digest's value, left on the device (column blocks against contiguous rows)");
    expect(h[1] != a, "digest_to changes with one flipped bit (control)");
    cudaFree(out);
    cudaFree(d1), cudaFree(d2), cudaFree(d3), cudaFree(scratch);
  }
}

// ------------------------------------------------------------------------------------------------- tower

struct Setup {
  Weights whole;
  DevWeights dw, dr[4];
  Setup(const std::string& model, int blocks) {
    whole = model.empty() ? make_synthetic(42, blocks) : load_checkpoint(model, blocks);
    dw = upload(whole);
    for (int r = 0; r < 4; r++) dr[r] = upload(slice_rank(whole, r));
  }
};

struct Result {
  std::vector<u16> span[4];  // split: ranks 0..3; unsplit in span[0]
  std::vector<uint64_t> trace;
};

std::vector<uint8_t> noise_image(int nh, int nw, uint64_t seed) {
  Rng g(seed);
  std::vector<uint8_t> px((size_t)nh * 14 * nw * 14 * 3);
  for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t)(128 + 127 * g.uniform() * (0.4 + 0.6 * ((i / 3) % 29) / 29.0));
  return px;
}

Result run_one(Setup& S, int nh, int nw, bool split, Wrong wrong, uint64_t seed) {
  const Grid gr = make_grid(nh, nw);
  const std::vector<uint8_t> px = noise_image(nh, nw, seed);
  uint8_t* dpx = dev(px);
  Image img{gr, dpx};
  const size_t rows = (size_t)gr.rows() * kLm;
  bf16* span[4];
  for (auto& p : span) CUDA_CHECK(cudaMalloc(&p, rows * 2));
  Result res;
  RunOut out{span[0], {span[1], span[2], span[3]}, &res.trace};
  if (!split) {
    void* work;
    CUDA_CHECK(cudaMalloc(&work, unsplit_work_bytes(gr.patches(), gr.merged())));
    run_unsplit(S.dw, img, work, out, st);
    cudaFree(work);
    res.span[0] = down(span[0], rows);
  } else {
    void* works[4];
    for (auto& w : works) CUDA_CHECK(cudaMalloc(&w, split_work_bytes(gr.patches(), gr.merged())));
    DevWeights wr[4];
    const DevWeights* use = S.dr;
    if (wrong != Wrong::None) {
      for (int r = 0; r < 4; r++) wr[r] = upload(wrong_slice(S.whole, r, wrong));
      use = wr;
    }
    run_split(use, img, works, out, wrong, SplitHooks{}, st);
    if (wrong != Wrong::None)
      for (auto& w : wr) release(w);
    for (auto& w : works) cudaFree(w);
    for (int r = 0; r < 4; r++) res.span[r] = down(span[r], rows);
  }
  for (auto& p : span) cudaFree(p);
  cudaFree(dpx);
  return res;
}

int first_diff(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
  for (size_t i = 0; i < a.size() && i < b.size(); i++)
    if (a[i] != b[i]) return (int)i;
  return -1;
}

void test_tower(Setup& S, const std::vector<std::pair<int, int>>& grids) {
  for (auto g : grids) {
    const Result u = run_one(S, g.first, g.second, false, Wrong::None, 100 + g.first);
    const Result s = run_one(S, g.first, g.second, true, Wrong::None, 100 + g.first);
    const std::string tag = "tower " + std::to_string(g.first) + "x" + std::to_string(g.second) + " (" + std::to_string(S.whole.blocks.size()) + " blocks)";
    const int d = first_diff(u.trace, s.trace);
    expect(d < 0 && u.trace.size() == s.trace.size(), tag + ": x after every block, split equals unsplit" + (d < 0 ? "" : " (first differs after block " + std::to_string(d) + ")"));
    for (int r = 0; r < 4; r++)
      expect(s.span[r] == u.span[0], tag + ": rank " + std::to_string(r) + "'s span rows equal the unsplit run's, bytes");
    bool finite = true;
    for (u16 v : u.span[0]) finite &= (v & 0x7F80) != 0x7F80;
    expect(finite, tag + ": the rows are finite");
  }
}

// The same image through four RankRuns stepped in lockstep. ranges: each [b0, b1) in turn (b1 < 0: through the last
// block), a new set of RankRuns for each, with every buffer but x and the rotary table poisoned between two calls.
Result run_lock(Setup& S, int nh, int nw, Wrong wrong, uint64_t seed, const std::vector<std::pair<int, int>>& ranges,
                int skip_gather = -1, int* gathers = nullptr, int chunks = 1, void* const* lands = nullptr) {
  const Grid gr = make_grid(nh, nw);
  const std::vector<uint8_t> px = noise_image(nh, nw, seed);
  uint8_t* dpx = dev(px);
  Image img{gr, dpx};
  const size_t rows = (size_t)gr.rows() * kLm;
  bf16* span[4];
  for (auto& p : span) CUDA_CHECK(cudaMalloc(&p, rows * 2));
  void* works[4];
  for (auto& w : works) CUDA_CHECK(cudaMalloc(&w, rank_work_bytes(gr.patches(), gr.merged())));
  DevWeights wr[4];
  const DevWeights* use = S.dr;
  if (wrong != Wrong::None) {
    for (int r = 0; r < 4; r++) wr[r] = upload(wrong_slice(S.whole, r, wrong));
    use = wr;
  }
  Result res;
  for (size_t k = 0; k < ranges.size(); k++) {
    if (k)
      for (auto& w : works) RankRun::poison_all_but_state(w, gr, st);
    LockstepOpts o;
    o.b0 = ranges[k].first, o.b1 = ranges[k].second, o.skip_gather = skip_gather, o.trace = &res.trace, o.gathers = gathers, o.chunks = chunks;
    o.lands = lands;
    run_lockstep(use, img, works, span, wrong, o, st);
  }
  if (wrong != Wrong::None)
    for (auto& w : wr) release(w);
  for (auto& w : works) cudaFree(w);
  for (int r = 0; r < 4; r++) res.span[r] = down(span[r], rows);
  for (auto& p : span) cudaFree(p);
  cudaFree(dpx);
  return res;
}

bool spans_equal(const Result& a, const Result& b) {
  for (int r = 0; r < 4; r++)
    if (a.span[r] != b.span[r]) return false;
  return true;
}

void test_lockstep(Setup& S, const std::vector<std::pair<int, int>>& grids) {
  const int nb = (int)S.whole.blocks.size();
  for (auto g : grids) {
    const uint64_t seed = 100 + g.first;
    const std::string tag = "lockstep " + std::to_string(g.first) + "x" + std::to_string(g.second) + " (" + std::to_string(nb) + " blocks)";
    const Result ref = run_one(S, g.first, g.second, true, Wrong::None, seed);
    int gathers = 0;
    const Result a = run_lock(S, g.first, g.second, Wrong::None, seed, {{0, -1}}, -1, &gathers);
    expect(spans_equal(a, ref), tag + ": the four RankRuns' span rows equal run_split's, bytes, every rank");
    expect(a.trace == ref.trace && a.trace.size() == (size_t)nb, tag + ": x after every block equals run_split's");
    expect(gathers == RankRun::gather_count(0, -1, nb) && gathers == 1 + 4 * nb + 2,
           tag + ": " + std::to_string(gathers) + " gathers (1 pixel + 4 a block + 2 aligner)");
    if (nb >= 2) {
      const int k = nb / 2;
      const Result b = run_lock(S, g.first, g.second, Wrong::None, seed, {{0, k}, {k, -1}});
      expect(spans_equal(b, ref) && b.trace == ref.trace,
             tag + ": blocks [0, " + std::to_string(k) + ") then [" + std::to_string(k) + ", " + std::to_string(nb) +
                 ") with all but x and the rotary table poisoned between: run_split's bytes");
      const Result c = run_lock(S, g.first, g.second, Wrong::None, seed, {{0, 1}, {1, nb}});
      expect(spans_equal(c, ref), tag + ": blocks [0, 1) then [1, " + std::to_string(nb) + "): run_split's bytes");
    }
    // negative controls: each must differ from run_split's bytes
    for (int skip : {0, 3, 1 + 4 * nb}) {  // the pixel gather, a block's h gather, the first aligner gather
      const Result d = run_lock(S, g.first, g.second, Wrong::None, seed, {{0, -1}}, skip);
      expect(!spans_equal(d, ref), tag + ": a driver that skips gather " + std::to_string(skip) + " gives other bytes (control)");
    }
  }
  const Result u = run_one(S, 49, 65, false, Wrong::None, 9);
  const Result rs = run_one(S, 49, 65, true, Wrong::SwapShard, 9);
  const Result ls = run_lock(S, 49, 65, Wrong::SwapShard, 9, {{0, -1}});
  expect(spans_equal(ls, rs), "lockstep 49x65 swap-shard: the same bytes as run_split's swap-shard build");
  expect(ls.span[0] != u.span[0], "lockstep 49x65 swap-shard: differs from the unsplit run (control)");
}

void test_repeat(Setup& S, int nh, int nw) {
  const Result a = run_one(S, nh, nw, false, Wrong::None, 5), b = run_one(S, nh, nw, false, Wrong::None, 5);
  expect(a.span[0] == b.span[0] && a.trace == b.trace, "unsplit run twice: the same bytes");
  const Result c = run_one(S, nh, nw, true, Wrong::None, 5), d = run_one(S, nh, nw, true, Wrong::None, 5);
  expect(c.span[0] == d.span[0] && c.trace == d.trace, "split run twice: the same bytes");
  const Result e = run_one(S, nh, nw, false, Wrong::None, 6);
  expect(e.span[0] != a.span[0], "another image gives other bytes (the images are not ignored)");
}

void test_wrong(Setup& S, const std::vector<Wrong>& which, int nh, int nw) {
  const Result u = run_one(S, nh, nw, false, Wrong::None, 9);
  for (Wrong w : which) {
    const Result s = run_one(S, nh, nw, true, w, 9);
    const int d = first_diff(u.trace, s.trace);
    expect(s.span[0] != u.span[0], std::string("wrong build ") + name_of(w) + ": span rows differ from the unsplit run" +
                                       (d >= 0 ? " (x differs from block " + std::to_string(d) + ")" : " (x equal in every block: the error is in the aligner or the span)"));
  }
}

// ------------------------------------------------------------------------------------------------- quarter

// The four quarter spans side by side, in the order `order` names (rank order: {0, 1, 2, 3}): [rows][5120].
std::vector<u16> join_quarters(const std::vector<u16> q[4], int rows, const int order[4]) {
  std::vector<u16> j((size_t)rows * kLm);
  for (int r = 0; r < rows; r++)
    for (int k = 0; k < 4; k++)
      std::copy_n(q[order[k]].begin() + (size_t)r * kSpanQuarter, kSpanQuarter, j.begin() + (size_t)r * kLm + (size_t)k * kSpanQuarter);
  return j;
}

struct QuarterResult {
  std::vector<u16> q[4];       // rank r's quarter span as RankRun wrote it, [rows][1280]
  std::vector<u16> late[4];    // the same rows by write_span_rows_quarter after the run, in two pieces
  int gathers = 0;
};

QuarterResult run_lock_quarter(Setup& S, int nh, int nw, uint64_t seed) {
  const Grid gr = make_grid(nh, nw);
  const int rows = gr.rows();
  uint8_t* dpx = dev(noise_image(nh, nw, seed));
  bf16 *span[4], *late[4];
  void* works[4];
  for (int r = 0; r < 4; r++) {
    CUDA_CHECK(cudaMalloc(&span[r], (size_t)rows * kSpanQuarter * 2));
    CUDA_CHECK(cudaMalloc(&late[r], (size_t)rows * kSpanQuarter * 2));
    CUDA_CHECK(cudaMemset(late[r], 0xFF, (size_t)rows * kSpanQuarter * 2));
    CUDA_CHECK(cudaMalloc(&works[r], rank_work_bytes(gr.patches(), gr.merged())));
  }
  QuarterResult res;
  LockstepOpts o;
  o.quarter_span = true, o.gathers = &res.gathers;
  run_lockstep(S.dr, Image{gr, dpx}, works, span, Wrong::None, o, st);
  const int cut = rows / 3;  // the engine writes a span in runs that do not cross a store number's edge
  for (int r = 0; r < 4; r++) {
    write_span_rows_quarter(S.dr[r], works[r], gr, r, 0, cut, late[r], st);
    write_span_rows_quarter(S.dr[r], works[r], gr, r, cut, rows - cut, late[r] + (size_t)cut * kSpanQuarter, st);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < 4; r++) {
    res.q[r] = down(span[r], (size_t)rows * kSpanQuarter);
    res.late[r] = down(late[r], (size_t)rows * kSpanQuarter);
    cudaFree(span[r]), cudaFree(late[r]), cudaFree(works[r]);
  }
  cudaFree(dpx);
  return res;
}

void test_quarter(Setup& S) {
  const int nb = (int)S.whole.blocks.size();
  const int in_order[4] = {0, 1, 2, 3}, swapped[4] = {0, 2, 1, 3};
  for (auto g : std::vector<std::pair<int, int>>{{39, 39}, {55, 55}, {75, 75}, {93, 93}, {3, 3063}}) {
    const uint64_t seed = 400 + g.first;
    const std::string tag = "quarter " + std::to_string(g.first) + "x" + std::to_string(g.second) + " (" +
                            std::to_string(g.first * g.second) + " patches, " + std::to_string(nb) + " blocks)";
    const int rows = make_grid(g.first, g.second).rows();
    const Result whole = run_lock(S, g.first, g.second, Wrong::None, seed, {{0, -1}});
    const QuarterResult q = run_lock_quarter(S, g.first, g.second, seed);
    bool whole_same = true;
    for (int r = 1; r < 4; r++) whole_same &= whole.span[r] == whole.span[0];
    expect(whole_same && join_quarters(q.q, rows, in_order) == whole.span[0],
           tag + ": the four ranks' quarter spans side by side, rank order, equal the whole span, bytes");
    bool late_same = true;
    for (int r = 0; r < 4; r++) late_same &= q.late[r] == q.q[r];
    expect(late_same, tag + ": write_span_rows_quarter after the run, in two pieces, writes the same quarters");
    expect(q.gathers == RankRun::gather_count(0, -1, nb, true) && q.gathers == RankRun::gather_count(0, -1, nb) - 1,
           tag + ": " + std::to_string(q.gathers) + " gathers, one fewer than the whole span's (no aligner gather)");
    expect(join_quarters(q.q, rows, swapped) != whole.span[0], tag + ": ranks 1 and 2's quarters swapped: other bytes (control)");
  }
}

// ------------------------------------------------------------------------------------------------- pair

// One image of an overlapped run: its grid, its pixels' seed, its range. An image whose range starts past block 0 is
// first run alone through [0, b0) on work areas of its own (as a server that splits a large image does), every buffer
// but x and the rotary table then poisoned, and those work areas carry its range into the overlapped run.
struct PairImg {
  int nh, nw;
  uint64_t seed;
  int b0 = 0, b1 = -1;
};

struct PairRun {
  unsigned green_sms = 0;
  std::vector<Result> res;                    // each image's four span copies (ranks 0..3)
  std::vector<std::pair<int, int>> order;     // (image, index) of every gather, in issue order
};

// The images through vit::run_overlapped on this GPU: four RankRuns an image on the image's slot stream, the copy gather
// (run_lockstep's) on one comm stream. swap_rank1: images 0 and 1 (equal grids) exchange their rank-1 runs, which is
// what the ring does when rank 1 alone takes the two images' turns the other way round: its contributions go to the
// other image's collectives, so ranks 0, 2 and 3 compute image 0 with rank 1's run of image 1 (the control).
__global__ void k_hold(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}

PairRun run_pair(Setup& S, const std::vector<PairImg>& ims, int in_flight, bool swap_turns = false, bool swap_rank1 = false,
                 bool quarter = false, int lead = 0, const std::string& pattern = "", int chunks = 1, Wrong wrong = Wrong::None,
                 int delay_us = 0, int window = 0, int* outstanding = nullptr, bool green = false) {
  const int nimg = (int)ims.size();
  int maxp = 0, maxm = 0;
  for (const PairImg& im : ims) {
    const Grid g = make_grid(im.nh, im.nw);
    maxp = std::max(maxp, g.patches()), maxm = std::max(maxm, g.merged());
  }
  cudaStream_t cs[2], comm;
  for (auto& s : cs) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  PairRun out;
  if (green) {
    CUstream gs = nullptr;
    CUcontext gctx = nullptr;
    unsigned got = 0;
    if (!ctxprobe::green_stream(8, &gs, &gctx, &got)) die("vit_test --green: no green context");
    comm = (cudaStream_t)gs, out.green_sms = got;
  } else {
    CUDA_CHECK(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
  }
  OverlapSetup su;
  su.compute[0] = cs[0], su.compute[1] = cs[1], su.comm = comm, su.in_flight = in_flight, su.swap_turns = swap_turns;
  su.lead = lead, su.pattern = pattern;
  su.launch_window = window, su.max_outstanding = outstanding;
  if (outstanding) *outstanding = -1;
  std::vector<void*> owned;
  for (int k = 0; k < 2; k++)
    for (int r = 0; r < 4; r++) {
      void* w;
      CUDA_CHECK(cudaMalloc(&w, rank_work_bytes(maxp, maxm)));
      su.work[k].push_back(w), owned.push_back(w);
    }
  std::vector<uint8_t*> dpx(nimg);
  std::vector<std::vector<bf16*>> spans(nimg);
  std::vector<OverlapImage> images(nimg);
  for (int i = 0; i < nimg; i++) {
    const PairImg& im = ims[i];
    const Grid gr = make_grid(im.nh, im.nw);
    dpx[i] = dev(noise_image(im.nh, im.nw, im.seed));
    for (int r = 0; r < 4; r++) {
      bf16* p;
      CUDA_CHECK(cudaMalloc(&p, (size_t)gr.rows() * kLm * 2));
      CUDA_CHECK(cudaMemset(p, 0, (size_t)gr.rows() * kLm * 2));
      spans[i].push_back(p);
    }
    void* own[4] = {};
    if (im.b0 > 0) {  // [0, b0) alone, then its work areas go into the overlapped run with its range
      for (auto& w : own) {
        CUDA_CHECK(cudaMalloc(&w, rank_work_bytes(gr.patches(), gr.merged())));
        owned.push_back(w);
      }
      LockstepOpts o;
      o.b0 = 0, o.b1 = im.b0;
      run_lockstep(S.dr, Image{gr, dpx[i]}, own, nullptr, Wrong::None, o, st);
      for (auto& w : own) RankRun::poison_all_but_state(w, gr, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
    for (int r = 0; r < 4; r++) {
      RankRunConfig c;
      c.w = &S.dr[r], c.rank = r, c.grid = gr, c.work = own[r];
      c.pixels = r == 0 ? dpx[i] : nullptr;
      c.span = spans[i][r], c.b0 = im.b0, c.b1 = im.b1, c.quarter_span = quarter, c.chunks = chunks, c.wrong = wrong;
      images[i].runs.push_back(c);
    }
  }
  if (swap_rank1) std::swap(images[0].runs[1], images[1].runs[1]);
  CUDA_CHECK(cudaDeviceSynchronize());  // the set-up ran on the legacy stream, which the run's non-blocking streams do not wait for
  su.order = &out.order;
  run_overlapped(
      images,
      [delay_us](int, int, const GatherPoint* gp, int nruns, cudaStream_t cst) {
        const size_t bb = gp[0].block_bytes;
        if (delay_us > 0) k_hold<<<1, 1, 0, cst>>>((long long)delay_us * 2500);
        for (int src = 0; src < nruns; src++)
          for (int dst = 0; dst < nruns; dst++)
            if (dst != src)
              CUDA_CHECK(cudaMemcpyAsync((char*)gp[dst].buf + src * bb, (char*)gp[src].buf + src * bb, bb,
                                         cudaMemcpyDeviceToDevice, cst));
      },
      su);
  CUDA_CHECK(cudaStreamSynchronize(comm));
  for (int i = 0; i < nimg; i++) {
    const Grid gr = make_grid(ims[i].nh, ims[i].nw);
    Result res;
    for (int r = 0; r < 4; r++) res.span[r] = down(spans[i][r], (size_t)gr.rows() * (quarter ? kSpanQuarter : kLm));
    out.res.push_back(std::move(res));
    for (bf16* p : spans[i]) cudaFree(p);
    cudaFree(dpx[i]);
  }
  for (void* w : owned) cudaFree(w);
  for (auto& s : cs) CUDA_CHECK(cudaStreamDestroy(s));
  if (!green) CUDA_CHECK(cudaStreamDestroy(comm));
  return out;
}

std::string grid_name(const PairImg& im) {
  std::string s = std::to_string(im.nh) + "x" + std::to_string(im.nw);
  if (im.b0 > 0 || im.b1 >= 0) s += "[" + std::to_string(im.b0) + "," + (im.b1 < 0 ? std::string("end") : std::to_string(im.b1)) + ")";
  return s;
}

// The order the driver must issue: the slots take turns, an image that completes hands its slot to the next one, which
// steps in the same turn. lead: an image that enters a slot while the other slot holds an image waits until that image has
// issued `lead` gathers. Worked out here from the gather counts alone, independently of the driver's code.
// pattern: the slots' turns in that order, cyclically (A = slot 0), instead of alternating.
std::vector<std::pair<int, int>> expected_order(const std::vector<int>& counts, bool swap_turns, int lead = 0,
                                                std::vector<int>* slots = nullptr, const std::string& pattern = "") {
  std::vector<std::pair<int, int>> o;
  int img[2] = {-1, -1}, idx[2] = {0, 0}, held[2] = {-1, -1}, next = 0;
  const int n = (int)counts.size();
  if (slots) slots->assign(counts.size(), -1);
  auto enter = [&](int k) {
    img[k] = next < n ? next++ : -1, idx[k] = 0;
    if (slots && img[k] >= 0) (*slots)[(size_t)img[k]] = k;
    held[k] = img[k] >= 0 && lead > 0 && img[1 - k] >= 0 ? img[1 - k] : -1;
  };
  enter(0), enter(1);
  auto turn = [&](int k) {
    for (;;) {
      if (img[k] < 0) return;
      if (held[k] >= 0) {
        if (img[1 - k] == held[k] && idx[1 - k] < lead) return;
        held[k] = -1;
      }
      if (idx[k] < counts[img[k]]) {
        o.push_back({img[k], idx[k]++});
        return;
      }
      enter(k);
    }
  };
  if (!pattern.empty()) {
    for (size_t p = 0; img[0] >= 0 || img[1] >= 0; p = (p + 1) % pattern.size()) turn(pattern[p] == 'A' ? 0 : 1);
    return o;
  }
  for (bool any = true; any;) {
    any = false;
    for (int t = 0; t < 2; t++) {
      const int k = swap_turns ? 1 - t : t;
      any |= img[k] >= 0;
      turn(k);
    }
  }
  return o;
}

void test_pair(Setup& S) {
  const int nb = (int)S.whole.blocks.size();
  // each image's reference: the same image alone through run_lockstep, which vit_test --lockstep ties to run_split
  auto ref_of = [&](const PairImg& im) { return run_lock(S, im.nh, im.nw, Wrong::None, im.seed, {{0, -1}}); };
  auto count = [&](const PairImg& im) { return RankRun::gather_count(im.b0, im.b1, nb); };
  auto check = [&](const std::string& tag, const std::vector<PairImg>& ims, int in_flight, bool swap_turns, bool order_too) {
    const PairRun p = run_pair(S, ims, in_flight, swap_turns);
    for (size_t i = 0; i < ims.size(); i++)
      expect(spans_equal(p.res[i], ref_of(ims[i])),
             tag + ": image " + std::to_string(i) + " (" + grid_name(ims[i]) + "), every rank's span rows equal the image alone's, bytes");
    if (order_too) {
      std::vector<int> counts;
      for (const PairImg& im : ims) counts.push_back(count(im));
      const auto want = in_flight == 2 ? expected_order(counts, swap_turns) : std::vector<std::pair<int, int>>{};
      if (in_flight == 2)
        expect(p.order == want, tag + ": the gathers in the turn order (" + std::to_string(p.order.size()) + " gathers)");
      else {
        bool seq = true;
        size_t j = 0;
        for (size_t i = 0; i < ims.size(); i++)
          for (int x = 0; x < counts[i]; x++, j++) seq &= j < p.order.size() && p.order[j] == std::make_pair((int)i, x);
        expect(seq && j == p.order.size(), tag + ": one image at a time, each image's gathers in a row");
      }
    }
  };
  const PairImg small{39, 39, 201}, large{3, 3063, 202}, mid{55, 55, 203}, wide{49, 65, 204};
  check("pair small + large", {small, large}, 2, false, true);
  check("pair large + small", {large, small}, 2, false, true);
  check("pair small + large, one in flight", {small, large}, 1, false, true);
  check("pair small + large, turns 1 then 0", {small, large}, 2, true, true);
  check("sequence of five, mixed sizes, two in flight", {small, large, mid, wide, small}, 2, false, true);
  if (nb >= 2) {  // a large image split by block ranges: its second range overlapped with the next image's first blocks
    const int k = nb / 2;
    PairImg rest = large;
    rest.b0 = k;
    PairImg head = mid;
    head.b1 = k;
    check("pair large[" + std::to_string(k) + ", end) + 55x55", {rest, mid}, 2, false, true);
    // a range that stops before the end writes no span: it is checked by its gather order only
    const PairRun p = run_pair(S, {head, small}, 2);
    expect(p.order == expected_order({count(head), count(small)}, false) && p.res[1].span[0] == ref_of(small).span[0],
           "pair 55x55[0," + std::to_string(k) + ") + 39x39: the gathers in the turn order, 39x39 equal to alone");
  }
  {  // the lead at every entry: five images of mixed sizes, lead 2 (the driver's default)
    const std::vector<PairImg> five{small, large, mid, wide, small};
    const PairRun p = run_pair(S, five, 2, false, false, false, 2);
    bool same = true;
    std::vector<int> counts;
    for (size_t i = 0; i < five.size(); i++) same &= spans_equal(p.res[i], ref_of(five[i])), counts.push_back(count(five[i]));
    expect(same && p.order == expected_order(counts, false, 2),
           "sequence of five, mixed sizes, lead 2: each span equal to alone; the turn order (holds at every entry)");
  }
  for (const auto& tu : std::vector<std::pair<const char*, int>>{{"AABABBAB", 3}, {"ABBABAAB", 2}, {"AAB", 2}}) {
    // a turn pattern instead of alternation (with a lead), five images of mixed sizes
    const std::vector<PairImg> five{small, large, mid, wide, small};
    const PairRun p = run_pair(S, five, 2, false, false, false, tu.second, tu.first);
    bool same = true;
    std::vector<int> counts;
    for (size_t i = 0; i < five.size(); i++) same &= spans_equal(p.res[i], ref_of(five[i])), counts.push_back(count(five[i]));
    const auto want = expected_order(counts, false, tu.second, nullptr, tu.first);
    expect(same && p.order == want && want != expected_order(counts, false, tu.second),
           std::string("sequence of five, turn pattern ") + tu.first + ", lead " + std::to_string(tu.second) +
               ": each span equal to alone; the pattern's order (not the alternating one)");
  }
  if (nb >= 2) {  // two images that end in one round: the next two enter together, and the lead must hold between them too
    const int k = nb / 2;
    PairImg rest = large, head = mid;
    rest.b0 = k, head.b1 = k;
    const std::vector<PairImg> four{rest, head, small, wide};
    const PairRun p = run_pair(S, four, 2, false, false, false, 2);
    std::vector<int> counts;
    for (const PairImg& im : four) counts.push_back(count(im));
    expect(spans_equal(p.res[0], ref_of(large)) && spans_equal(p.res[2], ref_of(small)) && spans_equal(p.res[3], ref_of(wide)) &&
               p.order == expected_order(counts, false, 2),
           "sequence 3x3063[" + std::to_string(k) + ",end), 55x55[0," + std::to_string(k) +
               "), 39x39, 49x65, lead 2: spans equal to alone; the last two enter together and keep the lead");
  }
  for (int lead : {1, 2, 3}) {  // image 1 starts `lead` phases behind image 0
    const PairImg b{39, 39, 205};
    const PairRun p = run_pair(S, {small, b, mid}, 2, false, false, false, lead);
    const bool same = spans_equal(p.res[0], ref_of(small)) && spans_equal(p.res[1], ref_of(b)) && spans_equal(p.res[2], ref_of(mid));
    expect(same && p.order == expected_order({count(small), count(b), count(mid)}, false, lead),
           "pair 39x39 + 39x39b (+ 55x55 after), image 1 starting " + std::to_string(lead) +
               " gathers behind: each span equal to alone; the turn order");
  }
  {  // quarter output through the driver: two in flight, each image's quarters side by side equal its whole span
    const PairRun p = run_pair(S, {small, large}, 2, false, false, true);
    const int in_order[4] = {0, 1, 2, 3};
    bool ok = true;
    for (int i = 0; i < 2; i++) {
      const PairImg& im = i == 0 ? small : large;
      ok &= join_quarters(p.res[i].span, make_grid(im.nh, im.nw).rows(), in_order) == ref_of(im).span[0];
    }
    expect(ok && p.order == expected_order({RankRun::gather_count(0, -1, nb, true), RankRun::gather_count(0, -1, nb, true)}, false),
           "pair small + large, quarter output: each image's four quarters side by side equal its whole span; the turn order");
  }
  // controls: the check must see a wrong interleave
  {
    const PairImg a{49, 65, 301}, b{49, 65, 302};
    const Result ra = ref_of(a), rb = ref_of(b);
    expect(ra.span[0] != rb.span[0], "control: two images of one grid give other bytes (the pixels are not ignored)");
    const PairRun p = run_pair(S, {a, b}, 2, false, true);
    bool others = true;
    for (int r : {0, 2, 3}) others &= p.res[0].span[r] == ra.span[r] && p.res[1].span[r] == rb.span[r];
    expect(p.res[0].span[1] != ra.span[1] && p.res[1].span[1] != rb.span[1],
           "control: rank 1 taking the two images' turns the other way round: its spans differ from the images alone (detected)");
    expect(p.res[0].span[1] == rb.span[1] && p.res[1].span[1] == ra.span[1] && others,
           "control: ... and rank 1 holds the other image's span, every other rank its own (the gathers paired across the images)");
  }
}

// ------------------------------------------------------------------------------------------------- hooks

// The engine's way through run_overlapped (the driver's hooks): quarter output, no span in the configs; on_image_enter writes rank
// 0's pixels into the slot's pixel slot (pixels_staged); on_image_done writes each rank's quarter rows out of the slot's work
// area (write_span_rows_quarter, in two pieces); every run's g1_sum into a device array. Faults for the controls: skip_pixels
// (an image whose pixels on_image_enter does not write), late_rows (the rows written after the run instead of in
// on_image_done), g1_fault (at that image's "g" gather, rank 2 does not receive rank 0's block).
struct HookRun {
  std::vector<std::array<std::vector<u16>, 4>> q;  // [image][rank] quarter rows
  std::vector<std::array<uint64_t, 4>> g1;         // [image][rank]
  std::vector<int> slots;
  std::vector<std::pair<int, int>> order;
};
HookRun run_hooks(Setup& S, const std::vector<PairImg>& ims, int in_flight, int skip_pixels = -1, bool late_rows = false,
                  int g1_fault = -1) {
  const int nimg = (int)ims.size();
  int maxp = 0, maxm = 0;
  for (const PairImg& im : ims) {
    const Grid g = make_grid(im.nh, im.nw);
    maxp = std::max(maxp, g.patches()), maxm = std::max(maxm, g.merged());
  }
  cudaStream_t cs[2], comm;
  for (auto& s : cs) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
  OverlapSetup su;
  su.compute[0] = cs[0], su.compute[1] = cs[1], su.comm = comm, su.in_flight = in_flight;
  std::vector<void*> owned;
  for (int k = 0; k < 2; k++)
    for (int r = 0; r < 4; r++) {
      void* w;
      CUDA_CHECK(cudaMalloc(&w, rank_work_bytes(maxp, maxm)));
      CUDA_CHECK(cudaMemset(w, 0, rank_work_bytes(maxp, maxm)));
      su.work[k].push_back(w), owned.push_back(w);
    }
  uint64_t* g1;
  CUDA_CHECK(cudaMalloc(&g1, (size_t)nimg * 4 * 8));
  CUDA_CHECK(cudaMemset(g1, 0, (size_t)nimg * 4 * 8));
  std::vector<uint8_t*> dpx(nimg);
  std::vector<std::array<bf16*, 4>> q(nimg);
  std::vector<OverlapImage> images(nimg);
  for (int i = 0; i < nimg; i++) {
    const Grid gr = make_grid(ims[i].nh, ims[i].nw);
    dpx[i] = dev(noise_image(ims[i].nh, ims[i].nw, ims[i].seed));
    for (int r = 0; r < 4; r++) {
      CUDA_CHECK(cudaMalloc(&q[i][r], (size_t)gr.rows() * kSpanQuarter * 2));
      CUDA_CHECK(cudaMemset(q[i][r], 0xFF, (size_t)gr.rows() * kSpanQuarter * 2));
      RankRunConfig c;
      c.w = &S.dr[r], c.rank = r, c.grid = gr, c.quarter_span = true, c.g1_sum = g1 + (size_t)i * 4 + r;
      c.pixels_staged = r == 0;
      images[i].runs.push_back(c);
    }
  }
  auto write_rows = [&](int i, int slot, cudaStream_t s) {
    const Grid gr = make_grid(ims[i].nh, ims[i].nw);
    const int rows = gr.rows(), cut = rows / 3;
    for (int r = 0; r < 4; r++) {
      write_span_rows_quarter(S.dr[r], su.work[slot][r], gr, r, 0, cut, q[i][r], s);
      write_span_rows_quarter(S.dr[r], su.work[slot][r], gr, r, cut, rows - cut, q[i][r] + (size_t)cut * kSpanQuarter, s);
    }
  };
  su.on_image_enter = [&](int i, int slot, cudaStream_t s) {
    if (i == skip_pixels) return;
    const Grid gr = make_grid(ims[i].nh, ims[i].nw);
    uint8_t* pix = pixel_slot(su.work[slot][0], gr.patches(), gr.merged());
    CUDA_CHECK(cudaMemsetAsync(pix, 0, pixel_block_bytes(gr.patches()), s));
    CUDA_CHECK(cudaMemcpyAsync(pix, dpx[i], (size_t)gr.patches() * kPatchK, cudaMemcpyDeviceToDevice, s));
  };
  if (!late_rows) su.on_image_done = write_rows;
  HookRun out;
  su.slot_of = &out.slots, su.order = &out.order;
  CUDA_CHECK(cudaDeviceSynchronize());
  run_overlapped(
      images,
      [&](int image, int, const GatherPoint* gp, int nruns, cudaStream_t cst) {
        const size_t bb = gp[0].block_bytes;
        const bool fault = image == g1_fault && std::strcmp(gp[0].what, "g") == 0;
        for (int src = 0; src < nruns; src++)
          for (int dst = 0; dst < nruns; dst++)
            if (dst != src && !(fault && dst == 2 && src == 0))
              CUDA_CHECK(cudaMemcpyAsync((char*)gp[dst].buf + src * bb, (char*)gp[src].buf + src * bb, bb,
                                         cudaMemcpyDeviceToDevice, cst));
      },
      su);
  if (late_rows)
    for (int i = 0; i < nimg; i++) write_rows(i, out.slots[(size_t)i], comm);
  CUDA_CHECK(cudaStreamSynchronize(comm));
  std::vector<uint64_t> hg((size_t)nimg * 4);
  CUDA_CHECK(cudaMemcpy(hg.data(), g1, hg.size() * 8, cudaMemcpyDeviceToHost));
  for (int i = 0; i < nimg; i++) {
    const Grid gr = make_grid(ims[i].nh, ims[i].nw);
    std::array<std::vector<u16>, 4> qi;
    std::array<uint64_t, 4> gi;
    for (int r = 0; r < 4; r++) {
      qi[r] = down(q[i][r], (size_t)gr.rows() * kSpanQuarter);
      gi[r] = hg[(size_t)i * 4 + r];
      cudaFree(q[i][r]);
    }
    out.q.push_back(std::move(qi)), out.g1.push_back(gi);
    cudaFree(dpx[i]);
  }
  cudaFree(g1);
  for (void* w : owned) cudaFree(w);
  for (auto& s : cs) CUDA_CHECK(cudaStreamDestroy(s));
  CUDA_CHECK(cudaStreamDestroy(comm));
  return out;
}

// The digest of merger 1's output in the unsplit run (its tap "g"): what every rank's g1_sum must be.
uint64_t unsplit_g1(Setup& S, const PairImg& im) {
  const Grid gr = make_grid(im.nh, im.nw);
  uint8_t* dpx = dev(noise_image(im.nh, im.nw, im.seed));
  void* work;
  CUDA_CHECK(cudaMalloc(&work, unsplit_work_bytes(gr.patches(), gr.merged())));
  bf16* span;
  CUDA_CHECK(cudaMalloc(&span, (size_t)gr.rows() * kLm * 2));
  uint64_t* scratch;
  CUDA_CHECK(cudaMalloc(&scratch, digest_scratch_bytes(gr.merged())));
  uint64_t d = 0;
  RunOut out{span};
  out.tap = [&](const char* point, const bf16* rows, int nrows, int ncols) {
    if (std::strcmp(point, "g") == 0) d = digest(rows_view(rows, ncols), nrows, ncols, scratch, st);
  };
  run_unsplit(S.dw, Image{gr, dpx}, work, out, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaFree(scratch), cudaFree(span), cudaFree(work), cudaFree(dpx);
  return d;
}

void test_hooks(Setup& S) {
  const int nb = (int)S.whole.blocks.size();
  const int in_order[4] = {0, 1, 2, 3};
  const PairImg small{39, 39, 501}, large{3, 3063, 502}, mid{55, 55, 503}, wide{49, 65, 504}, sq{39, 39, 505};
  const std::vector<PairImg> five{small, large, mid, wide, sq};
  std::vector<std::vector<u16>> ref;
  std::vector<uint64_t> refg;
  std::vector<int> counts;
  for (const PairImg& im : five) {
    ref.push_back(run_lock(S, im.nh, im.nw, Wrong::None, im.seed, {{0, -1}}).span[0]);
    refg.push_back(unsplit_g1(S, im));
    counts.push_back(RankRun::gather_count(0, -1, nb, true));
  }
  auto rows_ok = [&](const HookRun& h, size_t i) { return join_quarters(h.q[i].data(), (int)(ref[i].size() / kLm), in_order) == ref[i]; };
  auto g1_ok = [&](const HookRun& h, size_t i) {
    for (int r = 0; r < 4; r++)
      if (h.g1[i][r] != refg[i]) return false;
    return true;
  };
  for (int in_flight : {2, 1}) {
    const std::string tag = "hooks, five images, " + std::to_string(in_flight) + " in flight";
    const HookRun h = run_hooks(S, five, in_flight);
    bool rows = true, g1s = true;
    for (size_t i = 0; i < five.size(); i++) rows &= rows_ok(h, i), g1s &= g1_ok(h, i);
    expect(rows, tag + ": rows written by on_image_done (quarters, two pieces) side by side equal each image's whole span; "
                       "pixels written by on_image_enter");
    expect(g1s, tag + ": every rank's g1_sum equals the digest of the unsplit run's merger 1 output, every image");
    std::vector<int> slots;
    const auto want = in_flight == 2 ? expected_order(counts, false, kOverlapLead, &slots) : std::vector<std::pair<int, int>>{};
    if (in_flight == 1) slots.assign(five.size(), 0);
    expect(h.slots == slots && (in_flight == 1 || h.order == want), tag + ": slot_of names each image's slot");
  }
  // controls: each must be seen
  {
    const HookRun h = run_hooks(S, five, 2, 2);
    expect(!rows_ok(h, 2) && rows_ok(h, 0) && rows_ok(h, 4),
           "control: image 2's pixels not written by on_image_enter: its rows differ, the others' do not");
  }
  {
    const HookRun h = run_hooks(S, five, 2, -1, true);
    std::vector<int> slots;
    (void)expected_order(counts, false, kOverlapLead, &slots);
    // an image whose slot a later image of as many patches or more ran in has had its aligner output overwritten (that image's
    // buffers cover the area up to past this one's); one whose slot a smaller image ran in may keep it (the smaller image's
    // layout can end before it), so it is not judged; the last image of each slot keeps its own
    int covered = 0;
    bool covered_differ = true, last_ok = true;
    for (size_t i = 0; i < five.size(); i++) {
      bool reused = false, bigger = false;
      for (size_t j = i + 1; j < five.size(); j++)
        if (slots[j] == slots[i]) reused = true, bigger |= five[j].nh * five[j].nw >= five[i].nh * five[i].nw;
      if (!reused) last_ok &= rows_ok(h, i);
      else if (bigger) covered++, covered_differ &= !rows_ok(h, i);
    }
    expect(covered > 0 && covered_differ && last_ok,
           "control: the rows written after the run instead of in on_image_done: the " + std::to_string(covered) +
               " image(s) whose slot a later image at least as large ran in differ, the last in each slot does not");
  }
  {
    const HookRun h = run_hooks(S, five, 2, -1, false, 1);
    const bool others = h.g1[1][0] == h.g1[1][1] && h.g1[1][1] == h.g1[1][3] && h.g1[1][0] == refg[1];
    expect(h.g1[1][2] != h.g1[1][0] && others && g1_ok(h, 0) && g1_ok(h, 2),
           "control: rank 2 misses rank 0's block of image 1's \"g\" gather: its g1_sum differs (the vote sees it), the others' "
           "and the other images' do not");
  }
}

// ------------------------------------------------------------------------------------------------- guards

struct Died : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void die_throws(const std::string& m) { throw Died(m); }
// Runs f with die() throwing; returns the message, or "" when f did not die.
template <class F>
std::string dies(F&& f) {
  g_die_handler = die_throws;
  std::string msg;
  try {
    f();
  } catch (const Died& d) {
    msg = d.what();
  }
  g_die_handler = nullptr;
  return msg;
}

void test_guards(Setup& S) {
  const int nb = (int)S.whole.blocks.size();
  // run_overlapped: a named work area on an image past the first. [Y, X[0,k), Z, X[k,end) naming slot 1's area]: X[0,k) runs in
  // slot 1 and ends first, Z enters slot 1 over X's x, and X[k,end) would read Z's (the hole the check closes)
  if (nb >= 2) {
    const int k = nb / 2;
    const PairImg y{55, 55, 601}, x{39, 39, 602}, z{49, 65, 603};
    cudaStream_t cs[2], comm;
    for (auto& s : cs) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
    OverlapSetup su;
    su.compute[0] = cs[0], su.compute[1] = cs[1], su.comm = comm;
    std::vector<void*> owned;
    const Grid gmax = make_grid(55, 55);
    for (int s = 0; s < 2; s++)
      for (int r = 0; r < 4; r++) {
        void* w;
        CUDA_CHECK(cudaMalloc(&w, rank_work_bytes(gmax.patches(), gmax.merged())));
        su.work[s].push_back(w), owned.push_back(w);
      }
    std::vector<uint8_t*> px;
    auto image = [&](const PairImg& im, int b0, int b1, bool named) {
      OverlapImage oi;
      px.push_back(dev(noise_image(im.nh, im.nw, im.seed)));
      for (int r = 0; r < 4; r++) {
        RankRunConfig c;
        c.w = &S.dr[r], c.rank = r, c.grid = make_grid(im.nh, im.nw), c.b0 = b0, c.b1 = b1;
        c.pixels = r == 0 ? px.back() : nullptr;
        c.work = named ? su.work[1][r] : nullptr;
        oi.runs.push_back(c);
      }
      return oi;
    };
    const std::vector<OverlapImage> seq{image(y, 0, -1, false), image(x, 0, k, false), image(z, 0, -1, false), image(x, k, -1, true)};
    int gathers = 0;
    const std::string m = dies([&] {
      run_overlapped(seq, [&](int, int, const GatherPoint*, int, cudaStream_t) { gathers++; }, su);
    });
    expect(!m.empty() && gathers == 0,
           "run_overlapped: an image past the first naming its work area ([Y, X[0," + std::to_string(k) + "), Z, X[" + std::to_string(k) +
               ",end) in slot 1's area]) stops the run before anything is queued" + (m.empty() ? " (it did not)" : ""));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (uint8_t* p : px) cudaFree(p);
    for (void* w : owned) cudaFree(w);
    for (auto& s : cs) CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaStreamDestroy(comm));
  }
  // span_rows / span_rows_cols / write_span_rows_quarter: rows past the span's end stop the call; no rows write nothing
  {
    const Grid g = make_grid(39, 39);
    const int rows = g.rows();
    void* work;
    CUDA_CHECK(cudaMalloc(&work, rank_work_bytes(g.patches(), g.merged())));
    CUDA_CHECK(cudaMemset(work, 0, rank_work_bytes(g.patches(), g.merged())));
    bf16* dst;
    CUDA_CHECK(cudaMalloc(&dst, (size_t)(rows + 4) * kLm * 2));
    const std::string past_q = dies([&] { write_span_rows_quarter(S.dr[1], work, g, 1, rows - 2, 3, dst, st); });
    const std::string past_w = dies([&] { write_span_rows(S.dr[0], work, g, 1, rows, dst, st); });
    const std::string none = dies([&] { write_span_rows_quarter(S.dr[1], work, g, 1, 5, 0, dst, st); });
    CUDA_CHECK(cudaStreamSynchronize(st));
    const cudaError_t e = cudaGetLastError();
    expect(!past_q.empty() && !past_w.empty(), "span rows past the span's end stop write_span_rows_quarter and write_span_rows");
    expect(none.empty() && e == cudaSuccess, "no rows (count 0) write nothing and launch nothing");
    cudaFree(dst), cudaFree(work);
  }
}

}  // namespace

void test_chunks(Setup& S) {
  const int nb = (int)S.whole.blocks.size();
  struct G {
    int nh, nw, chunks;
  };
  const G cases[] = {{16, 16, 2}, {39, 39, 2}, {39, 39, 3}, {55, 55, 2}, {49, 65, 4}, {3, 3063, 2}};
  for (const G& g : cases) {
    const uint64_t seed = 100 + g.nh;
    const int C = chunk_plan(g.nh * g.nw, g.chunks).chunks();
    const std::string tag = "chunks " + std::to_string(g.nh) + "x" + std::to_string(g.nw) + " in " + std::to_string(C) + " (" + std::to_string(nb) + " blocks)";
    const Result ref = run_one(S, g.nh, g.nw, true, Wrong::None, seed);
    int gathers = 0;
    const Result a = run_lock(S, g.nh, g.nw, Wrong::None, seed, {{0, -1}}, -1, &gathers, g.chunks);
    expect(spans_equal(a, ref), tag + ": the four RankRuns' span rows through the copy gathers equal run_split's, bytes, every rank");
    expect(a.trace == ref.trace && a.trace.size() == (size_t)nb, tag + ": x after every block (the chunks' digests summed) equals run_split's");
    expect(gathers == RankRun::gather_count(0, -1, nb, false, C) && gathers == 1 + 4 * C * nb + 2,
           tag + ": " + std::to_string(gathers) + " gathers (1 pixel + 4 x " + std::to_string(C) + " a block + 2 aligner)");
    if (nb >= 2) {
      const int k = nb / 2;
      const Result b = run_lock(S, g.nh, g.nw, Wrong::None, seed, {{0, k}, {k, -1}}, -1, nullptr, g.chunks);
      expect(spans_equal(b, ref) && b.trace == ref.trace,
             tag + ": blocks [0, " + std::to_string(k) + ") then [" + std::to_string(k) + ", " + std::to_string(nb) + ") with all but x and the rotary table poisoned between: run_split's bytes");
    }
    std::vector<PairImg> one{{g.nh, g.nw, seed}};
    const PairRun p = run_pair(S, one, 1, false, false, false, 0, "", g.chunks);
    bool seq = (int)p.order.size() == gathers;
    for (size_t j = 0; j < p.order.size(); j++) seq &= p.order[j] == std::make_pair(0, (int)j);
    expect(spans_equal(p.res[0], ref) && seq, tag + ": through run_overlapped, one image in flight (two streams, the waits): run_split's bytes, the gathers in the schedule's order");
    const PairRun q = run_pair(S, one, 1, false, false, false, 0, "", g.chunks, Wrong::None, 1500);
    expect(spans_equal(q.res[0], ref), tag + ": the same with every gather landing 1.5 ms late: run_split's bytes (the waits hold)");
    if (C == 2 && g.nh == 39) {
      const PairRun r2 = run_pair(S, {{g.nh, g.nw, seed}, {55, 55, 203}}, 2, false, false, false, 2, "", g.chunks);
      expect(spans_equal(r2.res[0], ref) && spans_equal(r2.res[1], run_one(S, 55, 55, true, Wrong::None, 203)),
             tag + " + 55x55 chunked, two in flight (lead 2 phases): each image's span equal to the image alone's");
      const PairRun qp = run_pair(S, one, 1, false, false, true, 0, "", g.chunks);
      const int in_order[4] = {0, 1, 2, 3};
      expect(join_quarters(qp.res[0].span, make_grid(g.nh, g.nw).rows(), in_order) == run_one(S, g.nh, g.nw, false, Wrong::None, seed).span[0],
             tag + ", quarter output through the driver: the four quarters side by side equal the unsplit span");
    }
    if (g.nh == 16 || (g.nh == 39 && g.chunks == 2)) {
      const std::string base = tag + ": ";
      for (int skip : {3, 5}) {
        const Result d = run_lock(S, g.nh, g.nw, Wrong::None, seed, {{0, -1}}, skip, nullptr, g.chunks);
        expect(!spans_equal(d, ref), base + "a driver that skips gather " + std::to_string(skip) + " (a chunk's gather) gives other bytes (control)");
      }
      if (g.nh == 16) {
        const Result o = run_lock(S, g.nh, g.nw, Wrong::ChunkOrder, seed, {{0, -1}}, -1, nullptr, g.chunks);
        expect(!spans_equal(o, ref), base + "rank 1 issuing o(1) before o(0) gives other bytes (control: the order is part of the bytes)");
      }
      const PairRun nw = run_pair(S, one, 1, false, false, false, 0, "", g.chunks, Wrong::ChunkNoWait, 1500);
      expect(!spans_equal(nw.res[0], ref), base + "units queued without their waits, under a gather landing 1.5 ms late, give other bytes (control: the waits are needed)");
    }
  }
}

void test_land(Setup& S) {
  struct G {
    int nh, nw, chunks;
  };
  const G cases[] = {{16, 16, 1}, {39, 39, 1}, {39, 39, 2}, {49, 65, 2}};
  for (const G& g : cases) {
    const uint64_t seed = 300 + g.nh;
    const Grid gr = make_grid(g.nh, g.nw);
    const std::string tag = "land " + std::to_string(g.nh) + "x" + std::to_string(g.nw) + " in " + std::to_string(g.chunks) + " chunk(s)";
    const Result ref = run_lock(S, g.nh, g.nw, Wrong::None, seed, {{0, -1}}, -1, nullptr, g.chunks);
    const size_t bytes = land_bytes(gr.patches());
    for (const char* flavour : {"device", "host", "host-wc"}) {
      void* hosts[4];
      void* lands[4];
      const bool dev_mem = std::string(flavour) == "device";
      for (int i = 0; i < 4; i++) {
        if (dev_mem) {
          CUDA_CHECK(cudaMalloc(&lands[i], bytes));
          CUDA_CHECK(cudaMemset(lands[i], 0xFF, bytes));
          hosts[i] = nullptr;
        } else {
          CUDA_CHECK(cudaHostAlloc(&hosts[i], bytes, std::string(flavour) == "host" ? cudaHostAllocMapped : (cudaHostAllocMapped | cudaHostAllocWriteCombined)));
          CUDA_CHECK(cudaHostGetDevicePointer(&lands[i], hosts[i], 0));
          std::memset(hosts[i], 0xFF, bytes);
        }
      }
      const Result r = run_lock(S, g.nh, g.nw, Wrong::None, seed, {{0, -1}}, -1, nullptr, g.chunks, lands);
      expect(spans_equal(r, ref) && r.trace.empty() == ref.trace.empty(), tag + ", x / big / y in " + flavour + " memory: the four ranks' spans equal the work area's, bytes");
      std::vector<uint8_t> h(bytes);
      if (dev_mem) CUDA_CHECK(cudaMemcpy(h.data(), lands[0], bytes, cudaMemcpyDeviceToHost));
      else std::memcpy(h.data(), hosts[0], bytes);
      size_t poison = 0;
      for (uint8_t b : h) poison += b == 0xFF;
      expect(poison < bytes / 2, tag + ", " + flavour + ": the land area was written by the run (control: a run that ignored it would leave it poison, " + std::to_string(poison) + " of " + std::to_string(bytes) + " bytes are 0xFF)");
      for (int i = 0; i < 4; i++) {
        if (dev_mem) cudaFree(lands[i]);
        else cudaFreeHost(hosts[i]);
      }
    }
  }
}

void test_green(Setup& S) {
  struct G {
    int nh, nw, in_flight, chunks;
  };
  const G cases[] = {{16, 16, 1, 2}, {39, 39, 1, 2}, {39, 39, 2, 1}};
  for (const G& g : cases) {
    const std::vector<PairImg> ims = g.in_flight == 2 ? std::vector<PairImg>{{g.nh, g.nw, 11}, {g.nh, g.nw, 12}} : std::vector<PairImg>{{g.nh, g.nw, 11}};
    const std::string tag = "green " + std::to_string(g.nh) + "x" + std::to_string(g.nw) + ", " + std::to_string(ims.size()) + " image(s), " + std::to_string(g.chunks) + " chunk(s)";
    const PairRun base = run_pair(S, ims, g.in_flight, false, false, false, 0, "", g.chunks);
    const PairRun late = run_pair(S, ims, g.in_flight, false, false, false, 0, "", g.chunks, Wrong::None, 1500, 0, nullptr, true);
    bool eq = base.res.size() == late.res.size();
    for (size_t i = 0; eq && i < base.res.size(); i++)
      for (int r = 0; r < 4; r++) eq &= base.res[i].span[r] == late.res[i].span[r];
    expect(late.green_sms > 0, tag + ": the gathers ran on a green stream (" + std::to_string(late.green_sms) + " SMs)");
    expect(eq, tag + ": gathers 1.5 ms late on the green stream, compute on primary streams with PDL: every span equal to the run without the delay");
    if (g.chunks > 1) {
      const PairRun nw = run_pair(S, ims, g.in_flight, false, false, false, 0, "", g.chunks, Wrong::ChunkNoWait, 1500, 0, nullptr, true);
      bool same = true;
      for (size_t i = 0; i < base.res.size(); i++)
        for (int r = 0; r < 4; r++) same &= base.res[i].span[r] == nw.res[i].span[r];
      expect(!same, tag + ": control, the units queued without their waits under late green gathers give other bytes (the instrument sees a missing wait across contexts)");
    }
  }
}

void test_window(Setup& S) {
  struct G {
    int nh, nw, in_flight, chunks;
  };
  const G cases[] = {{16, 16, 1, 2}, {39, 39, 1, 2}, {39, 39, 2, 1}};
  for (const G& g : cases) {
    const std::vector<PairImg> ims = g.in_flight == 2 ? std::vector<PairImg>{{g.nh, g.nw, 11}, {g.nh, g.nw, 12}} : std::vector<PairImg>{{g.nh, g.nw, 11}};
    const std::string tag = "window " + std::to_string(g.nh) + "x" + std::to_string(g.nw) + ", " + std::to_string(ims.size()) + " image(s), " + std::to_string(g.chunks) + " chunk(s)";
    int free_run = -1, win = -1;
    const PairRun base = run_pair(S, ims, g.in_flight, false, false, false, 0, "", g.chunks, Wrong::None, 1500, 0, &free_run);
    const int W = 4;
    const PairRun w = run_pair(S, ims, g.in_flight, false, false, false, 0, "", g.chunks, Wrong::None, 1500, W, &win);
    bool eq = base.res.size() == w.res.size() && base.order == w.order;
    for (size_t i = 0; eq && i < base.res.size(); i++)
      for (int r = 0; r < 4; r++) eq &= base.res[i].span[r] == w.res[i].span[r];
    expect(eq, tag + ": the same bytes and the same gather order with a window of " + std::to_string(W));
    expect(win >= 1 && win <= W, tag + ": with a window of " + std::to_string(W) + " at most " + std::to_string(W) + " gathers are queued and not landed (the most seen: " + std::to_string(win) + ")");
    expect(free_run > W, tag + ": control, no window, gathers landing 1.5 ms late: the host runs ahead of them (the most queued and not landed: " + std::to_string(free_run) + ")");
  }
}

int main(int argc, char** argv) {
  bool kernels = false, tower = false, repeat = false, lockstep = false, pair = false, quarter = false, hooks = false, chunks = false, land = false, window = false, green = false;
  std::vector<Wrong> wrong;
  std::string model;
  int blocks = 4;
  std::vector<std::pair<int, int>> grids;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--kernels") kernels = true;
    else if (a == "--tower") tower = true;
    else if (a == "--repeat") repeat = true;
    else if (a == "--lockstep") lockstep = true;
    else if (a == "--pair") pair = true;
    else if (a == "--quarter") quarter = true;
    else if (a == "--hooks") hooks = true;
    else if (a == "--chunks") chunks = true;
    else if (a == "--land") land = true;
    else if (a == "--window") window = true;
    else if (a == "--green") green = true;
    else if (a == "--pdl") vit::set_pdl(std::atoi(next().c_str()) != 0);
    else if (a == "--model") model = next();
    else if (a == "--blocks") blocks = std::atoi(next().c_str());
    else if (a == "--grid") {
      int h, w;
      if (std::sscanf(next().c_str(), "%dx%d", &h, &w) != 2 || h * w > kMaxPatches) die("--grid HxW with H * W <= %d", kMaxPatches);
      grids.push_back({h, w});
    } else if (a == "--wrong") {
      const std::string v = next();
      if (v == "all") wrong = all_wrong();
      else {
        bool found = false;
        for (Wrong w : all_wrong())
          if (v == name_of(w)) wrong.push_back(w), found = true;
        if (!found) die("unknown wrong build %s", v.c_str());
      }
    } else die("usage: vit_test [--kernels] [--tower] [--repeat] [--lockstep] [--pair] [--quarter] [--hooks] [--chunks] [--land] [--window] [--green] [--pdl 0|1] [--wrong NAME|all] [--model DIR] [--blocks N] [--grid HxW]");
  }
  if (!kernels && !tower && !repeat && !lockstep && !pair && !quarter && !hooks && !chunks && !land && !window && !green && wrong.empty())
    kernels = tower = repeat = lockstep = pair = quarter = hooks = chunks = land = window = green = true, wrong = all_wrong();
  if (grids.empty()) grids = {{39, 39}, {49, 65}, {55, 55}, {3, 3063}};
  CUDA_CHECK(cudaSetDevice(0));
  if (kernels) test_gemm(), test_attention(), test_norm_pointwise(), test_rope(), test_copies();
  if (tower || repeat || lockstep || pair || quarter || hooks || chunks || land || window || green || !wrong.empty()) {
    Setup S(model, blocks);
    if (tower) test_tower(S, grids);
    if (repeat) test_repeat(S, 39, 39);
    if (lockstep) test_lockstep(S, grids);
    if (pair) test_pair(S), test_guards(S);
    if (quarter) test_quarter(S);
    if (hooks) test_hooks(S);
    if (chunks) test_chunks(S);
    if (land) test_land(S);
    if (window) test_window(S);
    if (green) test_green(S);
    if (!wrong.empty()) test_wrong(S, wrong, 49, 65);
  }
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
