// Bit-exactness of the encoder's two heavy kernels against their earlier forms (vit_legacy.cuh), in bytes:
// vit::gemm and vit::attention at every shape the tower runs at 74 x 74 and at the tails, on random data.
// vit_bits_test [--gemm] [--attention] [--elementwise] [--fused] (default: all four). One GPU, the engine
// stopped. Another summation order must give other bytes (the data has a wide spread of exponents); the
// negative controls (the legacy kernels with a changed order) must differ, else the data cannot tell an
// order and the test FAILs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/check.h"
#include "vision/tests/vit_legacy.cuh"
#include "vision/vit.h"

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
  uint64_t next() { return s ^= s << 13, s ^= s >> 7, s ^= s << 17; }
};

std::vector<u16> spread(Rng& g, size_t n, int emax, float scale) {
  std::vector<u16> v(n);
  for (auto& x : v) {
    const uint64_t r = g.next();
    if ((r & 63) == 0) {
      x = 0;
      continue;
    }
    const int e = (int)((r >> 8) % (2 * emax + 1)) - emax;
    const float m = 1.0f + (float)((r >> 32) & 0xFFFF) / 65536.0f;
    x = to_bf16(scale * ((r >> 7) & 1 ? -m : m) * std::ldexp(1.0f, e));
  }
  return v;
}

bf16* to_dev(const std::vector<u16>& h) {
  bf16* d;
  CUDA_CHECK(cudaMalloc(&d, h.size() * 2));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return d;
}

std::vector<u16> from_dev(const bf16* d, size_t n) {
  std::vector<u16> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
  return h;
}

size_t differ(const std::vector<u16>& a, const std::vector<u16>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); i++) n += a[i] != b[i];
  return n;
}

struct GemmCase {
  const char* name;
  int M, N, K;
  int cb;
  bool bias;
  int out_cb;
};

std::vector<u16> run_gemm(const GemmCase& c, bool* same, size_t* ndiff, bool control) {
  Rng g(1000 + c.M + 7 * c.N + 13 * c.K);
  const std::vector<u16> a = spread(g, (size_t)c.M * c.K, 6, 1.0f), w = spread(g, (size_t)c.N * c.K, 5, 0.05f), b = spread(g, c.N, 3, 0.05f);
  bf16 *da = to_dev(a), *dw = to_dev(w), *db = c.bias ? to_dev(b) : nullptr, *dout;
  const size_t nout = (size_t)c.M * c.N;
  CUDA_CHECK(cudaMalloc(&dout, nout * 2));
  const View av = c.cb ? blocks_view(da, c.M, c.cb) : rows_view(da, c.K);
  const OutView ov = c.out_cb ? blocks_out(dout, c.M, c.out_cb) : rows_out(dout, c.N);
  CUDA_CHECK(cudaMemset(dout, 0xFF, nout * 2));
  vit_legacy::gemm<false>(av, dw, db, ov, c.M, c.N, c.K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<u16> want = from_dev(dout, nout);
  CUDA_CHECK(cudaMemset(dout, 0xFF, nout * 2));
  if (control) vit_legacy::gemm<true>(av, dw, db, ov, c.M, c.N, c.K, 0);
  else gemm(av, dw, db, ov, c.M, c.N, c.K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<u16> got = from_dev(dout, nout);
  *ndiff = differ(got, want);
  *same = *ndiff == 0;
  cudaFree(da), cudaFree(dw), cudaFree(dout);
  if (db) cudaFree(db);
  return want;
}

void test_gemm() {
  const GemmCase cases[] = {
      {"patch embedding M 5476 N 1024 K 640, output as 256-column blocks", 5476, 1024, 640, 0, true, 256},
      {"wqkv M 5476 N 768 K 1024", 5476, 768, 1024, 0, true, 0},
      {"wo M 5476 N 256 K 1024, input as 256-column blocks", 5476, 256, 1024, 256, true, 0},
      {"w1 M 5476 N 1408 K 1024, no bias", 5476, 1408, 1024, 0, false, 0},
      {"w2 M 5476 N 256 K 2816, input as 704-column blocks, no bias", 5476, 256, 2816, 704, false, 0},
      {"merger 1 M 625 N 1280 K 9216", 625, 1280, 9216, 0, true, 0},
      {"merger 2 M 625 N 1280 K 5120, input as 1280-column blocks", 625, 1280, 5120, 1280, true, 0},
      {"tail M 1 N 256 K 1024", 1, 256, 1024, 0, true, 0},
      {"tail M 63 N 64 K 64", 63, 64, 64, 0, true, 0},
      {"tail M 127 N 128 K 192", 127, 128, 192, 0, false, 0},
      {"tail M 129 N 192 K 1024, input as 64-column blocks", 129, 192, 1024, 64, true, 0},
      {"tail M 300 N 256 K 1024, input as 512-column blocks", 300, 256, 1024, 512, true, 0},
      {"M 1521 N 768 K 1024 (a 39 x 39 image)", 1521, 768, 1024, 0, true, 0},
      {"M 3025 N 1408 K 1024 (a 55 x 55 image)", 3025, 1408, 1024, 0, false, 0},
      {"K 64: one stage, M 200 N 64", 200, 64, 64, 0, true, 0},
      {"K 128: two stages, M 200 N 64", 200, 64, 128, 0, true, 0},
  };
  for (const GemmCase& c : cases) {
    bool same;
    size_t nd;
    run_gemm(c, &same, &nd, false);
    expect(same, std::string("gemm ") + c.name + ": the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " of " +
                     std::to_string((size_t)c.M * c.N) + " words differ)");
  }
  for (const GemmCase& c : {cases[1], cases[4], cases[5]}) {
    bool same;
    size_t nd;
    run_gemm(c, &same, &nd, true);
    expect(!same, std::string("control gemm ") + c.name + ": the k16 steps of a stage reversed give other bytes (" + std::to_string(nd) +
                      " words differ: the data can tell an order)");
  }
}

struct AttnCase {
  const char* name;
  int n, heads;
  bool rank;
  int escale;
};

std::vector<u16> run_attention(const AttnCase& c, bool* same, size_t* ndiff, bool control) {
  Rng g(5000 + c.n + 31 * c.heads);
  const int ld = c.rank ? 768 : 3072, ldo = c.rank ? 256 : 1024, hw = c.heads * 64;
  const int qo = 0, ko = hw, vo = 2 * hw;
  std::vector<u16> x((size_t)c.n * ld);
  const std::vector<u16> q = spread(g, (size_t)c.n * hw, c.escale, 0.25f), k = spread(g, (size_t)c.n * hw, c.escale, 0.25f),
                         v = spread(g, (size_t)c.n * hw, 4, 1.0f);
  for (int r = 0; r < c.n; r++)
    for (int j = 0; j < hw; j++) {
      x[(size_t)r * ld + qo + j] = q[(size_t)r * hw + j];
      x[(size_t)r * ld + ko + j] = k[(size_t)r * hw + j];
      x[(size_t)r * ld + vo + j] = v[(size_t)r * hw + j];
    }
  bf16* dx = to_dev(x);
  bf16* dout;
  const size_t nout = (size_t)c.n * ldo;
  CUDA_CHECK(cudaMalloc(&dout, nout * 2));
  CUDA_CHECK(cudaMemset(dout, 0xFF, nout * 2));
  vit_legacy::attention<false>(dx + qo, ld, dx + ko, ld, dx + vo, ld, dout, ldo, c.n, c.heads, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<u16> want = from_dev(dout, nout);
  CUDA_CHECK(cudaMemset(dout, 0xFF, nout * 2));
  if (control) vit_legacy::attention<true>(dx + qo, ld, dx + ko, ld, dx + vo, ld, dout, ldo, c.n, c.heads, 0);
  else attention(dx + qo, ld, dx + ko, ld, dx + vo, ld, dout, ldo, c.n, c.heads, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<u16> got = from_dev(dout, nout);
  *ndiff = differ(got, want);
  *same = *ndiff == 0;
  cudaFree(dx), cudaFree(dout);
  return want;
}

void test_attention() {
  const AttnCase cases[] = {
      {"n 5476, a rank's 4 heads (74 x 74)", 5476, 4, true, 2},
      {"n 5625, a rank's 4 heads (75 x 75)", 5625, 4, true, 2},
      {"n 1521, a rank's 4 heads (39 x 39)", 1521, 4, true, 2},
      {"n 5476, wide score spread (6 binades)", 5476, 4, true, 6},
      {"n 1521, all 16 heads, the unsplit layout", 1521, 16, false, 2},
      {"n 65: one key past a tile", 65, 4, true, 2},
      {"n 64: exactly one tile", 64, 4, true, 2},
      {"n 129", 129, 4, true, 3},
      {"n 63: a short tile", 63, 4, true, 2},
      {"n 36: the tail of 74 x 74's last tile", 36, 4, true, 2},
      {"n 7: odd and tiny", 7, 4, true, 2},
      {"n 1", 1, 4, true, 2},
      {"n 3063 (a 3 x 1021 grid)", 3063, 4, true, 2},
  };
  for (const AttnCase& c : cases) {
    bool same;
    size_t nd;
    run_attention(c, &same, &nd, false);
    expect(same, std::string("attention ") + c.name + ": the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " words differ)");
  }
  for (const AttnCase& c : {cases[0], cases[2], cases[3]}) {
    bool same;
    size_t nd;
    run_attention(c, &same, &nd, true);
    expect(!same, std::string("control attention ") + c.name + ": the key tiles in reverse order give other bytes (" + std::to_string(nd) +
                      " words differ: the data can tell an order)");
  }
}

float uniform(Rng& g) { return (float)(int32_t)(g.next() >> 32) * (1.0f / 2147483648.0f); }

struct Dev {
  bf16* p = nullptr;
  explicit Dev(const std::vector<u16>& h) { p = to_dev(h); }
  explicit Dev(size_t n) {
    CUDA_CHECK(cudaMalloc(&p, n * 2));
    CUDA_CHECK(cudaMemset(p, 0xFF, n * 2));
  }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
};

void test_elementwise() {
  struct NormCase {
    const char* name;
    int n, cb;
  };
  const NormCase norms[] = {{"rmsnorm n 5476, contiguous rows", 5476, 1024}, {"rmsnorm n 5476, input as 256-column blocks", 5476, 256},
                            {"rmsnorm n 1521, input as 256-column blocks", 1521, 256}, {"rmsnorm n 625, input as 128-column blocks", 625, 128},
                            {"rmsnorm n 1", 1, 1024}, {"rmsnorm n 7, 256-column blocks", 7, 256}, {"rmsnorm n 4099, contiguous rows", 4099, 1024}};
  for (const NormCase& c : norms) {
    Rng g(300 + c.n + c.cb);
    const std::vector<u16> x = spread(g, (size_t)c.n * 1024, 6, 1.0f), w = spread(g, 1024, 3, 1.0f);
    Dev dx(x), dw(w), o1((size_t)c.n * 1024), o2((size_t)c.n * 1024), o3((size_t)c.n * 1024);
    const View v = blocks_view(dx.p, c.n, c.cb);
    vit_legacy::rmsnorm(v, dw.p, o1.p, c.n, 0);
    rmsnorm(v, dw.p, o2.p, c.n, 0);
    vit_legacy::rmsnorm<true>(v, dw.p, o3.p, c.n, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(o1.p, (size_t)c.n * 1024);
    const size_t nd = differ(from_dev(o2.p, (size_t)c.n * 1024), want);
    expect(nd == 0, std::string(c.name) + ": the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " of " + std::to_string(want.size()) + " words differ)");
    if (c.n >= 1521) {
      const size_t nc = differ(from_dev(o3.p, (size_t)c.n * 1024), want);
      expect(nc != 0, std::string("control ") + c.name + ": the columns of a lane summed in another order give other bytes (" + std::to_string(nc) + " words differ)");
    }
  }
  for (int cols : {256, 1024}) {
    const int n = 5476;
    Rng g(400 + cols);
    const std::vector<u16> a = spread(g, (size_t)n * cols, 5, 1.0f), b = spread(g, (size_t)n * cols, 5, 1.0f);
    Dev da(a), db(b), o1((size_t)n * cols), da2(a);
    vit_legacy::add(da.p, cols, db.p, cols, o1.p, cols, n, cols, 0);
    add(da2.p, cols, db.p, cols, da2.p, cols, n, cols, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t nd = differ(from_dev(da2.p, (size_t)n * cols), from_dev(o1.p, (size_t)n * cols));
    expect(nd == 0, "add n 5476, " + std::to_string(cols) + " wide, in place: the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " words differ)");
  }
  for (int n : {5476, 1521, 1, 63}) {
    const int width = 704, ldg = 1408;
    Rng g(500 + n);
    const std::vector<u16> gu = spread(g, (size_t)n * ldg, 7, 1.0f);
    Dev dg(gu), o1((size_t)n * width), o2((size_t)n * width);
    vit_legacy::swiglu(dg.p, ldg, width, o1.p, width, n, 0);
    swiglu(dg.p, ldg, width, o2.p, width, n, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const size_t nd = differ(from_dev(o2.p, (size_t)n * width), from_dev(o1.p, (size_t)n * width));
    expect(nd == 0, "swiglu n " + std::to_string(n) + ": the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " words differ)");
  }
  for (int n : {5476, 1521, 1, 130}) {
    Rng g(600 + n);
    const std::vector<u16> qkv = spread(g, (size_t)n * 768, 3, 1.0f);
    std::vector<float> cs((size_t)n * 32), sn((size_t)n * 32);
    for (auto& f : cs) f = uniform(g);
    for (auto& f : sn) f = uniform(g);
    float *dc, *ds;
    CUDA_CHECK(cudaMalloc(&dc, cs.size() * 4));
    CUDA_CHECK(cudaMalloc(&ds, sn.size() * 4));
    CUDA_CHECK(cudaMemcpy(dc, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice));
    Dev d1(qkv), d2(qkv);
    vit_legacy::rope_apply(d1.p, d1.p + 256, 768, n, 4, dc, ds, 0);
    rope_apply(d2.p, d2.p + 256, 768, n, 4, dc, ds, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(d1.p, (size_t)n * 768);
    const size_t nd = differ(from_dev(d2.p, (size_t)n * 768), want);
    expect(nd == 0 && differ(want, qkv) != 0, "rope n " + std::to_string(n) + ": the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " words differ; the legacy kernel did rotate)");
    cudaFree(dc), cudaFree(ds);
  }
}

void test_gemm_add() {
  struct C {
    const char* name;
    int M, N, K, cb;
    bool bias;
  };
  const C cases[] = {
      {"wo M 5476 N 256 K 1024, input as 256-column blocks, bias", 5476, 256, 1024, 256, true},
      {"w2 M 5476 N 256 K 2816, input as 704-column blocks, no bias", 5476, 256, 2816, 704, false},
      {"wo M 1521 (39 x 39)", 1521, 256, 1024, 256, true},
      {"M 1", 1, 256, 1024, 256, true},
      {"M 63 N 64 K 64", 63, 64, 64, 64, true},
      {"M 129 N 128 K 192, 64-column blocks", 129, 128, 192, 64, false},
      {"M 300 N 192 K 1024, 512-column blocks", 300, 192, 1024, 512, true},
  };
  for (const C& c : cases) {
    Rng g(900 + c.M + 7 * c.N + 13 * c.K);
    const std::vector<u16> a = spread(g, (size_t)c.M * c.K, 6, 1.0f), w = spread(g, (size_t)c.N * c.K, 5, 0.05f), b = spread(g, c.N, 3, 0.05f),
                           res = spread(g, (size_t)c.M * c.N, 6, 1.0f);
    Dev da(a), dw(w), dres(res), dy((size_t)c.M * c.N), dwant((size_t)c.M * c.N), dip(res), dout((size_t)c.M * c.N);
    Dev db(b);
    const bf16* bias = c.bias ? db.p : nullptr;
    const View av = blocks_view(da.p, c.M, c.cb);
    vit_legacy::gemm<false>(av, dw.p, bias, rows_out(dy.p, c.N), c.M, c.N, c.K, 0);
    vit_legacy::add(dres.p, c.N, dy.p, c.N, dwant.p, c.N, c.M, c.N, 0);
    gemm_add(av, dw.p, bias, dip.p, c.N, rows_out(dip.p, c.N), c.M, c.N, c.K, 0);
    gemm_add(av, dw.p, bias, dres.p, c.N, rows_out(dout.p, c.N), c.M, c.N, c.K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(dwant.p, (size_t)c.M * c.N);
    const size_t n1 = differ(from_dev(dip.p, (size_t)c.M * c.N), want), n2 = differ(from_dev(dout.p, (size_t)c.M * c.N), want);
    expect(n1 == 0 && n2 == 0, std::string("gemm_add ") + c.name + ": in place and to another buffer equal gemm then add (" + std::to_string(n1) + " and " +
                                   std::to_string(n2) + " of " + std::to_string(want.size()) + " words differ)");
  }
}

void test_gemm_swiglu() {
  struct C {
    const char* name;
    int M, width, K;
  };
  const C cases[] = {{"w1 M 5476 width 704 K 1024", 5476, 704, 1024}, {"M 1521", 1521, 704, 1024}, {"M 1", 1, 704, 1024},
                     {"M 63 width 64 K 64", 63, 64, 64},  {"M 129 width 96 K 192", 129, 96, 192}, {"M 300 width 352 K 512", 300, 352, 512}};
  for (const C& c : cases) {
    Rng g(1100 + c.M + 7 * c.width + 13 * c.K);
    const std::vector<u16> a = spread(g, (size_t)c.M * c.K, 5, 1.0f), w = spread(g, (size_t)2 * c.width * c.K, 5, 0.06f);
    Dev da(a), dw(w), dy((size_t)c.M * 2 * c.width), dwant((size_t)c.M * c.width), dout((size_t)c.M * c.width);
    vit_legacy::gemm<false>(rows_view(da.p, c.K), dw.p, nullptr, rows_out(dy.p, 2 * c.width), c.M, 2 * c.width, c.K, 0);
    vit_legacy::swiglu(dy.p, 2 * c.width, c.width, dwant.p, c.width, c.M, 0);
    gemm_swiglu(rows_view(da.p, c.K), dw.p, rows_out(dout.p, c.width), c.M, c.width, c.K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(dwant.p, (size_t)c.M * c.width);
    const size_t nd = differ(from_dev(dout.p, (size_t)c.M * c.width), want);
    expect(nd == 0, std::string("gemm_swiglu ") + c.name + ": equals gemm then swiglu (" + std::to_string(nd) + " of " + std::to_string(want.size()) + " words differ)");
  }
}

void test_gemm_rope() {
  struct C {
    const char* name;
    int M, N, K, rope_cols;
    bool bias;
  };
  const C cases[] = {{"wqkv M 5476 N 768 K 1024, q and k rotated (4 + 4 heads)", 5476, 768, 1024, 512, true}, {"M 1521", 1521, 768, 1024, 512, true},
                     {"M 1", 1, 768, 1024, 512, true},  {"M 63 N 256 K 64, 1 + 1 heads", 63, 256, 64, 128, true},
                     {"M 129 N 384 K 192, 2 + 2 heads, no bias", 129, 384, 192, 256, false}, {"M 300 N 128 K 512, all rotated", 300, 128, 512, 128, true}};
  for (const C& c : cases) {
    Rng g(1300 + c.M + 7 * c.N + 13 * c.K);
    const std::vector<u16> a = spread(g, (size_t)c.M * c.K, 5, 1.0f), w = spread(g, (size_t)c.N * c.K, 5, 0.05f), b = spread(g, c.N, 3, 0.05f);
    std::vector<float> cs((size_t)c.M * 32), sn((size_t)c.M * 32);
    for (auto& f : cs) f = uniform(g);
    for (auto& f : sn) f = uniform(g);
    float *dc, *ds;
    CUDA_CHECK(cudaMalloc(&dc, cs.size() * 4));
    CUDA_CHECK(cudaMalloc(&ds, sn.size() * 4));
    CUDA_CHECK(cudaMemcpy(dc, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice));
    Dev da(a), dw(w), db(b), dwant((size_t)c.M * c.N), dout((size_t)c.M * c.N);
    const bf16* bias = c.bias ? db.p : nullptr;
    vit_legacy::gemm<false>(rows_view(da.p, c.K), dw.p, bias, rows_out(dwant.p, c.N), c.M, c.N, c.K, 0);
    vit_legacy::rope_apply(dwant.p, dwant.p + c.rope_cols / 2, c.N, c.M, c.rope_cols / 128, dc, ds, 0);
    gemm_rope(rows_view(da.p, c.K), dw.p, bias, rows_out(dout.p, c.N), c.M, c.N, c.K, c.rope_cols, dc, ds, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(dwant.p, (size_t)c.M * c.N);
    const size_t nd = differ(from_dev(dout.p, (size_t)c.M * c.N), want);
    expect(nd == 0, std::string("gemm_rope ") + c.name + ": equals gemm then rope_apply (" + std::to_string(nd) + " of " + std::to_string(want.size()) + " words differ)");
    cudaFree(dc), cudaFree(ds);
  }
}

void test_attention_rows() {
  const int ld = 768, ldo = 256, qo = 0, ko = 256, vo = 512;
  struct C {
    const char* name;
    int n;
    std::vector<int> cuts;
    bool reverse = false;
  };
  const C cases[] = {{"n 300 cut at 100 (not a tile boundary), launched last chunk first", 300, {0, 100, 300}, true},
                     {"n 5476 in 2 chunks (2688 | 2788)", 5476, {0, 2688, 5476}},       {"n 5476 in 3 chunks", 5476, {0, 1792, 3712, 5476}},
                     {"n 1521 in 2 chunks (768 | 753)", 1521, {0, 768, 1521}},         {"n 5476, a chunk of 128 rows and the rest", 5476, {0, 128, 5476}},
                     {"n 300 in 2 chunks (128 | 172)", 300, {0, 128, 300}},            {"n 9216 in 2 chunks", 9216, {0, 4608, 9216}}};
  for (const C& c : cases) {
    Rng g(7000 + c.n);
    const int n = c.n, hw = 256;
    std::vector<u16> x((size_t)n * ld);
    const std::vector<u16> q = spread(g, (size_t)n * hw, 2, 0.25f), k = spread(g, (size_t)n * hw, 2, 0.25f), v = spread(g, (size_t)n * hw, 4, 1.0f);
    for (int r = 0; r < n; r++)
      for (int j = 0; j < hw; j++) {
        x[(size_t)r * ld + qo + j] = q[(size_t)r * hw + j];
        x[(size_t)r * ld + ko + j] = k[(size_t)r * hw + j];
        x[(size_t)r * ld + vo + j] = v[(size_t)r * hw + j];
      }
    Dev dx(x), dwant((size_t)n * ldo), dgot((size_t)n * ldo), dctl((size_t)n * ldo);
    vit_legacy::attention<false, false>(dx.p + qo, ld, dx.p + ko, ld, dx.p + vo, ld, dwant.p, ldo, n, 4, 0);
    for (size_t j = 0; j + 1 < c.cuts.size(); j++) {
      const size_t i = c.reverse ? c.cuts.size() - 2 - j : j;
      const int r0 = c.cuts[i], r1 = c.cuts[i + 1];
      attention_rows(dx.p + qo + (size_t)r0 * ld, ld, dx.p + ko, ld, dx.p + vo, ld, dgot.p + (size_t)r0 * ldo, ldo, r1 - r0, n, 4, 0);
      attention_rows(dx.p + qo + (size_t)r0 * ld, ld, dx.p + ko, ld, dx.p + vo, ld, dctl.p + (size_t)r0 * ldo, ldo, r1 - r0, r1, 4, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<u16> want = from_dev(dwant.p, (size_t)n * ldo);
    const size_t nd = differ(from_dev(dgot.p, (size_t)n * ldo), want), nc = differ(from_dev(dctl.p, (size_t)n * ldo), want);
    expect(nd == 0, std::string("attention_rows ") + c.name + ": the chunks' bytes equal the whole launch's (" + std::to_string(nd) + " words differ)");
    expect(nc != 0, std::string("control attention_rows ") + c.name + ": keys only up to each chunk's end give other bytes (" + std::to_string(nc) + " words differ)");
  }
}

__global__ void k_exp2_check(unsigned long long* bad, unsigned first, unsigned count) {
  for (unsigned i = blockIdx.x * (unsigned)blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const float x = __uint_as_float(first + i);
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    if (__float_as_uint(r) != __float_as_uint(exp2f(x))) atomicAdd(bad, 1ull);
  }
}

void test_attention_denormal() {
  const int n = 128, ld = 768, ldo = 256;
  std::vector<u16> x((size_t)n * ld, 0);
  const u16 one = to_bf16(1.0f);
  for (int r = 0; r < n; r++)
    for (int h = 0; h < 4; h++) {
      x[(size_t)r * ld + h * 64] = one;
      const bool first = r < 64;
      x[(size_t)r * ld + 256 + h * 64] = first ? to_bf16(1.0f) : r == 64 ? to_bf16(704.0f) : to_bf16(2.0f);
      for (int j = 0; j < 64; j++) x[(size_t)r * ld + 512 + h * 64 + j] = r == 64 ? 0 : one;
    }
  Dev dx(x), o1((size_t)n * ldo), o2((size_t)n * ldo), o3((size_t)n * ldo);
  vit_legacy::attention<false, false>(dx.p, ld, dx.p + 256, ld, dx.p + 512, ld, o1.p, ldo, n, 4, 0);
  attention(dx.p, ld, dx.p + 256, ld, dx.p + 512, ld, o2.p, ldo, n, 4, 0);
  vit_legacy::attention<false, true>(dx.p, ld, dx.p + 256, ld, dx.p + 512, ld, o3.p, ldo, n, 4, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<u16> want = from_dev(o1.p, (size_t)n * ldo);
  const size_t nd = differ(from_dev(o2.p, (size_t)n * ldo), want), nc = differ(from_dev(o3.p, (size_t)n * ldo), want);
  expect(nd == 0, "attention, a denormal rescale (the second tile 126.78 binades above): the library's bytes equal the legacy kernel's (" + std::to_string(nd) + " words differ)");
  expect(nc != 0, "control attention, the same with the bare exp2 for every argument: other bytes (" + std::to_string(nc) + " words differ: the data reaches the denormal range)");
}

void test_exp2() {
  unsigned long long* bad;
  CUDA_CHECK(cudaMalloc(&bad, 8));
  CUDA_CHECK(cudaMemset(bad, 0, 8));
  const float m126 = -126.0f;
  unsigned last;
  std::memcpy(&last, &m126, 4);
  const unsigned first = 0x80000000u;
  k_exp2_check<<<4096, 256>>>(bad, first, last - first + 1);
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpy(&h, bad, 8, cudaMemcpyDeviceToHost));
  expect(h == 0, "exp2f equals ex2.approx.ftz for all " + std::to_string((unsigned long long)(last - first + 1)) + " floats in [-126, -0] (" + std::to_string(h) + " differ)");
  CUDA_CHECK(cudaMemset(bad, 0, 8));
  k_exp2_check<<<1, 1>>>(bad, 0x00000000u, 1);
  CUDA_CHECK(cudaMemcpy(&h, bad, 8, cudaMemcpyDeviceToHost));
  expect(h == 0, "exp2f equals ex2.approx.ftz at +0 (the row maximum's argument: " + std::to_string(h) + " differ)");
  CUDA_CHECK(cudaMemset(bad, 0, 8));
  k_exp2_check<<<4096, 256>>>(bad, last + 1, 1u << 20);
  CUDA_CHECK(cudaMemcpy(&h, bad, 8, cudaMemcpyDeviceToHost));
  expect(h != 0, "control: below -126 the bare instruction and exp2f differ (" + std::to_string(h) + " of 1,048,576 floats just under -126)");
  cudaFree(bad);
}

}  // namespace

int main(int argc, char** argv) {
  bool g = false, a = false, e = false, f = false;
  for (int i = 1; i < argc; i++) {
    const std::string s = argv[i];
    if (s == "--gemm") g = true;
    else if (s == "--attention") a = true;
    else if (s == "--elementwise") e = true;
    else if (s == "--fused") f = true;
    else die("usage: vit_bits_test [--gemm] [--attention] [--elementwise] [--fused]");
  }
  if (!g && !a && !e && !f) g = a = e = f = true;
  CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
  std::printf("vit_bits_test on %s (sm_%d%d)\n", p.name, p.major, p.minor);
  if (g) test_gemm();
  if (a) test_attention(), test_attention_denormal(), test_exp2(), test_attention_rows();
  if (e) test_elementwise();
  if (f) test_gemm_add(), test_gemm_swiglu(), test_gemm_rope();
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
