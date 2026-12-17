// The draft pass's cheaper formats (docs/engine.md, "The draft pass's approximations": bundle B) against the
// study's simulations of them, which they must reproduce bit for bit:
//   gemv:   dsk::gemv_fp4w_f32 on head_fp4()'s copy of a random FP8 matrix of the head's shape (some rows with
//           tiny values, so that groups' scales move) against dsk::gemv_fp8w_f32 (ch8) on sim_fp4's rounding of
//           it, at 1, 5 and 8 rows, for every mt and wn the kernel takes (wk 8, as the pass);
//   gemm:   dsk::gemm_fp4w_f32_p (DSGB10_DRAFT_HEAD4_BATCH: a pass's rows in one read of the head) on the same weights at 1 up to
//           224 rows, around every tile edge (16, 64, 128 and 192 rows) and at the largest pass (kWideRows): each row against
//           gemv_fp4w_f32 with one warp over K (bit for bit), against the pass's wk 8 (inside the sum-order bound, the bits that
//           differ counted) and against the same row computed alone (bit for bit);
//   mxf4:   the drafter's dense weights as MXFP4 (DSGB10_DRAFT_FP4): dsk::quant_fp8_to_mxf4_l3 against a host oracle of the scale choice
//           and the rounding (every group of 32), dsk::gemv_mxf4 at 1, 8, 9, 10, 15 and 16 rows and dsk::gemv_mxf4_woa at 10 and 15
//           against host references on the decoded weights, within the bf16 / e4m3 roundings and the sum-order bound;
//   module: the pass on --draft-head4 and --draft-markov8's weights (head_fp4(), markov_fp8()) against the pass
//           on DSPARK_SIM=fp4head,fp8markov's (sim_fp4 on the FP8 copy, sim_fp8_l2 on the Markov head): one rank,
//           stand-in collectives, the golden run's positions; logits, Markov bias, biased logits, drafts and
//           confidences, every bit.
//
//   lite_tests [--rank0 FILE] [--golden DIR] [--steps N] [--module 0]
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "common/check.h"
#include "dspark/dspark.h"
#include "weights/loader.h"

using namespace dspark;

namespace {

int failures = 0;

// the data of a little-endian float32 / int32 .npy (mapped)
const char* npy_data(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) die("cannot open %s", path.c_str());
  struct stat st;
  fstat(fd, &st);
  void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (m == MAP_FAILED) die("cannot map %s", path.c_str());
  const char* p = static_cast<const char*>(m);
  uint16_t hl;
  std::memcpy(&hl, p + 8, 2);
  if (p[6] != 1) die("%s: npy version %d", path.c_str(), p[6]);
  return p + 10 + hl;
}

uint16_t bf16_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

template <class T>
T* dev(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

// a and b bit for bit; prints the first difference
template <class T>
void same(const char* what, const std::vector<T>& a, const std::vector<T>& b) {
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(T)) && bad++ == 0) first = i;
  if (bad) {
    ++failures;
    double va, vb;
    if constexpr (std::is_floating_point_v<T>) va = a[first], vb = b[first];
    else va = (double)a[first], vb = (double)b[first];
    std::printf("FAIL %s: %zu of %zu differ; first at %zu: %.9g against %.9g\n", what, bad, a.size(), first, va, vb);
  }
}

void test_gemv() {
  constexpr int N = kVocabRank, K = kDim;
  std::mt19937 rng(20261012);
  std::vector<uint8_t> w((size_t)N * K), sc((size_t)N / 32 * (K / 32));
  // rows in L1 tiles: most random e4m3 (no NaN), every 50th of subnormals only, every 50th from 25 of the
  // subnormals 0..3 (x 2^-9) with a 3 leading each group of 32: sim_fp4 puts such a group under 2^-10, where its
  // 3 becomes 6 x 2^-10; halved into e4m3 (1.5 x 2^-9) that rounds up to 2^-8, so the simulated value is 2^-7,
  // 8 x 2^-10, past e2m1's 6: head_fp4 moves the group's scale up (the head itself has no such group)
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      uint32_t b = rng() & 0xFF;
      if (n % 50 == 0) b = (b & 0x80) | (b & 0x07);
      else if (n % 50 == 25) b = (b & 0x80) | (k % 32 == 0 ? 3 : b % 4);
      else if ((b & 0x7F) == 0x7F) b ^= 1;
      w[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = (uint8_t)b;
    }
  for (uint8_t& s : sc) s = (uint8_t)(104 + rng() % 18);  // group scales up to 2, gemv_fp4w_f32's range
  std::vector<uint16_t> x(8 * (size_t)K);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (uint16_t& v : x) v = bf16_of(u(rng) * std::exp2(std::floor(u(rng) * 6)));

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  uint8_t *w8 = dev<uint8_t>(w.size()), *s8 = dev<uint8_t>(sc.size()), *ws = dev<uint8_t>(w.size()),
          *ss = dev<uint8_t>(sc.size());
  uint8_t *w4 = dev<uint8_t>(w.size() / 2), *s4 = dev<uint8_t>(w.size() / 32);
  uint16_t* xd = dev<uint16_t>(x.size());
  float *ya = dev<float>(8 * (size_t)N), *yb = dev<float>(8 * (size_t)N);
  CUDA_CHECK(cudaMemcpy(w8, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ws, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s8, sc.data(), sc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ss, sc.data(), sc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(xd, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  sim_fp4(ws, ss, N, K, true, st);  // the study's simulation
  const long moved = head_fp4(w8, s8, w4, s4, st);
  std::printf("gemv: head_fp4 of a random FP8 head: %ld of %d groups under a scale above sim_fp4's\n", moved, N * K / 32);
  const long tiny = (long)((N - 1 - 25) / 50 + 1) * (K / 32);  // every group of the rows n % 50 == 25
  if (moved != tiny) {
    ++failures;
    std::printf("FAIL gemv: %ld groups under a moved scale, not the tiny rows' %ld\n", moved, tiny);
  }
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(xd);
  for (int M : {1, 5, 8}) {
    CUDA_CHECK(cudaMemset(ya, 0xFF, 8 * (size_t)N * 4));
    dsk::gemv_fp8w_f32(xb, M, ws, ss, N, K, ya, dsk::GemvCfg{2, 1, 8}, st);
    const std::vector<float> ha = host(ya, (size_t)M * N);
    size_t nz = 0;
    for (float v : ha) nz += v != 0.f;
    const std::pair<int, int> cfgs[] = {{1, 1}, {2, 1}, {4, 1}, {1, 2}, {2, 2}};
    for (const auto& c : cfgs) {
      CUDA_CHECK(cudaMemset(yb, 0xFF, 8 * (size_t)N * 4));
      dsk::gemv_fp4w_f32(xb, M, w4, s4, N, K, yb, dsk::GemvCfg{c.first, c.second, 8}, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const std::string what = "gemv M=" + std::to_string(M) + " mt=" + std::to_string(c.first) + " wn=" +
                               std::to_string(c.second);
      same(what.c_str(), ha, host(yb, (size_t)M * N));
    }
    std::printf("gemv M=%d: %zu of %zu outputs nonzero, 5 configurations compared\n", M, nz, ha.size());
  }

  // ---- gemm_fp4w_f32_p: the same weights, any number of rows in one read
  {
    constexpr int kMaxM = 224;  // into a second 192-row tile, covering sizes around 128, 192 and the pass's largest (kWideRows)
    std::vector<uint16_t> xg((size_t)kMaxM * K);
    for (uint16_t& v : xg) v = bf16_of(u(rng) * std::exp2(std::floor(u(rng) * 6)));
    uint16_t* xgd = dev<uint16_t>(xg.size());
    CUDA_CHECK(cudaMemcpy(xgd, xg.data(), xg.size() * 2, cudaMemcpyHostToDevice));
    const auto* xgb = reinterpret_cast<const __nv_bfloat16*>(xgd);
    float *yg = dev<float>((size_t)kMaxM * N), *yr = dev<float>((size_t)kMaxM * N), *y1 = dev<float>(N);

    // the sum-order bound of an output: both kernels add the same exact products in fp32, so they differ by at most
    // 2^-12 sum |w x| <= 2^-12 ||w_n|| ||x_m|| (320 MMA steps of K, each within 2^-23 of what it adds); ||w_n|| from the simulated
    // matrix, whose values are the MXFP4 head's (the gemv check above)
    const std::vector<uint8_t> wsim = host(ws, w.size()), ssim = host(ss, sc.size());
    double sq[256];
    for (int b = 0; b < 256; ++b) {
      const int e = (b >> 3) & 15, m = b & 7;
      const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
      sq[b] = (b & 0x7F) == 0x7F ? 0.0 : v * v;
    }
    std::vector<double> wnorm(N), xnorm(kMaxM);
    for (int n = 0; n < N; ++n) {
      double a = 0;
      for (int kb = 0; kb < K / 32; ++kb) {  // a group of 32 values: one scale
        const double sc2 = std::ldexp(1.0, 2 * ((int)ssim[(size_t)(n / 32) * (K / 32) + kb] - 127));
        double g = 0;
        for (int k = kb * 32; k < kb * 32 + 32; ++k) g += sq[wsim[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]];
        a += g * sc2;
      }
      wnorm[n] = std::sqrt(a);
    }
    for (int m = 0; m < kMaxM; ++m) {
      double a = 0;
      for (int k = 0; k < K; ++k) {
        uint32_t bits = (uint32_t)xg[(size_t)m * K + k] << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        a += (double)f * f;
      }
      xnorm[m] = std::sqrt(a);
    }
    // a and b equal (+0 and -0 are one value: the GEMV's final sum adds 0 first)
    const auto equal_bits = [](float a, float b) { return a == b || std::memcmp(&a, &b, 4) == 0; };

    const int row_edges[] = {0, 15, 16, 63, 64, 127, 128, 159, 191, 192, 223};
    for (int M : {1, 2, 8, 15, 16, 17, 33, 64, 65, 127, 128, 129, kWideRows, 191, 192, 193, kMaxM}) {
      CUDA_CHECK(cudaMemset(yg, 0xFF, (size_t)M * N * 4));
      dsk::gemm_fp4w_f32_p(xgb, M, w4, s4, N, K, yg, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const std::vector<float> hg = host(yg, (size_t)M * N);
      const std::string tag = "gemm M=" + std::to_string(M);
      size_t nz = 0;
      for (float v : hg) nz += v != 0.f;

      // each row against gemv_fp4w_f32 with one warp over K (the GEMV's calls of at most 8 rows), bit for bit
      CUDA_CHECK(cudaMemset(yr, 0xFF, (size_t)M * N * 4));
      for (int r0 = 0; r0 < M; r0 += 8)
        dsk::gemv_fp4w_f32(xgb + (size_t)r0 * K, std::min(8, M - r0), w4, s4, N, K, yr + (size_t)r0 * N, dsk::GemvCfg{2, 1, 1}, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const std::vector<float> h1 = host(yr, (size_t)M * N);
      size_t bad1 = 0, first1 = 0;
      for (size_t i = 0; i < hg.size(); ++i)
        if (!equal_bits(hg[i], h1[i]) && bad1++ == 0) first1 = i;
      if (bad1) {
        ++failures;
        std::printf("FAIL %s against the GEMV with wk 1: %zu of %zu differ; first at row %zu, vocabulary row %zu: %.9g against %.9g\n",
                    tag.c_str(), bad1, hg.size(), first1 / N, first1 % N, hg[first1], h1[first1]);
      }

      // against the pass's own GEMV (wk 8): the sums are added in another order, so within the bound
      CUDA_CHECK(cudaMemset(yr, 0xFF, (size_t)M * N * 4));
      for (int r0 = 0; r0 < M; r0 += 8)
        dsk::gemv_fp4w_f32(xgb + (size_t)r0 * K, std::min(8, M - r0), w4, s4, N, K, yr + (size_t)r0 * N, dsk::GemvCfg{2, 1, 8}, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const std::vector<float> h8 = host(yr, (size_t)M * N);
      size_t differ = 0, beyond = 0;
      double worst = 0;
      for (size_t i = 0; i < hg.size(); ++i) {
        const size_t m = i / N, n = i % N;
        const double d = std::fabs((double)hg[i] - (double)h8[i]), bound = std::ldexp(wnorm[n] * xnorm[m], -12);
        differ += !equal_bits(hg[i], h8[i]);
        worst = std::max(worst, bound > 0 ? d / bound : (d > 0 ? 1e30 : 0.0));
        if (!(d <= bound)) ++beyond;
      }
      if (beyond) {
        ++failures;
        std::printf("FAIL %s against the GEMV with wk 8: %zu of %zu outputs past the sum-order bound (worst %.3g of it)\n", tag.c_str(),
                    beyond, hg.size(), worst);
      }

      // a row is its own: the same row computed alone gives the same bits, at every place in the tiles
      size_t alone = 0;
      for (int r : row_edges) {
        if (r >= M) continue;
        CUDA_CHECK(cudaMemset(y1, 0xFF, (size_t)N * 4));
        dsk::gemm_fp4w_f32_p(xgb + (size_t)r * K, 1, w4, s4, N, K, y1, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const std::vector<float> ha = host(y1, N);
        for (int n = 0; n < N; ++n)
          if (!equal_bits(ha[n], hg[(size_t)r * N + n])) {
            if (!alone++) {
              ++failures;
              std::printf("FAIL %s: row %d alone differs from it in the call: vocabulary row %d: %.9g against %.9g\n", tag.c_str(), r, n, ha[n],
                          hg[(size_t)r * N + n]);
            }
          }
      }
      std::printf("%s: %zu of %zu outputs nonzero; %zu differ from the GEMV's wk 8 in the last bits (worst %.3g of the bound)\n", tag.c_str(),
                  nz, hg.size(), differ, worst);
    }
    for (void* p : {(void*)xgd, (void*)yg, (void*)yr, (void*)y1}) CUDA_CHECK(cudaFree(p));
  }

  for (void* p : {(void*)w8, (void*)s8, (void*)ws, (void*)ss, (void*)w4, (void*)s4, (void*)xd, (void*)ya, (void*)yb})
    CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaStreamDestroy(st));
}

// ---- the drafter's dense weights as MXFP4 -------------------------------------------------------------------------
// e4m3 -> double, the finite values (0x7F and 0xFF are NaN)
double e4m3_value(uint32_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
  return b & 0x80 ? -v : v;
}
const double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
// x rounded to e2m1 (nearest, ties to the even code, saturating at 6): the code with the sign in bit 3
uint32_t e2m1_code(double x) {
  const double a = std::fabs(x);
  int best = 0;
  for (int c = 1; c < 8; ++c) {
    const double d = std::fabs(a - kE2m1[c]), db = std::fabs(a - kE2m1[best]);
    if (d < db || (d == db && (c & 1) == 0)) best = c;
  }
  return (uint32_t)best | (x < 0 ? 8u : 0u);
}
double e2m1_value(uint32_t nib) { return (nib & 8 ? -1.0 : 1.0) * kE2m1[nib & 7]; }

// L3 MXFP4 [N/16][K/64][32 lanes][16 B] + S4 [N/16][K/64][8][4] -> the values and the scale bytes it holds, [N][K] and [N][K/32]
void decode_l3(const std::vector<uint8_t>& w4, const std::vector<uint8_t>& s4, int N, int K, std::vector<double>* v, std::vector<uint8_t>* e) {
  const int P = K / 64, KB = K / 32;
  v->assign((size_t)N * K, 0.0), e->assign((size_t)N * KB, 0);
  for (int n = 0; n < N; ++n)
    for (int blk = 0; blk < KB; ++blk) {
      const int n16 = n >> 4, r16 = n & 15, g = r16 & 7, h = r16 >> 3, p = blk >> 1, b = blk & 1, j = 2 * h + b;
      const size_t tile = (size_t)n16 * P + p;
      const uint8_t sc = s4[(tile * 8 + g) * 4 + j];
      (*e)[(size_t)n * KB + blk] = sc;
      for (int k = 0; k < 32; ++k) {
        const int t = k / 8, i = k % 8;
        const uint8_t byte = w4[(tile * 32 + g * 4 + t) * 16 + 4 * j + i / 2];
        const uint32_t nib = i & 1 ? byte >> 4 : byte & 15;
        (*v)[(size_t)n * K + blk * 32 + k] = e2m1_value(nib) * std::ldexp(1.0, (int)sc - 127);
      }
    }
}

// a random e4m3 matrix in the L1 tile layout [N/8][K/64][8 rows][64 B] with ue8m0 32x32 block scales (no NaN; a few groups of tiny and of
// huge values, so that the scale choice has both of its cases)
void random_l1(std::mt19937& rng, int N, int K, std::vector<uint8_t>* w, std::vector<uint8_t>* sc) {
  w->assign((size_t)N * K, 0), sc->assign((size_t)(N / 32) * (K / 32), 0);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      uint32_t b = rng() & 0xFF;
      if ((b & 0x7F) == 0x7F) b ^= 1;
      if (n % 37 == 5) b = (b & 0x80) | (b & 0x0F);          // small values only
      if (n % 41 == 7 && k % 64 < 32) b = (b & 0x80) | 0x70 | (b & 7);  // large ones
      (*w)[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = (uint8_t)b;
    }
  for (uint8_t& s : *sc) s = (uint8_t)(112 + rng() % 12);
}
double l1_value(const std::vector<uint8_t>& w, const std::vector<uint8_t>& sc, int N, int K, int n, int k) {
  (void)N;
  return e4m3_value(w[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]) *
         std::ldexp(1.0, (int)sc[(size_t)(n / 32) * (K / 32) + k / 32] - 127);
}

// The quantizer against the oracle: each group of 32 takes the better of the two scales nearest above its largest value (e0 = the scale
// that puts the largest value under 6, e0 - 1), rounding to nearest even; errors equal to float's precision may go either way.
void check_quantizer(const char* what, const std::vector<double>& orig, const std::vector<double>& got, const std::vector<uint8_t>& got_e, int N, int K) {
  const int KB = K / 32;
  size_t bad_scale = 0, bad_val = 0;
  double worst = 0;
  for (int n = 0; n < N; ++n)
    for (int blk = 0; blk < KB; ++blk) {
      double amax = 0;
      for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(orig[(size_t)n * K + blk * 32 + k]));
      if (amax == 0) continue;
      const float sr = std::max((float)amax, 1e-30f) * (1.0f / 6.0f);
      uint32_t bits;
      std::memcpy(&bits, &sr, 4);
      uint32_t e0 = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
      e0 = std::min(std::max(e0, 1u), 254u);
      const uint32_t e1 = e0 > 1 ? e0 - 1 : 1;
      double err[2] = {0, 0};
      const uint32_t es[2] = {e0, e1};
      std::vector<double> dq[2];
      for (int c = 0; c < 2; ++c)
        for (int k = 0; k < 32; ++k) {
          const double x = orig[(size_t)n * K + blk * 32 + k], sc = std::ldexp(1.0, (int)es[c] - 127);
          const double d = e2m1_value(e2m1_code(x / sc)) * sc;
          dq[c].push_back(d);
          err[c] += (d - x) * (d - x);
        }
      const uint32_t chose = got_e[(size_t)n * KB + blk];
      const int ci = chose == e0 ? 0 : chose == e1 ? 1 : -1;
      const int best = err[1] < err[0] ? 1 : 0;
      if (ci < 0 || (ci != best && std::fabs(err[0] - err[1]) > 1e-5 * (err[0] + err[1]))) {
        ++bad_scale;
        continue;
      }
      for (int k = 0; k < 32; ++k)
        if (got[(size_t)n * K + blk * 32 + k] != dq[ci][k]) ++bad_val;
      // the error against the original: at most the e0 step's half (3 on the grid's widest step)
      worst = std::max(worst, std::sqrt(err[ci] / 32) / std::max(amax, 1e-300));
    }
  if (bad_scale || bad_val) {
    ++failures;
    std::printf("FAIL mxf4 %s quantizer: %zu groups of %d under another scale than the oracle's, %zu values other than its rounding\n", what, bad_scale,
                N * KB, bad_val);
  } else {
    std::printf("mxf4 %s quantizer: all %d groups as the oracle's (worst rms error %.3g of the group's largest value)\n", what, N * KB, worst);
  }
}

void test_mxf4() {
  std::mt19937 rng(20261215);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  struct Shape {
    const char* name;
    int N, K;
  };
  // the drafter's three matrices: wq_b [8192][1024], wo_b [5120][2048], wo_a [2048][4096] (two groups of 1024 outputs over 4096 inputs each)
  const Shape shapes[] = {{"wq_b", 8192, kQLora}, {"wo_b", kDim, 2048}, {"wo_a", 2048, 4096}};
  for (const Shape& sh : shapes) {
    const int N = sh.N, K = sh.K, KB = K / 32;
    std::vector<uint8_t> w8, s8;
    random_l1(rng, N, K, &w8, &s8);
    uint8_t *dw8 = dev<uint8_t>(w8.size()), *ds8 = dev<uint8_t>(s8.size()), *dw4 = dev<uint8_t>(w8.size() / 2), *ds4 = dev<uint8_t>(w8.size() / 32);
    CUDA_CHECK(cudaMemcpy(dw8, w8.data(), w8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds8, s8.data(), s8.size(), cudaMemcpyHostToDevice));
    dsk::quant_fp8_to_mxf4_l3(dw8, ds8, dw4, ds4, N, K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<double> orig((size_t)N * K), q;
    std::vector<uint8_t> qe;
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) orig[(size_t)n * K + k] = l1_value(w8, s8, N, K, n, k);
    decode_l3(host(dw4, w8.size() / 2), host(ds4, w8.size() / 32), N, K, &q, &qe);
    check_quantizer(sh.name, orig, q, qe, N, K);

    // the row norms of the decoded weights, for the sum-order bound
    std::vector<double> wn(N);
    for (int n = 0; n < N; ++n) {
      double a = 0;
      for (int k = 0; k < K; ++k) a += q[(size_t)n * K + k] * q[(size_t)n * K + k];
      wn[n] = std::sqrt(a);
    }
    const bool woa = std::strcmp(sh.name, "wo_a") == 0;
    const int ng = woa ? 2 : 1, ldk = ng * K;  // x [M][ng K]
    for (int M : woa ? std::vector<int>{10, 15} : std::vector<int>{1, 8, 9, 10, 15, 16}) {
      std::vector<uint8_t> xq((size_t)M * ldk), xs((size_t)M * ng * KB);
      for (uint8_t& b : xq) {
        b = (uint8_t)(rng() & 0xFF);
        if ((b & 0x7F) == 0x7F) b ^= 1;
      }
      for (uint8_t& b : xs) b = (uint8_t)(118 + rng() % 8);
      uint8_t *dxq = dev<uint8_t>(xq.size()), *dxs = dev<uint8_t>(xs.size());
      CUDA_CHECK(cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dxs, xs.data(), xs.size(), cudaMemcpyHostToDevice));
      std::vector<double> xv((size_t)M * ldk), xn(M, 0.0);
      for (int m = 0; m < M; ++m)
        for (int k = 0; k < ldk; ++k) xv[(size_t)m * ldk + k] = e4m3_value(xq[(size_t)m * ldk + k]) * std::ldexp(1.0, (int)xs[(size_t)m * ng * KB + k / 32] - 127);
      // y[m][n] in double from the decoded weights (the group of n for wo_a); the norm of the input the output reads
      std::vector<double> ref((size_t)M * N), xnorm((size_t)M * ng);
      for (int m = 0; m < M; ++m)
        for (int g = 0; g < ng; ++g) {
          double a = 0;
          for (int k = 0; k < K; ++k) a += xv[(size_t)m * ldk + g * K + k] * xv[(size_t)m * ldk + g * K + k];
          xnorm[(size_t)m * ng + g] = std::sqrt(a);
        }
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          const int g = woa ? n / 1024 : 0;
          double a = 0;
          for (int k = 0; k < K; ++k) a += xv[(size_t)m * ldk + g * K + k] * q[(size_t)n * K + k];
          ref[(size_t)m * N + n] = a;
        }
      const std::string tag = std::string("mxf4 ") + sh.name + " M=" + std::to_string(M);
      size_t beyond = 0;
      double worst = 0;
      if (!woa) {
        uint16_t* dy = dev<uint16_t>((size_t)M * N);
        dsk::gemv_mxf4(dxq, dxs, M, dw4, ds4, N, K, reinterpret_cast<__nv_bfloat16*>(dy), dsk::GemvCfg{1, 1, 8}, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const std::vector<uint16_t> hy = host(dy, (size_t)M * N);
        for (size_t i = 0; i < hy.size(); ++i) {
          uint32_t bits = (uint32_t)hy[i] << 16;
          float f;
          std::memcpy(&f, &bits, 4);
          const size_t m = i / N, n = i % N;
          const double tol = std::ldexp(std::fabs(ref[i]), -8) + std::ldexp(wn[n] * xnorm[m], -11), d = std::fabs((double)f - ref[i]);
          worst = std::max(worst, tol > 0 ? d / tol : (d > 0 ? 1e30 : 0.0));
          beyond += !(d <= tol);
        }
        CUDA_CHECK(cudaFree(dy));
      } else {
        uint8_t *doq = dev<uint8_t>((size_t)M * N), *dos = dev<uint8_t>((size_t)M * (N / 32));
        dsk::gemv_mxf4_woa(dxq, dxs, M, dw4, ds4, N, K, 1024, doq, dos, dsk::GemvCfg{1, 2, 8}, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const std::vector<uint8_t> hq = host(doq, (size_t)M * N), hs = host(dos, (size_t)M * (N / 32));
        for (size_t i = 0; i < hq.size(); ++i) {
          const size_t m = i / N, n = i % N;
          const double sc = std::ldexp(1.0, (int)hs[m * (N / 32) + n / 32] - 127), got = e4m3_value(hq[i]) * sc;
          // e4m3's half step is 2^-4 of a value (2^-10 of the scale below its smallest normal), plus the bf16 rounding and the sum order
          const double tol = 0.07 * std::fabs(ref[i]) + sc * std::ldexp(1.0, -8) + std::ldexp(std::fabs(ref[i]), -8) + std::ldexp(wn[n] * xnorm[m * ng + n / 1024], -11),
                       d = std::fabs(got - ref[i]);
          worst = std::max(worst, tol > 0 ? d / tol : (d > 0 ? 1e30 : 0.0));
          beyond += !(d <= tol);
        }
        CUDA_CHECK(cudaFree(doq));
        CUDA_CHECK(cudaFree(dos));
      }
      if (beyond) {
        ++failures;
        std::printf("FAIL %s: %zu of %zu outputs beyond the bound (worst %.3g of it)\n", tag.c_str(), beyond, (size_t)M * N, worst);
      } else {
        std::printf("%s: all %zu outputs within the bound (worst %.3g of it)\n", tag.c_str(), (size_t)M * N, worst);
      }
      CUDA_CHECK(cudaFree(dxq));
      CUDA_CHECK(cudaFree(dxs));
    }
    for (void* p : {(void*)dw8, (void*)ds8, (void*)dw4, (void*)ds4}) CUDA_CHECK(cudaFree(p));
  }
  CUDA_CHECK(cudaStreamDestroy(st));
}

// One pass's outputs per step: the head's logits, the Markov bias, the biased logits, the chain's tokens and the
// confidences.
struct Out {
  std::vector<float> logits, bias, dl, conf;
  std::vector<int> ids;
};

std::vector<Out> run_module(const Weights& w, const std::string& golden, int steps, cudaStream_t s) {
  float2* table;
  CUDA_CHECK(cudaMalloc(&table, 256 * 32 * sizeof(float2)));
  attn::rope_table_build(table, 256, false, s);
  std::vector<Out> outs;
  {
    Draft d(w, 0, standin_comm(), table);
    const float* L[3];
    for (int l = 0; l < 3; ++l) L[l] = reinterpret_cast<const float*>(npy_data(golden + "/L" + std::to_string(36 + l) + ".out.npy"));
    const int32_t* tokens = reinterpret_cast<const int32_t*>(npy_data(golden + "/tokens.npy"));
    uint16_t *x = dev<uint16_t>((size_t)kMaxAcc * kHc * kDim), *mh = dev<uint16_t>((size_t)kMaxAcc * kMainK);
    int *count = dev<int>(1), *pos0 = dev<int>(1), *token = dev<int>(1);
    auto hidden = [&](int p, int n) {
      std::vector<uint16_t> h((size_t)n * kHc * kDim);
      for (int l = 0; l < 3; ++l) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_of(L[l][(size_t)p * kHc * kDim + i]);
        CUDA_CHECK(cudaMemcpy(x, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        main_hidden(x, n, l, mh, false, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
      }
      CUDA_CHECK(cudaMemcpy(count, &n, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(pos0, &p, 4, cudaMemcpyHostToDevice));
    };
    float *lg = dev<float>((size_t)kDraftModel * kVocabRank), *bias = dev<float>((size_t)kDraftModel * kVocabRank);
    d.taps.logits = lg, d.taps.bias = bias;
    const int anchor0 = 100;
    for (int p = 0; p <= anchor0; p += kMaxAcc) {
      hidden(p, std::min(kMaxAcc, anchor0 + 1 - p));
      d.accept(mh, count, pos0, s);
    }
    for (int i = 0; i < steps; ++i) {
      const int anchor = anchor0 + i;
      if (i) {
        hidden(anchor, 1);
        d.accept(mh, count, pos0, s);
      }
      const int tok = tokens[anchor + 1];
      CUDA_CHECK(cudaMemcpy(token, &tok, 4, cudaMemcpyHostToDevice));
      d.draft(token, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      const size_t n = (size_t)kDraftModel * kVocabRank;
      outs.push_back({host(lg, n), host(bias, n), host(d.logits(), n), host(d.confidence(), 16), host(d.ids(), 6)});
    }
    for (void* p : {(void*)x, (void*)mh, (void*)count, (void*)pos0, (void*)token, (void*)lg, (void*)bias})
      CUDA_CHECK(cudaFree(p));
  }
  CUDA_CHECK(cudaFree(table));
  return outs;
}

void test_module(const std::string& rank0, const std::string& golden, int steps) {
  dsw::WeightFile f(rank0);
  dsw::LoadOptions o;
  o.select = [](const dsw::DeviceTensor& t) {
    return t.name.rfind("mtp.", 0) == 0 || t.name == "head.weight" || t.name == "embed.weight";
  };
  f.load(o);
  Weights w = weights_from({&f});
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  uint8_t *q8 = dev<uint8_t>((size_t)kVocabRank * kDim), *s8 = dev<uint8_t>((size_t)kVocabRank * kDim / 1024);
  head_fp8(w.head, q8, s8, s);
  // --draft-head4 --draft-markov8's weights, made from the weights as loaded
  uint8_t *q4 = dev<uint8_t>((size_t)kVocabRank * kDim / 2), *s4 = dev<uint8_t>((size_t)kVocabRank * kDim / 32);
  uint8_t *m8 = dev<uint8_t>((size_t)kVocabRank * kMarkov), *m8s = dev<uint8_t>((size_t)kVocabRank * kMarkov / 1024);
  const long moved = head_fp4(q8, s8, q4, s4, s);
  markov_fp8(w.markov_head, m8, m8s, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  std::printf("module: the real head as MXFP4: %ld of %d groups under a scale above sim_fp4's\n", moved,
              kVocabRank * kDim / 32);
  Weights wn = w;
  wn.head4 = q4, wn.head4_s = s4, wn.markov8 = m8, wn.markov8_s = m8s;
  const std::vector<Out> a = run_module(wn, golden, steps, s);
  // DSPARK_SIM=fp4head,fp8markov's: the FP8 copy and the Markov head rounded in place
  sim_fp4(q8, s8, kVocabRank, kDim, true, s);
  sim_fp8_l2(const_cast<uint8_t*>(w.markov_head), kVocabRank, kMarkov, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  Weights ws = w;
  ws.head8 = q8, ws.head8_s = s8;
  const std::vector<Out> b = run_module(ws, golden, steps, s);
  int differ = 0;
  for (int i = 0; i < steps; ++i) {
    const int f0 = failures;
    same(("module step " + std::to_string(i) + " logits").c_str(), a[i].logits, b[i].logits);
    same(("module step " + std::to_string(i) + " bias").c_str(), a[i].bias, b[i].bias);
    same(("module step " + std::to_string(i) + " biased logits").c_str(), a[i].dl, b[i].dl);
    same(("module step " + std::to_string(i) + " drafts").c_str(), a[i].ids, b[i].ids);
    same(("module step " + std::to_string(i) + " confidences").c_str(), a[i].conf, b[i].conf);
    differ += failures > f0;
  }
  std::printf("module: %d steps compared, %d with a difference; drafts of the last: %d %d %d %d %d\n", steps, differ,
              a.back().ids[1], a.back().ids[2], a.back().ids[3], a.back().ids[4], a.back().ids[5]);
  for (void* p : {(void*)q8, (void*)s8, (void*)q4, (void*)s4, (void*)m8, (void*)m8s}) CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaStreamDestroy(s));
}

}  // namespace

int main(int argc, char** argv) {
  std::string rank0 = "/data/dsgb10/weights/rank0.dsw", golden = "/data/dsgb10/golden/prose";
  int steps = 16;
  bool module = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--rank0") rank0 = v;
    else if (k == "--golden") golden = v;
    else if (k == "--steps") steps = std::stoi(v);
    else if (k == "--module") module = v == "1";
    else die("unknown argument %s", k.c_str());
  }
  test_gemv();
  test_mxf4();
  if (module) test_module(rank0, golden, steps);
  std::printf(failures ? "lite_tests: %d FAILED\n" : "lite_tests: all passed\n", failures);
  return failures ? 1 : 0;
}
