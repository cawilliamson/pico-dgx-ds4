// Time of the encoder's kernels at its shapes, on random data: each matrix product, the attention, a rank's
// share of one block (the four-rank run's per-rank work, without the exchanges) and the unsplit block.
// Median of N runs, each a launch timed with events after a warm-up.
//   bench_vit [--iters N] [n ...]     n = patches (default 1521 3025 9189)
//   bench_vit --corun [n ...]         a rank's attention and w1 GEMM alone and beside spinning blocks shaped like a waiting
//                                     all-gather (k_spin's three polls), n default 5625 9189
// Run with the engine stopped. A rank's share + the exchange time of the design (about 1.44 ms a block at
// n = 3,025) times 32 is the split encode's time.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/check.h"
#include "vision/vit.h"
#include "vision/vit_overlap.h"

using namespace vit;

namespace {

cudaStream_t st = 0;
cudaEvent_t e0, e1;

template <class F>
double time_ms(int iters, F f) {
  for (int i = 0; i < 3; i++) f();
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> t;
  for (int i = 0; i < iters; i++) {
    CUDA_CHECK(cudaEventRecord(e0, st));
    f();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

bf16* rnd(size_t n, float scale) {
  std::vector<u16> h(n);
  uint64_t s = 0x2545F4914F6CDD1Dull + n;
  for (auto& x : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, x = to_bf16(scale * (float)(int32_t)(s >> 32) / 2147483648.0f);
  bf16* d;
  CUDA_CHECK(cudaMalloc(&d, n * 2));
  CUDA_CHECK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}

// --corun: what a waiting all-gather block costs the compute beside it, on one GPU, no ring. k_spin is shaped like a block of
// comm::allgather_multi waiting in wait_all (1024 threads, thread 0 polling a flag, the others at a barrier): mode 0 polls with
// ld.acquire.gpu (wait_all's load: SASS LDG.E.64.STRONG.GPU + CCTL.IVALL every turn), mode 1 with ld.relaxed.gpu and one acquire
// fence once set (allgather_multi_quiet's), mode 2 the same with __nanosleep(ns) between polls. The flag is set by k_flag on a
// third stream once the timed kernels are done.
// A spinner gives up after kSpinMaxNs (globaltimer) whatever happens, so the bench can never hold the GPU: a run whose spinners
// timed out (the flag never came) reports it and its numbers are not used.
constexpr unsigned long long kSpinMaxNs = 20ull * 1000 * 1000 * 1000;
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void __launch_bounds__(1024) k_spin(const unsigned long long* flag, int mode, unsigned ns, unsigned* timed_out) {
  if (threadIdx.x == 0) {
    const unsigned long long t0 = gtime();
    unsigned long long v = 0;
    if (mode == 0) {
      do asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(flag) : "memory");
      while (v == 0 && gtime() - t0 < kSpinMaxNs);
    } else {
      for (;;) {
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(flag) : "memory");
        if (v || gtime() - t0 >= kSpinMaxNs) break;
        if (mode == 2) __nanosleep(ns);
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    if (!v) atomicAdd(timed_out, 1u);
  }
  __syncthreads();
}
__global__ void k_flag(unsigned long long* flag) { asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(flag), "l"(1ull) : "memory"); }

void row(const char* name, double ms, double flop) {
  if (flop > 0) std::printf("  %-34s %8.3f ms  %6.1f TFLOPS\n", name, ms, flop / (ms * 1e-3) / 1e12);
  else std::printf("  %-34s %8.3f ms\n", name, ms);
}

// The timed kernels (a rank's attention and its w1 GEMM at n patches) alone, then beside `blocks` k_spin blocks of each mode.
void corun(int n, int iters) {
  cudaStream_t ts, sp, sr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&ts, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&sp, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&sr, cudaStreamNonBlocking));
  bf16* x = rnd((size_t)n * 3072, 1.0f);
  bf16* out;
  CUDA_CHECK(cudaMalloc(&out, (size_t)n * 1408 * 2));
  bf16* w1 = rnd((size_t)1408 * 1024, 0.05f);
  unsigned long long* flag;
  CUDA_CHECK(cudaMalloc(&flag, 8));
  unsigned* timed_out;
  CUDA_CHECK(cudaMalloc(&timed_out, 4));
  CUDA_CHECK(cudaMemset(timed_out, 0, 4));
  // loaded now: a kernel's first launch may need its module loaded, which waits for the device, and the spinners wait for k_flag
  // (CUDA's lazy loading: else the bench can hang)
  cudaFuncAttributes fa;
  CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)k_spin));
  CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)k_flag));
  vit::load_kernels();
  cudaEvent_t a0, a1;
  CUDA_CHECK(cudaEventCreate(&a0));
  CUDA_CHECK(cudaEventCreate(&a1));
  // median of iters, each one launch timed by events on ts
  auto timed = [&](auto&& f) {
    for (int i = 0; i < 3; i++) f();
    std::vector<float> t;
    for (int i = 0; i < iters; i++) {
      CUDA_CHECK(cudaEventRecord(a0, ts));
      f();
      CUDA_CHECK(cudaEventRecord(a1, ts));
      CUDA_CHECK(cudaEventSynchronize(a1));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a0, a1));
      t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return (double)t[t.size() / 2];
  };
  auto attn = [&] { attention(x, 768, x + 256, 768, x + 512, 768, out, 256, n, 4, ts); };
  auto gemm1 = [&] { gemm(rows_view(x, 1024), w1, nullptr, rows_out(out, 1408), n, 1408, 1024, ts); };
  const double a_alone = timed(attn), g_alone = timed(gemm1);
  std::printf("n = %d patches: attention (4 heads) %.3f ms, gemm w1 (rank) %.3f ms alone\n", n, a_alone, g_alone);
  std::fflush(stdout);
  std::printf("  %-50s %10s %8s %10s %8s\n", "beside", "attention", "%", "gemm w1", "%");
  for (int blocks : {8, 16, 48})
    for (int mode : {0, 1, 2, 3}) {
      const unsigned sleep_ns = 300;
      // mode 3: mode 0's acquire poll with the spinner's preferred shared-memory carveout at its largest, the one the GEMM (82,944 B
      // of dynamic shared memory) needs: an SM runs blocks of one L1/shared split only, so a spinner placed under a small split
      // keeps the GEMM's blocks off its SM (the hypothesis this arm tests); -1 (the default) for the other modes
      CUDA_CHECK(cudaFuncSetAttribute((const void*)k_spin, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      mode == 3 ? (int)cudaSharedmemCarveoutMaxShared : -1));
      CUDA_CHECK(cudaMemsetAsync(flag, 0, 8, sp));
      CUDA_CHECK(cudaStreamSynchronize(sp));
      k_spin<<<blocks, 1024, 0, sp>>>(flag, mode == 3 ? 0 : mode, sleep_ns, timed_out);
      CUDA_CHECK(cudaGetLastError());
      usleep(2000);  // the spinners resident before the timed kernels
      const double a = timed(attn), g = timed(gemm1);
      k_flag<<<1, 1, 0, sr>>>(flag);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamSynchronize(sp));
      CUDA_CHECK(cudaStreamSynchronize(sr));
      char what[96];
      std::snprintf(what, sizeof what, "%d spinning blocks, %s", blocks,
                    mode == 0 ? "acquire poll" : mode == 1 ? "relaxed poll" : mode == 2 ? "relaxed poll, 300 ns sleeps"
                                                                                 : "acquire poll, carveout max shared");
      unsigned to = 0;
      CUDA_CHECK(cudaMemcpy(&to, timed_out, 4, cudaMemcpyDeviceToHost));
      std::printf("  %-50s %10.3f %+7.1f%% %10.3f %+7.1f%%%s\n", what, a, 100.0 * (a / a_alone - 1), g, 100.0 * (g / g_alone - 1),
                  to ? "  (SPINNERS TIMED OUT: not used)" : "");
      std::fflush(stdout);
      CUDA_CHECK(cudaMemset(timed_out, 0, 4));
    }
  cudaFree(x), cudaFree(out), cudaFree(w1), cudaFree(flag), cudaFree(timed_out);
  CUDA_CHECK(cudaStreamDestroy(ts));
  CUDA_CHECK(cudaStreamDestroy(sp));
  CUDA_CHECK(cudaStreamDestroy(sr));
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 20;
  bool co = false;
  std::vector<int> ns;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--corun") co = true;
    else ns.push_back(std::atoi(a.c_str()));
  }
  if (ns.empty()) ns = co ? std::vector<int>{5625, 9189} : std::vector<int>{1521, 3025, 9189};
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  if (co) {
    for (int n : ns) corun(n, iters);
    return 0;
  }
  for (int n : ns) {
    std::printf("n = %d patches\n", n);
    const struct { const char* name; int N, K; } mm[] = {
        {"gemm wqkv, rank (768 x 1024)", 768, 1024},  {"gemm wo, rank (256 x 1024)", 256, 1024},
        {"gemm w1, rank (1408 x 1024)", 1408, 1024},  {"gemm w2, rank (256 x 2816)", 256, 2816},
        {"gemm wqkv, whole (3072 x 1024)", 3072, 1024}, {"gemm wo, whole (1024 x 1024)", 1024, 1024},
        {"gemm w1, whole (5632 x 1024)", 5632, 1024}, {"gemm w2, whole (1024 x 2816)", 1024, 2816}};
    bf16* x = rnd((size_t)n * 3072, 1.0f);
    bf16* big = rnd((size_t)n * 5632, 1.0f);
    bf16* out;
    CUDA_CHECK(cudaMalloc(&out, (size_t)n * 5632 * 2));
    double rank_block = 0, whole_block = 0;
    double t_mm[8];
    for (int i = 0; i < 8; i++) {
      const int N = mm[i].N, K = mm[i].K;
      bf16* w = rnd((size_t)N * K, 0.05f);
      bf16* b = rnd(N, 0.05f);
      // inputs in column blocks where the split run has them (wo: o, w2: h) cost the same as contiguous rows
      t_mm[i] = time_ms(iters, [&] { gemm(rows_view(big, K), w, b, rows_out(out, N), n, N, K, st); });
      row(mm[i].name, t_mm[i], 2.0 * n * N * K);
      cudaFree(w), cudaFree(b);
    }
    bf16* q = x;
    const double t_a4 = time_ms(iters, [&] { attention(q, 768, q + 256, 768, q + 512, 768, out, 256, n, 4, st); });
    const double t_a16 = time_ms(iters, [&] { attention(q, 3072, q + 1024, 3072, q + 2048, 3072, out, 1024, n, 16, st); });
    row("attention, 4 heads (a rank)", t_a4, 4.0 * 4 * 64 * (double)n * n);
    row("attention, 16 heads", t_a16, 16.0 * 4 * 64 * (double)n * n);
    bf16* w = rnd(1024, 0.3f);
    const double t_norm = time_ms(iters, [&] { rmsnorm(rows_view(big, 1024), w, out, n, st); });
    const double t_add = time_ms(iters, [&] { add(big, 1024, big, 1024, out, 1024, n, 1024, st); });
    const double t_swi4 = time_ms(iters, [&] { swiglu(big, 1408, 704, out, 704, n, st); });
    const double t_swi = time_ms(iters, [&] { swiglu(big, 5632, 2816, out, 2816, n, st); });
    float* cs;
    CUDA_CHECK(cudaMalloc(&cs, (size_t)n * 128 * 2));
    const double t_rope4 = time_ms(iters, [&] { rope_apply(q, q + 256, 768, n, 4, cs, cs + (size_t)n * 32, st); });
    const double t_rope16 = time_ms(iters, [&] { rope_apply(q, q + 1024, 3072, n, 16, cs, cs + (size_t)n * 32, st); });
    row("rmsnorm", t_norm, 0), row("add (1024 wide)", t_add, 0), row("swiglu, rank (704)", t_swi4, 0);
    row("swiglu, whole (2816)", t_swi, 0);
    row("rope on q and k, rank (4 heads)", t_rope4, 0), row("rope on q and k, whole (16 heads)", t_rope16, 0);
    // a rank's block: 2 norms, wqkv, rope, attention (4 heads), wo, add, w1, swiglu, w2, add
    rank_block = 2 * t_norm + t_mm[0] + t_rope4 + t_a4 + t_mm[1] + t_add + t_mm[2] + t_swi4 + t_mm[3] + t_add;
    whole_block = 2 * t_norm + t_mm[4] + t_rope16 + t_a16 + t_mm[5] + t_add + t_mm[6] + t_swi + t_mm[7] + t_add;
    std::printf("  a rank's share of one block        %8.3f ms   x32 = %7.1f ms\n", rank_block, 32 * rank_block);
    std::printf("  one block on one GPU, unsplit      %8.3f ms   x32 = %7.1f ms\n", whole_block, 32 * whole_block);
    cudaFree(x), cudaFree(big), cudaFree(out), cudaFree(w), cudaFree(cs);
  }
  return 0;
}
