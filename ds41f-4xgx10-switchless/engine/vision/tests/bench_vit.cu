// Time of the encoder's kernels at its shapes, on random data: each matrix product, the attention, a rank's
// share of one block (the four-rank run's per-rank work, without the exchanges) and the unsplit block.
// Median of N runs, each a launch timed with events after a warm-up.
//   bench_vit [--iters N] [n ...]     n = patches (default 1521 3025 9189)
//   bench_vit --corun [n ...]         a rank's attention and w1 GEMM alone and beside spinning blocks shaped like a waiting
//                                     all-gather (k_spin's three polls), n default 5625 9189
// --arena none|device|host|wc|mmap: where the gathered tensors (x, big, y) live: the work area's,
// cudaMalloc, mapped host, write-combined, or mmap + mlock + cudaHostRegister (the ring slots' kind).
// bench_vit --encode HxW [--blocks K] [--warm W] [--iters N] [--model DIR] [--dump DIR]
// one whole image (74x74 = a 1024 x 1024 image) through the engine's four RankRuns stepped one after the
// other on this GPU, every gather a device copy, timed per phase with events; K blocks of the tower
// (default 32), W warm-ups (1), N counted runs (3). The last run is inside cudaProfilerStart/Stop. The
// output is hashed (FNV-1a 64) after every run; --dump DIR writes the spans.
// Run with the engine stopped. A rank's share + the exchange time of the design (about 1.44 ms a block at
// n = 3,025) times 32 is the split encode's time.
#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <sys/mman.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/check.h"
#include "vision/vit.h"
#include "vision/vit_overlap.h"
#include "vision/vit_rank.h"

using namespace vit;

namespace {

struct Area {
  void* host = nullptr;
  void* dev = nullptr;
  size_t bytes = 0;
  std::string kind;
};
Area area_alloc(const std::string& kind, size_t bytes) {
  Area a;
  a.kind = kind, a.bytes = bytes;
  if (kind == "device") {
    CUDA_CHECK(cudaMalloc(&a.dev, bytes));
  } else if (kind == "host" || kind == "wc") {
    CUDA_CHECK(cudaHostAlloc(&a.host, bytes, kind == "host" ? cudaHostAllocMapped : (cudaHostAllocMapped | cudaHostAllocWriteCombined)));
    CUDA_CHECK(cudaHostGetDevicePointer(&a.dev, a.host, 0));
  } else if (kind == "mmap") {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("bench_vit --arena mmap: mmap of %zu bytes failed", bytes);
    madvise(p, bytes, MADV_HUGEPAGE);
    if (mlock(p, bytes)) die("bench_vit --arena mmap: mlock of %zu bytes failed (ulimit -l)", bytes);
    CUDA_CHECK(cudaHostRegister(p, bytes, cudaHostRegisterMapped));
    a.host = p;
    CUDA_CHECK(cudaHostGetDevicePointer(&a.dev, p, 0));
  } else {
    die("bench_vit --arena %s: none, device, host, wc or mmap", kind.c_str());
  }
  return a;
}
void area_free(Area& a) {
  if (a.kind == "device") cudaFree(a.dev);
  else if (a.kind == "host" || a.kind == "wc") cudaFreeHost(a.host);
  else if (a.kind == "mmap") cudaHostUnregister(a.host), munlock(a.host, a.bytes), munmap(a.host, a.bytes);
  a = Area{};
}
std::string g_arena = "none";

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

std::vector<Area> g_areas;

bf16* rnd(size_t n, float scale, bool in_arena = false) {
  std::vector<u16> h(n);
  uint64_t s = 0x2545F4914F6CDD1Dull + n;
  for (auto& x : h) s ^= s << 13, s ^= s >> 7, s ^= s << 17, x = to_bf16(scale * (float)(int32_t)(s >> 32) / 2147483648.0f);
  if (in_arena && g_arena != "none") {
    Area a = area_alloc(g_arena, n * 2);
    if (a.host) std::memcpy(a.host, h.data(), n * 2);
    else CUDA_CHECK(cudaMemcpy(a.dev, h.data(), n * 2, cudaMemcpyHostToDevice));
    g_areas.push_back(a);
    return static_cast<bf16*>(a.dev);
  }
  bf16* d;
  CUDA_CHECK(cudaMalloc(&d, n * 2));
  CUDA_CHECK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}
bf16* out_buf(size_t n) {
  if (g_arena != "none") {
    Area a = area_alloc(g_arena, n * 2);
    g_areas.push_back(a);
    return static_cast<bf16*>(a.dev);
  }
  bf16* d;
  CUDA_CHECK(cudaMalloc(&d, n * 2));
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


struct StepTime {
  std::string what;
  double ms;
  double copy_ms;
};

std::vector<StepTime> encode_run(const DevWeights* dw, const Grid& g, const uint8_t* px, void* const works[kRanks], void* const lands[kRanks], bf16* const spans[kRanks],
                                 cudaStream_t s, const std::vector<cudaEvent_t>& ev, double* wall_ms) {
  std::vector<RankRun> runs;
  runs.reserve(kRanks);
  for (int r = 0; r < kRanks; r++) {
    RankRunConfig c;
    c.w = &dw[r], c.rank = r, c.grid = g, c.work = works[r], c.land = lands ? lands[r] : nullptr;
    c.pixels = r == 0 ? px : nullptr;
    c.span = spans[r], c.quarter_span = true, c.st = s;
    runs.emplace_back(c);
  }
  std::vector<std::string> names;
  const auto t0 = std::chrono::steady_clock::now();
  size_t k = 0;
  for (;;) {
    if (k + 3 > ev.size()) die("bench_vit --encode: out of events (%zu)", ev.size());
    GatherPoint gp[kRanks];
    bool more[kRanks];
    CUDA_CHECK(cudaEventRecord(ev[k], s));
    for (int r = 0; r < kRanks; r++) more[r] = runs[r].step(&gp[r]);
    CUDA_CHECK(cudaEventRecord(ev[k + 1], s));
    for (int r = 1; r < kRanks; r++) {
      if (more[r] != more[0]) die("bench_vit --encode: rank %d is %s, rank 0 is not", r, more[r] ? "gathering" : "done");
      if (more[0] && (gp[r].block_bytes != gp[0].block_bytes || std::string(gp[r].what) != gp[0].what))
        die("bench_vit --encode: rank %d stops at %s (%zu B), rank 0 at %s (%zu B)", r, gp[r].what, gp[r].block_bytes, gp[0].what, gp[0].block_bytes);
    }
    if (!more[0]) {
      names.push_back("tail");
      CUDA_CHECK(cudaEventRecord(ev[k + 2], s));
      k += 3;
      break;
    }
    names.push_back(gp[0].what);
    const size_t bb = gp[0].block_bytes;
    for (int src = 0; src < kRanks; src++)
      for (int dst = 0; dst < kRanks; dst++)
        if (dst != src)
          CUDA_CHECK(cudaMemcpyAsync((char*)gp[dst].buf + src * bb, (char*)gp[src].buf + src * bb, bb, cudaMemcpyDefault, s));
    CUDA_CHECK(cudaEventRecord(ev[k + 2], s));
    k += 3;
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  *wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::vector<StepTime> out;
  for (size_t i = 0; i < names.size(); i++) {
    float a, b;
    CUDA_CHECK(cudaEventElapsedTime(&a, ev[3 * i], ev[3 * i + 1]));
    CUDA_CHECK(cudaEventElapsedTime(&b, ev[3 * i + 1], ev[3 * i + 2]));
    out.push_back({names[i], a / kRanks, names[i] == "tail" ? 0.0 : b});
  }
  return out;
}

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

void encode(int nh, int nw, int blocks, int warm, int iters, const std::string& model, const std::string& dump) {
  const Grid g = make_grid(nh, nw);
  if (nh < 1 || nw < 1 || g.patches() > kMaxPatches || g.rows() > 1024) die("bench_vit --encode %dx%d: 1 to %d patches, at most 1,024 rows", nh, nw, kMaxPatches);
  if (blocks < 1 || blocks > kLayers) die("bench_vit --encode: --blocks 1 to %d", kLayers);
  if (warm < 0 || iters < 1) die("bench_vit --encode: --warm 0 or more, --iters 1 or more");
  std::printf("encode %dx%d: %d patches, %d merged tokens, %d rows, %d blocks, %d warm-up + %d counted runs; the four ranks one after the other on this GPU, "
              "copy gathers (not the ring), quarter output\n",
              nh, nw, g.patches(), g.merged(), g.rows(), blocks, warm, iters);
  std::fflush(stdout);
  const Weights whole = model.empty() ? make_synthetic(7, blocks) : load_checkpoint(model, blocks);
  DevWeights dw[kRanks];
  void* works[kRanks];
  void* lands[kRanks] = {};
  Area land_area[kRanks];
  bf16* spans[kRanks];
  if (g_arena != "none") std::printf("arena %s: x, big and y (the all-gathers' targets, %zu bytes a rank) in their own %s area\n", g_arena.c_str(), land_bytes(g.patches()),
                                     g_arena == "device" ? "device-memory" : "host-memory");
  for (int r = 0; r < kRanks; r++) {
    dw[r] = upload(slice_rank(whole, r));
    CUDA_CHECK(cudaMalloc(&works[r], rank_work_bytes(g.patches(), g.merged())));
    if (g_arena != "none") {
      land_area[r] = area_alloc(g_arena, land_bytes(g.patches()));
      lands[r] = land_area[r].dev;
    }
    CUDA_CHECK(cudaMalloc((void**)&spans[r], (size_t)g.rows() * kSpanQuarter * 2));
  }
  std::vector<uint8_t> hpx((size_t)g.patches() * kPatchK);
  uint64_t x = 0x9E3779B97F4A7C15ull;
  for (auto& b : hpx) x ^= x << 13, x ^= x >> 7, x ^= x << 17, b = (uint8_t)(x >> 24);
  uint8_t* px;
  CUDA_CHECK(cudaMalloc(&px, hpx.size()));
  CUDA_CHECK(cudaMemcpy(px, hpx.data(), hpx.size(), cudaMemcpyHostToDevice));
  vit::load_kernels();
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const int nsteps = RankRun::gather_count(0, -1, blocks, true) + 1;
  std::vector<cudaEvent_t> ev((size_t)3 * nsteps);
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  std::vector<std::vector<StepTime>> runs;
  uint64_t first_hash[kRanks] = {};
  bool hash_moved = false;
  for (int i = 0; i < warm + iters; i++) {
    const bool last = i == warm + iters - 1, counted = i >= warm;
    if (last) CUDA_CHECK(cudaProfilerStart());
    double wall;
    std::vector<StepTime> r = encode_run(dw, g, px, works, g_arena == "none" ? nullptr : lands, spans, s, ev, &wall);
    if (last) CUDA_CHECK(cudaProfilerStop());
    uint64_t hsh[kRanks];
    {
      std::vector<u16> h((size_t)g.rows() * kSpanQuarter);
      CUDA_CHECK(cudaDeviceSynchronize());
      for (int rk = 0; rk < kRanks; rk++) {
        CUDA_CHECK(cudaMemcpy(h.data(), spans[rk], h.size() * 2, cudaMemcpyDeviceToHost));
        hsh[rk] = fnv1a(h.data(), h.size() * 2);
      }
    }
    std::printf("output hash run %d: rank 0 %016llx, rank 1 %016llx, rank 2 %016llx, rank 3 %016llx\n", i, (unsigned long long)hsh[0], (unsigned long long)hsh[1],
                (unsigned long long)hsh[2], (unsigned long long)hsh[3]);
    if (i == 0) std::memcpy(first_hash, hsh, sizeof hsh);
    else if (std::memcmp(first_hash, hsh, sizeof hsh)) hash_moved = true;
    double comp = 0, copy = 0;
    for (const StepTime& t : r) comp += t.ms, copy += t.copy_ms;
    std::printf("run %d%s: host wall %.2f ms (the four ranks); one rank's compute %.2f ms in %zu steps; the gathers' device copies %.2f ms\n", i,
                counted ? "" : " (warm-up)", wall, comp, r.size(), copy);
    if (counted) runs.push_back(std::move(r));
  }
  std::vector<std::string> order;
  for (const StepTime& t : runs[0])
    if (std::find(order.begin(), order.end(), t.what) == order.end()) order.push_back(t.what);
  std::printf("  %-8s %6s | %9s %9s %9s | %10s %6s | %12s\n", "phase", "steps", "mean ms", "min", "max", "ms / image", "share", "copies ms");
  double total = 0, per_block = 0;
  for (const std::string& p : order)
    for (const StepTime& t : runs[0])
      if (t.what == p) total += t.ms;
  for (const std::string& p : order) {
    std::vector<double> v;
    double sum = 0, csum = 0;
    for (const auto& r : runs)
      for (const StepTime& t : r)
        if (t.what == p) v.push_back(t.ms), sum += t.ms, csum += t.copy_ms;
    std::sort(v.begin(), v.end());
    const double mean = sum / v.size(), per_image = sum / runs.size();
    std::printf("  %-8s %6zu | %9.3f %9.3f %9.3f | %10.2f %5.1f%% | %12.2f\n", p.c_str(), v.size() / runs.size(), mean, v.front(), v.back(), per_image,
                100.0 * per_image / (total > 0 ? total : 1), csum / runs.size());
    if (p == "o" || p == "x1" || p == "h" || p == "x2") per_block += mean;
  }
  std::printf("  one rank's compute: %.2f ms an image (counted run 1); a block (o + x1 + h + x2, means) %.3f ms\n", total, per_block);
  std::vector<u16> hs((size_t)g.rows() * kSpanQuarter);
  CUDA_CHECK(cudaMemcpy(hs.data(), spans[0], hs.size() * 2, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  double sabs = 0;
  for (u16 v : hs) {
    if ((v & 0x7f80) == 0x7f80) bad++;
    else sabs += std::fabs(from_bf16(v));
  }
  std::printf("  rank 0's span quarter: %zu values, %zu non-finite, mean |x| %.4f%s\n", hs.size(), bad, sabs / (hs.size() - bad ? hs.size() - bad : 1),
              bad ? "  <-- NOT A VALID RUN" : "");
  std::printf("  output hash: %s across the %d runs\n", hash_moved ? "DIFFERS from run to run (not deterministic)" : "the same", warm + iters);
  if (!dump.empty()) {
    for (int rk = 0; rk < kRanks; rk++) {
      std::vector<u16> h((size_t)g.rows() * kSpanQuarter);
      CUDA_CHECK(cudaMemcpy(h.data(), spans[rk], h.size() * 2, cudaMemcpyDeviceToHost));
      const std::string path = dump + "/rank" + std::to_string(rk) + ".span.bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (!f || std::fwrite(h.data(), 2, h.size(), f) != h.size()) die("bench_vit --dump: cannot write %s", path.c_str());
      std::fclose(f);
    }
    std::printf("  dumped rank0..3.span.bin to %s\n", dump.c_str());
  }
  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
  CUDA_CHECK(cudaStreamDestroy(s));
  cudaFree(px);
  for (int r = 0; r < kRanks; r++) release(dw[r]), cudaFree(works[r]), cudaFree(spans[r]), area_free(land_area[r]);
}

}  // namespace

int main(int argc, char** argv) {
  int iters = -1, blocks = kLayers, warm = 1;
  bool co = false;
  std::string enc, model, dump;
  std::vector<int> ns;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--corun") co = true;
    else if (a == "--encode") enc = next();
    else if (a == "--blocks") blocks = std::atoi(next().c_str());
    else if (a == "--warm") warm = std::atoi(next().c_str());
    else if (a == "--model") model = next();
    else if (a == "--dump") dump = next();
    else if (a == "--pdl") vit::set_pdl(std::atoi(next().c_str()) != 0);
    else if (a == "--arena") g_arena = next();
    else if (a.rfind("--", 0) == 0) die("usage: bench_vit [--iters N] [n ...] | --corun [n ...] | --encode HxW [--blocks K] [--warm W] [--iters N] [--model DIR] [--dump DIR] [--pdl 0|1] [--arena none|device|host|wc|mmap]");
    else ns.push_back(std::atoi(a.c_str()));
  }
  if (g_arena != "none" && g_arena != "device" && g_arena != "host" && g_arena != "wc" && g_arena != "mmap") die("--arena none, device, host, wc or mmap");
  if (!enc.empty()) {
    int h = 0, w = 0;
    if (std::sscanf(enc.c_str(), "%dx%d", &h, &w) != 2) die("--encode HxW (patches), e.g. 74x74 for a 1024 x 1024 image");
    CUDA_CHECK(cudaSetDevice(0));
    encode(h, w, blocks, warm, iters < 0 ? 3 : iters, model, dump);
    return 0;
  }
  if (iters < 0) iters = 20;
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
    bf16* big = rnd((size_t)n * 5632, 1.0f, true);
    bf16* out = out_buf((size_t)n * 5632);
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
    bf16* const xs = big;
    bf16* const ys = big + (size_t)n * 256;
    const double t_add256 = time_ms(iters, [&] { add(xs, 256, ys, 256, xs, 256, n, 256, st); });
    const double t_swi4 = time_ms(iters, [&] { swiglu(big, 1408, 704, out, 704, n, st); });
    const double t_swi = time_ms(iters, [&] { swiglu(big, 5632, 2816, out, 2816, n, st); });
    float* cs;
    CUDA_CHECK(cudaMalloc(&cs, (size_t)n * 128 * 2));
    const double t_rope4 = time_ms(iters, [&] { rope_apply(q, q + 256, 768, n, 4, cs, cs + (size_t)n * 32, st); });
    const double t_rope16 = time_ms(iters, [&] { rope_apply(q, q + 1024, 3072, n, 16, cs, cs + (size_t)n * 32, st); });
    row("rmsnorm", t_norm, 0), row("add, rank (256 wide, in place)", t_add256, 0), row("add, unsplit (1024 wide)", t_add, 0);
    row("swiglu, rank (704)", t_swi4, 0);
    row("swiglu, whole (2816)", t_swi, 0);
    row("rope on q and k, rank (4 heads)", t_rope4, 0), row("rope on q and k, whole (16 heads)", t_rope16, 0);
    // a rank's block: 2 norms, wqkv, rope, attention (4 heads), wo, add, w1, swiglu, w2, add
    rank_block = 2 * t_norm + t_mm[0] + t_rope4 + t_a4 + t_mm[1] + t_add256 + t_mm[2] + t_swi4 + t_mm[3] + t_add256;
    whole_block = 2 * t_norm + t_mm[4] + t_rope16 + t_a16 + t_mm[5] + t_add + t_mm[6] + t_swi + t_mm[7] + t_add;
    std::printf("  a rank's share of one block        %8.3f ms   x32 = %7.1f ms\n", rank_block, 32 * rank_block);
    std::printf("  one block on one GPU, unsplit      %8.3f ms   x32 = %7.1f ms\n", whole_block, 32 * whole_block);
    cudaFree(x), cudaFree(w), cudaFree(cs);
    if (g_arena == "none") cudaFree(big), cudaFree(out);
    for (Area& a : g_areas) area_free(a);
    g_areas.clear();
  }
  return 0;
}
