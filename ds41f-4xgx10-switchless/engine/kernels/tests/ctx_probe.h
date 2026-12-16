// Two context probes: can the encoder's compute stream leave the green context while its gathers stay in it?
// probe 1  an event between a green stream and a primary-context stream orders their kernels, both ways
// probe 2  a runtime-API kernel launched on a green stream from a primary-context thread stays on its SMs
// Both print PASS or FAIL with the numbers. Included by bench_chain (--probes) and by probe_ctx.cu.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace ctxprobe {

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__global__ void k_end_stamp(unsigned long long* out, unsigned long long ns) {
  const unsigned long long t0 = gtimer();
  while (gtimer() - t0 < ns) {
  }
  *out = gtimer();
}
__global__ void k_start_stamp(unsigned long long* out) { *out = gtimer(); }
__global__ void k_smid(unsigned* seen) {
  if (threadIdx.x) return;
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  atomicOr(&seen[smid >> 5], 1u << (smid & 31));
  const unsigned long long t0 = gtimer();
  while (gtimer() - t0 < 20000) {
  }
}

inline bool ok(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return true;
  const char* s = nullptr;
  cuGetErrorString(r, &s);
  std::printf("  %s: CUDA driver error %d (%s)\n", what, (int)r, s ? s : "?");
  return false;
}
inline bool okr(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  std::printf("  %s: CUDA runtime error %d (%s)\n", what, (int)e, cudaGetErrorString(e));
  return false;
}

inline bool green_stream(int sms, CUstream* s, CUcontext* ctx, unsigned* got) {
  int d = 0;
  if (!okr(cudaGetDevice(&d), "cudaGetDevice")) return false;
  CUdevice dev;
  CUdevResource all{}, part{}, rest{};
  if (!ok(cuDeviceGet(&dev, d), "cuDeviceGet") || !ok(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource")) return false;
  unsigned nb = 1;
  if (!ok(cuDevSmResourceSplitByCount(&part, &nb, &all, &rest, 0, (unsigned)sms), "cuDevSmResourceSplitByCount")) return false;
  CUdevResourceDesc desc;
  CUgreenCtx g;
  if (!ok(cuDevResourceGenerateDesc(&desc, &part, 1), "cuDevResourceGenerateDesc") || !ok(cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate") ||
      !ok(cuGreenCtxStreamCreate(s, g, CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate") || !ok(cuCtxFromGreenCtx(ctx, g), "cuCtxFromGreenCtx"))
    return false;
  *got = part.sm.smCount;
  return true;
}

inline bool order_ok(cudaStream_t from, cudaStream_t to, const char* name, bool wait = true) {
  unsigned long long* t;
  if (!okr(cudaMalloc(&t, 16), "cudaMalloc") || !okr(cudaMemset(t, 0, 16), "cudaMemset")) return false;
  cudaEvent_t e;
  if (!okr(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate")) return false;
  k_end_stamp<<<1, 1, 0, from>>>(t, 300000);
  bool good = okr(cudaGetLastError(), "launch A") && okr(cudaEventRecord(e, from), "cudaEventRecord") && (!wait || okr(cudaStreamWaitEvent(to, e, 0), "cudaStreamWaitEvent"));
  k_start_stamp<<<1, 1, 0, to>>>(t + 1);
  good = good && okr(cudaGetLastError(), "launch B") && okr(cudaStreamSynchronize(to), "sync to") && okr(cudaStreamSynchronize(from), "sync from");
  unsigned long long h[2] = {};
  good = good && okr(cudaMemcpy(h, t, 16, cudaMemcpyDeviceToHost), "cudaMemcpy");
  cudaEventDestroy(e);
  cudaFree(t);
  if (!good) return false;
  const double gap_us = ((double)h[1] - (double)h[0]) * 1e-3;
  std::printf("  %s%s: A ended at %llu, B started at %llu: B starts %.1f us after A ended%s\n", name, wait ? "" : " (control: no wait)", h[0], h[1], gap_us,
              wait ? " (must not be negative)" : " (must be negative: B runs beside A, else the probe cannot see an order)");
  return wait ? (h[1] >= h[0] && h[0] != 0) : (h[1] < h[0] && h[0] != 0);
}

inline int run_ctx_probes() {
  std::printf("== ctx probes\n");
  CUstream gs_drv;
  CUcontext gctx = nullptr;
  unsigned got = 0;
  if (cudaFree(nullptr) != cudaSuccess) return 1;
  const int want = 8;
  if (!green_stream(want, &gs_drv, &gctx, &got)) {
    std::printf("probe 1: FAIL (no green context)\nprobe 2: FAIL (no green context)\n");
    return 1;
  }
  std::printf("a green context of %u SMs (asked %d)\n", got, want);
  cudaStream_t gs = (cudaStream_t)gs_drv, ps;
  cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking);
  const bool a = order_ok(gs, ps, "green -> primary");
  const bool b = order_ok(ps, gs, "primary -> green");
  const bool ca = order_ok(gs, ps, "green -> primary", false);
  const bool cb = order_ok(ps, gs, "primary -> green", false);
  std::printf("probe 1 (an event across the green and the primary context, both ways; the controls without the wait must show the overlap): %s\n", a && b && ca && cb ? "PASS" : "FAIL");
  CUcontext cur = nullptr;
  cuCtxGetCurrent(&cur);
  int dev_sms = 0;
  cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, 0);
  auto count = [&](cudaStream_t s) -> int {
    unsigned* seen;
    cudaMalloc(&seen, 16 * 4);
    cudaMemset(seen, 0, 16 * 4);
    k_smid<<<8 * dev_sms, 32, 0, s>>>(seen);
    cudaStreamSynchronize(s);
    unsigned h[16] = {};
    cudaMemcpy(h, seen, sizeof h, cudaMemcpyDeviceToHost);
    cudaFree(seen);
    int n = 0;
    for (unsigned w : h) n += __builtin_popcount(w);
    return n;
  };
  const int on_green = count(gs), on_primary = count(ps);
  std::printf("  the thread's current context is %s; a runtime-API kernel of %d blocks: on the green stream %d distinct SMs (the context holds %u), on a primary stream %d (of %d)\n",
              cur == gctx ? "the green one (not the probe's intent)" : "the primary one", 8 * dev_sms, on_green, got, on_primary, dev_sms);
  const bool p2 = on_green > 0 && (unsigned)on_green <= got && on_primary > (int)got;
  std::printf("probe 2 (a runtime-API launch on a green stream from a primary-context thread stays on its SMs; the primary stream is the control and spreads): %s\n", p2 ? "PASS" : "FAIL");
  return a && b && ca && cb && p2 ? 0 : 1;
}

}  // namespace ctxprobe
