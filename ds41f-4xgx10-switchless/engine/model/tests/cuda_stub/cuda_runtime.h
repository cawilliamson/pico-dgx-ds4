// A stand-in for <cuda_runtime.h> for a host test of the disk tier's file writer (spill.cpp) on a machine with no GPU: the few calls the writer
// makes, with a stream that runs when the test says so. An async copy is queued, an event is recorded in the queue, and run_stream() performs
// them in order (a stream's order); cudaEventSynchronize waits until the event's place in the queue has been run. So a test can check that
// the writer touches a staging slot only after the event, and what the file holds before and after it. Memory is plain host memory; the
// "device" of a copy is another host buffer.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

enum cudaError_t { cudaSuccess = 0, cudaErrorStub = 1 };
using cudaStream_t = void*;
struct CUevent_st {
  bool done = true;
};
using cudaEvent_t = CUevent_st*;
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
constexpr unsigned cudaHostAllocDefault = 0, cudaHostAllocMapped = 2;
constexpr unsigned cudaEventDefault = 0, cudaEventDisableTiming = 2;

namespace cuda_stub {
inline std::mutex g_mu;
inline std::condition_variable g_cv;
inline std::vector<std::function<void()>> g_queue;  // the stream
inline void run_stream() {  // runs everything queued so far, in order
  std::vector<std::function<void()>> q;
  {
    std::lock_guard<std::mutex> l(g_mu);
    q.swap(g_queue);
  }
  for (auto& f : q) f();
  g_cv.notify_all();
}
inline void enqueue(std::function<void()> f) {  // work the stream does at its place in the order (a kernel)
  std::lock_guard<std::mutex> l(g_mu);
  g_queue.push_back(std::move(f));
}
inline size_t queued() {
  std::lock_guard<std::mutex> l(g_mu);
  return g_queue.size();
}
}  // namespace cuda_stub

inline const char* cudaGetErrorString(cudaError_t) { return "stub"; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) {
  *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
  return *p ? cudaSuccess : cudaErrorStub;
}
template <class T>
inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned flags) {  // the C++ overload of the real header
  return cudaHostAlloc(reinterpret_cast<void**>(p), n, flags);
}
inline cudaError_t cudaFreeHost(void* p) {
  std::free(p);
  return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
  *e = new CUevent_st;
  return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
  delete e;
  return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) {
  {
    std::lock_guard<std::mutex> l(cuda_stub::g_mu);
    e->done = false;
    cuda_stub::g_queue.push_back([e] {
      std::lock_guard<std::mutex> l2(cuda_stub::g_mu);
      e->done = true;
    });
  }
  return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  std::unique_lock<std::mutex> l(cuda_stub::g_mu);
  cuda_stub::g_cv.wait(l, [e] { return e->done; });
  return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
  *ms = 0;
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  std::lock_guard<std::mutex> l(cuda_stub::g_mu);
  cuda_stub::g_queue.push_back([=] { std::memcpy(dst, src, n); });
  return cudaSuccess;
}
