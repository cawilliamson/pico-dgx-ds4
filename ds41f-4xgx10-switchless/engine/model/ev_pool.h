// CUDA events made once and reused. Creating (and destroying) an event takes the CUDA driver's lock, which other threads' driver work
// can hold for a long time while kernels run (the image encoder's beside decode); a request's end or a step must never wait for that.
// Measured on four GB10s: cudaEventCreate on the SSD copy's path at a request's end took 72-215 ms while image requests ran.
// get() hands out a made event (making one more only when all are in use); put() takes it back once nothing waits on it any more.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <mutex>
#include <vector>

#include "common/check.h"

namespace model::detail {

class EvPool {
 public:
  // n events with these flags, made now: call where the device is current (with the stream they will be recorded on)
  void make(const char* name, unsigned flags, int n) {
    std::lock_guard<std::mutex> l(mu_);
    name_ = name, flags_ = flags;
    for (int i = 0; i < n; ++i) {
      cudaEvent_t e;
      CUDA_CHECK(cudaEventCreateWithFlags(&e, flags_));
      free_.push_back(e);
    }
    made_ += n;
  }
  cudaEvent_t get() {
    {
      std::lock_guard<std::mutex> l(mu_);
      if (!free_.empty()) {
        const cudaEvent_t e = free_.back();
        free_.pop_back();
        return e;
      }
      ++made_;
    }
    cudaEvent_t e;  // every made event is in use: one more (the pool keeps it), said, as it is made on the caller's path
    CUDA_CHECK(cudaEventCreateWithFlags(&e, flags_));
    std::printf("ev_pool: %s: all %d events in use, one more made on the caller's path (%d now)\n", name_, made() - 1, made());
    return e;
  }
  void put(cudaEvent_t e) {
    if (!e) return;
    std::lock_guard<std::mutex> l(mu_);
    free_.push_back(e);
  }
  int made() const {
    std::lock_guard<std::mutex> l(mu_);
    return made_;
  }
  ~EvPool() {
    for (cudaEvent_t e : free_) cudaEventDestroy(e);
  }

 private:
  mutable std::mutex mu_;
  std::vector<cudaEvent_t> free_;
  const char* name_ = "";
  unsigned flags_ = cudaEventDefault;
  int made_ = 0;
};

}  // namespace model::detail
