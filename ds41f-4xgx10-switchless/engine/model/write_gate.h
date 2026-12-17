// The meeting point of the two writers of the cache file: the thread that writes stored image results and the spill thread that writes conversations. A result is
// written one block at a time. When its entry is dropped its blocks are free and a conversation may be given one; the result's write must not land after that
// conversation's: it starts no further block, and the spill thread waits, before it writes, until no result write is on its bytes. The wait is the spill thread's
// (never the engine's thread) and only as long as one block's write. Host only; no lock is held across a write.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "model/block_head.h"

namespace model {

class WriteGate {
 public:
  // the results' thread: the job of `save` starts; `begin(offset)` is called before each block and `end()` after its write; `finished()` says at the end whether it was cancelled
  void running(uint64_t save) {
    std::lock_guard<std::mutex> l(mu_);
    run_ = save, has_run_ = true, cancelled_ = false;
  }
  bool begin(size_t off) {
    std::lock_guard<std::mutex> l(mu_);
    if (cancelled_) return false;
    busy_ = true, busy_off_ = off;
    return true;
  }
  void end() {
    {
      std::lock_guard<std::mutex> l(mu_);
      busy_ = false;
    }
    cv_.notify_all();
  }
  bool finished() {
    std::lock_guard<std::mutex> l(mu_);
    const bool c = cancelled_;
    has_run_ = cancelled_ = false;
    return c;
  }
  // any thread: drops the entry of `save`; a job of it that is running starts no further block
  void cancel(uint64_t save) {
    std::lock_guard<std::mutex> l(mu_);
    if (has_run_ && run_ == save) cancelled_ = true;
  }
  // the spill thread: waits until no result write is on [off, off + n)
  void wait_clear(size_t off, size_t n) {
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return !busy_ || busy_off_ + blockhead::kBlockBytes <= off || off + n <= busy_off_; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  uint64_t run_ = 0;
  bool has_run_ = false, cancelled_ = false, busy_ = false;
  size_t busy_off_ = 0;
};

}  // namespace model
