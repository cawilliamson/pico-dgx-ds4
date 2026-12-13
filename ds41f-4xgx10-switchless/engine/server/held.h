// The sessions the engine holds, for kHeld at each protocol-9 connect: the server publishes the front-end's ids of its sessions (once
// its kept sessions are loaded, then whenever the set may have changed), and the reader waits for the first list before it answers a
// connect. Host only: no engine, no socket.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace held {

class List {
 public:
  // The server: `gen` names the state of its session set (bumped wherever a session is added or removed); ids_fn() gives the ids, built
  // again only when `gen` changed. True when the list was built again.
  template <class IdsFn>
  bool publish(uint64_t gen, IdsFn&& ids_fn) {
    if (built_ && gen == gen_) return false;
    std::vector<uint64_t> ids = ids_fn();
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    {
      std::lock_guard<std::mutex> l(mu_);
      ids_ = std::move(ids);
      ready_ = true;
    }
    built_ = true, gen_ = gen;
    cv_.notify_all();
    return true;
  }
  // The reader: the list, once the server's first one came; nullopt when `stopping()` turns true first (no kHeld then: the connection
  // closes, and a front-end never forgets its sessions for a start that stopped before it loaded them)
  template <class Stopping>
  std::optional<std::vector<uint64_t>> wait(Stopping&& stopping, std::chrono::milliseconds poll = std::chrono::milliseconds(100)) {
    std::unique_lock<std::mutex> l(mu_);
    while (!ready_ && !stopping()) cv_.wait_for(l, poll);
    if (!ready_) return std::nullopt;
    return ids_;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool ready_ = false;          // under mu_: the server's first list came
  std::vector<uint64_t> ids_;   // under mu_
  bool built_ = false;          // the server's thread only: a list was built, at generation gen_
  uint64_t gen_ = 0;
};

}  // namespace held
