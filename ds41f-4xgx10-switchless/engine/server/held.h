// The sessions the engine holds, for kHeld at each protocol-9 connect: the server publishes the front-end's ids of its sessions (once
// its kept sessions are loaded, then whenever the set may have changed), and the reader waits for the first list before it answers a
// connect. A connection that asked for kDropped is kept with its list, and told of a drop exactly when the
// list it was told held that id.
// Host only: no engine, no socket.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace held {

// What a rebuilt list tells the front-ends that asked for
// kDropped: the ids the previous list held and this one does not.
struct Notice {
  std::vector<uint64_t> dropped;
  std::vector<std::shared_ptr<void>> to;
};

class List {
 public:
  // The server: `gen` names the state of its session set (bumped wherever a session is added or removed); ids_fn() gives the ids, built
  // again only when `gen` changed. True when the list was built again.
  // `note` (may be null): what the rebuilt list tells the connections that asked. `told` (may be null): ids
  // a DONE reported kept since the last call, counted as held before.
  template <class IdsFn>
  bool publish(uint64_t gen, IdsFn&& ids_fn, Notice* note = nullptr, const std::vector<uint64_t>* told = nullptr) {
    if (built_ && gen == gen_) return false;
    std::vector<uint64_t> ids = ids_fn();
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    {
      std::lock_guard<std::mutex> l(mu_);
      if (ready_) {
        std::vector<uint64_t> before = ids_, gone;
        if (told && !told->empty()) {
          before.insert(before.end(), told->begin(), told->end());
          std::sort(before.begin(), before.end());
          before.erase(std::unique(before.begin(), before.end()), before.end());
        }
        std::set_difference(before.begin(), before.end(), ids.begin(), ids.end(), std::back_inserter(gone));
        std::vector<std::shared_ptr<void>> to;
        for (auto it = subs_.begin(); it != subs_.end();) {  // a closed connection leaves the list
          if (std::shared_ptr<void> c = it->lock()) to.push_back(std::move(c)), ++it;
          else it = subs_.erase(it);
        }
        if (note && !gone.empty()) note->dropped = std::move(gone), note->to = std::move(to);
      }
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
  // The reader's answer to a protocol-9 connect: waits as wait() does, then gives on_list the list and
  // keeps `sub` for later rebuilds. False when `stopping()` turns true first.
  template <class Stopping, class OnList>
  bool answer(Stopping&& stopping, std::shared_ptr<void> sub, OnList&& on_list, std::chrono::milliseconds poll = std::chrono::milliseconds(100)) {
    std::unique_lock<std::mutex> l(mu_);
    while (!ready_ && !stopping()) cv_.wait_for(l, poll);
    if (!ready_) return false;
    on_list(static_cast<const std::vector<uint64_t>&>(ids_));
    if (sub && std::none_of(subs_.begin(), subs_.end(), [&](const std::weak_ptr<void>& w) { return w.lock() == sub; })) subs_.push_back(sub);
    return true;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool ready_ = false;          // under mu_: the server's first list came
  std::vector<uint64_t> ids_;   // under mu_
  std::vector<std::weak_ptr<void>> subs_;
  bool built_ = false;          // the server's thread only: a list was built, at generation gen_
  uint64_t gen_ = 0;
};

}  // namespace held
