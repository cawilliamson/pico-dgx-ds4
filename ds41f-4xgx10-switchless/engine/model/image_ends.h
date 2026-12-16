// The image commands' end events, oldest first: done_seq is the last command whose event has completed.
// Host-testable over any event type (tests/image_ends_test.cpp).
#pragma once
#include <chrono>
#include <cstdint>
#include <deque>

namespace model {

template <class Ev>
struct ImageEnds {
  struct End {
    uint64_t seq;
    Ev ev;
    std::chrono::steady_clock::time_point t;
  };
  std::deque<End> q;
  uint64_t done_seq = 0;

  template <class Done, class Put>
  void reap(Done done, Put put) {
    while (!q.empty() && done(q.front().ev)) {
      done_seq = q.front().seq;
      put(q.front().ev);
      q.pop_front();
    }
  }
  // a command's end: finished ones are collected first (`may_reap`), then `get()` gives the command's
  // event, queued for recording. Without the collection the queue would grow by every image command.
  template <class Get, class Done, class Put>
  Ev end(uint64_t seq, bool may_reap, Get get, Done done, Put put) {
#ifndef PICO_OLD_RULES
    if (may_reap) reap(done, put);
#else
    (void)may_reap, (void)done, (void)put;
#endif
    const Ev ev = get();
    q.push_back({seq, ev, std::chrono::steady_clock::now()});
    return ev;
  }
};

}  // namespace model
