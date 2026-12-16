// The lent prefill row set's policy (model/rows_lend.cu: tenant lend::kTenantPrefill): when rank 0 asks the pool for the set and when it
// leaves it alone. Pure functions of facts of the moment, so tables and a simulation test them (tests/rows_loan_test.cpp).
//
// The set is taken at the start and kept. The policy never gives it back by itself: it goes only when a consumer of the pool's memory is
// short after everything else went (Server::give_back: free numbers and cache on the SSD, idle lines, cache at rest not yet on the SSD, the
// windows no request needs, the Engram cache down to its floor: give_order), and nothing reads on it. After that it is not asked for again before a cool-off, and then only when
//   - no change of a tenant is in flight, the last failed ask is not repeated yet, the take's cut can be cleared,
//   - no decoding run is in flight (a take never pauses one),
//   - `ready` covers the set and what a take must leave: ready >= set + keep.
// Every count is in the consumers' own count, numbers: `ready` is the spare numbers (free less every line's reservation) plus the cache at
// rest, on the SSD or not; `keep` is the larger of the store's high mark and the largest ask any consumer made of give_back in the last ten
// minutes (AskPeak). So a take can never leave less than a consumer asked for a moment ago: it cannot produce what a consumer calls short.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <utility>

namespace rowsloan {

// What gives way for a consumer that would otherwise wait or fail, once the free numbers, the cache and the idle lines gave what they had, in
// this order: a window no request needs is closed, the Engram cache gives a group (down to its floor), and last the prefill's second set of
// row buffers goes back. So the set is the last memory a request takes before it waits. PICO_OLD_RULES (never defined by the engine): the
// set first, the order before the rule.
enum class Tier { Window, Engram, RowSet };
inline std::array<Tier, 3> give_order() {
#ifdef PICO_OLD_RULES
  return {Tier::RowSet, Tier::Window, Tier::Engram};
#else
  return {Tier::Window, Tier::Engram, Tier::RowSet};
#endif
}

// Whether the set came free for a consumer since the last
// look: held, a prompt read on it since, none does now.
inline bool came_free(bool held, bool was_used, bool in_use) { return held && was_used && !in_use; }

// 1: a closed window gave the numbers; 2: a tier began giving; 0: none
template <class W, class E, class R, class Sh>
int tiers_give(bool window, W&& close_window, E&& engram, R&& rowset, Sh&& still_short) {
  for (const Tier t : give_order()) {
    if (t == Tier::Window) { if (window && close_window() && !still_short()) return 1; }
    else if (t == Tier::Engram) { if (engram()) return 2; }
    else if (rowset()) return 2;
  }
  return 0;
}

struct State {
  bool enabled = false;         // a second set is configured (--prefill-rows-max above --prefill-rows)
  int64_t set = 0;              // the numbers the set takes
  int held = 0;                 // the groups the tenant holds now (0: not held)
  bool change_active = false;   // a tenant's change is in flight
  bool in_use = false;          // a prompt is being read on the set
  bool going_back = false;      // held and asked back by a consumer: it goes when nothing reads on it
  bool run_in_flight = false;   // a decoding run is in flight or paused between turns
  int64_t ready = 0;            // spare numbers plus the cache at rest
  int64_t keep = 0;             // what a take must leave (keep_of)
  bool cut_free = false;        // the take's cut can be cleared (Model::pool_top_free)
  bool backoff = false;         // the last ask failed and the same ask is not repeated yet
  bool cooling = false;         // a consumer took the set back and the cool-off has not ended
};

// The start's take failed or was refused: the same ask is not repeated before the backoff (the setting is unchanged), as for any tenant.
inline bool start_backoff(bool enabled, int held) { return enabled && held == 0; }

inline int64_t keep_of(int64_t high_mark, int64_t ask_peak) { return std::max(high_mark, ask_peak); }

enum class Act { Keep, Ask };

inline Act decide(const State& s) {
  if (!s.enabled || s.change_active || s.held > 0) return Act::Keep;  // held: only a consumer sends it back (give_back)
  if (s.backoff || s.cooling || s.run_in_flight || !s.cut_free) return Act::Keep;
  return s.ready >= s.set + s.keep ? Act::Ask : Act::Keep;
}

// Why decide() answers as it does: one value per state the loan can sit in, so the log names it whenever it changes. Every line built from
// it prints the numbers that were compared (ready, the set, keep).
enum class Why {
  Off,            // no second set configured
  Changing,       // a tenant's change is in flight
  Held,           // held
  HeldGoing,      // held, a consumer asked it back, a prompt still reads on it: it goes when that prompt ends
  WaitBackoff,    // not held, the last ask failed
  WaitCool,       // not held, a consumer took it back a moment ago
  WaitRun,        // not held, a decoding run is in flight: a take does not pause it
  WaitCut,        // not held, the take's cut cannot be cleared
  WaitRoom,       // not held, ready is under the set plus keep
  CanAsk          // not held, every condition holds
};

inline Why why(const State& s) {
  if (!s.enabled) return Why::Off;
  if (s.change_active) return Why::Changing;
  if (s.held > 0) return s.going_back && s.in_use ? Why::HeldGoing : Why::Held;
  if (s.backoff) return Why::WaitBackoff;
  if (s.cooling) return Why::WaitCool;
  if (s.ready < s.set + s.keep) return Why::WaitRoom;
  if (!s.cut_free) return Why::WaitCut;
  if (s.run_in_flight) return Why::WaitRun;
  return Why::CanAsk;
}

// The cool-off after a consumer took the set back: 60 s, doubled by each time it is taken back again before it was held for as long as the
// cool-off it followed, up to 15 min; back to 60 s after a hold that outlived its cool-off.
struct Cool {
  static constexpr double kFirstS = 60, kMaxS = 900;
  double len = 0, until = 0, held_since = -1;
  void taken(double now) { held_since = now; }
  void forced(double now) {
    const bool short_hold = len > 0 && held_since >= 0 && now - held_since < len;
    len = short_hold ? std::min(2 * len, kMaxS) : kFirstS;
    until = now + len;
    held_since = -1;
  }
  bool cooling(double now) const { return now < until; }
};

// The largest ask (numbers, margin included) any consumer made of give_back in the last kWindowS seconds.
struct AskPeak {
  static constexpr double kWindowS = 600;
  std::deque<std::pair<double, int64_t>> q;  // (time, ask), asks falling from front to back
  void note(double now, int64_t n) {
    while (!q.empty() && q.back().second <= n) q.pop_back();
    q.emplace_back(now, n);
    trim(now);
  }
  void trim(double now) {
    while (!q.empty() && now - q.front().first > kWindowS) q.pop_front();
  }
  int64_t peak(double now) {
    trim(now);
    return q.empty() ? 0 : q.front().second;
  }
};

}  // namespace rowsloan
