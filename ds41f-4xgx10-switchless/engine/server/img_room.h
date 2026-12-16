// Decides whether an image request gets memory now, waits, or is refused.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../common/frontend_protocol.h"

namespace imgroom {

enum class Take { Rows, Lease, Areas };
enum class Act { Go, Wait, FirstAlone, Tiers, Refuse };
struct State {
  Take take = Take::Rows;
  bool groups = false;
  int64_t lack = 0;         // still missing, in chunks or groups
  int64_t tiers = 0;        // what the tiers can give
  bool sum = false;
  bool change = false, imager = false;
  int owed = 0;
  int running = 0;
  uint64_t unsubmitted = 0;
  double reclaim_s = 0;
};
// How long the reclaim's work counts as a reason to wait (lendpace::kRoomWaitS).
constexpr double kReclaimMaxS = 60;
inline Act decide(const State& s) {
#ifdef PICO_OLD_RULES
  return s.tiers > 0 ? Act::Tiers : Act::Wait;
#else
  const int64_t lack = s.groups ? std::max<int64_t>(s.lack, 1) : s.lack;
  if (lack <= 0) return Act::Wait;
  if ((s.change || s.owed > 0 || (!s.groups && s.imager)) && s.reclaim_s < kReclaimMaxS) return Act::Wait;
  if (s.sum) return Act::FirstAlone;
  if (s.tiers >= lack) return Act::Tiers;
  if (s.unsubmitted > 0 || s.running > 0) return Act::Wait;
  return Act::Refuse;
#endif
}
template <class L, class S, class T>
Act short_step(L&& lines, S&& state, T&& tiers) {
  if (lines()) return Act::Go;
  State st = state();
  Act a = decide(st);
  if (a == Act::Tiers && !tiers()) st.tiers = 0, a = decide(st);
  return a;
}
// A back-off blocks a give only while a give is asked.
inline bool give_blocked(int64_t goal_mib, int64_t cur_mib, bool backed_off) { return goal_mib < cur_mib && backed_off; }
// A queued request that no line fits is judged in the queue; it is never refused after tokens were sent.
inline bool judge_queued(bool resume, int64_t rows_asked, bool count_fits) {
#ifdef PICO_OLD_RULES
  return false;
#else
  return !resume && rows_asked > 0 && !count_fits;
#endif
}
inline int tier_groups(int engram, int engram_floor, bool engram_blocked, int set, bool set_blocked) {
  return (engram_blocked ? 0 : std::max(0, engram - engram_floor)) + (set_blocked ? 0 : set);
}
struct Flight {
  uint64_t session = 0;
  bool parked = false, waits_room = false, begun = true;
  bool grows = false;
  bool lease = false;
};
inline Flight view(uint64_t session, bool parked, uint32_t wait_kind, bool begun, bool line, bool lease) {
  Flight f;
  f.session = session, f.parked = parked, f.begun = begun, f.lease = lease;
  f.waits_room = wait_kind != fe::kWaitNone, f.grows = wait_kind == fe::kWaitPool && line;
  return f;
}
// A flight that moves: begun, not parked and not waiting for memory.
inline bool moves(const Flight& f) { return f.begun && !f.parked && !(f.waits_room && !f.grows); }
// An unbegun request that holds a lease: a reason to wait only while a begun flight moves.
inline Flight queued_view(uint64_t session, bool waits, bool any_moves) {
  return view(session, false, waits && !any_moves ? (uint32_t)fe::kWaitSlot : (uint32_t)fe::kWaitNone, false, false, true);
}
enum class Idle { Start, TooLong, Refuse, Again };
// An idle engine's answer to a request that no line fits: refused (503), or asked again while a tier gives.
inline Idle idle_answer(bool fits, int64_t rows_asked, Act a) {
  if (fits) return Idle::Start;
  if (rows_asked <= 0) return Idle::TooLong;
  return a == Act::Refuse ? Idle::Refuse : Idle::Again;
}
// The fork base of a request asked again: `was` before the rescue let it go, `now` after; it keeps its base.
inline uint64_t base_after(Idle a, uint64_t was, uint64_t now) { return a == Idle::Again ? was : now; }
// After a busy answer with nothing moving, the idle holder's conversation is let go.
inline std::vector<int> lines_to_detach(const std::vector<bool>& idle, int busy_line) {
  if (busy_line < 0 || busy_line >= (int)idle.size() || !idle[(size_t)busy_line]) return {};
  return {busy_line};
}
inline int others_running(const std::vector<Flight>& fl, uint64_t sid, bool groups) {
  int n = 0;
  for (const Flight& f : fl) {
    if (sid != 0 && f.session == sid) continue;
#ifndef PICO_OLD_RULES
    if (f.parked || (f.waits_room && !f.grows)) continue;
    if (!f.begun && !f.lease) continue;
    if (groups && !f.lease) continue;  // text frees no group room
#endif
    ++n;
  }
  return n;
}

}  // namespace imgroom
