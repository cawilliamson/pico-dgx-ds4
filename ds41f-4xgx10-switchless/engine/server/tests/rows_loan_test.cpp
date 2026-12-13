// server/rows_loan.h: when the lent prefill row set is asked for and when it is left alone. Tables of cases, and a simulation of the first
// real agent load (measured on four GB10: the store full, 2,243 numbers free with the set out, a decoding run every 0.3 s whose
// bookmark room is asked of give_back, a take landing 1.40 s after its ask, a return 0.83 s after it is forced).
//   rows_loan_test          the policy: every row ok, the simulation takes the set 0 times after it went back
//   rows_loan_test --old    the policy before it (free groups against two marks, the set first to give way, nothing remembered after a
//                           return): the RED run. The simulation shows the cycle that was measured (897 takes in 40.4 min) and the rows
//                           that name the old faults fail.
// Host only.
#include <array>
#include <cstdio>
#include <cstring>

#include "../rows_loan.h"

using rowsloan::Act;
using rowsloan::State;
using rowsloan::Why;

namespace {
int fails = 0;
bool old = false;

constexpr int64_t kGroup = 64, kSet = 23 * kGroup;

// The policy before: ask at the set's groups plus 8 free and the cut clear, whatever the reservations and whatever just happened.
Act decide_old(const State& s, int64_t free_numbers) {
  if (!s.enabled || s.change_active || s.held > 0) return Act::Keep;
  if (s.backoff || !s.cut_free) return Act::Keep;
  return free_numbers / kGroup >= s.set / kGroup + 8 ? Act::Ask : Act::Keep;
}

void check(const char* what, bool ok) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
void row(const char* what, const State& s, Act want, int64_t free_numbers = 1 << 20) {
  const Act got = old ? decide_old(s, free_numbers) : rowsloan::decide(s);
  check(what, got == want);
}

State base() {
  State s;
  s.enabled = true, s.set = kSet, s.ready = 9000, s.keep = 556, s.cut_free = true;
  return s;
}

// The measured load. `ask`: what each run asks of give_back (its bookmarks' numbers and the margin); `gaps`: no run is in flight at the policy's
// tick (the worst case for the count: nothing but the count keeps the set out). Returns takes after the start.
struct SimOut {
  int takes = 0, returns = 0;
};
SimOut simulate(int64_t ask, bool gaps, double seconds) {
  const int64_t free_out = 2243, unheld = 334, high = 556;  // numbers: free with the set out, the lines' reservations, the store's high mark
  const double take_s = 1.40, return_s = 0.83, run_s = 0.3;
  bool held = true;                 // taken at the start
  double change_until = -1;         // a change of the tenant in flight until then
  bool taking = false;
  rowsloan::Cool cool;
  rowsloan::AskPeak peak;
  cool.taken(0);
  SimOut out;
  double next_tick = 1.0, next_run = run_s;
  for (double t = 0; t < seconds;) {
    const double step = std::min(next_tick, next_run);
    t = step;
    if (change_until >= 0 && t >= change_until) {  // the change lands
      held = taking;
      if (taking) cool.taken(t);
      change_until = -1;
    }
    if (t >= next_run) {  // a decoding run begins: its bookmark room
      next_run += run_s;
      peak.note(t, ask);
      const int64_t spare = (held ? free_out - kSet : free_out) - unheld;
      // nothing is clean and no idle line is left in this load: a short consumer has only the set to ask back
      if (held && change_until < 0 && spare < ask) {
        ++out.returns;
        taking = false, change_until = t + return_s;
        cool.forced(t);
      }
    }
    if (t >= next_tick) {  // the policy's tick
      next_tick += 1.0;
      State s;
      s.enabled = true, s.set = kSet, s.held = held ? 23 : 0, s.change_active = change_until >= 0;
      s.run_in_flight = !gaps;
      s.ready = free_out - unheld;                       // the set is out when this matters; no cache at rest in this load
      s.keep = rowsloan::keep_of(high, peak.peak(t));
      s.cut_free = free_out >= kSet + unheld;            // Model::pool_top_free's count
      s.cooling = cool.cooling(t);
      const Act a = old ? decide_old(s, free_out) : rowsloan::decide(s);
      if (a == Act::Ask) {
        ++out.takes;
        taking = true, change_until = t + take_s;
      }
    }
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  old = argc > 1 && !std::strcmp(argv[1], "--old");
  State s;
  // ---- decide
  s = base();
  row("out, room, the cut clear, no run in flight: ask", s, Act::Ask);
  s = base(), s.enabled = false;
  row("no second set configured: keep", s, Act::Keep);
  s = base(), s.change_active = true;
  row("a change of a tenant in flight: keep", s, Act::Keep);
  s = base(), s.backoff = true;
  row("the last ask failed, not repeated yet: keep", s, Act::Keep);
  s = base(), s.cut_free = false;
  row("the take's cut cannot be cleared: keep", s, Act::Keep);
  s = base(), s.held = 23, s.ready = 0;
  row("held and the pool short: the policy keeps it (only a consumer sends it back)", s, Act::Keep);
  s = base(), s.ready = kSet + 556;
  row("ready exactly the set plus keep: ask", s, Act::Ask);
  // the rows that name the old faults (RED with --old)
  s = base(), s.ready = kSet + 555;
  row("39 groups free, but ready one under the set plus keep (the reservations own the rest): keep", s, Act::Keep, 39 * kGroup);
  s = base(), s.keep = rowsloan::keep_of(556, 1300), s.ready = kSet + 1299;
  row("a consumer asked for 1,300 numbers five minutes ago, the take would leave 1,299: keep", s, Act::Keep, 48 * kGroup);
  s = base(), s.cooling = true;
  row("a consumer took the set back a moment ago, memory is free again: keep (the cool-off)", s, Act::Keep, 48 * kGroup);
  s = base(), s.run_in_flight = true;
  row("a decoding run is in flight: no take begins (it would pause the run)", s, Act::Keep, 48 * kGroup);
  // ---- the order of giving way for a consumer that would otherwise wait (give_order): the set is last
  {
    using rowsloan::Tier;
    const std::array<Tier, 3> order = old ? std::array<Tier, 3>{Tier::RowSet, Tier::Window, Tier::Engram} : rowsloan::give_order();
    // what goes first, given what can still give
    auto first = [&](bool window_unused, bool engram_above_floor, bool set_held) {
      for (const Tier t : order)
        if (t == Tier::Window ? window_unused : t == Tier::Engram ? engram_above_floor : set_held) return (int)t;
      return -1;
    };
    check("a window nobody needs is open, the Engram cache above its floor, the set held: the window goes", first(true, true, true) == (int)Tier::Window);
    check("no window to close, the Engram cache above its floor, the set held: the Engram cache gives a group, the set stays",
          first(false, true, true) == (int)Tier::Engram);
    check("no window to close, the Engram cache at its floor: only then the set goes back", first(false, false, true) == (int)Tier::RowSet);
    check("nothing left to give: the request waits", first(false, false, false) == -1);
    // a consumer asks again and again: four Engram groups above the floor and one window go before the set does
    int window = 1, engram = 4, gone_before_set = 0;
    bool set = true;
    for (int ask = 0; ask < 8 && set; ++ask) {
      const int t = first(window > 0, engram > 0, set);
      if (t == (int)Tier::Window) --window, ++gone_before_set;
      else if (t == (int)Tier::Engram) --engram, ++gone_before_set;
      else if (t == (int)Tier::RowSet) set = false;
    }
    check("a consumer that stays short: the window and the Engram cache's four groups give way before the set", gone_before_set == 5 && !set);
  }
  // ---- why: the reason that is logged
  if (!old) {
    auto w = [&](const char* what, const State& st, Why want) { check(what, rowsloan::why(st) == want); };
    s = base();
    w("why: every condition holds", s, Why::CanAsk);
    s = base(), s.enabled = false;
    w("why: off", s, Why::Off);
    s = base(), s.change_active = true;
    w("why: a change in flight", s, Why::Changing);
    s = base(), s.held = 23;
    w("why: held", s, Why::Held);
    s = base(), s.held = 23, s.going_back = true, s.in_use = true;
    w("why: held, asked back, a prompt reads on it", s, Why::HeldGoing);
    s = base(), s.backoff = true;
    w("why: the last ask failed", s, Why::WaitBackoff);
    s = base(), s.cooling = true;
    w("why: the cool-off", s, Why::WaitCool);
    s = base(), s.ready = kSet;
    w("why: ready under the set plus keep", s, Why::WaitRoom);
    s = base(), s.cut_free = false;
    w("why: the cut", s, Why::WaitCut);
    s = base(), s.run_in_flight = true;
    w("why: a run in flight", s, Why::WaitRun);
    check("a start that made no set sets the backoff (a held or a disabled loan does not)",
          rowsloan::start_backoff(true, 0) && !rowsloan::start_backoff(true, 23) && !rowsloan::start_backoff(false, 0));
    // ---- the cool-off
    rowsloan::Cool c;
    c.taken(0);
    c.forced(1000);
    check("cool-off: the first time 60 s", c.len == 60 && c.cooling(1059) && !c.cooling(1060));
    c.taken(1060), c.forced(1070);
    check("cool-off: taken back again after a hold of 10 s: 120 s", c.len == 120 && c.cooling(1189) && !c.cooling(1190));
    for (int i = 0; i < 6; ++i) c.taken(c.until), c.forced(c.until + 1);
    check("cool-off: doubling stops at 15 min", c.len == 900);
    c.taken(c.until), c.forced(c.until + 901);
    check("cool-off: a hold that outlived its cool-off: back to 60 s", c.len == 60);
    // ---- the largest ask of the last ten minutes
    rowsloan::AskPeak p;
    p.note(0, 100), p.note(10, 1300), p.note(20, 200);
    check("ask peak: the largest of the window", p.peak(30) == 1300);
    check("ask peak: the largest ask leaves the window after ten minutes, the next largest stays", p.peak(611) == 200);
    check("ask peak: nothing asked for ten minutes: 0", p.peak(1300) == 0);
    check("keep: the larger of the store's high mark and the peak", rowsloan::keep_of(556, 0) == 556 && rowsloan::keep_of(556, 1300) == 1300);
  }
  // ---- the simulation of the measured load: 40 minutes
  {
    const SimOut a = simulate(1300, false, 2400);
    std::printf("     the measured load, runs back to back, each asking 1,300 numbers: %d takes after the start, %d returns\n", a.takes, a.returns);
    check("the measured load: the set goes back once and is not taken again (measured before: 897 takes in 40.4 min)", a.takes == 0 && a.returns == 1);
    const SimOut b = simulate(1300, true, 2400);
    std::printf("     the same with no run in flight at the policy's ticks: %d takes, %d returns\n", b.takes, b.returns);
    check("the same with gaps between the runs: the count alone keeps the set out", b.takes == 0 && b.returns == 1);
    const SimOut c = simulate(200, true, 2400);
    std::printf("     runs asking 200 numbers: %d takes, %d returns\n", c.takes, c.returns);
    check("small asks: the set is never sent back", c.takes == 0 && c.returns == 0);
  }
  std::printf("%s rows_loan_test (%s): %d failed\n", fails ? "FAIL" : "PASS", old ? "the old policy" : "the policy", fails);
  return fails ? 1 : 0;
}
