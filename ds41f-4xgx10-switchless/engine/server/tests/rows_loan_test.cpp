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
#include <string>

#include "../img_room.h"
#include "../lend_pace.h"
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
  {
    using imgroom::Act;
    using imgroom::Take;
    imgroom::State s;
    s.take = Take::Rows, s.lack = 576;
    check("nothing can give and nothing runs: refused (503), not left waiting", imgroom::decide(s) == Act::Refuse);
    s.change = true;
    check("a tenant's change under way (a tier giving): it waits", imgroom::decide(s) == Act::Wait);
    s.change = false, s.lack = 1472, s.tiers = 1472;
    check("the tiers cover the lack: they give", imgroom::decide(s) == Act::Tiers);
    s.lack = 1920;
    check("the tiers would not make it fit: they stay (text keeps its 16K passes), and the take is refused", imgroom::decide(s) == Act::Refuse);
    s.tiers = 0, s.running = 1;
    check("another request runs: it waits", imgroom::decide(s) == Act::Wait);
    const std::vector<imgroom::Flight> fl = {imgroom::view(7, false, fe::kWaitNone, true, false, false), imgroom::view(8, true, fe::kWaitNone, true, false, false),
                                             imgroom::view(9, false, fe::kWaitWindow, true, false, false), imgroom::view(10, false, fe::kWaitNone, false, false, false)};
    check("of four flights only one other runs (not its own, not parked, not waiting for a window, not a read not begun)",
          imgroom::others_running(fl, 7, false) == 0 && imgroom::others_running(fl, 1, false) == 1);
  }
  {
    using imgroom::Act;
    using imgroom::Take;
    {
      imgroom::State s;
      s.take = Take::Lease, s.lack = 576, s.sum = true;
      check("M1, the sum is short of numbers, the first ask alone: FirstAlone [Refuse]", imgroom::decide(s) == Act::FirstAlone);
    }
    {
      bool sent = false;
      imgroom::State st;
      st.take = Take::Rows, st.lack = 1920, st.tiers = 1472;
      const Act a = imgroom::short_step([] { return false; }, [&] { return st; }, [&] { sent = true; return true; });
      check("M2, the tiers cannot cover, none is asked: Refuse and !sent [sent]", a == Act::Refuse && !sent);
    }
    {
      imgroom::State s;
      s.take = Take::Areas, s.groups = true, s.lack = 3, s.unsubmitted = 9ull << 20;
      check("S1, the areas wait beside another's lease: Wait [Refuse]", imgroom::decide(s) == Act::Wait);
    }
    {  // a grow that fits gives nothing away
      imgroom::State s;
      s.take = Take::Lease, s.lack = 0, s.tiers = 64;
      check("S3, a grow that fits gives nothing away: Wait [Tiers]", imgroom::decide(s) == Act::Wait);
    }
    {  // text frees no group room
      check("S4, text frees no group room: others_running(text, groups) == 0, with lease 1 [1]",
            imgroom::others_running({imgroom::view(7, false, 0, true, true, false)}, 0, true) == 0 &&
                imgroom::others_running({imgroom::view(7, false, 0, true, true, true)}, 0, true) == 1);
    }
    {  // owed groups are the reclaim at work
      imgroom::State s;
      s.take = Take::Lease, s.groups = true, s.lack = 2, s.owed = 2;
      check("S4, owed groups are the reclaim at work: Wait [Refuse]", imgroom::decide(s) == Act::Wait);
    }
    {
      imgroom::State s;
      s.take = Take::Rows, s.lack = 100, s.imager = true;
      check("text's rule, the imager still copies: Wait [Refuse]", imgroom::decide(s) == Act::Wait);
    }
    {
      check("S2, a decoder waiting to grow counts: kWaitPool on a line 1 [0]",
            imgroom::others_running({imgroom::view(9, false, fe::kWaitPool, true, true, false)}, 0, false) == 1);
      check("S2, one waiting for a window does not: 0",
            imgroom::others_running({imgroom::view(9, false, fe::kWaitWindow, true, true, false)}, 0, false) == 0);
      check("S2, one waiting for numbers with no line does not: 0",
            imgroom::others_running({imgroom::view(9, false, fe::kWaitPool, true, false, false)}, 0, false) == 0);
    }
    {  // a backed-off tier counts nothing
      check("S5, a backed-off tier counts nothing: tier_groups(5,2,true,23,false) == 23, (5,2,false,23,true) == 3 [26]",
            imgroom::tier_groups(5, 2, true, 23, false) == 23 && imgroom::tier_groups(5, 2, false, 23, true) == 3);
    }
    {
      const int r = rowsloan::tiers_give(false, [] { return false; }, [] { return false; }, [] { return true; }, [] { return true; });
      check("S5, the row set is asked when the Engram cache cannot give: 2 [0]", r == 2);
    }
    {
      imgroom::State st;
      st.take = Take::Lease, st.lack = 64, st.tiers = 64;
      const Act a = imgroom::short_step([] { return false; }, [&] { return st; }, [] { return false; });
      check("S5, counted tiers that cannot act, refused: Refuse [Tiers]", a == Act::Refuse);
    }
  }
  {
    using imgroom::Act;
    using imgroom::Take;
    const char* an[] = {"Go", "Wait", "FirstAlone", "Tiers", "Refuse"};
    {
      imgroom::State s;
      s.take = Take::Lease, s.groups = true, s.lack = -7, s.sum = true;
      std::printf("     a no-room answer, lack -7, a sum: %s\n", an[(int)imgroom::decide(s)]);
      check("red: a no-room answer with a lack the server counts under 1 still falls to the first ask: FirstAlone [Wait]", imgroom::decide(s) == Act::FirstAlone);
      imgroom::State a;
      a.take = Take::Areas, a.groups = true, a.lack = 0;
      std::printf("     the areas' no-room answer, lack 0: %s\n", an[(int)imgroom::decide(a)]);
      check("red: ... and is refused when nothing will free it: Refuse [Wait]", imgroom::decide(a) == Act::Refuse);
    }
    std::printf("     judge_queued(false, 751, false): %d\n", (int)imgroom::judge_queued(false, 751, false));
    check("red: a queued image request no line fits is judged: true [false]", imgroom::judge_queued(false, 751, false));
    check("a resumed read is not judged in the queue (never refused): false", !imgroom::judge_queued(true, 751, false));
    check("a text request (rows 0) is not judged: false", !imgroom::judge_queued(false, 0, false));
    check("a request the count fits is not judged: false", !imgroom::judge_queued(false, 751, true));
    std::printf("     give_blocked(2048, 1024, true): %d\n", (int)imgroom::give_blocked(2048, 1024, true));
    check("red: a failed grow blocks no give: false [true]", !imgroom::give_blocked(2048, 1024, true));
    check("a failed give blocks the give: true", imgroom::give_blocked(512, 1024, true));
    std::printf("     others_running(a queued request with a lease, groups): %d\n", imgroom::others_running({imgroom::view(7, false, 0, false, false, true)}, 0, true));
    check("red: a queued request counts through its lease: 1 [0]", imgroom::others_running({imgroom::view(7, false, 0, false, false, true)}, 0, true) == 1);
    check("a queued request without a lease does not: 0", imgroom::others_running({imgroom::view(7, false, 0, false, false, false)}, 0, true) == 0);
    check("a queued request waiting for a line does not: 0", imgroom::others_running({imgroom::view(7, false, fe::kWaitSlot, false, false, true)}, 0, true) == 0);
  }
  {
    using imgroom::Act;
    using imgroom::Idle;
    using imgroom::Take;
    const char* an[] = {"Go", "Wait", "FirstAlone", "Tiers", "Refuse"};
    const char* in[] = {"Start", "TooLong", "Refuse", "Again"};
    {
      imgroom::State s;
      s.take = Take::Lease, s.groups = true, s.lack = 2, s.owed = 2, s.reclaim_s = 61;
      std::printf("     owed groups 61 s: %s\n", an[(int)imgroom::decide(s)]);
      check("red: owed groups that do not settle are no reason to wait for ever: Refuse [Wait]", imgroom::decide(s) == Act::Refuse);
      s.reclaim_s = 10;
      check("owed groups 10 s: Wait", imgroom::decide(s) == Act::Wait);
    }
    {
      imgroom::State s;
      s.take = Take::Rows, s.lack = 100, s.imager = true, s.reclaim_s = 61;
      std::printf("     the imager 61 s: %s\n", an[(int)imgroom::decide(s)]);
      check("red: the imager at work for over a minute holds no image take: Refuse [Wait]", imgroom::decide(s) == Act::Refuse);
    }
    {
      imgroom::State s;
      s.take = Take::Areas, s.lack = 64, s.change = true, s.reclaim_s = 61;
      std::printf("     a change 61 s: %s\n", an[(int)imgroom::decide(s)]);
      check("red: a change in flight for over a minute: Refuse [Wait]", imgroom::decide(s) == Act::Refuse);
    }
    std::printf("     others_running(queued_view(7, true, false), numbers): %d; groups: %d\n",
                imgroom::others_running({imgroom::queued_view(7, true, false)}, 0, false), imgroom::others_running({imgroom::queued_view(7, true, false)}, 0, true));
    check("red: a request waiting in the queue counts only while a flight moves: 0 [1]", imgroom::others_running({imgroom::queued_view(7, true, false)}, 0, false) == 0);
    check("red: ... for a lease's room too: 0 [1]", imgroom::others_running({imgroom::queued_view(7, true, false)}, 0, true) == 0);
    check("a waiting queued request while a flight moves: 1", imgroom::others_running({imgroom::queued_view(7, true, true)}, 0, false) == 1);
    check("a queued request that does not wait: 1", imgroom::others_running({imgroom::queued_view(7, false, false)}, 0, false) == 1);
    std::printf("     idle_answer(false, 751, Tiers): %s; (false, 751, Refuse): %s\n", in[(int)imgroom::idle_answer(false, 751, Act::Tiers)],
                in[(int)imgroom::idle_answer(false, 751, Act::Refuse)]);
    check("red: an idle engine answers an image request by the image decision: Again [TooLong]", imgroom::idle_answer(false, 751, Act::Tiers) == Idle::Again);
    check("red: ... and refuses it 503 when nothing will give: Refuse [TooLong]", imgroom::idle_answer(false, 751, Act::Refuse) == Idle::Refuse);
    check("a text request no line fits: TooLong", imgroom::idle_answer(false, 0, Act::Refuse) == Idle::TooLong);
    check("a request that fits: Start", imgroom::idle_answer(true, 751, Act::Refuse) == Idle::Start);
    std::printf("     base_after(Again, 7, 0): %d\n", (int)imgroom::base_after(Idle::Again, 7, 0));
    check("red: a fork asked again keeps its base: 7 [0, read cold]", imgroom::base_after(Idle::Again, 7, 0) == 7);
    check("one that starts cold has none, one whose base fits keeps it", imgroom::base_after(Idle::Start, 7, 0) == 0 && imgroom::base_after(Idle::Start, 7, 7) == 7);
    check("moves: a parked flight, a reader waiting for room, an unbegun one: false; a decoder waiting to grow: true",
          !imgroom::moves(imgroom::view(1, true, fe::kWaitNone, true, true, false)) && !imgroom::moves(imgroom::view(2, false, fe::kWaitPool, true, false, false)) &&
              !imgroom::moves(imgroom::view(3, false, fe::kWaitNone, false, false, false)) && imgroom::moves(imgroom::view(4, false, fe::kWaitPool, true, true, false)));
  }
  {
    const std::vector<bool> idle = {true, true, false, true};
    const auto str = [](const std::vector<int>& v) { std::string o = "{"; for (int x : v) o += (o.size() > 1 ? "," : "") + std::to_string(x); return o + "}"; };
    std::printf("     lines_to_detach(idle, 1): %s; (idle, 2): %s; (idle, -1): %s\n", str(imgroom::lines_to_detach(idle, 1)).c_str(),
                str(imgroom::lines_to_detach(idle, 2)).c_str(), str(imgroom::lines_to_detach(idle, -1)).c_str());
    check("red: only the line the busy answer named lets go: {1} [{0, 1, 3}]", imgroom::lines_to_detach(idle, 1) == std::vector<int>{1});
    check("red: a line a request holds stays: {} [{0, 1, 3}]", imgroom::lines_to_detach(idle, 2).empty());
    check("red: no line named, none let go: {} [{0, 1, 3}]", imgroom::lines_to_detach(idle, -1).empty());
  }
  {
    const auto asks = [](bool reader_ends_at_30) {
      double next = 0;
      int n = 0;
      bool used = reader_ends_at_30;
      for (int sec = 0; sec < 60; ++sec) {
        const bool in_use = reader_ends_at_30 && sec < 30;
        if (rowsloan::came_free(true, used, in_use)) {
          used = false;
          if (lendpace::room_waits(sec, next)) next = 0;
        }
        if (sec >= next) ++n, next = lendpace::room_retry_at(sec, false);
      }
      return n;
    };
    const int idle = asks(false), reader = asks(true);
    std::printf("     asks in a minute: the set idle %d, a reader ending at 30 s %d\n", idle, reader);
    check("red: the set held and idle: the waiting image grow asks once in a minute: 1 [60]", idle == 1);
    check("red: a reader on the set ends at 30 s: one more ask, then no other: 2 [31]", reader == 2);
    check("a set that is not held never comes free", !rowsloan::came_free(false, true, false));
    double next = 0;
    int busy = 0;
    for (int sec = 0; sec < 60; ++sec) {
      if (rowsloan::came_free(true, false, false) && lendpace::room_waits(sec, next)) next = 0;
      if (sec >= next) ++busy, next = sec + lendpace::busy_delay(busy);
    }
    std::printf("     busy answers in a minute: %d\n", busy);
    check("red: a busy grow backs off: 6 asks in a minute [59]", busy == 6);
  }
  std::printf("%s rows_loan_test (%s): %d failed\n", fails ? "FAIL" : "PASS", old ? "the old policy" : "the policy", fails);
  return fails ? 1 : 0;
}
