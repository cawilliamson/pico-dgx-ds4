// server/lease_table.h: the leases as one state machine. A randomized run over every event the
// server feeds it (stage, growth, final, zero close, over-max, SUBMIT and its looks while it waits, read end, request end, a dead
// connection, grants of random sizes, the helper down, reconcile, the clock), asserting after each event:
//   - a lease ends exactly once: one terminal frame (or none, for a dead connection), and no frame of it after that
//   - the tables agree (Table::consistent): ids, live, the book and the reader's E
//   - what is granted never exceeds what tenant 2 lends at the grant
//   - a SUBMIT waiting for its lease always progresses: each look either admits it, ends it (no lease, charge bug), or finds its lease
//     live; once its lease ends the next look ends it
//   - every refusal is a terminal kStagedRefused that maps to 413 or 503
//   - once every lease has ended: the book holds nothing (want 0, held 0), nothing may encode
// (The limits' order is the limiter's: memlimit_test. The capability Caps.lease_max_bytes > 0 and an engine without leases answering a
// kStage at once: lease_test.) Seeded, deterministic; the leaks it guards against (an over-max re-stage leaving its lease, a SUBMIT
// with none waiting forever, a dead connection's E kept) fail it. Exit code: the number of failed lines.
#include <cstdio>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../lease_table.h"

namespace {
int fails = 0;
int checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++fails;
    if (fails <= 20) std::printf("FAIL %s\n", what.c_str());
  }
}
constexpr uint64_t MiB = 1ull << 20;
}  // namespace

int main() {
  const uint64_t kMax = 1434 * MiB, kWindow = 2 * 9216 * 588;
  for (uint64_t seed = 1; seed <= 200; ++seed) {
    std::mt19937_64 rng(seed);
    auto rnd = [&](uint64_t n) { return n ? rng() % n : 0; };
    lease::Table t(kMax, 120.0);
    double now = 0;
    std::map<uint64_t, int> terminal;            // id -> terminal frames said
    std::set<uint64_t> ended_seen;               // ids the table ended
    std::map<std::pair<uint64_t, uint64_t>, bool> waiting;  // (conn, req) -> a SUBMIT waits (true)
    std::set<std::pair<uint64_t, uint64_t>> going;          // admitted
    uint64_t lent = 0;
    auto take = [&](const char* ev) {
      for (const lease::Effect& e : t.take_effects()) {
        if (e.kind != lease::Effect::kFrame) continue;
        if (e.id && ended_seen.count(e.id)) check(false, std::string(ev) + ": a frame after the lease ended");
        if (e.terminal) {
          if (e.id) ++terminal[e.id];
          going.erase(std::make_pair(e.conn, e.req));  // its lease ended (refused, closed, reconciled, the clock): it is no admitted request
          waiting.erase(std::make_pair(e.conn, e.req));  // of the test's any more; a later stage of the same (conn, req) is a new lease
          if (e.st.state == fe::kStagedRefused) check(lease::http_of(e.st) == 413 || lease::http_of(e.st) == 503, "a refusal maps to 413 or 503");
          if (lease::refusal(e.why)) check(e.st.state == fe::kStagedRefused, "a refusal's terminal frame is kStagedRefused");
        }
      }
      for (const uint64_t id : t.ended()) {
        if (!ended_seen.count(id)) ended_seen.insert(id);
        check(terminal[id] <= 1, std::string(ev) + ": at most one terminal frame for a lease");
      }
      std::string why;
      check(t.consistent(&why), std::string(ev) + ": the tables agree: " + why);
    };
    for (int step = 0; step < 400; ++step) {
      now += 0.5 * (double)rnd(10);
      const uint64_t conn = 1 + rnd(3), req = 1 + rnd(6);
      const auto k = std::make_pair(conn, req);
      switch (rnd(12)) {
        case 0: case 1: case 2: {  // a stage: grow, final, or a size over the largest lease now and then
          const bool over = rnd(15) == 0;
          const lease::Size s{over ? kMax : (1 + rnd(200)) * MiB, rnd(2) ? kWindow : (1 + rnd(20)) * MiB, rnd(50) * MiB};
          t.stage(conn, req, s, rnd(2) == 0, now);
          take("stage");
          break;
        }
        case 3:  // the front-end closes it (a zero kStage)
          t.stage(conn, req, lease::Size{}, false, now);
          take("close");
          break;
        case 4: case 5: {  // its SUBMIT, or a look at it while it waits
          const lease::Admit a = t.admit(conn, req, true, kWindow, rnd(4) != 0);
          if (a == lease::Admit::Go) going.insert(k), waiting.erase(k);
          else if (a == lease::Admit::Wait) {
            check(t.has(conn, req), "a SUBMIT that waits has a live lease");
            waiting[k] = true;
          } else {  // ended: no lease, a charge bug, or its E too small: the request ends (DONE), and with it any lease left
            waiting.erase(k), going.erase(k);
            t.request_end(conn, req);
          }
          take("admit");
          break;
        }
        case 6:  // a read's end changes nothing: an admitted request's lease holds its E to its DONE
          if (going.count(k) && !t.has(conn, req)) going.erase(k);  // its lease ended otherwise (the front-end's reconcile)
          else if (going.count(k)) check(t.any_may_encode() && t.e_of(conn, req) > 0, "an admitted request's lease, its E and its encoding hold to its end");
          take("read end");
          break;
        case 7:  // the request's DONE
          t.request_end(conn, req);
          going.erase(k), waiting.erase(k);
          take("request end");
          break;
        case 8:
          if (rnd(6) == 0) {
            t.conn_dead(conn);
            for (auto it = waiting.begin(); it != waiting.end();) it = it->first.first == conn ? waiting.erase(it) : std::next(it);
            for (auto it = going.begin(); it != going.end();) it = it->first == conn ? going.erase(it) : std::next(it);
            take("dead");
          }
          break;
        case 9:
          lent = rnd(3000) * MiB;
          {
            const uint64_t held0 = t.book().held_bytes();
            t.grant(lent);
            take("grant");
            // a grant adds only within what tenant 2 lends (what was held before may be more: lent may have shrunk)
            check(t.book().held_bytes() == held0 || t.book().held_bytes() <= lent, "a grant never takes past what tenant 2 lends");
          }
          break;
        case 10:
          if (rnd(8) == 0) t.unavailable(now + lease::kUnavailableAfterS);  // every ask waiting by then: refused
          else {
            std::vector<uint64_t> keep;
            for (uint64_t r = 1; r <= 6; ++r)
              if (rnd(3)) keep.push_back(r);
            t.reconcile(conn, keep, now);
          }
          take("unavailable / reconcile");
          break;
        default:
          t.tick(now);
          take("tick");
          break;
      }
      // every waiting SUBMIT progresses at its next look: its lease live, or it ends
      for (auto it = waiting.begin(); it != waiting.end();) {
        if (!t.has(it->first.first, it->first.second)) {
          const lease::Admit a = t.admit(it->first.first, it->first.second, true, kWindow, true);
          check(a == lease::Admit::NoLease, "a waiting SUBMIT whose lease ended ends at its next look");
          it = waiting.erase(it);
        } else {
          ++it;
        }
      }
    }
    // the end: every request ends, every connection goes
    for (uint64_t c = 1; c <= 3; ++c)
      for (uint64_t r = 1; r <= 6; ++r) t.request_end(c, r);
    take("all ended");
    now += 1000;
    t.tick(now);
    take("the clock");
    for (uint64_t c = 1; c <= 3; ++c) t.conn_dead(c);
    take("all gone");
    check(t.open() == 0 && t.book().want_bytes() == 0 && t.book().held_bytes() == 0 && !t.any_may_encode(),
          "every lease ended: nothing held, nothing wanted, nothing may encode (seed " + std::to_string(seed) + ")");
    for (const auto& kv : terminal) check(kv.second <= 1, "a lease's terminal frames: at most one");
  }
  // the leaks, one by one: each is a plain sequence
  {
    lease::Table t(kMax);
    t.stage(1, 7, {100 * MiB, 10 * MiB, 0}, false, 0);
    t.grant(200 * MiB);
    t.stage(1, 7, {kMax, 10 * MiB, 0}, true, 1);  // over the largest lease: refused, the lease ends
    bool refused = false;
    for (const lease::Effect& e : t.take_effects())
      if (e.kind == lease::Effect::kFrame && e.terminal && e.st.state == fe::kStagedRefused && lease::http_of(e.st) == 413) refused = true;
    check(refused && !t.has(1, 7) && t.book().held_bytes() == 0, "an over-max growth refuses (413) and ends the lease");
    check(t.admit(1, 7, true, kWindow, true) == lease::Admit::NoLease, "its SUBMIT then finds no lease and ends at once");
  }
  {
    lease::Table t(kMax);
    t.stage(2, 9, {4 * MiB, kWindow, 0}, true, 0);
    t.grant(100 * MiB);
    check(t.e_of(2, 9) == kWindow, "a granted lease's E is the reader's");
    t.conn_dead(2);
    check(t.e_of(2, 9) == 0 && !t.has(2, 9), "a dead connection's leases end and their E goes");
  }
  {
    lease::Table t(kMax, 120.0);
    t.stage(3, 1, {4 * MiB, 10 * MiB, 0}, true, 0);
    t.tick(119);
    check(t.has(3, 1), "a lease with no SUBMIT yet stays inside the bound");
    t.tick(121);
    check(!t.has(3, 1), "a lease whose SUBMIT never came ends after 120 s");
  }
  {  // the reconcile's grace (as agreed with the front-end): a lease ends only when the front-end's list left it out TWICE in a row
    lease::Table t(kMax);
    t.stage(4, 1, {4 * MiB, 10 * MiB, 0}, false, 0);
    t.reconcile(4, {}, 0);
    check(t.has(4, 1), "left out of one list: kept (a frame may be in flight)");
    t.reconcile(4, {1}, 0);
    t.reconcile(4, {}, 0);
    check(t.has(4, 1), "listed between: the count starts again");
    t.reconcile(4, {}, 0);
    check(!t.has(4, 1), "left out of two lists in a row: ended");
  }
  {  // the front-end waits up to 900 s for a grant (STAGE_WAIT_MAX) and lists its open leases every 5 s; the no-SUBMIT bound counts from
     // the last list that named the lease, not from its first kStage (which would end a lease the front-end still waits on after 120 s)
    lease::Table t(kMax, 120.0);
    t.stage(5, 1, {4 * MiB, 10 * MiB, 0}, false, 0);
    for (double s = 5; s <= 400; s += 5) t.reconcile(5, {1}, s);
    t.tick(400);
    check(t.has(5, 1), "a lease the front-end keeps listing stays past 120 s with no SUBMIT (listed until 400 s)");
    t.tick(519);
    check(t.has(5, 1), "... and up to 120 s after the last list that named it");
    t.tick(521);
    check(!t.has(5, 1), "... and ends 120 s after the last list that named it (the front-end stopped listing it)");
    t.stage(5, 2, {4 * MiB, 10 * MiB, 0}, false, 600);
    t.reconcile(5, {}, 605);
    t.reconcile(5, {}, 610);
    check(!t.has(5, 2), "an empty list twice still ends a lease the front-end no longer holds (the grace)");
  }
  {  // the ended leases' ids are kept only as many as the checks need (else they grow for the engine's life)
    lease::Table t(kMax);
    for (uint64_t r = 1; r <= 10000; ++r) {
      t.stage(6, r, {1 * MiB, 1 * MiB, 0}, true, 0);
      t.stage(6, r, {}, false, 0);
      t.take_effects();
    }
    check(t.ended().size() <= lease::kEndedKept, "10,000 leases ended: at most kEndedKept of their ids kept");
  }
  {  // a planned stop: every open lease (granted or waiting, its request admitted or not) gets one terminal frame, closed
    lease::Table t(kMax);
    t.stage(8, 1, {4 * MiB, 10 * MiB, 0}, true, 0);
    t.grant(100 * MiB);
    t.stage(8, 2, {500 * MiB, 10 * MiB, 0}, false, 0);  // waits
    t.take_effects();
    t.stop();
    int closed = 0;
    for (const lease::Effect& e : t.take_effects())
      if (e.kind == lease::Effect::kFrame && e.terminal && e.st.state == fe::kStagedClosed) ++closed;
    check(closed == 2 && t.open() == 0, "a planned stop ends every open lease with one closed frame (" + std::to_string(closed) + " of 2)");
  }
  {  // a kStage pauses a decoding run as an arrival does when it is a growth a request waits on, whether what is lent covers it or
     // tenant 2 must grow for it; shrinks, closes, covered asks and asks queued behind a waiting one never stop anyone's decode
    lease::Table t(kMax);
    t.stage(10, 1, {32 * MiB, 10 * MiB, 0}, false, 0);
    t.grant(100 * MiB);  // held: 42 MiB
    t.take_effects();
    check(!t.stage_due(10, 1, {4 * MiB, 10 * MiB, 0}), "a shrink pauses no run");
    check(!t.stage_due(10, 1, {}), "a close pauses no run");
    check(!t.stage_due(10, 1, {32 * MiB, 10 * MiB, 0}), "an ask its grant already covers pauses no run");
    check(t.stage_due(10, 1, {40 * MiB, 10 * MiB, 0}), "a growth the store can grant now pauses the run");
    check(t.stage_due(10, 1, {200 * MiB, 10 * MiB, 0}), "a growth that needs tenant 2 to grow pauses the run too, as an arrival does");
    check(t.stage_due(10, 2, {4 * MiB, 10 * MiB, 0}), "a new lease's first ask that fits pauses the run");
    t.stage(10, 3, {80 * MiB, 10 * MiB, 0}, false, 0);  // waits: 42 + 90 > 100
    t.take_effects();
    check(!t.stage_due(10, 4, {4 * MiB, 10 * MiB, 0}), "an ask behind one that waits does not (it is granted after it)");
  }
  {  // a helper reported down refuses only asks that waited kDownS (5 s): a helper that recovered meanwhile is read again by then (the
     // side thread reads once a second and at once when asked), so an ask that came while the report was stale is granted, not 503
    lease::Table t(kMax);
    t.stage(9, 1, {4 * MiB, 10 * MiB, 0}, true, 100.0);  // waits (nothing lent)
    t.take_effects();
    t.unavailable(101.0);
    check(t.has(9, 1), "an ask 1 s old is not refused for a helper reported down");
    t.unavailable(105.5, 100.0);
    check(!t.has(9, 1), "an ask that waited past 5 s with the helper down as long: refused (503)");
    // an ask that has waited 30 s for tenant 2 to grow is not refused on a single down reading: the helper must have been down 5 s
    t.stage(9, 2, {4 * MiB, 10 * MiB, 0}, true, 200.0);
    t.take_effects();
    t.unavailable(230.0, 229.5);
    check(t.has(9, 2), "an ask 30 s old is not refused for a helper down 0.5 s (a single down reading)");
    t.unavailable(235.0, 229.5);
    check(!t.has(9, 2), "it is refused once the helper has been down 5 s");
  }
  {
    lease::Table t(kMax);
    t.stage(9, 1, {4 * MiB, 10 * MiB, 0}, true, 100.0);
    t.stage(9, 2, {4 * MiB, 10 * MiB, 0}, true, 101.0);
    t.take_effects();
    check(t.refuse_oldest() && !t.has(9, 1) && t.has(9, 2), "the oldest waiting ask is refused; the younger still waits");
    int http = 0;
    for (const lease::Effect& e : t.take_effects())
      if (e.kind == lease::Effect::kFrame && e.terminal) http = lease::http_of(e.st);
    check(http == 503, "its frame is kStagedRefused, unavailable: the front-end answers 503");
    check(t.refuse(9, 2) && !t.has(9, 2) && !t.refuse(9, 2) && !t.refuse_oldest(), "a named lease is refused once; nothing left to refuse");
  }
  {  // the reader's E is set before the granted frame is sent: a front-end that sends its SUBMIT as soon as it reads the grant finds it
     // readable (the effects are applied in their order: kSetE before kFrame)
    lease::Table t(kMax);
    t.stage(7, 1, {4 * MiB, 10 * MiB, 0}, true, 0);
    t.take_effects();
    t.grant(100 * MiB);
    int set_at = -1, frame_at = -1, i = 0;
    for (const lease::Effect& e : t.take_effects()) {
      if (e.kind == lease::Effect::kSetE && e.e > 0 && set_at < 0) set_at = i;
      if (e.kind == lease::Effect::kFrame && e.st.state == fe::kStagedGranted && frame_at < 0) frame_at = i;
      ++i;
    }
    check(set_at >= 0 && frame_at >= 0 && set_at < frame_at, "a grant sets the reader's E before its granted frame is sent");
  }
  {
    lease::Table t(kMax, 120.0);
    t.stage(3, 1, {3 * MiB, 0, 0}, false, 0);
    t.grant(8 * MiB);
    check(t.granted_unsubmitted(10) == 3 * MiB, "a lease granted, no SUBMIT yet, asked 10 s ago: its 3 MiB count");
    t.reconcile(3, {1}, 119);
    std::printf("     listed at 119, granted_unsubmitted(121): %llu MiB\n", (unsigned long long)(t.granted_unsubmitted(121) >> 20));
    check(t.granted_unsubmitted(121) == 0, "red: a lease the front-end only lists is no reason to wait 120 s after its last ask: 0 [3 MiB]");
    t.stage(3, 1, {2 * MiB, 0, 0}, false, 125);
    std::printf("     asked again at 125, granted_unsubmitted(130): %llu MiB\n", (unsigned long long)(t.granted_unsubmitted(130) >> 20));
    check(t.granted_unsubmitted(130) == 2 * MiB, "a new ask renews it: 2 MiB");
    t.stage(3, 1, {1 * MiB, 0, 0}, false, 899);
    std::printf("     asked again at 899, granted_unsubmitted(901): %llu MiB\n", (unsigned long long)(t.granted_unsubmitted(901) >> 20));
    check(t.granted_unsubmitted(901) == 0, "red: nor 900 s after its first, whatever it asks: 0 [1 MiB]");
    lease::Table u(kMax, 120.0);
    u.stage(3, 1, {3 * MiB, 0, 0}, false, 1);
    u.tick(100);
    u.grant(8 * MiB);
    std::printf("     waited until 100, granted_unsubmitted(150): %llu MiB\n", (unsigned long long)(u.granted_unsubmitted(150) >> 20));
    check(u.granted_unsubmitted(150) == 3 * MiB, "an ask that waits does not age: 3 MiB at 150 (0 without tick's line)");
  }
  std::printf("lease_table_test: %d checks, %d failed\n", checks, fails);
  std::printf("lease_table_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
