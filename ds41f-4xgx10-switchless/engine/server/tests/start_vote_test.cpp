// The start-up vote of the encoder beside decode (server/start_vote.h): one rendezvous after every
// rank-local decision, so that a rank that cannot start ends the start in a refusal on every rank, not in a
// hang. Holds: the verdicts (Ok, NoEncoder, GatherMismatch), four threads meeting once with rank 2 failing,
// and two controls that show a hang is seen. Command: start_vote_test (exit 0 = all pass)
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "server/start_vote.h"

namespace {
int fails = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  fails += !ok;
}

struct Rendezvous {
  std::mutex m;
  std::condition_variable cv;
  uint64_t w[startvote::kRanks] = {};
  bool in[startvote::kRanks] = {};
  int count = 0;
  bool arrive(int rank, uint64_t word, int timeout_ms, uint64_t out[startvote::kRanks]) {
    std::unique_lock<std::mutex> l(m);
    w[rank] = word, in[rank] = true, ++count;
    cv.notify_all();
    if (!cv.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return count == startvote::kRanks; })) return false;
    for (int r = 0; r < startvote::kRanks; r++) out[r] = w[r];
    return true;
  }
};
}  // namespace

int main() {
  using namespace startvote;
  const uint64_t a[4] = {word(true, false), word(true, false), word(true, false), word(true, false)};
  check(decide(a) == Verdict::Ok, "V1 four ranks started, the same setting: Ok");
  const uint64_t b[4] = {word(true, false), word(true, false), word(false, false), word(true, false)};
  check(decide(b) == Verdict::NoEncoder, "V1 rank 2 did not start: NoEncoder");
  const uint64_t c[4] = {word(true, false), word(true, true), word(true, false), word(true, false)};
  check(decide(c) == Verdict::GatherMismatch, "V1 rank 1 alone has DSGB10_VIT_GATHER=today: GatherMismatch");
  const uint64_t d[4] = {word(true, false), word(true, false), word(false, true), word(true, false)};
  check(decide(d) == Verdict::GatherMismatch, "V1 rank 2 failed to start AND has the other setting: GatherMismatch (a failed rank still reports its setting)");
  const uint64_t e[4] = {word(true, true), word(true, true), word(true, true), word(true, true)};
  check(decide(e) == Verdict::Ok, "V1 all four have today: Ok (the control for the mismatch)");

  {
    Rendezvous rv;
    Verdict got[4];
    bool met[4];
    std::vector<std::thread> th;
    for (int r = 0; r < 4; r++)
      th.emplace_back([&, r] {
        const bool started = r != 2;  // rank 2 has no green context
        uint64_t all[4] = {};
        met[r] = rv.arrive(r, word(started, false), 2000, all);
        got[r] = met[r] ? decide(all) : Verdict::Ok;
      });
    for (auto& t : th) t.join();
    bool ok = true;
    for (int r = 0; r < 4; r++) ok &= met[r] && got[r] == Verdict::NoEncoder;
    check(ok, "V2 rank 2 cannot start: the four ranks meet once and all four reach NoEncoder (the refusal / in-place line), no hang");
  }
  {
    Rendezvous inner, outer;
    bool in_met[4] = {}, out_met[4] = {};
    std::vector<std::thread> th;
    for (int r = 0; r < 4; r++)
      th.emplace_back([&, r] {
        uint64_t all[4] = {};
        const bool started = r != 2;
        if (started) in_met[r] = inner.arrive(r, 0, 300, all);
        if (started && !in_met[r]) return;
        out_met[r] = outer.arrive(r, started ? 1 : 0, 300, all);  // main's vote on the main ring
      });
    for (auto& t : th) t.join();
    check(!in_met[0] && !in_met[1] && !in_met[3] && !out_met[2] && !out_met[0], "V3 control, the protocol before: ranks 0, 1, 3 time out in the first vote and rank 2 in the second: a hang the test sees");
  }
  {
    Rendezvous rv;
    bool met[4] = {};
    std::vector<std::thread> th;
    for (int r = 0; r < 4; r++)
      th.emplace_back([&, r] {
        if (r == 3) return;  // a rank that skipped the rendezvous
        uint64_t all[4] = {};
        met[r] = rv.arrive(r, word(true, false), 300, all);
      });
    for (auto& t : th) t.join();
    check(!met[0] && !met[1] && !met[2], "V4 control: a rank that skips the one rendezvous leaves the other three timing out");
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
