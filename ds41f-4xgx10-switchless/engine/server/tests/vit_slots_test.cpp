// model/vit_slots.h: the encoder's output slots beside decode. The rule: a job is queued only into a free slot, so the worker, which runs
// the jobs in order, never waits for a copy, and a wait for the worker (a drain: the read going whole or in place, the stop) always ends.
// Slots given in turn whatever their state would hang every rank: with five jobs queued and none copied the fifth waits for the first's
// copy, which the engine issues only after its drain.
// A randomized run of the engine and the worker: the engine queues jobs (only when take() gives a slot), copies done ones out (a settle),
// drops a flight's jobs, or drains; the worker runs the queue's head. Host only.
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "../../model/vit_slots.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

constexpr int kN = 4;  // this test's table: four slots, where the rule binds soonest (the engine's count: model::vitslots::kOutSlots)
using Slots = model::vitslots::Slots<kN>;

struct Job {
  int id = 0, flight = 0, slot = -1;
  uint64_t use = 0;
  bool done = false, copied = false, dropped = false;
};

// One run: `jobs` jobs over `flights` flights. Returns "" or what went wrong.
std::string run(uint32_t seed, int jobs, int flights) {
  std::mt19937 rng(seed);
  Slots sl;
  std::vector<Job> all;
  std::deque<int> q;  // the worker's queue (ids)
  int queued = 0;
  auto worker_step = [&]() -> bool {  // false: its head may not write its slot (the worker would wait for a copy)
    if (q.empty()) return true;
    Job& j = all[(size_t)q.front()];
    if (!sl.ready(j.slot, j.use)) return false;
    j.done = true;
    q.pop_front();
    return true;
  };
  auto settle = [&] {  // the engine copies every done job still in its slot
    for (Job& j : all)
      if (j.done && !j.copied && !j.dropped) j.copied = true, sl.release(j.slot);
  };
  for (int step = 0; step < 4000 && (queued < jobs || !q.empty()); ++step) {
    const int a = (int)(rng() % 10);
    if (a < 4 && queued < jobs) {  // queue the next job, only into a free slot
      uint64_t use = 0;
      const int s = sl.take(&use);
      if (s < 0) continue;  // none free: the read waits (a reader waiting for a slot)
      Job j;
      j.id = queued++, j.flight = (int)(rng() % (uint32_t)flights), j.slot = s, j.use = use;
      all.push_back(j);
      q.push_back(j.id);
    } else if (a < 7) {
      if (!worker_step()) return "the worker waits for a copy (job " + std::to_string(all[(size_t)q.front()].id) + ")";
    } else if (a < 8) {
      settle();
    } else if (a < 9) {  // a flight's rows freed: its jobs not copied are dropped, their slots free at once (the worker still runs them)
      const int f = (int)(rng() % (uint32_t)flights);
      for (Job& j : all)
        if (j.flight == f && !j.copied && !j.dropped) j.dropped = true, sl.release(j.slot);
    } else {  // a drain: the worker runs every queued job while the engine waits for it (no copy meanwhile)
      while (!q.empty())
        if (!worker_step()) return "a drain never ends: the worker waits for a copy the engine issues only after it";
      settle();
    }
  }
  return queued == jobs && q.empty() ? "" : "the run did not finish (" + std::to_string(queued) + " of " + std::to_string(jobs) + " queued)";
}
}  // namespace

int main() {
  {
    Slots sl;
    uint64_t use = 0;
    for (int i = 0; i < kN; ++i) sl.take(&use);
    check(sl.free_count() == 0, "four jobs queued, none copied: no slot free");
    check(sl.take(&use) < 0, "a fifth job finds no slot: take() refuses it (it may not be queued)");
  }
  {
    Slots sl;
    uint64_t u[kN] = {};
    int s[kN] = {};
    for (int i = 0; i < kN; ++i) s[i] = sl.take(&u[i]);
    sl.release(s[2]);
    uint64_t use = 0;
    const int t = sl.take(&use);
    check(t == s[2] && sl.ready(t, use), "a released slot is taken next, and its new job may write it at once");
  }
  // the deadlock the rule prevents: twelve images one at a time beside one decoder, none copied before the read goes whole (a drain)
  {
    Slots sl;
    std::deque<std::pair<int, uint64_t>> q;
    for (int i = 0; i < 12; ++i) {
      uint64_t use = 0;
      const int s = sl.take(&use);
      if (s < 0) break;
      q.push_back({s, use});
    }
    bool hung = false;
    while (!q.empty()) {
      if (!sl.ready(q.front().first, q.front().second)) {
        hung = true;
        break;
      }
      q.pop_front();
    }
    check(!hung, "twelve images queued with nothing copied, then a drain: the worker never waits for a copy (it ends)");
  }
  // how many slots: enough that a prompt piece's images are all queued at once. A read waits for the LAST image its piece reaches, so
  // the decoders' run beside it ends once a piece; when the slots are fewer than the piece's jobs the read must run again to queue the
  // rest, one more run edge for each slots' worth of jobs (about 58 ms of the decoders' time each). A request of 40 images is read in
  // 3 pieces, 13 or 14 images each: 7 jobs. 600 of the smallest images (184 rows) in pieces of about 5,000 rows: 28 images, 14 jobs.
  // With four slots each of those pieces costs one to three more edges, 16 to 38 of the decoders' tokens of about 600
  {
    using model::vitslots::jobs_for;
    using model::vitslots::kOutSlots;
    check(jobs_for(14) == 7 && jobs_for(13) == 7 && jobs_for(28) == 14, "jobs: two images a job (13 or 14 images: 7 jobs; 28 images: 14)");
    check(kOutSlots >= jobs_for(14), "the slots hold a piece of a 40-image request whole (14 images, 7 jobs): " + std::to_string(kOutSlots) + " slots");
    check(kOutSlots >= jobs_for(28), "... and a 5,000-row piece of the smallest images (28 images, 14 jobs)");
  }
  int bad = 0;
  std::string first;
  for (uint32_t seed = 1; seed <= 400; ++seed) {
    const std::string w = run(seed, 6 + (int)(seed % 20), 1 + (int)(seed % 3));
    if (!w.empty() && bad++ == 0) first = "seed " + std::to_string(seed) + ": " + w;
  }
  check(bad == 0, "400 random runs: the worker never waits for a copy and every drain ends" + (bad ? " (" + std::to_string(bad) + " failed; " + first + ")" : std::string()));
  std::printf("vit_slots_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
