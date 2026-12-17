// The rules that keep rank 0's host memory from growing with the conversations served while requests never stop (host only: no
// engine, no GPU): ids_mem.h's end_need, end_files and pick_out's `need` (a request's end frees what the request brought in, for
// each of its two conversations, then its budget); alt_map.h's forget (an alternate that leaves the session map takes its entry
// with it); mem_watch.h's standing line.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../alt_map.h"
#include "../ids_mem.h"
#include "../mem_watch.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  using idsmem::Cand;
  const uint64_t MiB = 1ull << 20, cap = 1024 * MiB;

  // ---- a request's end sends out what the request brought in, in a bounded number of files ----
  {
    check(idsmem::end_need(16 * MiB, 16 * MiB) == 32 * MiB, "red: a request's need is its conversation's ids and its fork base's (16 + 16 MiB)");
    check(idsmem::end_need(3 * MiB, 0) == 3 * MiB, "red: without a base, its own");
    check(idsmem::end_files(16 * MiB, 16 * MiB) == 2 && idsmem::end_files(3 * MiB, 0) == 1 && idsmem::end_files(0, 0) == 0,
          "the need's files: one for each conversation the request brought (its own, its base)");
    // a fork of a 4M-window conversation: two histories of 16 MiB came in; ten idle ones of 16 MiB can go
    std::vector<Cand> big;
    for (int i = 0; i < 10; ++i) big.push_back({100 + i, (uint64_t)(i + 1), 4 * MiB});  // positions: 4M each, 16 MiB
    const uint64_t need = idsmem::end_need(16 * MiB, 16 * MiB);
    const std::vector<int> out = idsmem::pick_out(big, cap + 32 * MiB, cap, idsmem::kEndBudget, idsmem::kEndFiles, need, 2);
    check(out.size() == 2 && out[0] == 100 && out[1] == 101, "red: the end of a request that brought 32 MiB sends 32 MiB out (two histories; the 4 MiB budget alone sends one)");
    // a 4 MiB conversation among short idle ones: 2,000 histories of 8 KB
    std::vector<Cand> small;
    for (int i = 0; i < 2000; ++i) small.push_back({1000 + i, (uint64_t)(i + 1), 2000});
    const size_t among = idsmem::pick_out(small, cap + 16 * MiB, cap, idsmem::kEndBudget, idsmem::kEndFiles, 4 * MiB, 1).size();
    std::printf("     a request that brought 4 MiB among 8 KB histories: its end writes %zu files\n", among);
    check(among <= 1 + (size_t)idsmem::kEndFiles, "work: a request that brought 4 MiB among 8 KB histories writes at most 9 files: one for its conversation and the 8 of every end");
    // what the need does not change
    check(idsmem::pick_out(big, cap, cap, idsmem::kEndBudget, idsmem::kEndFiles, need, 2).empty(), "within the cap nothing goes, whatever the need");
    check(idsmem::pick_out(big, cap + MiB, cap, idsmem::kEndBudget, idsmem::kEndFiles, need, 2).size() == 1, "the call ends at the cap: 1 MiB over sends one history, not the need's two");
    check(idsmem::pick_out({}, cap + 64 * MiB, cap, idsmem::kEndBudget, idsmem::kEndFiles, need, 2).empty(), "no idle conversation: nothing can go");
    check(idsmem::pick_out(big, cap + 400 * MiB, cap).size() == 10, "the idle call sends everything that can go");

    // steady traffic that never idles: 200 requests, each a fork of an old 4M-window conversation (its base read back, 16 MiB, and
    // its own history, 16 MiB), every end one call. The ids over the cap after an end never pass what one request brought.
    struct Conv {
      int h;
      uint64_t used, positions;
    };
    std::vector<Conv> mem;
    uint64_t clock = 0, total = 0, worst_over = 0;
    int next_h = 1;
    for (int i = 0; i < 64; ++i) mem.push_back({next_h++, ++clock, 4 * MiB}), total += 16 * MiB;  // 1,024 MiB of idle histories: at the cap
    for (int r = 0; r < 200; ++r) {
      const int base = next_h++, own = next_h++;
      mem.push_back({base, ++clock, 4 * MiB}), mem.push_back({own, ++clock, 4 * MiB});
      total += 32 * MiB;
      std::vector<Cand> c;
      for (const Conv& x : mem)
        if (x.h != own) c.push_back({x.h, x.used, x.positions});  // the conversation that just ended stays (its next request may follow)
      for (const int h : idsmem::pick_out(c, total, cap, idsmem::kEndBudget, idsmem::kEndFiles, idsmem::end_need(16 * MiB, 16 * MiB), 2)) {
        const auto it = std::find_if(mem.begin(), mem.end(), [&](const Conv& x) { return x.h == h; });
        total -= it->positions * 4;
        mem.erase(it);
      }
      worst_over = std::max(worst_over, total > cap ? total - cap : 0);
    }
    std::printf("     200 forks of 4M-window conversations, no idle moment: the ids' highest sum after a request's end is the cap + %llu MiB\n",
                (unsigned long long)(worst_over / MiB));
    check(worst_over <= 32 * MiB, "red: under traffic that never idles the ids stay within the cap and one request's own (the budget alone: +16 MiB a request, 3,200 MiB over after 200)");

    // a backlog: 512 short idle histories (8 KB, the oldest) over a cap that 256 histories of 4 MiB fill, then 200 requests of a
    // new 4 MiB conversation each, no idle moment. No end writes more than its need's one file and the 8 of every end; the backlog
    // goes out over the next ends, and what those ends left over the cap after it.
    mem.clear(), total = 0, worst_over = 0;
    for (int i = 0; i < 512; ++i) mem.push_back({next_h++, ++clock, 2000}), total += 8000;
    for (int i = 0; i < 256; ++i) mem.push_back({next_h++, ++clock, MiB}), total += 4 * MiB;
    size_t most_files = 0;
    int cleared_at = -1;
    for (int r = 0; r < 200; ++r) {
      const int own = next_h++;
      mem.push_back({own, ++clock, MiB});
      total += 4 * MiB;
      std::vector<Cand> c;
      for (const Conv& x : mem)
        if (x.h != own) c.push_back({x.h, x.used, x.positions});
      const std::vector<int> picks = idsmem::pick_out(c, total, cap, idsmem::kEndBudget, idsmem::kEndFiles, idsmem::end_need(4 * MiB, 0), idsmem::end_files(4 * MiB, 0));
      size_t at = 0;  // the picks come oldest first, as `mem` is ordered: one pass
      for (const int h : picks) {
        while (mem[at].h != h) ++at;
        total -= mem[at].positions * 4, mem[at].positions = 0;
      }
      mem.erase(std::remove_if(mem.begin(), mem.end(), [](const Conv& x) { return x.positions == 0; }), mem.end());
      most_files = std::max(most_files, picks.size());
      worst_over = std::max(worst_over, total > cap ? total - cap : 0);
      if (cleared_at < 0 && std::none_of(mem.begin(), mem.end(), [](const Conv& x) { return x.positions == 2000; })) cleared_at = r + 1;
    }
    std::printf("     a backlog of 512 short histories, then 200 conversations of 4 MiB: at most %zu files an end, the backlog out after %d ends, "
                "highest sum the cap + %.1f MiB, after the 200 ends the cap + %.1f MiB\n",
                most_files, cleared_at, worst_over / 1048576.0, (total > cap ? total - cap : 0) / 1048576.0);
    check(most_files <= 1 + (size_t)idsmem::kEndFiles, "work: with a backlog of 512 files over the cap no end writes more than its need's file and 8 (9 files)");
    check(cleared_at > 0 && cleared_at <= 64, "the backlog goes out over the next ends (64 at most)");
    check(total <= cap + 4 * MiB, "red: and what those ends left over the cap goes out after it: back at the cap and the last request's own");
  }

  // ---- an alternate that leaves the session map takes its entry with it ----
  {
    std::map<std::pair<uint64_t, int>, uint64_t> alt;
    const uint64_t K = (1ull << 63) | 1;
    alt[{7, 32}] = K;
    check(!altmap::forget(alt, 0, 16, 7) && alt.size() == 1, "a primary has no entry: nothing to erase");
    check(!altmap::forget(alt, 7, 32, K + 1) && alt.size() == 1, "an entry that names another key (the alternate made after this one) stays");
    check(altmap::forget(alt, 7, 32, K) && alt.empty(), "red: the alternate's entry goes with it");
    for (uint64_t id = 1; id <= 1000; ++id) {  // 1,000 conversations cross their window; the copies they left are evicted and never asked for again
      alt[{id, 16}] = (1ull << 63) | (id + 1);
      altmap::forget(alt, id, 16, (1ull << 63) | (id + 1));
    }
    check(alt.empty(), "red: 1,000 alternates made and evicted leave no entry (else the map holds all 1,000)");
  }

  // ---- the watch's standing line ----
  {
    check(memwatch::note_due(true, memwatch::kNoteS, 0), "red: the standing line is due every 600 s");
    check(!memwatch::note_due(true, memwatch::kNoteS - 1, 0), "not before");
    check(!memwatch::note_due(false, 1e6, 0), "never with the watch off");
    const memwatch::Sample s[4] = {{7ull << 30, 812ull << 20}, {7ull << 30, 640ull << 20}, {7ull << 30, 641ull << 20}, {6ull << 30, 640ull << 20}};
    const std::string line = memwatch::note_line(s, 4, 61ull << 20);
    std::printf("     %s\n", line.c_str());
    check(line.find("heap by rank 812 640 641 640 MiB") != std::string::npos && line.find("61.0 MiB in memory") != std::string::npos &&
              line.find("available 7.00 7.00 7.00 6.00 GiB") != std::string::npos,
          "the line names each rank's heap, the ids in memory and each rank's available memory");
  }

  std::printf("%s\n", fails ? "drift_test FAILED" : "drift_test passed");
  return fails ? 1 : 0;
}
