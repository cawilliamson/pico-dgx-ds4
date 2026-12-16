// model/image_ends.h on the host: end events of image commands (steady load, nothing done, a slow rank).
// Host only, no GPU.
#include <cstdint>
#include <cstdio>
#include <set>

#include "model/image_ends.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  std::fflush(stdout);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  {
    model::ImageEnds<int> ends;
    int next = 0;
    std::set<int> out;
    size_t peak = 0;
    bool twice = false;
    for (uint64_t seq = 1; seq <= 1000; ++seq) {
      const int ev = ends.end(seq, true, [&] { out.insert(next); return next++; }, [](int) { return true; }, [&](int e) { twice |= !out.erase(e); });
      (void)ev;
      if (ends.q.size() > peak) peak = ends.q.size();
    }
    check(peak <= 1, "red: under steady load the queue holds only the command still running (not every command since the last ride)");
    check(ends.done_seq == 999 || ends.done_seq == 0, "done_seq is the last collected command");
    check(!twice, "no event is given back twice");
    check(out.size() == ends.q.size(), "every event given out is back or still queued");
  }
  {
    model::ImageEnds<int> ends;
    int next = 0;
    for (uint64_t seq = 1; seq <= 10; ++seq) ends.end(seq, true, [&] { return next++; }, [](int) { return false; }, [](int) {});
    check(ends.q.size() == 10 && ends.done_seq == 0, "commands still running stay queued; done_seq does not move");
    ends.reap([](int e) { return e < 4; }, [](int) {});
    check(ends.q.size() == 6 && ends.done_seq == 4, "the ride collects the finished ones, oldest first, and stops at the first running one");
  }
  {
    model::ImageEnds<int> ends;
    int next = 0;
    for (uint64_t seq = 1; seq <= 5; ++seq) ends.end(seq, false, [&] { return next++; }, [](int) { return true; }, [](int) {});
    check(ends.q.size() == 5 && ends.done_seq == 0, "a held rank collects nothing at a command's end");
  }
  std::printf("%s\n", fails ? "image_ends_test: FAIL" : "image_ends_test: PASS");
  return fails ? 1 : 0;
}
