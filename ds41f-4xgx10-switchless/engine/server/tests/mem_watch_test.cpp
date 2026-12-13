// server/mem_watch.h: when the watch's readings are worth a line. A reading under keep - 64 MiB on any rank prints once; the same
// again does not; a lower one does; back at keep, the next dip prints again; MemAvailable is read from /proc/meminfo's text.
// The watch rides a decoding run as a toggle bit of rank 0's control word: the step that shows the other value than the one a loop saw last
// runs the reading, once; the bit ends no single session's reply; a flip no step read leaves the watch due.
// Built twice: with -DPICO_OLD_RULES (every reading under the threshold prints; the watch never rides a run) the cases marked "red" fail.
// Host only.
#include <cstdint>
#include <cstdio>
#include <string>

#include "../mem_watch.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}
}  // namespace

int main() {
  const uint64_t G = 1ull << 30, M = 1ull << 20;
  memwatch::Watch w;
  w.keep = 10 * G;
  memwatch::Sample ok[4] = {{10 * G + 5 * M, 0}, {16 * G, 0}, {16 * G, 0}, {16 * G, 0}};
  check(!w.observe(ok) && w.min_bytes == 10 * G + 5 * M && w.min_rank == 0, "every rank above keep: no line; the smallest reading is kept for STATS");
  memwatch::Sample near[4] = {{10 * G - 50 * M, 0}, {16 * G, 0}, {16 * G, 0}, {16 * G, 0}};
  check(!w.observe(near) && w.low_count == 0, "a reading under keep by less than 64 MiB (the noise floor of a read) is not reported");
  memwatch::Sample low[4] = {{16 * G, 0}, {16 * G, 0}, {9 * G, 0}, {16 * G, 0}};
  check(w.observe(low) && w.min_rank == 2 && w.low_count == 1, "a reading under keep - 64 MiB on a worker is a new low: reported once, naming the rank");
  check(!w.observe(low) && w.low_count == 1, "red: the same reading again is not reported again");
  memwatch::Sample lower[4] = {{16 * G, 0}, {16 * G, 0}, {8 * G, 0}, {16 * G, 0}};
  check(w.observe(lower) && w.low_count == 2, "a lower reading is a new low");
  check(!w.observe(low) && w.low_count == 2, "red: a reading above the last low, still under keep, is not a new low");
  check(!w.observe(ok) && w.last_low == UINT64_MAX, "back above keep ends the episode");
  check(w.observe(low) && w.low_count == 3, "red: the next dip is reported again");
  const std::string l = memwatch::low_line(2, 9 * G, 10 * G, "rank 0 server token ids 1.20 GiB > 1.00 GiB");
  check(l == "memory: rank 2 has 9.00 GiB available, under the 10.00 GiB left to the host; lines over their cap: rank 0 server token ids 1.20 GiB > 1.00 GiB",
        "the line's text");
  check(memwatch::low_line(1, G, 10 * G, "").find("none known") != std::string::npos, "no line known over its cap is said so");
  check(memwatch::parse_mem_available("MemTotal: 1 kB\nMemFree: 2 kB\nMemAvailable:   30664032 kB\nBuffers: 3 kB\n") == 30664032ull * 1024,
        "MemAvailable is read from /proc/meminfo's text");
  check(memwatch::parse_mem_available("MemTotal: 1 kB\n") == 0, "a text without the line reads 0");
  // the watch stays out of the store's command path
  check(!memwatch::due(false, 1000.0, 0.0), "red: with the watch off (no reservation to hold: a --pool-tokens start) no watch command is due, however long it waits");
  check(memwatch::due(true, 1000.0, 0.0) && !memwatch::due(true, 5.0, 0.0) && memwatch::due(true, 10.0, 0.0), "with the watch on one is due every 10 s");
  const int kWatch = 99, kFree = 6;
  const int only[] = {kWatch, kWatch}, mixed[] = {kWatch, kFree}, free_only[] = {kFree};
  check(memwatch::watch_only(2, [&](int i) { return only[i]; }, kWatch), "red: a command whose operations are all the watch runs the watch only: no trim, no pin, no digest line");
  check(!memwatch::watch_only(2, [&](int i) { return mixed[i]; }, kWatch), "a command with another operation beside the watch takes the ordinary path");
  check(!memwatch::watch_only(1, [&](int i) { return free_only[i]; }, kWatch), "a command of another operation takes the ordinary path");
  check(!memwatch::watch_only(0, [&](int) { return kWatch; }, kWatch), "a command with no operation is not the watch");
  {
    {  // nothing between two decode steps: the watch is never due inside a run, however late it is (red with -DPICO_WATCH_RIDES: it rode)
      bool any = false;
      for (const double now : {5.0, 11.0, 100.0, 3600.0})
        for (const bool pausing : {false, true})
          for (const bool flip : {false, true}) any = any || memwatch::ride_due(true, now, 0.0, pausing, flip);
      check(!any, "red: no watch exchange is asked inside a decoding run, a period late or an hour late");
      check(!memwatch::ride_due(false, 100.0, 0.0, false, false), "with the watch off the bit is never set");
      check(memwatch::due(true, 11.0, 0.0), "the same reading is due between runs: the loop's top issues it after the run ended");
      // a run of 40 s with the watch due at its 3rd second: it is read at the run's end, 37 s late, once
      double last = 0, now = 13;
      int in_run = 0;
      for (; now < 53; now += 0.127) in_run += memwatch::ride_due(true, now, last, false, false);
      check(in_run == 0 && memwatch::due(true, now, last), "red: a run of 40 s carries no reading; the reading is due at its end");
    }
    // a single session's reply: any low bit of the control word ends it as a cancel; no bit, none
    check(memwatch::ends_reply(1) != 0 && memwatch::ends_reply(0) == 0, "bit 0 ends a single session's reply; no bit: the reply goes on");
  }
  {  // the watch rides a prompt's chunk: kPfWatch on the chunk's command, no command of its own between two chunks
    check(memwatch::chunk_ride_due(true, 10.0, 0.0), "red: a chunk carries the watch when the period has passed");
    check(!memwatch::chunk_ride_due(true, 9.9, 0.0), "not before the period");
    check(!memwatch::chunk_ride_due(false, 100.0, 0.0), "red: with the watch off no chunk carries it");
    // a 49 s prompt of 57 chunks, 0.86 s each, the watch last done at 0: the chunks carry it at 10, 20, 30 and 40 s and the loop issues none
    int rode = 0, issued = 0;
    double last = 0;
    for (int chunk = 1; chunk <= 57; ++chunk) {
      const double now = 0.86 * chunk;
      if (memwatch::chunk_ride_due(true, now, last)) last = now, ++rode;  // pf_piece's chunk
      else if (memwatch::due(true, now, last) && !memwatch::defer_to_chunk(true, now, last)) last = now, ++issued;  // watch_tick between two chunks
    }
    check(rode == 4 && issued == 0, "red: a 49 s prompt: the watch rides four chunks (every 10 s) and the loop issues no command between chunks");
    check(memwatch::defer_to_chunk(true, 15.0, 0.0) && !memwatch::defer_to_chunk(true, 20.0, 0.0), "red: the loop leaves a due watch to the chunks until it is two periods late");
    check(!memwatch::defer_to_chunk(false, 15.0, 0.0), "no prompt being read: nothing to defer to, the loop issues the watch");
  }
  // rank 0's heap line leaves out the server's token ids (their own line); the other ranks hold none
  check(memwatch::heap_line(0, 5 * G, 2 * G) == 3 * G, "red: rank 0's heap line is its heap less the ids (5 GiB heap, 2 GiB of ids: 3 GiB)");
  check(memwatch::heap_line(1, 5 * G, 2 * G) == 5 * G, "another rank's heap line is its whole heap (the ids are rank 0's)");
  check(memwatch::heap_line(0, G, 2 * G) == 0, "red: never under 0 (ids counted by capacity can pass the heap's live bytes)");
  std::printf("%s\n", fails ? "mem_watch_test FAILED" : "mem_watch_test passed");
  return fails ? 1 : 0;
}
