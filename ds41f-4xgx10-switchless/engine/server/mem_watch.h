// The memory watch (host only: no engine state; tested by tests/mem_watch_test.cpp). Every 10 seconds between commands each
// rank reads MemAvailable and its heap, one host all-gather gives rank 0 the four, and rank 0 keeps them for STATS and prints a
// line when the smallest reading is a new low under `keep - 64 MiB`: once per new low, not once per reading; a reading back at or
// above `keep` ends the episode, so the next dip prints again.
//
// The watch never rides a decoding run and never ends one (ride_due): nothing is done between two decode steps. It is read where the engine is
// between commands anyway: at the loop's top after a run ended (a request's end, an arrival, a turn), while a prompt's chunk computes
// (chunk_ride_due), and on an idle engine. What it is for: STATS' available memory by Spark and one log line when the smallest reading is a
// new low under the memory kept free; it reports and decides nothing. How late it may be: by the length of one decoding run, so by the time
// until the next request ends or arrives (seconds under load; at worst the whole of the longest single reply when nothing else happens).
// Before, it rode the runs: rank 0 toggled bit 30 of its control word, every rank read its memory between two steps and joined a host
// all-gather there.
// PICO_WATCH_RIDES builds that gate (the red run of tests/mem_watch_test.cpp).
//
// PICO_OLD_RULES (never defined by the engine) builds the report without the rule: every reading under the threshold prints, and the
// watch never rides a run (a watch that is due ends the run, as a pause; the bit is never set).
// PICO_OLD_DRIFT (never defined by the engine) builds it without the standing line (note_due): the log then says nothing of the
// heaps unless a reading is low.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace memwatch {

constexpr double kEveryS = 10;               // the watch's period
constexpr uint64_t kMargin = 64ull << 20;    // a reading is reported when it is under keep less this

// What one rank sends: MemAvailable and the glibc heap it holds, bytes.
struct Sample {
  uint64_t avail = 0, heap = 0;
};

// What a rank sends as its heap line: its glibc heap, on rank 0 less the server's token ids, which live in that heap but are a line
// of their own (--ids-host-mib), so each is checked against its own cap. PICO_OLD_RULES: the whole heap (measured: "rank 0 glibc
// heap 5.43 GiB > 1.00 GiB" with 2.41 GiB of it the ids).
inline uint64_t heap_line(int rank, uint64_t heap, uint64_t ids) {
#ifdef PICO_OLD_RULES
  (void)rank, (void)ids;
  return heap;
#else
  return rank == 0 ? heap - (ids < heap ? ids : heap) : heap;
#endif
}

// Whether a watch is due: only when the watch is on (a keep to hold: a --pool-free-gib start) and a period has passed. A start with the watch
// off issues nothing, so its command stream is the same as one without the watch.
inline bool due(bool on, double now, double last) {
#ifdef PICO_OLD_RULES
  (void)on;
  return now - last >= kEveryS;  // without the rule: a watch command every period, whatever the settings
#else
  return on && now - last >= kEveryS;
#endif
}

// Whether a command's state operations are the watch and nothing else: such a command runs the watch on every rank and does nothing the
// store would see (no history trim, no pin, no digest line), so the store's traces and digests do not depend on the clock.
template <class OpAt>
inline bool watch_only(int n_ops, OpAt op_at, int watch_op) {
#ifdef PICO_OLD_RULES
  (void)n_ops, (void)op_at, (void)watch_op;
  return false;  // without the rule: the watch goes through the store's ordinary command path
#else
  if (n_ops <= 0) return false;
  for (int i = 0; i < n_ops; ++i)
    if (op_at(i) != watch_op) return false;
  return true;
#endif
}

// Whether rank 0 flips the watch's bit inside a decoding run: never (the header's first lines).
inline bool ride_due(bool on, double now, double last, bool pausing, bool flip_waiting) {
#ifdef PICO_WATCH_RIDES
  return on && !pausing && !flip_waiting && now - last >= kEveryS;
#else
  (void)on, (void)now, (void)last, (void)pausing, (void)flip_waiting;
  return false;  // never inside a decoding run: the watch is read between runs (due), on a prompt's chunk, or idle
#endif
}

// Whether a prompt's chunk carries the watch: the watch is on and a period has passed. The chunk's command says so (kPfWatch) and every
// rank reads its memory and joins the host all-gather after queuing the chunk, while the device computes it: no command of its own between
// two chunks. With PICO_OLD_RULES a chunk never carries it.
inline bool chunk_ride_due(bool on, double now, double last) {
#ifdef PICO_OLD_RULES
  (void)on, (void)now, (void)last;
  return false;
#else
  return on && now - last >= kEveryS;
#endif
}

// Whether the server's loop leaves a due watch to the chunks of the prompt being prefilled: while one is, unless the watch is two periods late (a
// reader that waits for a line reads no chunk, so the watch is then a command between turns as before).
inline bool defer_to_chunk(bool reading, double now, double last) {
#ifdef PICO_OLD_RULES
  (void)reading, (void)now, (void)last;
  return false;
#else
  return reading && now - last < 2 * kEveryS;
#endif
}

// The part of a control word's low half that ends a single session's response as a cancel: any bit. (Bits 29 and 30 were the imager's and the
// watch's toggles while they rode the runs; nothing sets them now. The batch loops test their own bits: an entry's and the pause.)
inline uint32_t ends_reply(uint32_t ctl) { return ctl; }

// MemAvailable from /proc/meminfo's text (a missing line: 0)
inline uint64_t parse_mem_available(const char* meminfo) {
  const char* p = std::strstr(meminfo, "MemAvailable:");
  unsigned long long kb = 0;
  if (!p || std::sscanf(p, "MemAvailable: %llu kB", &kb) != 1) return 0;
  return (uint64_t)kb << 10;
}

// MemAvailable now, bytes (0 when /proc/meminfo cannot be read)
inline uint64_t read_mem_available() {
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char text[8192];
  const size_t n = std::fread(text, 1, sizeof text - 1, f);
  std::fclose(f);
  text[n] = 0;
  return parse_mem_available(text);
}

struct Watch {
  uint64_t keep = 0;
  uint64_t last_low = UINT64_MAX;  // the lowest reading reported in the episode now running
  uint64_t low_count = 0;          // lows reported since the start
  uint64_t min_bytes = 0;          // the smallest of the last readings of the four ranks
  uint64_t last[4] = {};           // the four ranks' last readings
  int min_rank = 0;

  // The four readings. true: the smallest is a new low under keep - 64 MiB, to be printed.
  bool observe(const Sample* s, int n = 4) {
    uint64_t lo = UINT64_MAX;
    for (int r = 0; r < n; ++r)
      if (s[r].avail < lo) lo = s[r].avail, min_rank = r;
    min_bytes = lo;
    for (int r = 0; r < n && r < 4; ++r) last[r] = s[r].avail;
    if (lo >= keep) {
      last_low = UINT64_MAX;
      return false;
    }
    const bool under = keep > kMargin && lo < keep - kMargin;
    if (!under) return false;
#ifdef PICO_OLD_RULES
    ++low_count;
    return true;  // without the rule: every reading under the threshold prints
#else
    if (lo >= last_low) return false;
    last_low = lo;
    ++low_count;
    return true;
#endif
  }
};

// The line printed: the rank, its reading, the memory left to the host, and the lines known to be over their caps (text from the caller).
inline std::string low_line(int rank, uint64_t avail, uint64_t keep, const std::string& over) {
  char b[256];
  std::snprintf(b, sizeof b, "memory: rank %d has %.2f GiB available, under the %.2f GiB left to the host; lines over their cap: ", rank,
                avail / 1073741824.0, keep / 1073741824.0);
  return std::string(b) + (over.empty() ? "none known" : over);
}

// The standing line: every kNoteS rank 0 prints the four ranks' heap lines and MemAvailable and the token ids in memory, whether or
// not a reading is low. Read an hour apart, two of them say which line a rank's memory went to: its heap's live bytes (this line), the
// ids (their own figure), or neither, and then what the rank's resident memory gained is pages its allocator holds free, or the
// kernel's. PICO_OLD_DRIFT: never.
constexpr double kNoteS = 600;
inline bool note_due(bool on, double now, double last) {
#ifdef PICO_OLD_DRIFT
  (void)on, (void)now, (void)last;
  return false;
#else
  return on && now - last >= kNoteS;
#endif
}
inline std::string note_line(const Sample* s, int n, uint64_t ids) {
  std::string heap, avail;
  char b[64];
  for (int r = 0; r < n; ++r) {
    std::snprintf(b, sizeof b, " %.0f", s[r].heap / 1048576.0);
    heap += b;
    std::snprintf(b, sizeof b, " %.2f", s[r].avail / 1073741824.0);
    avail += b;
  }
  std::snprintf(b, sizeof b, "%.1f", ids / 1048576.0);
  return "memory: heap by rank" + heap + " MiB (rank 0's less its token ids, " + b + " MiB in memory); available" + avail + " GiB";
}

}  // namespace memwatch
