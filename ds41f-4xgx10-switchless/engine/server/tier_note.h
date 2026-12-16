// What the disk tier's lack cost, said in the log (host only: tests/tier_note_test.cpp): the totals of
// StoreCore::TierLoss, when they changed since the last line and at most once every kEveryS seconds.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace tiernote {

constexpr double kEveryS = 60;  // seconds between two lines

struct Loss {
  uint64_t cut_pieces = 0, cut_bookmarks = 0, freed_for_room = 0, copies_for_room = 0, freed_no_tier = 0;
  uint64_t sum() const { return cut_pieces + cut_bookmarks + freed_for_room + copies_for_room + freed_no_tier; }
  bool operator==(const Loss& o) const {
    return cut_pieces == o.cut_pieces && cut_bookmarks == o.cut_bookmarks && freed_for_room == o.freed_for_room &&
           copies_for_room == o.copies_for_room && freed_no_tier == o.freed_no_tier;
  }
};

// What was last said: when, and the totals then.
struct Said {
  double at = -1e18;
  Loss loss;
};

// Whether a line may be said now: kEveryS after the last.
inline bool due(double now, const Said& said) {
#ifdef PICO_OLD_RULES
  (void)now, (void)said;
  return true;
#else
  return now - said.at >= kEveryS;
#endif
}

inline std::string plural(uint64_t n, const char* one, const char* many) { return std::to_string((unsigned long long)n) + " " + (n == 1 ? one : many); }

// The line to say now, "" when there is none; a kind that never happened is left out; `said` is updated
// when a line is returned.
inline std::string line(double now, const Loss& l, Said* said) {
  if (l == said->loss || !due(now, *said)) return "";
  std::vector<std::string> parts;
  if (l.cut_pieces || l.cut_bookmarks) {
    std::string cut;
    if (l.cut_pieces) cut += plural(l.cut_pieces, "cache piece", "cache pieces");
    if (l.cut_pieces && l.cut_bookmarks) cut += " and ";
    if (l.cut_bookmarks) cut += plural(l.cut_bookmarks, "bookmark", "bookmarks");
    parts.push_back(cut + " cut for want of file space (each conversation keeps what lies below the cut)");
  }
  if (l.freed_for_room) parts.push_back(plural(l.freed_for_room, "conversation", "conversations") + " freed whole to make room (the oldest first)");
  if (l.copies_for_room) parts.push_back(plural(l.copies_for_room, "conversation", "conversations") + " gave SSD copies up for room and stayed in memory");
  if (l.freed_no_tier) parts.push_back(plural(l.freed_no_tier, "conversation", "conversations") + " freed with no disk tier to go to");
  std::string out = "serve: SSD tier, since the start: ";
  for (size_t i = 0; i < parts.size(); ++i) out += (i ? ", " : "") + parts[i];
  const uint64_t was = said->loss.sum(), now_sum = l.sum();
  out += "; " + std::to_string((unsigned long long)(now_sum >= was ? now_sum - was : now_sum)) + " new since the last line";
  said->at = now, said->loss = l;
  return out;
}

}  // namespace tiernote
