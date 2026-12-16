// server/tier_note.h: the disk tier's loss line: only when the totals changed, at most once a minute.
// Host only: no engine, no GPU.
#include <cstdio>
#include <string>

#include "../tier_note.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }
}  // namespace

int main() {
  using tiernote::Loss;
  using tiernote::Said;
  Said said;
  Loss l;
  check(tiernote::line(1000, l, &said).empty(), "nothing counted: nothing said");

  l.cut_pieces = 12, l.cut_bookmarks = 3;
  const std::string first = tiernote::line(1000, l, &said);
  check(!first.empty() && has(first, "12 cache pieces and 3 bookmarks cut for want of file space"), "the first change is said at once: " + first);
  check(has(first, "15 new since the last line") && has(first, "serve: SSD tier, since the start: "), "the first line counts all 15 as new: " + first);
  check(!has(first, "freed") && !has(first, "stayed in memory"), "a kind that never happened is left out: " + first);

  check(tiernote::line(1500, l, &said).empty(), "the totals as last said: nothing, however late");

  l.freed_for_room = 5, l.copies_for_room = 2, l.cut_pieces = 14;
  check(tiernote::line(1010, l, &said).empty(), "red: a change 10 s after the last line is not said (one line a minute at most)");
  check(tiernote::line(1059.9, l, &said).empty(), "red: nor at 59.9 s");
  const std::string second = tiernote::line(1060, l, &said);
  check(!second.empty(), "the change is said at 60 s: it was held, not lost");
  check(has(second, "14 cache pieces and 3 bookmarks") && has(second, "5 conversations freed whole to make room (the oldest first)") &&
            has(second, "2 conversations gave SSD copies up for room and stayed in memory"),
        "it names every kind with its total: " + second);
  check(has(second, "9 new since the last line"), "and what is new since the last line (2 pieces, 5 freed, 2 copies): " + second);
  check(tiernote::line(1200, l, &said).empty(), "said once: the next call with the same totals says nothing");

  Said nt;
  Loss n;
  n.freed_no_tier = 1;
  const std::string one = tiernote::line(5000, n, &nt);
  check(has(one, "1 conversation freed with no disk tier to go to") && !has(one, "cut for want"), "a conversation freed with no tier is its own sentence, singular: " + one);
  n.freed_no_tier = 7;
  check(tiernote::line(5030, n, &nt).empty() && has(tiernote::line(5061, n, &nt), "7 conversations freed with no disk tier to go to"),
        "red: a burst of frees 30 s later waits for the minute, then is one line");
  check(!tiernote::due(5062, nt) && tiernote::due(5121, nt), "due(): 60 s after the last line");

  std::printf(fails ? "tier_note_test: %d FAILED\n" : "tier_note_test: all passed\n", fails);
  return fails ? 1 : 0;
}
