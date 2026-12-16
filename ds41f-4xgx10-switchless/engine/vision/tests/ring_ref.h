// Which tests of vit_ring_test compare spans with the unsplit run's, and so need that reference computed: an
// empty one prints NO for every arm. The list is the program's own; a host test (vit_chunk_test) holds it.
#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace vit {

// The tests whose verdicts compare a span with the unsplit run's.
inline const std::vector<std::string>& ring_tests_comparing_spans() {
  static const std::vector<std::string> v = {"correct", "control", "pair", "quarter", "chunktime", "chunkmore"};
  return v;
}

inline bool ring_test_needs_reference(const std::vector<std::string>& tests, size_t index) {
  auto on = [&](const char* t) { return std::find(tests.begin(), tests.end(), t) != tests.end(); };
  return on("correct") || on("pair") || on("quarter") || on("chunktime") || on("chunkmore") || (on("control") && index < 2);
}

inline uint64_t fnv1a64(const std::vector<uint8_t>& v) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint8_t b : v) h = (h ^ b) * 0x100000001b3ull;
  return h;
}
struct RepeatHashes {
  uint64_t first = 0;
  bool have = false;
  int repeats = 0, differing = 0;
  void run(bool counted, const std::vector<uint8_t>& span) {
    const uint64_t h = fnv1a64(span);
    if (!counted) {
      first = h, have = true;
      return;
    }
    if (!have) return;
    ++repeats;
    differing += h != first;
  }
};

}  // namespace vit
