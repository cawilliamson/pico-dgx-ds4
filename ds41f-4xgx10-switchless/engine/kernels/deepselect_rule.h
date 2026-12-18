// DSGB10_PF_DEEPSELECT, its values and the sizes it applies to (host only, no GPU; tested by model/tests/exact_rule_test.cpp).
// kernels/prefill_index.cu reads the value through this; server/main.cpp refuses a start whose value is outside it
// (model/exact_rule.h, env_error), so a mistyped value never runs as another one. The selection it makes is the same bit for bit
// (the same positions and keys for every row), so the four ranks need not agree on it and no collective depends on it.
//
//   0 (or unset)  the scores of a batch of rows are written to memory and selected from there (index_score_p, attn::index_topk)
//   1             long scans (kMinPositions or more): the scores are filtered against each row's running 512th best before they
//                 are written, and only the survivors are kept (kernels/prefill_index.cu, "DeepSelect")
//   2             the same at any scan of kMinPositionsAny positions or more (for the tests)
#pragma once

namespace dsk::deepselect {

constexpr int kMinPositions = 98304;     // mode 1: compressed positions in the scan (about 196K tokens at ratio 2)
constexpr int kMinPositionsAny = 4096;   // mode 2
constexpr int kMaxPositions = 1 << 24;   // the positions the exact tie-break sorts (three bytes of position)

// Unset or empty means 0. Otherwise 0, 1 or 2; -1 when the text is not a valid value.
inline int mode(const char* e) {
  if (!e || !*e) return 0;
  if (e[1] == 0 && e[0] >= '0' && e[0] <= '2') return e[0] - '0';
  return -1;
}

}  // namespace dsk::deepselect
