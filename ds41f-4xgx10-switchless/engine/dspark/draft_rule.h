// The draft pass's optional switches, their ranges and parsers (host only, no GPU; tested by model/tests/exact_rule_test.cpp).
// dspark.cu reads the values through these; server/main.cpp refuses a start whose value is outside its range
// (model/exact_rule.h, env_error), so a mistyped value never runs as another one. Both switches change drafts only: the target
// verifies every draft, so no token differs.
//
//   DSGB10_DRAFT_HEAD4_BATCH=N   0 | 1..kMaxPassRows   a draft pass over several sessions of at most N rows reads the MXFP4 head
//                                                       once as one GEMM, in place of the FP8 copy (when unset or 0, it does not)
//   DSGB10_DRAFT_FP4=BITS        0..15                 the draft model's own dense weights also as MXFP4 (made at the start from the FP8
//                                                       ones, kept beside them), read by a batch pass of 2 or 3 sessions: 1 the shared
//                                                       experts, 2 wo_b, 4 wo_a, 8 wq_b (when unset or 0, none)
//   DSGB10_DRAFT_SPLITS=1        0 | 1                  a draft pass of kOneSplitRows rows or more runs sparse_attn in one split, so
//                                                       it needs no merge pass (when unset or 0, it uses kSplits splits at every size)
#pragma once

namespace dspark::rule {

// The most rows a draft pass has: kDraftModel rows per session, kWideEnts sessions (dspark.h; dspark.cu asserts they agree).
constexpr int kMaxPassRows = 160;

// The rows from which DSGB10_DRAFT_SPLITS=1 takes one split: one CTA per row is enough to fill the GPU from there.
constexpr int kOneSplitRows = 48;

// Parses a whole decimal number up to `max`, with no sign and no trailing text. Returns false if the text is not such a number.
inline bool parse_rows(const char* e, int max, int* v) {
  if (!e || !*e) return false;
  long x = 0;
  for (const char* p = e; *p; ++p) {
    if (*p < '0' || *p > '9') return false;
    x = x * 10 + (*p - '0');
    if (x > max) return false;
  }
  *v = (int)x;
  return true;
}

// Unset or empty means 0 (off). Otherwise the value, 0..kMaxPassRows; -1 when the text is not a valid value.
inline int head4_batch(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_rows(e, kMaxPassRows, &v) ? v : -1;
}

// The parts of DSGB10_DRAFT_FP4.
constexpr int kFp4Shared = 1, kFp4WoB = 2, kFp4WoA = 4, kFp4WqB = 8, kFp4Bits = kFp4Shared | kFp4WoB | kFp4WoA | kFp4WqB;

// Unset or empty means 0 (none). Otherwise a sum of the parts, 0..kFp4Bits; -1 when the text is not a valid sum.
inline int draft_fp4(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_rows(e, kFp4Bits, &v) && !(v & ~kFp4Bits) ? v : -1;
}

// Unset or empty means 0 (off). Otherwise 0 or 1; -1 when the text is neither.
inline int draft_splits(const char* e) {
  if (!e || !*e) return 0;
  int v;
  return parse_rows(e, 1, &v) ? v : -1;
}

}  // namespace dspark::rule
