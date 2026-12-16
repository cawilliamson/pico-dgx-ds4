// The ranks' skew inside a gather's wait, from the probe's per-gather stamps. The four GPUs' globaltimers
// are unrelated clocks, so each rank's post is placed against its own previous gather's end: the rank with
// the largest gap posted last, skew_r(g) = max gap - gap_r, and the wait is skew + transfer. No CUDA:
// vit_chunk_test holds it and vit_ring_test's probe applies it.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace vit {

struct GatherStamp {
  uint64_t post = 0, arrive = 0, end = 0;
};
struct SkewRow {
  bool valid = false;
  double wait_ms = 0, skew_ms = 0, transfer_ms = 0;
  int latest = -1;
};

inline std::vector<SkewRow> skew_split(const std::array<std::vector<GatherStamp>, 4>& r, int me) {
  const size_t n = r[0].size();
  for (const auto& v : r)
    if (v.size() != n) return {};
  std::vector<SkewRow> rows(n);
  for (size_t g = 0; g < n; g++) {
    const GatherStamp& m = r[(size_t)me][g];
    rows[g].wait_ms = ((double)m.arrive - (double)m.post) * 1e-6;
    if (g == 0) continue;
    double gap[4], big = -1e300;
    int latest = 0;
    for (int k = 0; k < 4; k++) {
      gap[k] = (double)((int64_t)r[(size_t)k][g].post - (int64_t)r[(size_t)k][g - 1].end);
      if (gap[k] > big) big = gap[k], latest = k;
    }
    rows[g].valid = true;
    rows[g].skew_ms = (big - gap[me]) * 1e-6;
    rows[g].transfer_ms = rows[g].wait_ms - rows[g].skew_ms;
    rows[g].latest = latest;
  }
  return rows;
}

}  // namespace vit
