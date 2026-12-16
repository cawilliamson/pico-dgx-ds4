// common/stream_prio.h on the host: the engine's stream
// priorities (lo: the least priority; hi: the greatest).
// Holds: the main stream is one level above the encoder (lo - 1)
// where a level is free, the side streams stay at hi, the store's image stream (sg) is at the main stream's
// level, and the control (main = lo, a tie) is refused.
// Command: stream_prio_test (exit 0 = all pass)
#include <cstdio>
#include <string>

#include "common/stream_prio.h"

namespace {
int fails = 0, checks = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  fails += !ok;
}
}  // namespace

int main() {
  {
    const auto p = streamprio::stream_prios(0, -5);
    check(p.encoder == 0 && p.main == -1 && p.side == -5, "S1 range [0, -5]: encoder 0, main -1, side -5 (got " + std::to_string(p.encoder) + " " + std::to_string(p.main) + " " + std::to_string(p.side) + ")");
    check(p.above(), "S1 the main stream is above the encoder");
  }
  bool order = true, strict = true;
  for (int hi = 0; hi >= -10; hi--) {
    const auto p = streamprio::stream_prios(0, hi);
    order &= p.side <= p.main && p.main <= p.encoder && p.side >= hi && p.encoder <= 0;
    strict &= (hi < 0) == (p.main < p.encoder);
  }
  check(order, "S2 side <= main <= encoder, all within [hi, lo], for every range [0, 0] .. [0, -10]");
  check(strict, "S2 the main stream is strictly above the encoder exactly when the device has a level above lo");
  {
    const auto p = streamprio::stream_prios(0, 0);
    check(p.encoder == 0 && p.main == 0 && p.side == 0 && !p.above(), "S3 one level: all three at 0, above() false");
  }
  {
    const auto p = streamprio::stream_prios(0, -1);
    check(p.encoder == 0 && p.main == -1 && p.side == -1 && p.above(), "S4 two levels: main and side share -1, above the encoder");
  }
  {
    streamprio::Prios before{};
    before.encoder = 0, before.main = 0, before.imager = 0, before.side = -5;
    check(!before.above(), "S5 control: main = encoder (what cudaStreamCreateWithFlags gave) is a tie, and above() says it is not above");
    const auto p = streamprio::stream_prios(0, -5);
    check(p.main != before.main && p.above(), "S5 the function does not give that tie where a level exists");
    check(p.main != 0, "S5 the main stream is not the default priority (0) any more");
  }
  {
    check(streamprio::stream_prios(0, -1).side_shares_main() && streamprio::stream_prios(0, 0).side_shares_main(), "S7 two levels, or one: the side streams share the main stream's level");
    bool apart = true;
    for (int hi = -2; hi >= -10; hi--) apart &= !streamprio::stream_prios(0, hi).side_shares_main() && streamprio::stream_prios(0, hi).side < streamprio::stream_prios(0, hi).main;
    check(apart, "S7 three levels or more ([0, -2] .. [0, -10]): the side streams are above the main stream");
  }
  {
    const auto p = streamprio::stream_prios(0, -5);
    check(p.imager == p.main && p.imager == -1 && p.imager < p.encoder, "S6 range [0, -5]: the store's image stream at -1, the main stream's level, above the encoder's 0");
    bool same = true, above = true;
    for (int hi = 0; hi >= -10; hi--) {
      const auto q = streamprio::stream_prios(0, hi);
      same &= q.imager == q.main && q.imager >= hi && q.imager <= q.encoder;
      above &= (hi < 0) == (q.imager < q.encoder);
    }
    check(same, "S6 the image stream is at the main stream's level, within [hi, lo], for every range [0, 0] .. [0, -10]");
    check(above, "S6 the image stream is above the encoder exactly when the main stream is");
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
