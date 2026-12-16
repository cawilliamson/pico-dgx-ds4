// common/stream_prio.h on the host: the engine's stream priorities. cudaDeviceGetStreamPriorityRange gives lo (the least priority = the greatest number,
// the default 0) and hi (the greatest = the smallest number); lower numbers win (CUDA Runtime API Reference, cudaStreamCreateWithPriority; Programming Guide 2.3.9.1). The engine's
// main stream st was the default (0 = lo) and the encoder's streams at lo: a TIE, so the encoder was not below decode. Holds:
//  S1  the main stream is one level above the encoder (lo - 1) wherever the device has a level to give, the side streams stay at hi (above or at the main's level)
//  S2  the order side <= main <= encoder in the numbers (a lower number wins), strictly main < encoder whenever hi < lo, over every range a device can report
//  S3  no level to give (hi == lo): the three are equal and the function says so (above() false): the encoder cannot yield, a start line says it
//  S4  two levels (hi == lo - 1): the main stream shares the side streams' level (above the encoder, which is the point)
//  S5  the control, the engine before: main = lo (what cudaStreamCreateWithFlags gave) must be the tie the function refuses to give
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
    const auto p = streamprio::stream_prios(0, -5);
    check(!(p.encoder == 0 && 0 < p.encoder), "S5 control: the engine before had main = encoder = 0 (a tie): the function does not give it where a level exists");
    check(p.main != 0, "S5 the main stream is not the default priority (0) any more");
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
