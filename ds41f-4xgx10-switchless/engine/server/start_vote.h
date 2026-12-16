// The start-up vote of the encoder beside decode (main.cpp, after Model::vision_beside_start): ONE
// rendezvous after every rank-local decision; a start with two hangs when a rank returns between them. Each
// rank's word says whether its encoder started (bit 0) and its DSGB10_VIT_GATHER=today setting (bit 1). No
// CUDA: server/tests/start_vote_test.cpp holds the rules.
#pragma once
#include <cstdint>

namespace startvote {

constexpr int kRanks = 4;
inline uint64_t word(bool started, bool today) { return (started ? 1u : 0u) | (today ? 2u : 0u); }

enum class Verdict { Ok, NoEncoder, GatherMismatch };
// Every rank sees the same four words: a setting that differs is refused whatever else is the case.
inline Verdict decide(const uint64_t all[kRanks]) {
  for (int r = 1; r < kRanks; r++)
    if ((all[r] >> 1) != (all[0] >> 1)) return Verdict::GatherMismatch;
  for (int r = 0; r < kRanks; r++)
    if (!(all[r] & 1)) return Verdict::NoEncoder;
  return Verdict::Ok;
}

}  // namespace startvote
