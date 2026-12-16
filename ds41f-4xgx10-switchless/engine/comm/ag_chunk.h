// The piece of a multi-buffer all-gather (comm::allgather_multi): a contribution goes to the ring in pieces
// of at most one piece, so only the copy-out of the last piece is exposed after the last arrival. The
// ring's cap (4 MiB) is the most a slot holds; a caller whose gathers are shorter and run beside compute
// may ask for smaller pieces. No CUDA: comm/tests/ag_chunk_test.cpp includes it.
#pragma once
#include <cstddef>
#include <cstdint>

namespace comm {

// A piece smaller than this costs more in its post than its wire saves.
constexpr uint32_t kAgMinChunk = 64u << 10;

// The piece of an all-gather on a ring of capacity `cap`: want 0 = the ring's own (cap rounded down to 64),
// else want rounded down to a multiple of 64, within kAgMinChunk and the cap.
inline uint32_t ag_chunk_bytes(uint32_t cap, uint32_t want) {
  const uint32_t top = cap & ~63u;
  if (want == 0 || want >= top) return top;
  uint32_t w = want & ~63u;
  if (w < kAgMinChunk) w = kAgMinChunk;
  return w < top ? w : top;
}
inline size_t ag_pieces(size_t total, uint32_t piece) { return piece ? (total + piece - 1) / piece : 0; }
inline uint32_t ag_piece_len(size_t total, uint32_t piece, size_t j) {
  return (uint32_t)(total - j * piece < piece ? total - j * piece : piece);
}

}  // namespace comm
