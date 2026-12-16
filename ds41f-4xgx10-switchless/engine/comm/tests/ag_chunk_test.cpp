// comm/ag_chunk.h on the host: the ring piece of a multi-buffer all-gather (0 asks for the ring's own,
// requests are rounded and bounded, a contribution splits into pieces that add up) and the thin all-gather
// shape's registers beside the encoder's kernels.
// Command: ag_chunk_test (exit 0 = all pass)
#include <cstdio>
#include <initializer_list>
#include <cstdint>

#include "comm/ag_chunk.h"
#include "comm/ag_shape.h"

namespace {
int fails = 0, checks = 0;
void check(bool ok, const char* what, long a = 0, long b = 0) {
  ++checks;
  if (!ok) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
  fails += !ok;
}
}  // namespace

int main() {
  const uint32_t cap = 4u << 20;
  check(comm::ag_chunk_bytes(cap, 0) == (cap & ~63u), "K1 0 asks for the ring's piece", comm::ag_chunk_bytes(cap, 0));
  check(comm::ag_chunk_bytes(1000100, 0) == 1000064, "K1 an odd cap is rounded down to 64", comm::ag_chunk_bytes(1000100, 0));
  check(comm::ag_chunk_bytes(cap, 1u << 20) == (1u << 20), "K2 1 MiB under a 4 MiB cap is 1 MiB", comm::ag_chunk_bytes(cap, 1u << 20));
  check(comm::ag_chunk_bytes(cap, 1000100) == 1000064, "K2 a request that is not a multiple of 64 is rounded down", comm::ag_chunk_bytes(cap, 1000100));
  check(comm::ag_chunk_bytes(cap, 100) == comm::kAgMinChunk, "K2 a request under the floor is the floor", comm::ag_chunk_bytes(cap, 100));
  check(comm::ag_chunk_bytes(cap, 8u << 20) == (cap & ~63u), "K2 a request above the cap is the cap's", comm::ag_chunk_bytes(cap, 8u << 20));
  check(comm::ag_chunk_bytes(cap, cap) == (cap & ~63u), "K2 the cap itself", comm::ag_chunk_bytes(cap, cap));
  check(comm::ag_chunk_bytes(comm::kAgMinChunk / 2, 1u << 20) == ((comm::kAgMinChunk / 2) & ~63u), "K2 a cap under the floor wins over it", comm::ag_chunk_bytes(comm::kAgMinChunk / 2, 1u << 20));
  for (size_t total : std::initializer_list<size_t>{16, 4096, 1000000, 1u << 20, (1u << 20) + 16, 3855360, 7710720, 8u << 20}) {
    const uint32_t piece = comm::ag_chunk_bytes(cap, 1u << 20);
    const size_t n = comm::ag_pieces(total, piece);
    size_t sum = 0;
    bool ok = n == (total + piece - 1) / piece, all16 = true;
    for (size_t j = 0; j < n; j++) {
      const uint32_t l = comm::ag_piece_len(total, piece, j);
      ok &= j + 1 < n ? l == piece : l == total - (n - 1) * piece;
      all16 &= l % 16 == 0 || total % 16 != 0;
      sum += l;
    }
    check(ok && sum == total && all16, "K3 pieces add up to the contribution, all but the last whole", (long)total, (long)n);
  }
  check(comm::ag_pieces(0, 1u << 20) == 0, "K3 an empty contribution has no piece");
  const size_t half_h = 2688ul * 704 * 2;
  check(comm::ag_pieces(half_h, comm::ag_chunk_bytes(cap, 0)) == 1, "K4 a half of h is one piece at the engine's cap", (long)comm::ag_pieces(half_h, comm::ag_chunk_bytes(cap, 0)));
  check(comm::ag_pieces(half_h, comm::ag_chunk_bytes(cap, 1u << 20)) == 4, "K4 and four at 1 MiB", (long)comm::ag_pieces(half_h, comm::ag_chunk_bytes(cap, 1u << 20)));
  const size_t half_o = 2688ul * 256 * 2;
  check(comm::ag_pieces(half_o, comm::ag_chunk_bytes(cap, 1u << 20)) == 2, "K4 a half of o is two at 1 MiB", (long)comm::ag_pieces(half_o, comm::ag_chunk_bytes(cap, 1u << 20)));
  {
    using namespace comm;
    const int attn_free = regs_free(3, 133, 128), gemm_free = regs_free(2, 120, 256), gemm1_free = regs_free(1, 120, 256);
    check(attn_free == 13312, "K5 three attention blocks leave 13,312 registers", attn_free);
    check(!fits_beside(37, kAgWideThreads, attn_free), "K5 the wide all-gather block (37 registers x 1,024 threads) does not sit beside three attention blocks (the o gather's slot wait)", regs_alloc(37, kAgWideThreads), attn_free);
    check(fits_beside(kAgThinMaxRegs, kAgThinThreads, attn_free), "K5 a thin block of kAgThinMaxRegs registers sits beside all three", regs_alloc(kAgThinMaxRegs, kAgThinThreads), attn_free);
    check(!fits_beside(kAgThinMaxRegs + 8, kAgThinThreads, attn_free), "K5 control: eight registers more (56) and it would not: the limit is the right one", regs_alloc(kAgThinMaxRegs + 8, kAgThinThreads), attn_free);
    check(!fits_beside(kAgThinMaxRegs, kAgThinThreads, gemm_free) && fits_beside(kAgThinMaxRegs, kAgThinThreads, gemm1_free) && !fits_beside(37, kAgWideThreads, gemm1_free),
          "K5 beside two GEMM CTAs nothing of the gather fits (it waits for a CTA of 15-40 us), beside one the thin block does and the wide one does not", gemm_free, gemm1_free);
    check(kAgThinThreads * kAgThinUnroll * 8 >= kAgWideThreads * 8 / 1 && kAgThinThreads * kAgThinUnroll == kAgWideThreads,
          "K5 the thin block has as many 16-byte loads in flight as the wide one (threads x unroll = 1,024)", kAgThinThreads * kAgThinUnroll, kAgWideThreads);
  }
  std::printf("%d checks, %d failed\n", checks, fails);
  return fails ? 1 : 0;
}
