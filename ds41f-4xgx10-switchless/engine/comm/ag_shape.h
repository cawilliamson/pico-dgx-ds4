// The all-gather's thread shape and what it leaves beside the encoder's own kernels. The wide block (1,024
// threads, 37 registers) cannot start beside more than one attention block and keeps a GEMM off its SM
// while it waits; the thin block (256 threads, at most kAgThinMaxRegs registers) sits beside all three
// attention blocks and one GEMM CTA. No CUDA: comm/tests/ag_chunk_test.cpp includes it;
// comm/tests/ag_shape_check.sh holds the kernel's registers.
#pragma once

namespace comm {

constexpr int kSmRegs = 65536;  // a GB10 SM's 32-bit registers
constexpr int kAgWideThreads = 1024;
constexpr int kAgThinThreads = 256, kAgThinUnroll = 4;
constexpr int kAgThinMaxRegs = 48;  // 48 x 256 = 12,288 <= the 13,312 three attention blocks leave (56 x 256 = 14,336 is not)

constexpr int regs_alloc(int regs, int threads) { return (regs + 7) / 8 * 8 * threads; }
constexpr int regs_free(int blocks, int regs, int threads) { return kSmRegs - blocks * regs_alloc(regs, threads); }
constexpr bool fits_beside(int regs, int threads, int free_regs) { return regs_alloc(regs, threads) <= free_regs; }

}  // namespace comm
