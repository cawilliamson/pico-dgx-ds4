// The block count of a grid-barrier collective on a given number of SMs (no CUDA: the host tests include it).
#pragma once

#include <atomic>
#include <cstdint>

namespace comm {

// The blocks of a grid-barrier collective (post_grid counts every block's arrival before the bell, wait_all spins) on `sms` SMs: each
// block is kThreads (1024) threads, one an SM, so a grid of more blocks than SMs never has them all resident and never rings (the
// encoder's all-gather at 16 blocks in an 8-SM green context hangs every rank at its first image). `want` on the whole GPU.
inline int grid_blocks(int sms, int want = 16) {
  return sms < 1 ? 1 : sms < want ? sms : want;
}

// The most blocks a grid-barrier collective on the engine's own streams may take. Its 1024-thread blocks take a whole SM each, so a
// main collective of more blocks than the SMs outside the encoder's green context is never all resident while an encoder gather spins
// there, and the two wait on each other across the ranks (cuda-gdb on rank 0 shows comm::allgather_kernel's 48 blocks on 40 SMs
// beside the encoder's 8). The rule is static (main never waits on the encoder): the ceiling is the whole GPU until the encoder
// beside decode starts, and from then on, for the engine's life, the SMs outside its green context, for every main collective,
// launched now or captured into a step graph that is replayed whenever. Nothing turns it on for a unit or off after one: text
// requests lose nothing with the ceiling held (decode and the others' prefill first token stay within their spread without it), and a
// ceiling of the moment is one no captured graph can follow.
struct MainGrid {
  std::atomic<int> full{48};  // the GPU's SMs
  std::atomic<int> cap{48};   // a main collective's most blocks: the whole GPU, or the SMs outside the green context once the encoder started
};
inline MainGrid& main_grid() {
  static MainGrid g;
  return g;
}
// the GPU's SMs: the ceiling is the whole GPU (no encoder beside decode yet)
inline void set_main_grid_full(int sms) { main_grid().full = sms < 1 ? 1 : sms; main_grid().cap = main_grid().full.load(); }
inline int main_grid_cap() { return main_grid().cap.load(std::memory_order_relaxed); }
// The encoder beside decode starts (before its worker, before anything is served): the ceiling is `bcap`, the SMs outside its green
// context, from here on. The step graphs captured before it are dropped by the caller (Model::vision_beside_start).
inline void set_main_grid_beside(int bcap) { main_grid().cap = bcap < 1 ? 1 : bcap; }
// a main collective's block count: at least 1, at most the ceiling
inline int clamp_main_blocks(int blocks) {
  const int cap = main_grid_cap();
  return blocks < 1 ? 1 : blocks > cap ? cap : blocks;
}

// The largest grid a main-stream grid-barrier kernel launches with a fixed count, never clamped (fused.cu's kArGrid all-reduces, 40
// blocks of 1024 threads): the SMs outside the encoder's green context must hold it whole.
constexpr int kMainFixedGrid = 40;
inline bool beside_sms_ok(int all_sms, int beside_sms) { return beside_sms > 0 && all_sms - beside_sms >= kMainFixedGrid; }
inline int beside_sms_max(int all_sms) { return all_sms - kMainFixedGrid; }

}  // namespace comm
