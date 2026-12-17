// The disk tier's blocks (model/block_pool.h; host only, no GPU): the file is whole blocks; a block taken is the one freed longest ago; a pool
// built from what the scan gave back has those blocks in use and the rest free in offset order; growing adds blocks at the end of the queue,
// shrinking takes the cut blocks out of it. The file's header block is never given back or cut (the pool ends the process: a test's handler throws).
// Each row has the answer a plain stack or a best fit would not give.
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/die.h"
#include "model/block_pool.h"

using model::detail::BlockPool;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what.c_str());
  else std::printf("ok   %s\n", what.c_str());
}

constexpr size_t B = BlockPool::kBlock;

static void die_throws(const std::string& m) { throw std::runtime_error(m); }
template <class F>
static bool dies(F&& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

static std::vector<size_t> queue(const BlockPool& p) {
  std::vector<size_t> q;
  p.each_free([&](size_t o) { q.push_back(o / B); });
  return q;
}
int main() {
  g_die_handler = die_throws;
  // the file is whole blocks, the lowest offset first
  {
    BlockPool p;
    check(p.open(5 * B + 10 * 65536) && p.blocks() == 5 && p.size() == 5 * B && p.free_blocks() == 5, "a file of five blocks and ten grains is five blocks");
    check(p.take() == 0 && p.take() == B && p.take() == 2 * B, "the first three taken are blocks 0, 1, 2");
  }
  // the block freed longest ago comes first: not a stack, not the lowest offset
  {
    BlockPool p;
    p.open(6 * B);
    for (int i = 0; i < 6; ++i) p.take();
    p.give(4 * B), p.give(1 * B), p.give(3 * B);
    check(queue(p) == std::vector<size_t>({4, 1, 3}), "freed 4, 1, 3: the queue is 4, 1, 3");
    check(p.take() == 4 * B, "the block freed longest ago is taken first, not the lowest or the last");
    p.give(4 * B);
    check(queue(p) == std::vector<size_t>({1, 3, 4}), "a block freed again goes to the end");
    check(p.take() == B && p.take() == 3 * B && p.take() == 4 * B && p.take() == BlockPool::kNone, "the rest in order, then none");
  }
  // a block just freed is the last to be taken while never-used ones remain
  {
    BlockPool p;
    p.open(4 * B);
    const size_t a = p.take();
    p.give(a);
    check(p.take() == B && p.take() == 2 * B && p.take() == 3 * B && p.take() == a, "block 0 freed at once is taken after 1, 2 and 3");
  }
  // a pool built from what the scan gave back: its blocks are in use, the others free in offset order
  {
    BlockPool p;
    check(p.open(8 * B, {5 * B, 1 * B, 6 * B}) && queue(p) == std::vector<size_t>({0, 2, 3, 4, 7}) && p.in_use(5 * B) && !p.is_free(1 * B), "blocks 1, 5, 6 are in use; 0, 2, 3, 4, 7 are free");
    BlockPool q;
    check(!q.open(4 * B, {2 * B, 2 * B}), "a block given twice is refused");
    check(!q.open(4 * B, {4 * B}), "a block past the end is refused");
    check(!q.open(4 * B, {B + 65536}), "an offset that is not a block's is refused");
  }
  // growing: the new blocks are the last of the queue, lowest first
  {
    BlockPool p;
    p.open(3 * B);
    p.take(), p.give(0);
    p.grow(5 * B + 3);
    check(p.blocks() == 5 && queue(p) == std::vector<size_t>({1, 2, 0, 3, 4}), "grown to five blocks: 3 and 4 join after the freed 0");
    p.grow(4 * B);
    check(p.blocks() == 5, "a shorter size changes nothing");
  }
  // shrinking: blocks past the end leave the queue; one in use refuses
  {
    BlockPool p;
    p.open(8 * B);
    for (int i = 0; i < 8; ++i) p.take();
    p.give(7 * B), p.give(2 * B);
    check(!p.shrink(5 * B) && p.blocks() == 8, "block 5 is in use: no cut at five blocks, nothing changed");
    p.give(5 * B), p.give(3 * B), p.give(4 * B), p.give(0 * B), p.give(6 * B), p.give(1 * B);
    check(p.shrink(5 * B) && p.blocks() == 5 && queue(p) == std::vector<size_t>({2, 3, 4, 0, 1}), "cut to five blocks: 5, 6, 7 gone from the queue, the order of the rest kept");
    check(p.take() == 2 * B, "the queue still serves");
  }
  // the fingerprint follows the queue's order, whatever the history that made it
  {
    BlockPool a, b, d;
    a.open(6 * B), b.open(6 * B), d.open(6 * B);
    for (BlockPool* p : {&a, &b, &d})
      for (int i = 0; i < 6; ++i) p->take();
    a.give(1 * B), a.give(4 * B), a.give(2 * B);
    b.give(1 * B), b.give(2 * B), b.give(4 * B);
    d.give(1 * B), d.give(4 * B), d.give(2 * B);
    check(a.fingerprint() == d.fingerprint(), "the same blocks freed in the same order have the same fingerprint");
    check(a.fingerprint() != b.fingerprint(), "the same blocks in another order have another");
    BlockPool e, f;
    e.open(6 * B), f.open(6 * B);
    for (BlockPool* p : {&e, &f})
      for (int i = 0; i < 6; ++i) p->take();
    e.give(3 * B), e.give(1 * B), e.give(5 * B), e.take();   // 1, 5
    f.give(1 * B), f.give(5 * B);                            // 1, 5
    check(queue(e) == queue(f) && e.fingerprint() == f.fingerprint(), "a queue cut at the front by a take is the same queue, and the same fingerprint, as one never longer");
  }
  // the file's first block is its header's: in use for ever, never an image's, and the queue starts after it
  {
    BlockPool p;
    check(p.open(6 * B, {}, BlockPool::kHeaderBlocks) && p.blocks() == 6 && p.image_blocks() == 5 && p.free_blocks() == 5 && p.size() == 6 * B,
          "a file of six blocks with the header's: five for images, all five free");
    check(queue(p) == std::vector<size_t>({1, 2, 3, 4, 5}) && p.in_use(0) && !p.is_free(0), "the queue starts at block 1, block 0 is in use");
    check(p.take() == 1 * B && p.take() == 2 * B, "the first block an image takes is the second of the file");
    check(dies([&] { p.give(0); }) && p.in_use(0), "the header's block is not given back");
    check(dies([&] { p.shrink(0); }) && p.blocks() == 6, "a cut that takes it ends the process");
    check(p.shrink(5 * B) && p.blocks() == 5 && p.image_blocks() == 4, "a cut of the end leaves it");
    p.grow(8 * B);
    check(p.blocks() == 8 && p.image_blocks() == 7 && queue(p) == std::vector<size_t>({3, 4, 5, 6, 7}), "grown, the new blocks join the queue and the header's block is not one");
    check(!p.open(4 * B, {0}, BlockPool::kHeaderBlocks), "a scan that gives back block 0 is not one of this layout's: the pool is refused");
    check(p.open(4 * B, {2 * B}, BlockPool::kHeaderBlocks) && queue(p) == std::vector<size_t>({1, 3}) && p.in_use(2 * B), "a block the scan gave back is in use beside the header's");
    check(p.open(1 * B, {}, BlockPool::kHeaderBlocks) && p.free_blocks() == 0 && p.take() == BlockPool::kNone && p.image_blocks() == 0, "a file of only the header has no block for an image");
    check(p.open(0, {}, BlockPool::kHeaderBlocks) && p.blocks() == 0 && p.image_blocks() == 0, "a file of no blocks has none");
    BlockPool q;
    check(q.open(3 * B) && q.image_blocks() == 3 && queue(q) == std::vector<size_t>({0, 1, 2}), "a pool opened with no header's block is as it was");
  }
  // a million blocks: take and give are not scans
  {
    BlockPool p;
    p.open(700000 * B);
    size_t last = 0;
    for (int i = 0; i < 700000; ++i) last = p.take();
    for (size_t b = 0; b < 700000; b += 3) p.give(b * B);
    check(last == 699999 * B && p.free_blocks() == 233334 && p.take() == 0, "700,000 blocks taken, a third given back, the first of them taken again");
  }
  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "all passed", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
