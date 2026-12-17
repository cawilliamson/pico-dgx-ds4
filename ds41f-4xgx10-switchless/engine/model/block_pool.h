// The disk tier's file as blocks: the space the store's images are written to. The file is a row of blocks of one size (a quarter's image, 12
// grains); an image is one block, or a few that need not lie side by side. A block is in use or free. The free blocks are a queue: the one freed
// longest ago is taken first, so a block just freed is the last to be written over and its old bytes stay readable as long as possible.
// The file's first `reserved` blocks (the store gives it kHeaderBlocks: the file's header, two copies of it, written when the file is made) are in
// use for ever and never an image's; they are never given back or cut, and the queue starts after them.
// Host only: no CUDA header, no file; the offsets are the file's.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/die.h"
#include "model/store_geom.h"

namespace model::detail {

class BlockPool {
 public:
  static constexpr size_t kNone = SIZE_MAX;
  static constexpr size_t kBlock = sgeom::kQuarterDiskBytes;
  static constexpr size_t blocks_for(size_t bytes) { return (bytes + kBlock - 1) / kBlock; }
  static constexpr size_t kHeaderBlocks = 1;  // the blocks at the start of the file that hold its header, not images

  // The file's `bytes`: as many whole blocks as fit, the first `reserved` the file's header (in use, never an image's), the others free, the
  // lowest offset first in the queue. `used` (offsets) are in use instead and out of the queue (what the start's scan gave back). A block at or
  // past the end, a header's, or a repeated one is not a block of the file for an image; returns false.
  bool open(size_t bytes, const std::vector<size_t>& used = {}, size_t reserved = 0) {
    n_ = bytes / kBlock;
    st_.assign(n_, kFree);
    hdr_ = std::min(reserved, n_);
    for (size_t b = 0; b < hdr_; ++b) st_[b] = kUsed | kHeader;
    for (const size_t off : used) {
      if (off % kBlock || off / kBlock >= n_ || st_[off / kBlock] != kFree) return false;
      st_[off / kBlock] = kUsed;
    }
    prev_.assign(n_, kEnd), next_.assign(n_, kEnd);
    head_ = tail_ = kEnd, nfree_ = 0, pairs_ = 0;
    for (size_t b = 0; b < n_; ++b)
      if (state(b) == kFree) push((uint32_t)b);
    return true;
  }
  size_t blocks() const { return n_; }
  // the blocks that can hold images: the file's, minus its header's
  size_t image_blocks() const { return n_ - hdr_; }
  size_t size() const { return n_ * kBlock; }
  size_t free_blocks() const { return nfree_; }
  bool is_free(size_t off) const { return off % kBlock == 0 && off / kBlock < n_ && state(off / kBlock) == kFree; }
  bool in_use(size_t off) const { return off % kBlock == 0 && off / kBlock < n_ && state(off / kBlock) == kUsed; }
  // Takes the block freed longest ago, which is now in use (returns its offset); kNone when none is free.
  size_t take() {
    if (head_ == kEnd) return kNone;
    const uint32_t b = head_;
    unlink(b);
    st_[b] = kUsed;
    return (size_t)b * kBlock;
  }
  // The block freed last, now in use; this is what a stack would give. Only a test's wrong rule asks for it (store_core.h kFreedFirst).
  size_t take_newest() {
    if (tail_ == kEnd) return kNone;
    const uint32_t b = tail_;
    unlink(b);
    st_[b] = kUsed;
    return (size_t)b * kBlock;
  }
  // A block in use becomes free and goes to the end of the queue.
  void give(size_t off) {
    const uint32_t b = block_of(off, kUsed);
    if (st_[b] & kHeader) die_header(off, "given back");
    st_[b] = kFree;
    push(b);
  }
  // The file made `bytes` long: the new blocks join the queue at its end, the lowest first. A size that is not longer changes nothing.
  void grow(size_t bytes) {
    const size_t n = bytes / kBlock;
    if (n <= n_) return;
    st_.resize(n, kFree), prev_.resize(n, kEnd), next_.resize(n, kEnd);
    for (size_t b = n_; b < n; ++b) push((uint32_t)b);
    n_ = n;
  }
  // The file is cut to `bytes`: blocks at or past the new end leave the queue. None may be in use (the caller gives them up first); returns false,
  // with nothing changed, when one is.
  bool shrink(size_t bytes) {
    const size_t n = bytes / kBlock;
    if (n >= n_) return true;
    if (n < hdr_) die_header(0, "cut off the file");
    for (size_t b = n; b < n_; ++b)
      if (state(b) == kUsed) return false;
    for (size_t b = n; b < n_; ++b)
      if (state(b) == kFree) unlink((uint32_t)b);
    n_ = n;
    st_.resize(n), prev_.resize(n), next_.resize(n);
    return true;
  }
  // the free blocks in queue order (a test)
  template <class F>
  void each_free(F&& f) const {
    for (uint32_t b = head_; b != kEnd; b = next_[b]) f((size_t)b * kBlock);
  }
  // A fingerprint of the file's blocks as the queue holds them, for a digest: the order of the queue (a sequence of distinct blocks is its first
  // block and its pairs of neighbours, and the pairs are summed as they come and go, so computing it takes no walk of the queue).
  uint64_t fingerprint() const { return pair_hash(n_, nfree_) ^ pair_hash(head_, tail_) ^ pairs_; }

 private:
  static constexpr uint32_t kEnd = UINT32_MAX;
  // st_: each block's state, and whether the block is the file's header (in use for ever, never an image's)
  enum : uint8_t { kUsed = 0, kFree = 1, kStateMask = 3, kHeader = 0x40 };
  uint8_t state(size_t b) const { return st_[b] & kStateMask; }
  uint32_t block_of(size_t off, uint8_t want) const {
    if (off % kBlock || off / kBlock >= n_ || state(off / kBlock) != want) die_state(off);
    return (uint32_t)(off / kBlock);
  }
  [[noreturn]] void die_header(size_t off, const char* what) const {
    die("state: the disk tier's block at %zu is the file's header and was %s", off, what);
  }
  [[noreturn]] void die_state(size_t off) const {
    die("state: the disk tier's block at %zu is not one of the file's, or not in the state the store says", off);
  }
  static uint64_t pair_hash(uint64_t a, uint64_t b) {  // splitmix64 over the two
    uint64_t x = (a << 32 | (b & 0xFFFFFFFFull)) + (a >> 32) * 0x9E3779B97F4A7C15ull + 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
  void push(uint32_t b) {
    prev_[b] = tail_, next_[b] = kEnd;
    if (tail_ != kEnd) next_[tail_] = b, pairs_ += pair_hash(tail_, b);
    else head_ = b;
    tail_ = b;
    ++nfree_;
  }
  void unlink(uint32_t b) {
    const uint32_t p = prev_[b], n = next_[b];
    if (p != kEnd) pairs_ -= pair_hash(p, b);
    if (n != kEnd) pairs_ -= pair_hash(b, n);
    if (p != kEnd && n != kEnd) pairs_ += pair_hash(p, n);
    if (p != kEnd) next_[p] = n;
    else head_ = n;
    if (n != kEnd) prev_[n] = p;
    else tail_ = p;
    --nfree_;
  }
  size_t n_ = 0, nfree_ = 0, hdr_ = 0;
  uint64_t pairs_ = 0;  // the sum of pair_hash over the queue's neighbours
  uint32_t head_ = kEnd, tail_ = kEnd;
  std::vector<uint8_t> st_;
  std::vector<uint32_t> prev_, next_;
};

}  // namespace model::detail
