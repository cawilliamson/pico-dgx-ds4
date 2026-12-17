// What a start finds in the disk tier's file: the head of every block, read as page 1 of its zone, 4 KiB each, with O_DIRECT and many reads in
// flight (measured on a GB10 node's drive: 699,050 blocks in 2.2 s with 32 in flight). Block 0 is the file header's and is not read here.
// A head counts when it is valid (block_head.h: magic, check, kind, ranges); a block that was never written, or whose head is torn, is not a head.
// Host only.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/block_head.h"

namespace model::blockhead {

// A valid head found at a block, in the few words a start keeps of it (the sums are read with the data, when a block is read).
struct ScanHead {
  uint64_t save = 0, used = 0, conv = 0, zone_sum = 0;
  uint32_t block = 0, handle = 0, written = 0, zone_len = 0;
  int32_t piece = 0, pos = 0;
  int8_t list = 0;
  uint8_t kind = 0, rank = 0, index = 0, count = 1;
};

inline ScanHead scan_head_of(const BlockHead& b, size_t block) {
  ScanHead s;
  s.save = b.save, s.used = b.used, s.conv = b.conv, s.zone_sum = b.zone_sum;
  s.block = (uint32_t)block, s.handle = b.handle, s.written = b.written, s.zone_len = b.zone_len;
  s.piece = b.piece, s.pos = b.pos;
  s.list = (int8_t)b.list, s.kind = (uint8_t)b.kind, s.rank = (uint8_t)b.rank, s.index = (uint8_t)b.index, s.count = (uint8_t)b.count;
  return s;
}
// the fields the reader's questions use (refusal, continues); the sums, factor and the rest are not kept
inline BlockHead head_of(const ScanHead& s) {
  BlockHead b;
  b.save = s.save, b.used = s.used, b.conv = s.conv, b.zone_sum = s.zone_sum, b.handle = s.handle, b.written = s.written, b.zone_len = s.zone_len;
  b.piece = s.piece, b.pos = s.pos, b.list = s.list, b.kind = s.kind, b.rank = s.rank, b.index = s.index, b.count = s.count;
  b.block = s.block;
  return b;
}

struct ScanResult {
  size_t blocks = 0;         // the number of blocks of the file after the header's (the reads made)
  size_t failed = 0;         // reads that failed (an error from the drive or a short file, not a torn page)
  std::vector<ScanHead> heads;  // the valid heads, by block, lowest first
  uint64_t max_save = 0;     // the largest save number in any valid head
  uint32_t max_handle = 0;   // the largest writer handle in any valid head
  uint64_t max_used = 0;     // the largest logical use number in any valid head
  double seconds = 0;
  // the head at block `b`, or null
  const ScanHead* find(size_t b) const {
    size_t lo = 0, hi = heads.size();
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (heads[mid].block < b) lo = mid + 1;
      else hi = mid;
    }
    return lo < heads.size() && heads[lo].block == b ? &heads[lo] : nullptr;
  }
  void note(const ScanHead& h) {
    heads.push_back(h);
    if (h.save > max_save) max_save = h.save;
    if (h.handle > max_handle) max_handle = h.handle;
    if (h.used > max_used) max_used = h.used;
  }
};

}  // namespace model::blockhead
