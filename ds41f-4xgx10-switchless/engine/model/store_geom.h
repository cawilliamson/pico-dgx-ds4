// The store's geometry: the constants the store's bookkeeping needs, and the plain values the engine hands it at start. Host
// only (no CUDA header), so the bookkeeping builds and runs on the host. Each constant is checked against the header that owns
// it in state.cu (static_assert), so the two cannot drift.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "model/config.h"
#include "model/quarter_map.h"

namespace model::sgeom {

constexpr int kChunkShift = 13, kChunkEntries = 1 << kChunkShift;  // entries in a chunk number (attn.h)
constexpr int kSnapRows = 128;                                      // positions a window bookmark holds (prefill.h)
constexpr int kMapLookahead = 4096;                                 // positions a line's lists grow beyond what a step needs (impl.h)
constexpr size_t kPoolGrain = 64 << 10;                             // the disk tier's blocks: multiples of 64 KiB, at 64 KiB offsets
constexpr size_t kBk = (size_t)kChunkEntries * 256;                 // a bookmark number's bytes: its KV slice, 2 MiB
constexpr int kSlotShift = 2;                                       // a quarter slot is (number << 2) | quarter
constexpr size_t kQuarterBytes = quarter::kQuarterBytes;            // a quarter slot's bytes: a quarter of a number in every array
constexpr size_t kQuarterDiskBytes = quarter::kDiskBytes;           // a quarter's image on the disk tier: 12 grains, the quarter, then the zone with its head
// An image of a bookmark under the imager is this rank's slice of its bytes in the data areas of as many blocks as the slice needs (a block
// is a quarter image's size), each block with its head: one for a window bookmark, two or three for the end bookmark, by its size (with the
// draft module's windows three). `kMaxEndImageBytes` is the largest size the end bookmark's image can have, for the buffers made before the settings
// are known.
constexpr size_t kBookmarkImageBytes = kQuarterDiskBytes;
constexpr size_t kMaxEndImageBytes = blockhead::kMaxMarkerBlocks * kQuarterDiskBytes;
constexpr size_t bookmark_image_bytes(size_t bookmark_bytes) { return quarter::bk_blocks(bookmark_bytes) * kQuarterDiskBytes; }
static_assert(quarter::kEntries == (1u << kChunkShift) && kQuarterDiskBytes % kPoolGrain == 0, "a quarter's block is whole grains");

// the entries of list k's piece i that hold saved positions when `saved` positions are saved: all of them for a full piece, the written count for the last
inline int piece_entries(int saved, int k, size_t i) {
  const int ratio = k < 3 ? 2 : 1, total = (saved + ratio - 1) / ratio;
  return std::min(kChunkEntries, total - (int)i * kChunkEntries);
}

// the pieces of list k that hold saved positions when `saved` positions are saved (the entries the step reaches past them are not pieces of the conversation)
inline int pieces_holding(int saved, int k) {
  const int ratio = k < 3 ? 2 : 1, total = (saved + ratio - 1) / ratio;
  return total <= 0 ? 0 : (total + kChunkEntries - 1) / kChunkEntries;
}

// What the engine tells the store about itself once, when it makes it.
struct StoreGeom {
  int rank = 0;
  int nslots = 1, nunits = 1;
  int list_len = 0;                       // numbers a line's list can hold
  int max_ctx = 0;
  int unit_of[kMaxSlots] = {};            // slot -> unit
  int slot_ctx[kMaxSlots] = {};           // positions slot s can hold
  size_t image_bytes = 0;                 // a chunk number's bytes across the four arrays
  size_t snap_bytes = 0, end_bytes = 0;   // a window bookmark and an end bookmark (the draft module's part counted when loaded)
  bool spec = false;                      // the draft module is loaded
  bool poison = false;                    // taken numbers hold 0xFF until written, given-back ones 0xFD
  bool has_ring = false;                  // a host ring exists: a read-back's cut is agreed across the ranks
  bool split = false;                     // --kv-split cache: quarter images on the disk tier, the kept index of layout K4, its write agreed
  // Every write to the disk tier is each rank's own quarter, made in the background on the image stream (image,
  // settle); a stored conversation is marked (clean pieces become ghosts) and never copied; eviction takes clean pieces only; the
  // kept index is K5. The engine sets it (state.cu make_store); a host test that tests the old rules leaves it false.
  bool imager = false;
  bool mark = false;                      // with the imager: a settle marks the idle conversations (--kv-split tiered | max); off images and marks nothing
  // The disk tier keeps this share of its blocks free (percent, and at least `reserve_floor` blocks): a take that would leave fewer first frees the least recently used conversation, so a block
  // freed is not written over soon. It is the same on every rank (the first rank's value). 0 means none.
  int reserve_pct = 0, reserve_floor = 0;
  bool results = true;                    // stored image results are kept (DSGB10_IMAGE_RESULTS; rank 0's setting applies to every rank): when off, a start recovers no entry and no file side is opened
  bool end_own = false;                   // with the imager: the end bookmark's take may send the conversation's own window bookmarks to their images
                                          // (a store with nothing else to give). A trace recorded before the setting replays without it
};

}  // namespace model::sgeom
