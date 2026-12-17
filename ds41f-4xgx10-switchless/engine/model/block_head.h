// What a block of the disk tier's file says about itself. A block is 786,432 bytes: a data area of 729,088 and a zone of 14 pages of 4,096.
// Page 1 of the zone is the block's head, written once with the block and never again; page 2 is reserved and always zero (nothing is written
// in place), pages 3 to 14 hold what a block carries besides its data (a list piece's token ids, a marker's record, an image result's key). A quarter image's data is
// the quarter, a window marker's data is the slice of the bookmark, and the end marker's slice runs over as many blocks as it needs (a block's data is
// the part of the slice that falls in it); each block after the first says it is the continuation of the marker's save.
//
// The whole zone is made by the file's writer thread, after the block's data has landed in the staging slot and before the write (spill.cpp):
// the head from the fields the host gave at queue time and the five sums the image stream put in the slot, the zero page and the pages after it
// from the host (zeros where there is nothing), so a slot that held another block never leaks into this one. No kernel builds a head.
//
// The head's used words are the first 24 (192 bytes), all inside the first 512 bytes of the page, which a drive writes whole or not at all.
// The last used word is a check over the others. It also names what pages 3 to 14 must hold (their length and sum), so a zone that is
// half of one write and half of another is refused though its head is good.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace model::blockhead {

// ---- the block ---------------------------------------------------------------------------------------------------------------
constexpr size_t kBlockBytes = 12 * (size_t)(64 << 10);  // twelve grains of 64 KiB
constexpr size_t kPageBytes = 4096;
constexpr size_t kZonePages = 14;
constexpr size_t kZoneBytes = kZonePages * kPageBytes;
constexpr size_t kDataBytes = kBlockBytes - kZoneBytes;  // a piece's quarter, or a slice's part
// where the pages of the zone are in the block: the head, the reserved page (always zero), then the
// pages a marker's record or a piece's ids will fill. This version writes them as zero.
constexpr size_t kHeadOff = kDataBytes;
constexpr size_t kStampOff = kHeadOff + kPageBytes;
constexpr size_t kAfterStampOff = kStampOff + kPageBytes;  // page 3 onward holds the ids of a list piece or a marker's record
constexpr size_t kAfterStampBytes = kBlockBytes - kAfterStampOff;
constexpr size_t kAtomicBytes = 512;    // what a drive writes whole or not at all; the head lies within it
static_assert(kBlockBytes == 786432 && kZoneBytes == 57344 && kDataBytes == 729088, "the block's sizes");
static_assert(kHeadOff % kPageBytes == 0 && kStampOff % kPageBytes == 0 && kAfterStampOff % kPageBytes == 0, "the pages of the zone are on 4 KiB");
static_assert(kAfterStampBytes == 12 * kPageBytes && kAfterStampBytes % 8 == 0, "the zone's pages after the stamp");

// The number of blocks that a marker's slice of `slice` bytes takes. Its data is kept in the data areas, none of it in a zone.
constexpr size_t slice_blocks(size_t slice) { return slice ? (slice + kDataBytes - 1) / kDataBytes : 1; }
constexpr size_t kMaxMarkerBlocks = 3;  // the end marker with the drafter's windows (the slice is a quarter of 6,074,368 bytes); without them it takes two

// ---- the head ----------------------------------------------------------------------------------------------------------------
enum Kind : uint32_t { kNone = 0, kPiece = 1, kWindow = 2, kEnd = 3, kContinuation = 4, kImage = 5, kKinds = 6 };
constexpr uint64_t kMagic = 0x3130484247514344ull;  // "DCGQBH01", little endian
constexpr int kWords = 24;                         // the words in use; word kWords - 1 is the check
// Where the five sums of a block's data sit in the head's page while the block is made: the words of qsum[0..3] and wsum, which the image
// stream copies there (40 bytes) behind the kernels that made them, and the writer thread reads before it builds the page over them.
constexpr size_t kSumsInPage = 9 * sizeof(uint64_t);
constexpr size_t kSumsBytes = 5 * sizeof(uint64_t);
static_assert(kSumsInPage + kSumsBytes <= kWords * sizeof(uint64_t) && kWords * sizeof(uint64_t) <= kAtomicBytes, "the head's words lie in the first 512 bytes");

// The fields of a head. `list` is the cache list of a piece (0 to 3), or -1 (a window marker) or -2 (the end marker); `piece` is the
// piece's number in its list, or the position of a marker; `pos` is the first position the block's data holds, `written` the entries a
// piece holds or the bytes of a marker's bookmark. `handle` is the conversation that wrote it, which is not always the one that holds it
// (a shared piece is written under one handle), so a reader does not ask for it. `used` is the store's logical use number when the block
// was made. `index` and `count` give this block's place among the blocks of its marker (0 and 1 for any other). `data` is the bytes of data
// in this block. The five sums are the quarters' (qsum[r] of rank r's) and the whole piece's, as the sum kernel made them (zero in a
// continuation: its data is covered by the sums of the marker's first block). `zone_len` and `zone_sum` are the bytes the pages 3 to 14 hold
// (a list piece's ids, a marker's record; 0 where there are none) and the sum of those 12 pages whole (zero bytes after the held ones
// included), made with the zone. `conv` is the front end's id of the conversation (0 if none is known), which, unlike `handle`, means the
// same in every run. `wall` is the unix time, in seconds, at which the writer thread made the block (a marker's 30-day rule reads it; nothing in the
// store decides by it). `block` is the block's own number in the file (its offset divided by the block size): a block found at another place, copied
// or misdirected, is refused.
struct BlockHead {
  uint64_t save = 0;
  uint32_t kind = 0, rank = 0, handle = 0;
  int32_t list = 0, piece = 0, pos = 0;
  uint32_t written = 0, factor = 0;
  uint64_t used = 0;
  uint32_t index = 0, count = 1, data = 0;
  uint64_t qsum[4] = {}, wsum = 0;
  uint32_t zone_len = 0;
  uint64_t zone_sum = 0, conv = 0, wall = 0;
  uint32_t block = 0;
};

namespace detail {
inline uint64_t mix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0xFF51AFD7ED558CCDull;
  return h ^ (h >> 33);
}
inline uint64_t both(uint32_t lo, uint32_t hi) { return (uint64_t)lo | (uint64_t)hi << 32; }
}  // namespace detail

// the check over the head's first kWords - 1 words
inline uint64_t head_check(const uint64_t* w) {
  uint64_t h = kMagic;
  for (int i = 0; i < kWords - 1; ++i) h = detail::mix(h, w[i]);
  return h;
}

// the head's used words (kWords of them)
inline void head_words(const BlockHead& b, uint64_t* w) {
  w[0] = kMagic;
  w[1] = b.save;
  w[2] = detail::both(b.handle, (uint32_t)b.list);
  w[3] = detail::both((uint32_t)b.piece, (uint32_t)b.pos);
  w[4] = detail::both(b.written, b.factor);
  w[5] = detail::both(b.kind, b.rank);
  w[6] = b.used;
  w[7] = detail::both(b.index, b.count);
  w[8] = b.data;
  for (int i = 0; i < 4; ++i) w[9 + i] = b.qsum[i];
  w[13] = b.wsum;
  w[14] = b.zone_len;
  w[15] = b.zone_sum;
  w[16] = b.conv;
  w[17] = b.wall;
  w[18] = b.block;
  for (int i = 19; i < kWords - 1; ++i) w[i] = 0;  // reserved words are zero
  w[kWords - 1] = head_check(w);
}

enum class Reading { kOk, kMagic, kCheck, kKind, kRange };

// reads the head from its words and returns kOk, or the first thing wrong (the magic, then the check, then a kind that is none of ours, then a field out
// of its range: a zone length past the 12 pages, a reserved word that is not zero)
inline Reading head_from_words(const uint64_t* w, BlockHead* out) {
  if (w[0] != kMagic) return Reading::kMagic;
  if (w[kWords - 1] != head_check(w)) return Reading::kCheck;
  BlockHead b;
  b.save = w[1];
  b.handle = (uint32_t)w[2], b.list = (int32_t)(uint32_t)(w[2] >> 32);
  b.piece = (int32_t)(uint32_t)w[3], b.pos = (int32_t)(uint32_t)(w[3] >> 32);
  b.written = (uint32_t)w[4], b.factor = (uint32_t)(w[4] >> 32);
  b.kind = (uint32_t)w[5], b.rank = (uint32_t)(w[5] >> 32);
  b.used = w[6];
  b.index = (uint32_t)w[7], b.count = (uint32_t)(w[7] >> 32);
  b.data = (uint32_t)w[8];
  for (int i = 0; i < 4; ++i) b.qsum[i] = w[9 + i];
  b.wsum = w[13];
  b.zone_len = (uint32_t)w[14];
  b.zone_sum = w[15];
  b.conv = w[16];
  b.wall = w[17];
  b.block = (uint32_t)w[18];
  if (b.kind == kNone || b.kind >= kKinds) return Reading::kKind;
  bool reserved = (w[14] >> 32) == 0 && (w[18] >> 32) == 0;
  for (int i = 19; i < kWords - 1; ++i) reserved = reserved && w[i] == 0;
  if (!reserved || b.zone_len > kAfterStampBytes) return Reading::kRange;
  *out = b;
  return Reading::kOk;
}

// the head's page as it lies in a block: the words, then zeros for the rest of the page (host)
inline void head_pack(const BlockHead& b, uint8_t* page) {
  uint64_t w[kWords];
  head_words(b, w);
  std::memset(page, 0, kPageBytes);
  std::memcpy(page, w, sizeof w);
}

// reads the head from a page read back and returns kOk, or what is wrong. Words past the used ones must be zero (a head is written whole once).
inline Reading head_unpack(const uint8_t* page, BlockHead* out) {
  uint64_t w[kWords];
  std::memcpy(w, page, sizeof w);
  const Reading r = head_from_words(w, out);
  if (r != Reading::kOk) return r;
  for (size_t i = sizeof w; i < kAtomicBytes; ++i)
    if (page[i]) return Reading::kCheck;
  return Reading::kOk;
}

// ---- the zone ----------------------------------------------------------------------------------------------------------------
// The sum of `n` bytes (a multiple of 8) of a zone's pages 3 to 14: every word mixed with its place, so a page from another write, or the
// same words in another order, gives another sum.
inline uint64_t zone_sum_of(const uint8_t* p, size_t n) {
  uint64_t h = kMagic ^ n;
  for (size_t i = 0; i < n / 8; ++i) {
    uint64_t v;
    std::memcpy(&v, p + 8 * i, 8);
    h = detail::mix(h, v + 0x9E3779B97F4A7C15ull * (i + 1));
  }
  return h;
}

// the sum of a zone with nothing in pages 3 to 14, worked out once rather than for every block the writer thread makes
inline uint64_t empty_zone_sum() {
  static const uint64_t v = [] {
    static const uint8_t zeros[kAfterStampBytes] = {};
    return zone_sum_of(zeros, kAfterStampBytes);
  }();
  return v;
}

// What the writer thread needs to make a block's whole zone once the block's data is in its staging slot: the head's fields as the host
// knows them (the five sums are the stream's, and `take_sums` says they are in the slot's page 1 at kSumsInPage), and the bytes of pages
// 3 to 14 (a list piece's ids, a marker's record; empty means none, and the pages are zero).
struct ZoneFill {
  BlockHead head;
  bool take_sums = false;
  std::vector<uint8_t> payload;
};

// Makes the zone at `zone` (kZoneBytes, the end of the block's slot): page 1 is the head, page 2 is reserved (zero),
// pages 3 to 14 hold the payload and zeros; everything the slot held before is gone. `wall` (unix seconds) and `block` (the block's own number) are the
// writer's: they replace what the fields carry. Returns false, with nothing changed, when the payload does not fit.
inline bool fill_zone(uint8_t* zone, const ZoneFill& f, uint64_t wall = 0, uint32_t block = 0) {
  if (f.payload.size() > kAfterStampBytes) return false;
  BlockHead h = f.head;
  if (f.take_sums) {  // read before the page is cleared
    uint64_t w[5];
    std::memcpy(w, zone + kSumsInPage, sizeof w);
    for (int i = 0; i < 4; ++i) h.qsum[i] = w[i];
    h.wsum = w[4];
  } else {
    for (auto& q : h.qsum) q = 0;
    h.wsum = 0;
  }
  std::memset(zone, 0, kZoneBytes);
  if (!f.payload.empty()) std::memcpy(zone + 2 * kPageBytes, f.payload.data(), f.payload.size());
  h.zone_len = (uint32_t)f.payload.size();
  h.zone_sum = f.payload.empty() ? empty_zone_sum() : zone_sum_of(zone + 2 * kPageBytes, kAfterStampBytes);
  h.wall = wall, h.block = block;
  head_pack(h, zone);
  return true;
}

// Whether pages 3 to 14 (`pages`, kAfterStampBytes) are the ones the head says it was written with: the length is within them and the
// sum is the one made with the zone. A zone half of one write and half of another is not.
inline bool zone_ok(const uint8_t* pages, const BlockHead& h) {
  return h.zone_len <= kAfterStampBytes && zone_sum_of(pages, kAfterStampBytes) == h.zone_sum;
}

// ---- what a reader expects of a head -----------------------------------------------------------------------------------------
// A head is the block's own only if it is of the kind, rank, list and piece the reader looks for and of the save the store recorded
// when it wrote it: the same place with another save number is another write (an older or a newer one), never this one's bytes.
struct Expect {
  uint32_t kind = 0, rank = 0;
  int32_t list = 0, piece = 0;
  uint64_t save = 0;
  uint32_t written = 0, count = 1, block = 0;  // the entries a piece holds or the bytes of a marker's bookmark; the image's block count; the block's own number
  // If `written_max` is 0, `written` must be exactly what the head says (a marker's bytes). Otherwise the head's written count may be anything from `written`
  // (the entries the reader needs) up to `written_max` (the most a piece holds): a conversation rewound to a position inside a piece keeps the piece's image,
  // which holds more than it needs now.
  uint32_t written_max = 0;
};
enum class Refusal { kNone, kKind, kRank, kList, kPiece, kSave, kWritten, kCount, kBlock };

inline Refusal refusal(const BlockHead& h, const Expect& e) {
  if (h.kind != e.kind) return Refusal::kKind;
  if (h.rank != e.rank) return Refusal::kRank;
  if (h.list != e.list) return Refusal::kList;
  if (h.piece != e.piece) return Refusal::kPiece;
  if (h.save != e.save) return Refusal::kSave;
  if (e.written_max ? (h.written < e.written || h.written > e.written_max) : h.written != e.written) return Refusal::kWritten;
  if (h.count != e.count) return Refusal::kCount;
  if (h.block != e.block) return Refusal::kBlock;
  return Refusal::kNone;
}

// Whether `c` is the head of block `index` of a marker whose first block says `first`: a continuation of the same save, rank, list and position, with
// its own place among the blocks (a marker whose second or third block is another write's is not whole), lying at the block `block` that it says
inline bool continues(const BlockHead& first, const BlockHead& c, uint32_t index, uint32_t block) {
  return c.kind == kContinuation && c.save == first.save && c.rank == first.rank && c.handle == first.handle && c.list == first.list &&
         c.piece == first.piece && c.pos == first.pos && c.count == first.count && c.index == index && c.conv == first.conv && c.block == block &&
         c.written == first.written;
}

}  // namespace model::blockhead
