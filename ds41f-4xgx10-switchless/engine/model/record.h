// What a marker's zone holds (pages 3 to 14 of the first block of a window marker or of the end marker): the conversation as the marker names it, so that a start
// can rebuild the conversation from the file's blocks alone. Host only; tested by tests/record_test.cpp.
//
// The store's part is on every rank and is the same bytes on all four except for the flags (the offsets and the save numbers are the store's replicated state): the marker's own
// position, the positions saved, the factor, the blocks of the marker's own image after its first, the table of pieces (each by list, piece, block AND save number:
// a pointer is exact, never "the newest write of that place") and the window markers' images older than this marker. The server's part is rank 0's alone: what the
// server keeps of the conversation (its owner, epoch, images, restart points: prefix.h's record), opaque here. A list piece's own zone holds its token ids and nothing
// else (list 3: one id per entry, at most a piece's 8,192).
//
// Layout, little endian, offsets in bytes:
//    0 u32 magic   4 u32 version   8 u64 conv   16 u32 kind   20 i32 pos   24 i32 saved   28 i32 end_pos   32 i32 factor   36 u32 flags
//   40 u32 n_tail  44 u32 n_pieces 48 u32 n_marks 52 u32 server_bytes   56 u64 zero
//   64: u32 tail[n_tail] (padded with zeros to 8 bytes), then n_pieces x { u32 piece << 2 | list, u32 block, u64 save },
//       then n_marks x { i32 pos, u32 block, u64 save }, then the server's bytes.
// The zone's own length and sum (the block's head) cover all of it; the record is read only where the sum was checked, and its counts must add up to the length.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "model/block_head.h"

namespace model::record {

constexpr uint32_t kMagic = 0x31434552u;  // "REC1"
constexpr uint32_t kVersion = 1;
constexpr size_t kHeadBytes = 64;
constexpr size_t kEntryBytes = 16;
enum : uint32_t { kHasServer = 1 };  // flags: rank 0's part is in the record

struct PieceRef {
  uint32_t list = 0, piece = 0, block = 0;
  uint64_t save = 0;
};
struct MarkRef {
  int32_t pos = 0;
  uint32_t block = 0;
  uint64_t save = 0;
};
struct Table {
  uint64_t conv = 0;
  uint32_t kind = 0;      // blockhead::kWindow or kEnd
  int32_t pos = 0;        // the marker's own position
  int32_t saved = 0;      // the positions the conversation holds as this marker names it
  int32_t end_pos = -1;   // the end bookmark's position (-1 means none)
  int32_t factor = 16;
  uint32_t flags = 0;
  std::vector<uint32_t> tail;      // the blocks of the marker's own image after the first, in order
  std::vector<PieceRef> pieces;
  std::vector<MarkRef> marks;
  std::vector<uint8_t> server;     // rank 0's part, opaque (flags says whether it is there)
};

constexpr size_t pad8(size_t n) { return (n + 7) & ~(size_t)7; }
constexpr size_t bytes_for(size_t n_tail, size_t n_pieces, size_t n_marks, size_t server) {
  return kHeadBytes + pad8(4 * n_tail) + kEntryBytes * (n_pieces + n_marks) + server;
}
inline size_t bytes_of(const Table& t) { return bytes_for(t.tail.size(), t.pieces.size(), t.marks.size(), t.server.size()); }

// ---- the most a record holds, and what is written when it would be more ------------------------------------------------------------------
// The number of pieces of a conversation of `positions`: a piece is 8,192 entries (store_geom.h kChunkEntries); lists 0 to 2 hold one entry per two positions, list 3 one per position.
constexpr size_t kPieceEntries = 8192;
constexpr size_t pieces_for(int64_t positions) {
  const size_t half = (size_t)((positions / 2 + kPieceEntries - 1) / kPieceEntries), whole = (size_t)((positions + kPieceEntries - 1) / kPieceEntries);
  return 3 * half + whole;
}
// The number of window markers' images a conversation holds: winsnaps::keep_snap (server/win_snaps.h:16) keeps every snapshot within 8 x every of the end and four per doubling of the
// distance beyond: 44 at 4,194,304 positions with the default every of 1,024 (8 + 4 x 9), 56 at an every of 128. Its fork point, the one at its last prompt's end and the encoder's make
// three more. Without thinning (--snap-all) or a smaller every there is no bound, and the table keeps the newest kMaxMarks.
constexpr size_t kMaxMarks = 64;
// The server's part: prefix.h's record is 108 bytes, plus 4 per restart snapshot of the encoder (thinned as the window markers are; at most 4,096 are read back, serve.cpp's get_rec
// call) and 16 per image of the history (fe::kMaxImages, common/frontend_protocol.h:118, is 600).
constexpr size_t kServerFixed = 108, kMaxEncSnaps = 4096, kMaxImages = 600;
constexpr size_t kServerWorst = kServerFixed + 4 * kMaxEncSnaps + 16 * kMaxImages;
constexpr int64_t kMaxPositions = 4194304;
constexpr size_t kWorstBytes = bytes_for(2, pieces_for(kMaxPositions), kMaxMarks, kServerWorst);
static_assert(pieces_for(kMaxPositions) == 1280, "3 x 256 + 512 pieces at 4,194,304 positions");
static_assert(kWorstBytes == 47668, "64 + 8 + 1,280 x 16 + 64 x 16 + 26,092: the most a record holds at 4,194,304 positions with 600 images and the most restart snapshots read back");
static_assert(kWorstBytes <= blockhead::kAfterStampBytes, "the record fits the pages 3 to 14");
// What is written when it does not fit: the oldest window markers are dropped from the table (a restart there reads more; kMaxMarks of them, fewer when the pieces leave less room),
// then the oldest snapshots of the server's part are dropped; the pieces never are. A conversation whose pieces alone do not fit has no record (its marker is written without one).
inline size_t room_for_server(size_t n_tail, size_t n_pieces, size_t n_marks) {
  const size_t used = bytes_for(n_tail, n_pieces, n_marks, 0);
  return used >= blockhead::kAfterStampBytes ? 0 : blockhead::kAfterStampBytes - used;
}
inline bool pieces_fit(size_t n_tail, size_t n_pieces) { return bytes_for(n_tail, n_pieces, 0, 0) <= blockhead::kAfterStampBytes; }
// the number of window markers a table of `n_pieces` can name: at most kMaxMarks, and no more than the pages have room for beside the pieces
inline size_t marks_room(size_t n_tail, size_t n_pieces) {
  const size_t used = bytes_for(n_tail, n_pieces, 0, 0);
  return used >= blockhead::kAfterStampBytes ? 0 : std::min(kMaxMarks, (blockhead::kAfterStampBytes - used) / kEntryBytes);
}

// ---- the bytes -------------------------------------------------------------------------------------------------------------------
namespace detail {
template <class T>
inline void put(uint8_t*& p, T v) {
  std::memcpy(p, &v, sizeof v), p += sizeof v;
}
template <class T>
inline T get(const uint8_t*& p) {
  T v;
  std::memcpy(&v, p, sizeof v), p += sizeof v;
  return v;
}
}  // namespace detail

// The record's bytes. Returns false (nothing written) when they exceed `cap`.
inline bool encode(const Table& t, std::vector<uint8_t>* out, size_t cap = blockhead::kAfterStampBytes) {
  const size_t n = bytes_of(t);
  if (n > cap) return false;
  out->assign(n, 0);
  uint8_t* p = out->data();
  using namespace detail;
  put<uint32_t>(p, kMagic), put<uint32_t>(p, kVersion), put<uint64_t>(p, t.conv);
  put<uint32_t>(p, t.kind), put<int32_t>(p, t.pos), put<int32_t>(p, t.saved), put<int32_t>(p, t.end_pos), put<int32_t>(p, t.factor);
  put<uint32_t>(p, (t.flags & ~kHasServer) | (t.server.empty() ? 0u : kHasServer));
  put<uint32_t>(p, (uint32_t)t.tail.size()), put<uint32_t>(p, (uint32_t)t.pieces.size()), put<uint32_t>(p, (uint32_t)t.marks.size()), put<uint32_t>(p, (uint32_t)t.server.size());
  put<uint64_t>(p, 0);
  for (const uint32_t b : t.tail) put<uint32_t>(p, b);
  p = out->data() + kHeadBytes + pad8(4 * t.tail.size());
  for (const PieceRef& r : t.pieces) put<uint32_t>(p, r.piece << 2 | r.list), put<uint32_t>(p, r.block), put<uint64_t>(p, r.save);
  for (const MarkRef& m : t.marks) put<int32_t>(p, m.pos), put<uint32_t>(p, m.block), put<uint64_t>(p, m.save);
  if (!t.server.empty()) std::memcpy(p, t.server.data(), t.server.size());
  return true;
}

enum class Reading { kOk, kShort, kMagic, kVersion, kKind, kCounts };

// Reads a record back from `n` bytes (a zone whose sum was checked). Anything that does not add up is refused, never misread: the counts must give exactly `n` bytes, the kind
// must be a marker's, the reserved word must be zero, and the lists of a piece must be 0 to 3.
inline Reading decode(const uint8_t* data, size_t n, Table* t) {
  if (n < kHeadBytes) return Reading::kShort;
  const uint8_t* p = data;
  using namespace detail;
  if (get<uint32_t>(p) != kMagic) return Reading::kMagic;
  if (get<uint32_t>(p) != kVersion) return Reading::kVersion;
  Table r;
  r.conv = get<uint64_t>(p);
  r.kind = get<uint32_t>(p), r.pos = get<int32_t>(p), r.saved = get<int32_t>(p), r.end_pos = get<int32_t>(p), r.factor = get<int32_t>(p);
  r.flags = get<uint32_t>(p);
  const uint64_t n_tail = get<uint32_t>(p), n_pieces = get<uint32_t>(p), n_marks = get<uint32_t>(p), server = get<uint32_t>(p);
  if (get<uint64_t>(p) != 0) return Reading::kCounts;
  if (r.kind != blockhead::kWindow && r.kind != blockhead::kEnd) return Reading::kKind;
  if (n_tail > blockhead::kMaxMarkerBlocks || n_pieces > blockhead::kAfterStampBytes / kEntryBytes || n_marks > blockhead::kAfterStampBytes / kEntryBytes ||
      server > blockhead::kAfterStampBytes || ((r.flags & kHasServer) != 0) != (server != 0) || (r.flags & ~kHasServer) != 0)
    return Reading::kCounts;
  if (bytes_for(n_tail, n_pieces, n_marks, server) != n) return Reading::kCounts;
  r.tail.resize(n_tail);
  for (uint32_t& b : r.tail) b = get<uint32_t>(p);
  p = data + kHeadBytes + pad8(4 * n_tail);
  r.pieces.resize(n_pieces);
  for (PieceRef& e : r.pieces) {
    const uint32_t lp = get<uint32_t>(p);
    e.list = lp & 3u, e.piece = lp >> 2, e.block = get<uint32_t>(p), e.save = get<uint64_t>(p);
  }
  r.marks.resize(n_marks);
  for (MarkRef& m : r.marks) m.pos = get<int32_t>(p), m.block = get<uint32_t>(p), m.save = get<uint64_t>(p);
  r.server.assign(p, p + server);
  *t = std::move(r);
  return Reading::kOk;
}

}  // namespace model::record
