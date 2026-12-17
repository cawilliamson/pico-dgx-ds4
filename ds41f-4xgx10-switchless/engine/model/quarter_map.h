// A cache piece's quarters: who owns which entry, where a quarter's bytes sit, the checksum of a view, and the block a quarter's disk image
// is (block_head.h: its data area, then its head). Included by the kernels (quarter.cu) and by the host code and its oracle, so both read
// one map.
//
// A chunk number holds 8,192 entries in four arrays (bytes an entry: 256, 32, 64, 4). The first two (codes and their
// scales) are cut by the entry's low two bits: rank q owns entries with e & 3 == q, local index (e & 8191) >> 2. The last two
// (index keys and their scales) are cut by bits 9 and 10: rank q owns (e >> 9) & 3 == q, local index
// (((e & 8191) >> 11) << 9) | (e & 511). A quarter is 2,048 entries of each array, laid out array after array. A quarter slot
// is the number c and the quarter q: s = (c << 2) | q.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "model/block_head.h"

#ifdef __CUDACC__
#define QM_HD __host__ __device__
#else
#define QM_HD
#endif

struct CUstream_st;  // cudaStream_t is a pointer to it

namespace model::quarter {

constexpr uint32_t kEntries = 8192, kQuarterEntries = 2048;
QM_HD constexpr uint32_t arr_bytes(int a) { return a == 0 ? 256 : a == 1 ? 32 : a == 2 ? 64 : 4; }
// the byte offset of array a's slice in a whole piece's image, and in a quarter
QM_HD constexpr size_t image_off(int a) {
  size_t o = 0;
  for (int j = 0; j < a; ++j) o += (size_t)kEntries * arr_bytes(j);
  return o;
}
QM_HD constexpr size_t quarter_off(int a) {
  size_t o = 0;
  for (int j = 0; j < a; ++j) o += (size_t)kQuarterEntries * arr_bytes(j);
  return o;
}
constexpr size_t kImageBytes = image_off(4), kQuarterBytes = quarter_off(4);
// the disk tier's block for a quarter: 12 grains of 64 KiB, the quarter in its data area and the block's head after it
constexpr size_t kDiskBytes = blockhead::kBlockBytes;
static_assert(kImageBytes == 2916352 && kQuarterBytes == 729088 && kImageBytes == 4 * kQuarterBytes, "a piece and its quarter");
static_assert(kDiskBytes == 786432 && kQuarterBytes == blockhead::kDataBytes, "a quarter's image on the disk: the quarter is the block's data area");

QM_HD inline int code_owner(uint32_t e) { return (int)(e & 3); }
QM_HD inline uint32_t code_local(uint32_t e) { return (e & 8191) >> 2; }
QM_HD inline int key_owner(uint32_t e) { return (int)((e >> 9) & 3); }
QM_HD inline uint32_t key_local(uint32_t e) { return (((e & 8191) >> 11) << 9) | (e & 511); }
// the entry (in [0, 8192)) that is local index i of rank q's quarter, in array a
QM_HD inline uint32_t code_entry(int q, uint32_t i) { return (i << 2) | (uint32_t)q; }
QM_HD inline uint32_t key_entry(int q, uint32_t i) { return ((i >> 9) << 11) | ((uint32_t)q << 9) | (i & 511); }
QM_HD inline uint32_t entry_of(int a, int q, uint32_t i) { return a < 2 ? code_entry(q, i) : key_entry(q, i); }
QM_HD inline int owner_of(int a, uint32_t e) { return a < 2 ? code_owner(e) : key_owner(e); }
QM_HD inline uint32_t local_of(int a, uint32_t e) { return a < 2 ? code_local(e) : key_local(e); }

// Rank q's quarter, a 4-byte unit at byte qb (a multiple of 4) of its layout: the array and the byte of that array's slice in
// the whole piece that it comes from, and the entry that byte belongs to.
struct Src {
  int a;
  uint32_t off;    // bytes into array a's slice (8,192 entries)
  uint32_t entry;  // the entry in [0, 8192)
};
QM_HD inline Src quarter_src(int q, uint32_t qb) {
  int a = 0;
  while (a < 3 && qb >= quarter_off(a + 1)) ++a;
  const uint32_t lb = qb - (uint32_t)quarter_off(a), sz = arr_bytes(a), i = lb / sz;
  const uint32_t e = entry_of(a, q, i);
  return Src{a, e * sz + lb % sz, e};
}

// ---- the checksum of a view -------------------------------------------------------------------------------------------
// block_sum's mix (model/state.cu) over exactly the words given (no rounding to the pool's grain); the seed is added before the
// mix, and seed 0 is block_sum's own term. The terms add, so the order a sum is taken in does not matter.
constexpr uint64_t kSeedStep = 0xD6E8FEB86659FD93ull;
QM_HD inline uint64_t sum_term(uint64_t index, uint64_t word, uint64_t seed) {
  uint64_t x = word + index * 0x9E3779B97F4A7C15ull + seed * kSeedStep;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  return x ^ (x >> 27);
}
// a view's seeds: a quarter's is its owner rank, the whole piece's is kWholeSeed
constexpr uint64_t kWholeSeed = 4;
// host: the sum of `bytes` (a multiple of 8) at p
inline uint64_t sum_exact_host(const void* p, size_t bytes, uint64_t seed) {
  uint64_t s = 0;
  for (size_t i = 0; i < bytes / 8; ++i) {
    uint64_t w;
    std::memcpy(&w, (const uint8_t*)p + i * 8, 8);
    s += sum_term(i, w, seed);
  }
  return s;
}

// ---- the device's side (quarter.cu): every call is queued on the stream it is given -------------------------------------------
// The four arrays' slices of one chunk number (pool array a + (c << 13) entries), read or written as a piece.
struct Piece {
  const uint8_t* a[4];
};
struct PieceOut {
  uint8_t* a[4];
};
// dst (kQuarterBytes): rank q's quarter of the piece. Entries from `written` on are written as zero, whatever the piece
// holds there, so a quarter's bytes and sums depend on the written entries only.
void quarter(const Piece& src, uint8_t* dst, int q, int written, CUstream_st* st);
// the piece's arrays from four quarters, q * kQuarterBytes apart at `quarters`: every entry written (a quarter holds zero where
// its piece was not written)
void unquarter(const uint8_t* quarters, const PieceOut& dst, CUstream_st* st);
// *out (device or pinned memory) = the sum of `bytes` (a multiple of 8) at p with the seed; *out is zeroed first
void sum_exact(const void* p, size_t bytes, uint64_t seed, uint64_t* out, CUstream_st* st);
// out[0..3] = the four quarters' sums, each over its quarter layout with its owner's seed; out[4] = the whole piece's over its
// image layout with kWholeSeed; entries from `written` on read as zero in every view. out has 5 words; zeroed first
void piece_sums(const Piece& src, int written, uint64_t* out, CUstream_st* st);
// out[0..4] (host) = the five words piece_sums wrote at `rec`, once the work queued on `st` before the call has run: the copy is
// made on `st` and waited for (the model's stream does not synchronize with the default stream, so a plain blocking copy would
// not wait for the kernel)
void sums_read(const uint64_t* rec, uint64_t* out, CUstream_st* st);
// Every kernel of this file launched once, with the model's stream empty (the first launch of a kernel inside a decoding run, behind a step that waits for the host,
// does not return). `piece` / `piece_out` are one scratch piece, `quarter_dst` kQuarterBytes (a block's data area; kDiskBytes are held), `quarters` four
// quarters, `five` and `five_st` five device words each. `sg` is the image stream, `st` the model's. Returns the kernels launched; the table of their names is in warm()'s body.
int warm(const Piece& piece, const PieceOut& piece_out, uint8_t* quarter_dst, const uint8_t* quarters, uint64_t* five, uint64_t* five_st, CUstream_st* sg, CUstream_st* st);

// a window marker's or the end marker's image holds this rank's slice of the bookmark's bytes: `bytes` / 4, rounded up to 16
QM_HD constexpr size_t bk_slice(size_t bytes) { return (bytes / 4 + 15) / 16 * 16; }
// the blocks a bookmark of `bytes` takes (1 for the window marker's, 2 or 3 for the end marker's): its slice is kept in the data areas
QM_HD constexpr size_t bk_blocks(size_t bytes) { return blockhead::slice_blocks(bk_slice(bytes)); }

// ---- a marker's slice: cut into the blocks, read back, joined ----------------------------------------------------------------
// Rank r owns the bookmark's bytes [r * Q, min((r + 1) * Q, bytes)), Q = bk_slice(bytes). Its slice is laid in the data areas of the
// marker's blocks, kQuarterBytes of it a block. A read back puts block j's data into unit j of the batch to exchange; the exchange gives
// every rank's unit j, and the join lays rank r's unit j at r * Q + j * kQuarterBytes of the bookmark again. Each function says one such copy.
struct Move {
  size_t src = 0, dst = 0, len = 0;  // `len` bytes from src to dst, in the buffers each function names
};
// block i of rank `rank`'s image: src is in the bookmark's bytes, dst is in the image (blocks kDiskBytes apart)
QM_HD constexpr Move bk_cut(size_t bytes, int rank, size_t i) {
  const size_t Q = bk_slice(bytes), from = (size_t)rank * Q, len = from < bytes ? (Q < bytes - from ? Q : bytes - from) : 0, o = i * kQuarterBytes;
  return Move{from + o, i * kDiskBytes, o < len ? (kQuarterBytes < len - o ? kQuarterBytes : len - o) : 0};
}
// this rank's block i read back: src is the block (blocks kDiskBytes apart), dst is the unit of the batch (kQuarterBytes apart); the part of the
// slice's Q bytes that falls in the block (the bytes of the slice past this rank's own were written as zero)
QM_HD constexpr Move bk_unit(size_t bytes, size_t i) {
  const size_t Q = bk_slice(bytes), o = i * kQuarterBytes;
  return Move{i * kDiskBytes, o, o < Q ? (kQuarterBytes < Q - o ? kQuarterBytes : Q - o) : 0};
}
// after the exchange: src is the unit j of rank r in the exchanged batch (every unit's four ranks side by side), dst is the place in the bookmark
QM_HD constexpr Move bk_join(size_t bytes, int r, size_t j) {
  const size_t Q = bk_slice(bytes), from = (size_t)r * Q, len = from < bytes ? (Q < bytes - from ? Q : bytes - from) : 0, o = j * kQuarterBytes;
  return Move{(j * 4 + (size_t)r) * kQuarterBytes, from + o, o < len ? (kQuarterBytes < len - o ? kQuarterBytes : len - o) : 0};
}

}  // namespace model::quarter
