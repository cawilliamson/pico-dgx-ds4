// The disk tier's file header: block 0 of the file, which no image uses. Two copies of one page each, copy A at the start of the block and copy B
// at 384 KiB (the middle), so a write torn in one never touches the other. Each copy says: a generation, the sizes the blocks of the file were
// written with, the engine's three sizes (a piece's image, a window marker's and the end marker's bookmark: what the drafter changes), the file
// set (one number drawn by rank 0 when the four files are made, the same in all four), the rank the file belongs to, the three version numbers of
// what the cache holds (cache_versions.h), each with "counts from save number N", and a check over all of it. Its used words are the first 16, inside the first 512 bytes of the page, which a drive writes whole or not at all.
//
// A file is made with generation 1 in both copies. A change is written A first, then synced, then B, then synced: after a crash one copy has the
// new generation or both, never neither, and the reader takes the good copy with the higher generation. One torn copy is survived; both bad means
// the file is not one of this layout and is made anew.
//
// Host only: the words and the choice are pure functions; model/disk_file.cpp reads and writes the copies.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "model/block_head.h"
#include "model/cache_versions.h"

namespace model::fileheader {

constexpr size_t kCopyBytes = blockhead::kPageBytes;
constexpr size_t kCopyAOff = 0;
constexpr size_t kCopyBOff = 384 << 10;  // 393,216: the middle of block 0
constexpr int kWords = 16;               // the words in use; word kWords - 1 is the check
constexpr uint64_t kMagic = 0x3130484647514344ull;  // "DCGQFH01", little endian
static_assert(kCopyBOff % blockhead::kPageBytes == 0 && kCopyBOff + kCopyBytes <= blockhead::kBlockBytes && kCopyBOff >= kCopyAOff + kCopyBytes,
              "the two copies lie apart in block 0, each on 4 KiB");
static_assert(kWords * sizeof(uint64_t) <= blockhead::kAtomicBytes, "the header's words lie in the first 512 bytes");

// a version number, and the first save number it counts from (raising a number drops every save below it)
struct Counter {
  uint32_t number = 0;
  uint64_t from_save = 0;
};

struct FileHeader {
  uint64_t generation = 0;
  // the sizes the file's blocks were written with
  uint32_t block_bytes = 0, data_bytes = 0, zone_bytes = 0, head_words = 0;
  Counter cache_format, model_results, image_encoder;
  // the engine's sizes the images were made at: a piece's image, a window marker's bookmark, the end marker's bookmark (bytes); another size is
  // another layout (a file made with the drafter's windows, opened without them)
  uint64_t image_bytes = 0, snap_bytes = 0, end_bytes = 0;
  uint64_t set = 0;   // the file set: drawn by rank 0 when the files are made, the same in the four files
  uint32_t rank = 0;  // the rank the file belongs to
};

// the header of a file made now, by this build: its sizes, its three numbers, each counting from save number 1
inline FileHeader fresh(uint64_t generation, uint64_t image_bytes = 0, uint64_t snap_bytes = 0, uint64_t end_bytes = 0, uint64_t set = 0, uint32_t rank = 0) {
  FileHeader h;
  h.generation = generation;
  h.image_bytes = image_bytes, h.snap_bytes = snap_bytes, h.end_bytes = end_bytes, h.set = set, h.rank = rank;
  h.block_bytes = (uint32_t)blockhead::kBlockBytes, h.data_bytes = (uint32_t)blockhead::kDataBytes, h.zone_bytes = (uint32_t)blockhead::kZoneBytes;
  h.head_words = (uint32_t)blockhead::kWords;
  h.cache_format = {cachever::kCacheFormat, 1}, h.model_results = {cachever::kModelResults, 1}, h.image_encoder = {cachever::kImageEncoder, 1};
  return h;
}

// whether the file's blocks were written with the sizes this build reads: the block, its data area, its zone and the head's words
inline bool layout_ok(const FileHeader& h) {
  return h.block_bytes == blockhead::kBlockBytes && h.data_bytes == blockhead::kDataBytes && h.zone_bytes == blockhead::kZoneBytes &&
         h.head_words == (uint32_t)blockhead::kWords;
}

// What the four ranks' files must agree on: the file set and the three version numbers (the images' sizes are the engine's, the rank is its own). A
// start compares this across the ranks with the keep decision: a difference on one rank means a clean start on all four.
inline uint64_t identity(const FileHeader& f) {
  uint64_t h = blockhead::detail::mix(kMagic, f.set);
  h = blockhead::detail::mix(h, f.cache_format.number);
  h = blockhead::detail::mix(h, f.model_results.number);
  return blockhead::detail::mix(h, f.image_encoder.number);
}

// why this build cannot reuse a file whose header says `f`, or empty if it can: the engine's sizes or the rank are not this run's, or the cache format or the
// model-results number differs (the image encoder's number is handled by the start, which raises it: store_core.cpp)
inline std::string refusal_of(const FileHeader& f, uint64_t image_bytes, uint64_t snap_bytes, uint64_t end_bytes, uint32_t rank) {
  if (f.image_bytes != image_bytes || f.snap_bytes != snap_bytes || f.end_bytes != end_bytes)
    return "the file was written with another size of its images (piece " + std::to_string(f.image_bytes) + ", window marker " + std::to_string(f.snap_bytes) +
           ", end marker " + std::to_string(f.end_bytes) + "; this engine's " + std::to_string(image_bytes) + ", " + std::to_string(snap_bytes) + ", " +
           std::to_string(end_bytes) + ")";
  if (f.rank != rank) return "the file is rank " + std::to_string(f.rank) + "'s";
  if (f.cache_format.number != cachever::kCacheFormat)
    return "the file's cache format is " + std::to_string(f.cache_format.number) + ", this build's " + std::to_string(cachever::kCacheFormat);
  if (f.model_results.number != cachever::kModelResults)
    return "the file's model results number is " + std::to_string(f.model_results.number) + ", this build's " + std::to_string(cachever::kModelResults);
  return "";
}

inline uint64_t check_of(const uint64_t* w) {
  uint64_t h = kMagic;
  for (int i = 0; i < kWords - 1; ++i) h = blockhead::detail::mix(h, w[i]);
  return h;
}

inline void words_of(const FileHeader& f, uint64_t* w) {
  w[0] = kMagic;
  w[1] = f.generation;
  w[2] = blockhead::detail::both(f.block_bytes, f.data_bytes);
  w[3] = blockhead::detail::both(f.zone_bytes, f.head_words);
  w[4] = blockhead::detail::both(f.cache_format.number, f.model_results.number);
  w[5] = f.image_encoder.number;
  w[6] = f.cache_format.from_save, w[7] = f.model_results.from_save, w[8] = f.image_encoder.from_save;
  w[9] = f.image_bytes, w[10] = f.snap_bytes, w[11] = f.end_bytes;
  w[12] = f.set;
  w[13] = f.rank;
  w[14] = 0;  // reserved: zero
  w[kWords - 1] = check_of(w);
}

// a copy's page as it lies in the file: the words, the rest of the page zero
inline void pack(const FileHeader& f, uint8_t* page) {
  uint64_t w[kWords];
  words_of(f, w);
  std::memset(page, 0, kCopyBytes);
  std::memcpy(page, w, sizeof w);
}

enum class Reading { kOk, kMagic, kCheck, kRange };

// the header of a copy's page, or the first thing wrong with it: the magic, the check, a reserved word or byte that is not zero
inline Reading unpack(const uint8_t* page, FileHeader* out) {
  uint64_t w[kWords];
  std::memcpy(w, page, sizeof w);
  if (w[0] != kMagic) return Reading::kMagic;
  if (w[kWords - 1] != check_of(w)) return Reading::kCheck;
  bool zero = (w[5] >> 32) == 0 && (w[13] >> 32) == 0 && w[14] == 0;
  for (size_t i = sizeof w; i < blockhead::kAtomicBytes; ++i) zero = zero && page[i] == 0;
  if (!zero) return Reading::kRange;
  FileHeader f;
  f.generation = w[1];
  f.block_bytes = (uint32_t)w[2], f.data_bytes = (uint32_t)(w[2] >> 32);
  f.zone_bytes = (uint32_t)w[3], f.head_words = (uint32_t)(w[3] >> 32);
  f.cache_format = {(uint32_t)w[4], w[6]}, f.model_results = {(uint32_t)(w[4] >> 32), w[7]}, f.image_encoder = {(uint32_t)w[5], w[8]};
  f.image_bytes = w[9], f.snap_bytes = w[10], f.end_bytes = w[11], f.set = w[12], f.rank = (uint32_t)w[13];
  *out = f;
  return Reading::kOk;
}

// What the two copies say: the good one with the higher generation (A when they are equal), or none.
struct Pick {
  bool ok = false;
  FileHeader header;
  char from = 0;           // 'A' or 'B': the copy taken
  bool a_good = false, b_good = false;
  Reading a = Reading::kMagic, b = Reading::kMagic;
};
inline Pick pick(const uint8_t* page_a, const uint8_t* page_b) {
  Pick p;
  FileHeader fa, fb;
  p.a = unpack(page_a, &fa), p.b = unpack(page_b, &fb);
  p.a_good = p.a == Reading::kOk, p.b_good = p.b == Reading::kOk;
  if (p.a_good && (!p.b_good || fa.generation >= fb.generation)) p.ok = true, p.header = fa, p.from = 'A';
  else if (p.b_good) p.ok = true, p.header = fb, p.from = 'B';
  return p;
}

inline const char* reading_name(Reading r) {
  switch (r) {
    case Reading::kOk: return "good";
    case Reading::kMagic: return "no header there";
    case Reading::kCheck: return "torn or damaged";
    case Reading::kRange: return "a field out of its range";
  }
  return "?";
}

// A file read (disk_file.h read_header): what the copies said, and whether this build can use the file. `why` says what is wrong when `ok` is false.
struct FileRead {
  bool ok = false;  // a good copy, and the file's blocks were written with the sizes this build reads
  Pick pick;
  std::string why;
};

}  // namespace model::fileheader
