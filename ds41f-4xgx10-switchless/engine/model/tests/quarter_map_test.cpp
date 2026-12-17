// model/quarter_map.h on the host: the ownership maps against the oracle's arithmetic (every entry of every array has one owner
// and one place, and the maps are each other's inverse), the quarter layout's unit walk against the oracle's quarter and its
// inverse, the exact sum, and the block's sizes (the head itself is block_head_test's).
// A wrong-map control: owners taken from the wrong bits must fail the same checks.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/quarter_map.h"
#include "model/tests/quarter_oracle.h"

namespace q = model::quarter;
namespace o = quarter_oracle;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what);
  }
}

// a quarter as the map's unit walk builds it from an image (the host twin of k_quarter), entries from `written` on zero
std::vector<uint8_t> walk_quarter(const std::vector<uint8_t>& image, int qi, uint32_t written, bool wrong_bits) {
  std::vector<uint8_t> out(q::kQuarterBytes, 0);
  for (uint32_t b = 0; b < q::kQuarterBytes; b += 4) {
    q::Src s = q::quarter_src(qi, b);
    if (wrong_bits) s.off ^= 4;  // control: the walk reads the neighbouring unit
    if (s.entry < written) std::memcpy(&out[b], &image[q::image_off(s.a) + s.off], 4);
  }
  return out;
}
}  // namespace

int main() {
  // the maps against the oracle, and one place for every entry
  {
    bool same = true, bijection = true, inverse = true;
    for (int a = 0; a < 4; ++a) {
      std::vector<int> hit(4 * q::kQuarterEntries, 0);
      for (uint32_t e = 0; e < q::kEntries; ++e) {
        const int ow = q::owner_of(a, e);
        const uint32_t lo = q::local_of(a, e);
        same &= ow == o::owner(a, e) && lo == o::local(a, e);
        bijection &= lo < q::kQuarterEntries && ++hit[ow * q::kQuarterEntries + lo] == 1;
        inverse &= q::entry_of(a, ow, lo) == e;
      }
      for (const int h : hit) bijection &= h == 1;
    }
    check(same, "the maps equal the oracle's arithmetic");
    check(bijection, "every (owner, local index) is an entry, once");
    check(inverse, "entry_of is the maps' inverse");
    // the layout's sizes
    check(q::kQuarterBytes == 729088 && q::kImageBytes == 2916352 && q::kDiskBytes == 786432 && model::blockhead::kZoneBytes == 57344 &&
                q::kQuarterBytes == model::blockhead::kDataBytes,
          "the sizes");
  }
  // the unit walk against the oracle's quarter, and the inverse walk
  for (const uint32_t written : {8192u, 8191u, 5000u, 2049u, 1u, 0u}) {
    const std::vector<uint8_t> image = o::random_image(written + 7);
    std::vector<uint8_t> all;
    bool eq = true;
    for (int qi = 0; qi < 4; ++qi) {
      const std::vector<uint8_t> w = walk_quarter(image, qi, written, false), r = o::quarter_of(image, qi, written);
      eq &= w == r;
      all.insert(all.end(), r.begin(), r.end());
    }
    char what[96];
    std::snprintf(what, sizeof what, "the quarters' unit walk equals the oracle's quarters, written %u", written);
    check(eq, what);
    std::snprintf(what, sizeof what, "four quarters make the written image again, written %u", written);
    check(o::image_of(all) == o::written_of(image, written), what);
  }
  {  // control: a walk that reads the neighbouring unit differs
    const std::vector<uint8_t> image = o::random_image(3);
    check(walk_quarter(image, 1, q::kEntries, true) != o::quarter_of(image, 1, q::kEntries), "control: a wrong walk is not the oracle's quarter");
  }
  // the exact sums
  {
    const std::vector<uint8_t> image = o::random_image(11);
    bool eq = true;
    for (const size_t bytes : {(size_t)8, (size_t)64, (size_t)65536, (size_t)q::kQuarterBytes, (size_t)q::kImageBytes})
      for (const uint64_t seed : {0ull, 1ull, 3ull, 4ull}) eq &= q::sum_exact_host(image.data(), bytes, seed) == o::sum_of(image.data(), bytes, seed);
    check(eq, "sum_exact_host equals the oracle's block_sum terms");
    check(q::sum_exact_host(image.data(), 4096, 0) != q::sum_exact_host(image.data(), 4096, 1), "the seed changes the sum");
    std::vector<uint8_t> flipped = image;
    flipped[1000] ^= 1;
    check(q::sum_exact_host(image.data(), 4096, 0) != q::sum_exact_host(flipped.data(), 4096, 0), "a flipped bit changes the sum");
  }
  // the blocks a bookmark takes: the window marker's slice is one block with or without the drafter, the end marker's is three blocks with it and two without
  {
    constexpr size_t kSnap = 2906112, kSnapPlain = 2703360, kEnd = 6074368, kEndPlain = 5668864;  // with the drafter's windows, and without
    check(q::bk_slice(kSnap) == 726528 && q::bk_blocks(kSnap) == 1 && q::bk_slice(kSnapPlain) == 675840 && q::bk_blocks(kSnapPlain) == 1,
          "a window marker's slice is one block");
    check(q::bk_slice(kEnd) == 1518592 && q::bk_blocks(kEnd) == 3, "the end marker's slice is three blocks with the drafter's windows");
    check(q::bk_slice(kEndPlain) == 1417216 && q::bk_blocks(kEndPlain) == 2, "the end marker's slice is two blocks without them");
    check(q::bk_blocks(0) == 1 && q::bk_blocks(4 * model::blockhead::kDataBytes) == 1 && q::bk_blocks(4 * model::blockhead::kDataBytes + 64) == 2,
          "a slice that fills a data area exactly is one block, one byte more takes two");
  }
  // a marker's slice cut into the blocks, read back, exchanged and joined: against an oracle that follows one byte at a time by the
  // definition (rank r owns bytes [r * Q, min((r + 1) * Q, bytes)) of the bookmark, its byte k goes to block k / 729,088 at k % 729,088 of the
  // data area), for the sizes the engine runs (with and without the drafter's windows, the window marker and the end marker) and the edges
  // of a block, at every rank. (A bookmark is a multiple of 16 bytes, the engine's of 64.)
  {
    const size_t kD = model::blockhead::kDataBytes, kB = model::blockhead::kBlockBytes;
    struct Size {
      const char* name;
      size_t bytes;
    };
    const Size sizes[] = {{"window marker with the drafter", 2906112},   {"window marker without", 2703360}, {"end marker with the drafter", 6074368},
                          {"end marker without", 5668864},               {"a slice of exactly one data area", 4 * kD},
                          {"a slice one grain over a data area", 4 * kD + 64}, {"a slice of exactly two data areas", 8 * kD},
                          {"a slice of three data areas less one grain", 12 * kD - 64}, {"64 bytes (a slice of 16 a rank)", 64}, {"a bookmark whose last rank holds less", 400464}};
    for (const Size& sz : sizes) {
      const size_t bytes = sz.bytes, Q = q::bk_slice(bytes), n = q::bk_blocks(bytes);
      std::vector<uint8_t> book(bytes);
      uint64_t x = 0x9E3779B97F4A7C15ull ^ bytes;
      for (auto& b : book) x = x * 6364136223846793005ull + 1442695040888963407ull, b = (uint8_t)(x >> 33);
      std::vector<std::vector<uint8_t>> images(4, std::vector<uint8_t>(n * kB, 0));
      bool cut_ok = true, unit_ok = true, join_ok = true;
      std::vector<std::vector<uint8_t>> units(4, std::vector<uint8_t>(n * kD, 0));  // each rank's batch units 0..n-1, as the read leaves them
      for (int r = 0; r < 4; ++r) {
        for (size_t i = 0; i < n; ++i) {  // the code under test: the cut
          const q::Move mv = q::bk_cut(bytes, r, i);
          cut_ok &= !mv.len || (mv.src + mv.len <= bytes && mv.dst + mv.len <= images[r].size());
          if (cut_ok && mv.len) std::memcpy(images[r].data() + mv.dst, book.data() + mv.src, mv.len);
        }
        // the oracle: byte k of the rank's slice in its block
        for (size_t k = 0; k < Q; ++k) {
          const size_t at = (size_t)r * Q + k, blk = k / kD, off = k % kD;
          const uint8_t want = at < bytes ? book[at] : 0;
          cut_ok &= images[r][blk * kB + off] == want;
        }
        for (size_t blk = 0; blk < n; ++blk)  // nothing else in the image: the bytes past the data areas stay zero
          for (size_t i = kD; i < kB; ++i) cut_ok &= images[r][blk * kB + i] == 0;
        for (size_t i = 0; i < n; ++i) {  // the read back: block i's data into unit i
          const q::Move mv = q::bk_unit(bytes, i);
          unit_ok &= !mv.len || (mv.src + mv.len <= images[r].size() && mv.dst + mv.len <= units[r].size());
          if (unit_ok && mv.len) std::memcpy(units[r].data() + mv.dst, images[r].data() + mv.src, mv.len);
        }
      }
      // the exchange: the batch holds, for unit j, the four ranks' unit j side by side
      std::vector<uint8_t> batch(n * 4 * kD, 0), joined(bytes, 0xCC);
      for (size_t j = 0; j < n; ++j)
        for (int r = 0; r < 4; ++r) std::memcpy(batch.data() + (j * 4 + r) * kD, units[r].data() + j * kD, kD);
      std::vector<uint8_t> touched(bytes, 0);
      for (int r = 0; r < 4; ++r)
        for (size_t j = 0; j < n; ++j) {  // the join
          const q::Move mv = q::bk_join(bytes, r, j);
          join_ok &= !mv.len || (mv.src + mv.len <= batch.size() && mv.dst + mv.len <= bytes);
          if (!join_ok || !mv.len) continue;
          std::memcpy(joined.data() + mv.dst, batch.data() + mv.src, mv.len);
          for (size_t i = 0; i < mv.len; ++i) ++touched[mv.dst + i];
        }
      bool every = true;
      for (size_t i = 0; i < bytes; ++i) every &= touched[i] == 1;  // every byte of the bookmark lands once
      std::string what = std::string(sz.name) + " (" + std::to_string(bytes) + " B, " + std::to_string(n) + " blocks): ";
      check(cut_ok, (what + "each rank's slice is in the blocks' data areas, byte by byte, nothing else").c_str());
      check(unit_ok && join_ok && every && joined == book, (what + "read back, exchanged and joined it is the bookmark, every byte once").c_str());
    }
  }
  std::printf(g_fail ? "FAILED %d\n" : "quarter_map_test: all passed\n", g_fail);
  return g_fail != 0;
}
