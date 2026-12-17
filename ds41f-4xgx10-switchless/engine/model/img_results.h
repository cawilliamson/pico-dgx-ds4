// Stored image results: what the image encoder made of an image, kept in the disk tier's file so the same image is encoded once. An entry is a key (the
// SHA-256 of the image's bytes, the detail, the grid, the rows) and the blocks that hold this rank's quarter of the rows. The first block's head says kImage
// and its zone carries the key; the others continue the same save; every head carries the sum of its data. Host only; tests/img_results_test.cpp.
// The Table is the store's bookkeeping, equal on every rank: use numbers share the conversations' clock, the oldest ready entry nobody holds goes first.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "model/block_head.h"
#include "model/img_rows.h"

namespace model::imgres {

constexpr size_t kRowBytes = imgrows::kQuarterBytes;  // this rank's quarter of one row
constexpr int32_t kList = -3;                          // BlockHead::list of every block of a result (a marker's is -1 or -2)
constexpr uint32_t kMaxBlocks = 4;                     // an image of 1,024 rows (the encoder's maximum) is 2.6 MB: four blocks

// The blocks an image of `rows` rows takes, and the bytes of its quarter rows
inline constexpr size_t bytes_of(size_t rows) { return rows * kRowBytes; }
inline constexpr size_t blocks_for(size_t rows) { return (bytes_of(rows) + blockhead::kDataBytes - 1) / blockhead::kDataBytes; }
static_assert(blocks_for(1024) <= kMaxBlocks, "the largest image is kMaxBlocks blocks");

struct Key {
  std::array<uint8_t, 32> sha{};  // SHA-256 of the image's bytes (and, at detail low, of the detail's mark: the front end's digest)
  uint16_t nh = 0, nw = 0;        // the grid in patches
  uint8_t low = 0;                // the detail setting: 0 original, 1 low
  uint32_t rows = 0;              // the span's rows (grid-determined; kept so a zone says what it holds)
  bool operator==(const Key& o) const { return sha == o.sha && nh == o.nh && nw == o.nw && low == o.low && rows == o.rows; }
  bool operator<(const Key& o) const {
    if (const int c = std::memcmp(sha.data(), o.sha.data(), sha.size())) return c < 0;
    return std::tie(nh, nw, low, rows) < std::tie(o.nh, o.nw, o.low, o.rows);
  }
  bool empty() const { return rows == 0; }
};

// 64 bits of everything the key says (what the four ranks compare at a start; the key itself is checked at a load)
inline uint64_t digest(const Key& k) {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  const auto mix = [&](uint64_t v) {
    h = (h ^ v) * 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
  };
  for (int i = 0; i < 4; ++i) {
    uint64_t w;
    std::memcpy(&w, k.sha.data() + 8 * i, 8);
    mix(w);
  }
  mix((uint64_t)k.nh | (uint64_t)k.nw << 16 | (uint64_t)k.low << 32 | (uint64_t)k.rows << 40);
  return h;
}

// ---- the first block's zone: the key and the block count, at the start of pages 3 to 14 -------------------------------------------
constexpr size_t kZoneLen = 128;
constexpr uint64_t kZoneMagic = 0x3130534552474D49ull;  // "IMGRES01"
inline void zone_pack(const Key& k, uint32_t nblocks, uint8_t* out) {
  uint64_t w[kZoneLen / 8] = {};
  w[0] = kZoneMagic;
  w[1] = nblocks;
  w[2] = (uint64_t)k.nh | (uint64_t)k.nw << 16 | (uint64_t)k.low << 32;
  w[3] = k.rows;
  std::memcpy(&w[4], k.sha.data(), 32);
  std::memcpy(out, w, sizeof w);
}
inline bool zone_unpack(const uint8_t* p, size_t len, Key* k, uint32_t* nblocks) {
  if (len < kZoneLen) return false;
  uint64_t w[kZoneLen / 8];
  std::memcpy(w, p, sizeof w);
  if (w[0] != kZoneMagic || w[1] == 0 || w[1] > kMaxBlocks || w[3] == 0 || w[3] > 1024) return false;
  if ((w[2] >> 40) != 0 || ((w[2] >> 32) & 0xFF) > 1) return false;
  k->nh = (uint16_t)w[2], k->nw = (uint16_t)(w[2] >> 16), k->low = (uint8_t)(w[2] >> 32), k->rows = (uint32_t)w[3];
  std::memcpy(k->sha.data(), &w[4], 32);
  *nblocks = (uint32_t)w[1];
  return blocks_for(k->rows) == w[1];
}

// The sum of `n` bytes (a multiple of 8) of a block's data: four independent lanes, each word mixed with its place, so a swapped or shifted
// word or a block from another write gives a different sum
inline uint64_t sum_data(const uint8_t* p, size_t n) {
  uint64_t h[4] = {0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull};
  const auto step = [](uint64_t a, uint64_t v, uint64_t i) {
    a = (a ^ (v + 0x9E3779B97F4A7C15ull * (i + 1))) * 0xFF51AFD7ED558CCDull;
    return a ^ (a >> 29);
  };
  size_t i = 0;
  for (; i + 4 <= n / 8; i += 4) {
    uint64_t v[4];
    std::memcpy(v, p + 8 * i, 32);
    for (int l = 0; l < 4; ++l) h[l] = step(h[l], v[l], i + (uint64_t)l);
  }
  for (; i < n / 8; ++i) {
    uint64_t v;
    std::memcpy(&v, p + 8 * i, 8);
    h[0] = step(h[0], v, i);
  }
  uint64_t r = 0xFF51AFD7ED558CCDull ^ n;
  for (int l = 0; l < 4; ++l) r = (r ^ h[l]) * 0xC4CEB9FE1A85EC53ull, r ^= r >> 31;
  return r;
}

// ---- the heads ---------------------------------------------------------------------------------------------------------------
// The head of block i of n of an entry: block 0 says kImage and carries the key's zone, the rest continue the same save; wsum sums its data.
inline blockhead::BlockHead head_for(const Key& k, uint64_t save, uint64_t used, uint32_t rank, uint32_t block, uint32_t i, uint32_t n, uint32_t data, uint64_t wsum,
                                     uint64_t wall) {
  blockhead::BlockHead h;
  h.save = save, h.kind = i == 0 ? blockhead::kImage : blockhead::kContinuation, h.rank = rank, h.handle = 0, h.list = kList, h.piece = 0, h.pos = 0;
  h.written = k.rows, h.factor = 0, h.used = used, h.index = i, h.count = n, h.data = data, h.wsum = wsum, h.conv = 0, h.wall = wall, h.block = block;
  return h;
}
// whether `c` is block i of the entry whose first block says `first`
inline bool continues(const blockhead::BlockHead& first, const blockhead::BlockHead& c, uint32_t i, uint32_t block) {
  return c.kind == blockhead::kContinuation && c.list == kList && blockhead::continues(first, c, i, block);
}
// the bytes that the data area of block i of n holds, for an entry of `rows` rows
inline uint32_t data_in(size_t rows, uint32_t i) {
  const size_t total = bytes_of(rows), from = (size_t)i * blockhead::kDataBytes;
  return (uint32_t)(total > from ? std::min(blockhead::kDataBytes, total - from) : 0);
}

// ---- the table ----------------------------------------------------------------------------------------------------------------------
struct Entry {
  Key key;
  std::vector<uint32_t> blocks;  // the file's block numbers, in order
  uint64_t save = 0, used = 0;   // the write's save number (the head says the same), the logical use number
  bool ready = false;            // set when the write is queued, which makes the entry findable
  int pins = 0;                  // the number of loads in flight; an entry with pins is never a victim
};

class Table {
 public:
  Entry* find(const Key& k) {
    const auto it = m_.find(k);
    return it == m_.end() ? nullptr : &it->second;
  }
  const Entry* find(const Key& k) const {
    const auto it = m_.find(k);
    return it == m_.end() ? nullptr : &it->second;
  }
  // a new entry (not ready); returns false when the key is already there
  bool add(const Key& k, std::vector<uint32_t> blocks, uint64_t save, uint64_t used) {
    if (m_.count(k)) return false;
    Entry& e = m_[k];
    e.key = k, e.blocks = std::move(blocks), e.save = save, e.used = used;
    return true;
  }
  void set_ready(const Key& k) {
    if (Entry* e = find(k); e && !e->ready) {
      e->ready = true;
      if (!e->pins) order_.insert({e->used, k});
    }
  }
  // a hit: the entry is read now (its use number is set from the clock)
  void touch(const Key& k, uint64_t used) {
    Entry* e = find(k);
    if (!e) return;
    if (e->ready && !e->pins) order_.erase({e->used, k});
    e->used = used;
    if (e->ready && !e->pins) order_.insert({e->used, k});
  }
  void pin(const Key& k) {
    Entry* e = find(k);
    if (!e) return;
    if (e->ready && !e->pins) order_.erase({e->used, k});
    ++e->pins;
  }
  void unpin(const Key& k) {
    Entry* e = find(k);
    if (!e || !e->pins) return;
    if (!--e->pins && e->ready) order_.insert({e->used, k});
  }
  // removes the entry; its blocks are returned in *blocks
  bool drop(const Key& k, std::vector<uint32_t>* blocks) {
    const auto it = m_.find(k);
    if (it == m_.end()) return false;
    if (it->second.ready && !it->second.pins) order_.erase({it->second.used, k});
    if (blocks) *blocks = std::move(it->second.blocks);
    m_.erase(it);
    return true;
  }
  // the oldest entry that may be a victim (ready, no load in flight), or null
  const Entry* oldest() const { return order_.empty() ? nullptr : find(order_.begin()->second); }
  // every entry that has a block at or past `first` (they cannot stay in a smaller file)
  std::vector<Key> beyond(uint32_t first) const {
    std::vector<Key> v;
    for (const auto& [k, e] : m_)
      for (const uint32_t b : e.blocks)
        if (b >= first) {
          v.push_back(k);
          break;
        }
    return v;
  }
  size_t size() const { return m_.size(); }
  size_t blocks() const {
    size_t n = 0;
    for (const auto& [k, e] : m_) n += e.blocks.size();
    return n;
  }
  uint64_t max_used() const {
    uint64_t u = 0;
    for (const auto& [k, e] : m_) u = std::max(u, e.used);
    return u;
  }
  template <class F>
  void each(F&& f) const {
    for (const auto& [k, e] : m_) f(e);
  }
  void clear() { m_.clear(), order_.clear(); }

 private:
  std::map<Key, Entry> m_;
  std::set<std::pair<uint64_t, Key>> order_;  // ready entries nobody holds, by use number (a key breaks a tie)
};

}  // namespace model::imgres
