// A request's image rows as store numbers: where each row lives and which flight holds which numbers (host only, no GPU;
// tested by tests/img_rows_test.cpp). A row is 5,120 bf16 values (10,240 B); each rank holds its quarter of every row:
// columns [1280 r, 1280 r + 1280) on rank r, 2,560 B, as the encoder computes them (vit_rank.h's quarter output), so the
// four ranks hold one copy of the rows between them. A chunk number holds 2 MiB of its first array's slice (8,192 entries of
// 256 B), so 819 quarters fit in one number and the last 512 B of it stay unused. A prompt piece that reads image rows gives each
// rank the four quarters of its own rows (prefill.cu: an all-to-all, a byte copy).
// The rows of a flight are taken once, read by every prefill chunk of every run of the request (a resume sends nothing),
// and given back when the request ends, whichever way it ends. A flight is named by a key the server hands out.
//
// PICO_OLD_RULES (never defined by the engine) builds the rows in a pinned host buffer, no store numbers,
// one run for any span, so the tests can show they fail on it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace model::imgrows {

constexpr size_t kRowBytes = 5120 * 2;
constexpr int kQuarterCols = 1280;                // the columns of a row one rank holds
constexpr size_t kQuarterBytes = kRowBytes / 4;   // their bytes
constexpr size_t kNumberBytes = 8192 * 256;  // static_assert'ed against the pool's geometry in state.cu
constexpr size_t kPerNumber = kNumberBytes / kQuarterBytes;
static_assert(kPerNumber == 819, "819 rows' quarters in a chunk number");

// Numbers the rows of one request take.
inline size_t numbers_for(size_t rows) {
#ifdef PICO_OLD_RULES
  (void)rows;
  return 0;  // the rows were in a pinned host buffer
#else
  return (rows + kPerNumber - 1) / kPerNumber;
#endif
}

// Where row r sits: the index into the flight's numbers and the byte offset inside that number.
struct Where {
  size_t number = 0, offset = 0;
};
inline Where where(size_t r) { return {r / kPerNumber, r % kPerNumber * kQuarterBytes}; }

// Rows [r0, r1) cut at every number's edge: f(first_row, rows) for each piece inside one number.
template <class F>
void runs(size_t r0, size_t r1, F&& f) {
#ifdef PICO_OLD_RULES
  if (r0 < r1) f(r0, r1 - r0);
#else
  while (r0 < r1) {
    const size_t end = std::min(r1, (r0 / kPerNumber + 1) * kPerNumber);
    f(r0, end - r0);
    r0 = end;
  }
#endif
}

using Nums = std::vector<uint32_t>;

enum class Take { kTaken, kHeld, kNoRoom, kBad };

// The flights' rows: key -> its numbers. The numbers come from and go back to the pool through the functors, so that the
// pool's own accounting (refs, the allocator) stays where it is.
class Ledger {
 public:
  struct Rows {
    Nums nums;          // the numbers it holds, in row order: nums[0] holds rows from (freed * kPerNumber) on
    size_t rows = 0;    // rows [0, rows) are its (those below freed * kPerNumber gone back: trim)
    size_t freed = 0;   // its leading numbers given back while it ran (trim)
  };
  // Rows for `key` reach `rows`: numbers_for(rows) in all, those it holds kept where they are and the rest from take_fn(n, &out)
  // (false: none taken, nothing changed). A pulling read's rows grow image by image this way, as a line grows by a chunk.
  // kHeld: it holds that many rows already, and nothing is taken (a second go of the same request).
  template <class TakeFn>
  Take take(int key, size_t rows, TakeFn&& take_fn) {
    if (key <= 0 || rows == 0) return Take::kBad;
    auto it = m_.find(key);
    if (it != m_.end() && it->second.rows >= rows) return Take::kHeld;
    const size_t have = it == m_.end() ? 0 : it->second.nums.size() + it->second.freed;
    Nums add;
    if (numbers_for(rows) > have && !take_fn(numbers_for(rows) - have, &add)) return Take::kNoRoom;
    if (it == m_.end()) it = m_.emplace(key, Rows{}).first;
    it->second.nums.insert(it->second.nums.end(), add.begin(), add.end());
    it->second.rows = rows;
    return Take::kTaken;
  }
  // The leading numbers of `key` whose rows are all below row `below` back through give_fn(nums): a read past them never reads them
  // again (a long pulling read holds the rows ahead of it, not every row it read). The numbers given back.
  template <class GiveFn>
  size_t trim(int key, size_t below, GiveFn&& give_fn) {
    const auto it = m_.find(key);
    if (it == m_.end()) return 0;
    Rows& r = it->second;
    const size_t whole = std::min(below, r.rows) / kPerNumber;  // numbers whose every row is below `below`
    const size_t n = whole > r.freed ? std::min(whole - r.freed, r.nums.size()) : 0;
    if (n == 0) return 0;
    Nums back(r.nums.begin(), r.nums.begin() + (std::ptrdiff_t)n);
    r.nums.erase(r.nums.begin(), r.nums.begin() + (std::ptrdiff_t)n);
    r.freed += n;
    give_fn(back);
    return n;
  }
  const Rows* find(int key) const {
    const auto it = m_.find(key);
    return it == m_.end() ? nullptr : &it->second;
  }
  // key's numbers back through give_fn(nums); false when the key holds none.
  template <class GiveFn>
  bool release(int key, GiveFn&& give_fn) {
    const auto it = m_.find(key);
    if (it == m_.end()) return false;
    give_fn(it->second.nums);
    m_.erase(it);
    return true;
  }
  // every key's, whatever the server did; the numbers given back.
  template <class GiveFn>
  size_t release_all(GiveFn&& give_fn) {
    size_t n = 0;
    for (auto& kv : m_) n += kv.second.nums.size(), give_fn(kv.second.nums);
    m_.clear();
    return n;
  }
  size_t numbers() const {
    size_t n = 0;
    for (const auto& kv : m_) n += kv.second.nums.size();
    return n;
  }
  // A moved number's name changes in every flight that holds it (the bytes were copied under the new one): the count replaced.
  using Map = std::unordered_map<uint32_t, uint32_t>;
  size_t repoint(const Map& old_to_new) {
    size_t n = 0;
    for (auto& kv : m_)
      for (uint32_t& c : kv.second.nums)
        if (const auto it = old_to_new.find(c); it != old_to_new.end()) c = it->second, ++n;
    return n;
  }
  bool holds(uint32_t c) const {  // some flight names number c
    for (const auto& kv : m_)
      for (const uint32_t n : kv.second.nums)
        if (n == c) return true;
    return false;
  }
  size_t flights() const { return m_.size(); }
  template <class F>
  void each(F&& f) const {
    for (const auto& kv : m_) f(kv.first, kv.second);
  }

 private:
  std::map<int, Rows> m_;
};

}  // namespace model::imgrows
