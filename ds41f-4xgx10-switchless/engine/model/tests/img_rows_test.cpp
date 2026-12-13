// A request's image rows as store numbers (model/img_rows.h, pool_rules.h; host only, no GPU): a rank holds its quarter of each row
// (1,280 of the 5,120 columns), 819 to a number
// and no row across a number's edge; the runs a span is cut into; and the flights' rows against the real allocator:
// taken once per flight (a second take of the key takes nothing), held while other flights come and go, every number back
// when the flight is released or all are, and no room means nothing taken. The reservation for rows not yet taken counts with
// the reservations, so a bookmark or a restore cannot take the numbers first.
// Built with -DPICO_OLD_RULES (the rows in a pinned host buffer: no numbers, one run for any span, no reservation) the cases
// that need store numbers fail (exit 1). Exit 0 when every case passes.
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "model/chunks.h"
#include "model/img_rows.h"
#include "model/pool_rules.h"

using model::chunks::Alloc;
namespace ir = model::imgrows;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what);
  }
}
}  // namespace

int main() {
  {  // the geometry: a rank holds its quarter of a row (2,560 B), 819 of them to a number
    check(ir::kRowBytes == 10240 && ir::kQuarterBytes == 2560 && ir::kPerNumber == 819 && 819 * ir::kQuarterBytes <= ir::kNumberBytes &&
              820 * ir::kQuarterBytes > ir::kNumberBytes,
          "a rank's quarters of 819 rows fit a number, 820 do not");
    check(ir::numbers_for(1) == 1 && ir::numbers_for(819) == 1 && ir::numbers_for(820) == 2, "numbers_for at the edges");
    check(ir::numbers_for(40000) == 49 && ir::numbers_for(110000) == 135 && ir::numbers_for(614400) == 751,
          "numbers for 40,000 rows, 110,000 rows and the largest request's 614,400 (751 a rank; whole rows would take 3,012)");
    check(ir::numbers_for(0) == 0, "no rows, no numbers");
    bool inside = true;
    for (size_t r = 0; r < 110000; ++r) {
      const ir::Where w = ir::where(r);
      inside = inside && w.number == r / 819 && w.offset + ir::kQuarterBytes <= ir::kNumberBytes && w.offset % 16 == 0;
    }
    check(inside, "every row of 110,000 lies inside one number, 16-byte aligned");
    check(ir::where(818).number == 0 && ir::where(819).number == 1 && ir::where(819).offset == 0, "row 819 starts the second number");
  }
  {  // runs: pieces inside one number, in order, covering the span exactly
    std::mt19937_64 g(7);
    bool ok = true;
    for (int i = 0; i < 20000; ++i) {
      const size_t r0 = g() % 5000, len = g() % 1500;
      size_t next = r0, pieces = 0;
      ir::runs(r0, r0 + len, [&](size_t first, size_t n) {
        ok = ok && first == next && n > 0 && first / 819 == (first + n - 1) / 819;
        next = first + n, ++pieces;
      });
      ok = ok && next == r0 + len;
    }
    check(ok, "runs cover [r0, r1) in order, each inside one number");
    size_t pieces = 0;
    ir::runs(700, 1700, [&](size_t, size_t) { ++pieces; });
    check(pieces == 3, "rows 700..1700 cut at 819 and 1638: three pieces");
    pieces = 0;
    ir::runs(5, 5, [&](size_t, size_t) { ++pieces; });
    check(pieces == 0, "an empty span has no run");
  }
  {  // the flights' rows against the allocator
    Alloc a(1000);  // numbers 1..999
    ir::Ledger L;
    const auto take = [&](size_t n, ir::Nums* out) { return a.take((uint32_t)n, out); };
    const auto give = [&](ir::Nums& v) {
      for (const uint32_t c : v) a.give(c);
      v.clear();
    };
    check(L.take(0, 100, take) == ir::Take::kBad && L.take(3, 0, take) == ir::Take::kBad, "key 0 and no rows are refused");
    check(L.take(1, 1000, take) == ir::Take::kTaken, "flight 1 takes its rows");
    const size_t n1 = ir::numbers_for(1000);
    check(L.numbers() == n1 && a.held() == n1 && L.flights() == 1, "its numbers are held in the allocator and the ledger");
    const ir::Nums first = L.find(1) ? L.find(1)->nums : ir::Nums{};
    check(L.take(1, 1000, take) == ir::Take::kHeld && a.held() == n1, "a second take of the key (a resume) takes nothing");
    check(L.take(2, 408, take) == ir::Take::kTaken && L.flights() == 2, "flight 2 beside it");
    const ir::Ledger::Rows* r2 = L.find(2);
    bool apart = r2 != nullptr;
    for (const uint32_t c : first)
      for (const uint32_t d : r2 ? r2->nums : ir::Nums{}) apart = apart && c != d;
    check(apart, "two flights' numbers are different");
    check(L.release(2, give) && a.held() == n1 && L.find(1) && L.find(1)->nums == first, "flight 2 ends: its numbers back, flight 1's unchanged");
    check(!L.release(2, give), "a flight that holds nothing releases nothing");
    check(L.take(3, 819 * 2000, take) == ir::Take::kNoRoom && L.flights() == 1 && a.held() == n1, "no room: nothing taken, nothing recorded");
    check(L.take(4, 204, take) == ir::Take::kTaken, "flight 4");
    check(L.release_all(give) == n1 + 1 && L.numbers() == 0 && L.flights() == 0 && a.held() == 0 && a.free() == 999,
          "release_all gives every flight's numbers back");
  }
  {  // a random run of flights: numbers held = the live flights' sum, all back at the end
    std::mt19937_64 g(11);
    Alloc a(5000);
    ir::Ledger L;
    const auto take = [&](size_t n, ir::Nums* out) { return a.take((uint32_t)n, out); };
    const auto give = [&](ir::Nums& v) {
      for (const uint32_t c : v) a.give(c);
      v.clear();
    };
    std::set<int> live;
    bool ok = true;
    for (int i = 0; i < 5000; ++i) {
      const int key = 1 + (int)(g() % 40);
      if (live.count(key)) {
        ok = ok && L.release(key, give);
        live.erase(key);
      } else if (L.take(key, 1 + g() % 3000, take) == ir::Take::kTaken) {
        live.insert(key);
      }
      ok = ok && L.flights() == live.size() && a.held() == L.numbers();
    }
    for (const int key : live) ok = ok && L.release(key, give);
    check(ok && a.held() == 0, "random takes and releases: held = the live flights' numbers, nothing left");
  }
  {  // the reservation for rows not yet taken counts with the reservations
    const auto resv = [](int t) { return t == 0 ? 50 : 0; };
    const auto held = [](int t) { return t == 0 ? 20 : 0; };
    const auto img = [](int t) { return t == 1 ? 60 : 0; };
    const int64_t reserved = model::rules::unheld_sum(2, resv, held, img);
    check(reserved == 30 + 60, "the sum is the reservations' unheld part plus the rows' reservation");
    const auto none = []() { return 0; };
    check(!model::rules::covers(100, reserved, 20, none), "a bookmark may not take the numbers a request's rows are reserved");
    check(model::rules::covers(100, reserved, 10, none), "one that leaves them covered may");
  }
  {  // a pulling read's rows grow image by image, and the numbers wholly behind the read go back
    Alloc a(64);
    ir::Ledger L;
    const auto take = [&](size_t n, ir::Nums* out) { return a.take((uint32_t)n, out); };
    const auto give = [&](ir::Nums& v) {
      for (const uint32_t c : v) a.give(c);
      v.clear();
    };
    check(L.take(1, 500, take) == ir::Take::kTaken && L.find(1)->nums.size() == 1, "the first image's rows: one number");
    const uint32_t n0 = L.find(1)->nums[0];
    check(L.take(1, 900, take) == ir::Take::kTaken && L.find(1)->rows == 900 && L.find(1)->nums.size() == 2 && L.find(1)->nums[0] == n0,
          "the next image's rows: the flight grows by a number, the one it held stays where it is");
    check(L.take(1, 800, take) == ir::Take::kHeld && L.find(1)->rows == 900 && a.held() == 2, "rows it holds already: nothing taken");
    check(L.take(1, 819 * 3, take) == ir::Take::kTaken && L.find(1)->nums.size() == 3 && a.held() == 3, "grown to three numbers");
    check(L.trim(1, 819 + 10, give) == 1 && L.find(1)->nums.size() == 2 && L.numbers() == 2 && a.held() == 2,
          "the read past row 829: the number wholly behind it goes back");
    check(L.trim(1, 819 + 500, give) == 0 && a.held() == 2, "no other number wholly behind: nothing more");
    check(L.take(1, 819 * 4, take) == ir::Take::kTaken && L.find(1)->nums.size() == 3 && a.held() == 3, "a grow after a trim takes only what is new");
    check(L.release(1, give) && a.held() == 0, "its end gives the rest back");
  }
  {  // repoint: a moved number's name changes in every flight that holds it
    Alloc a(64);
    ir::Ledger L;
    const auto take = [&](size_t n, ir::Nums* out) { return a.take((uint32_t)n, out); };
    check(L.take(1, 819 * 2 + 500, take) == ir::Take::kTaken && L.take(2, 819 + 300, take) == ir::Take::kTaken && L.take(3, 100, take) == ir::Take::kTaken,
          "h10 premise: three flights hold 3, 2 and 1 numbers (1..3, 4..5, 6)");
    check(L.find(1)->nums == ir::Nums({1, 2, 3}) && L.find(2)->nums == ir::Nums({4, 5}) && L.find(3)->nums == ir::Nums({6}), "h10 premise: their numbers");
    ir::Ledger::Map map;
    map[2] = 40, map[3] = 41, map[5] = 42;  // 2 and 3 are in flight 1, 5 in flight 2; flight 3's 6 is not in the map
    const size_t n = L.repoint(map);
    check(n == 3, "h10: the count replaced is the numbers renamed");
    check(L.find(1)->nums == ir::Nums({1, 40, 41}) && L.find(2)->nums == ir::Nums({4, 42}), "h10: the flights that hold a moved number name the new one");
    check(L.find(3)->nums == ir::Nums({6}), "h10: a flight sharing no number with the map is untouched");
    check(L.repoint(ir::Ledger::Map()) == 0 && L.numbers() == 6, "h10: an empty map renames nothing");
  }
  std::printf(g_fail ? "img_rows_test: %d FAILED\n" : "img_rows_test: all passed\n", g_fail);
  return g_fail ? 1 : 0;
}
