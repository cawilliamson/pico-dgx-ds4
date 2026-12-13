// server/pull.h: a pixel request whose images are pulled (fe::kFlagPixelsPull). The slot table (asked, here, dropped, wrong length,
// duplicate, ended request, freed at the first block and at the last, how long an image has been asked for, every request failed when
// the connection's version changes), the window (the next 2 unwritten images at the read's current position, refilled as each is
// encoded; a read again from 0 asks again what it needs; an image whose span ends at or before the restart is never asked for), the
// arrived prefix (image k+1 here before k: the unit does not run), the readiness of a unit (the engine never waits for pixels: a unit
// whose first image is not here is pending, sized only once it is here; the bound --pull-timeout-s), when a pulling request is read whole
// or its images encoded ahead of a whole read, whether a read reaches an image and the rows a read from its restart takes. A walk of a
// read over 600 small images, with the front-end's answers in two orders. Built twice: with -DPICO_OLD_RULES (no window: nothing asked
// ahead, a unit runs only with its whole run here; a pulling request read whole whatever is here) the cases marked "red" fail; without it
// every case passes. Host only: no engine, no GPU.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <set>
#include <thread>
#include <vector>

#include "../pull.h"

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

using vitsched::Img;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// n images of `rows` rows each, `gap` text ids before each
std::vector<Img> imgs(int n, int rows = 184, int patches = 39 * 39, int gap = 10) {
  std::vector<Img> v;
  int at = 0;
  for (int i = 0; i < n; ++i) {
    at += gap;
    v.push_back({at, rows, patches, false});
    at += rows;
  }
  return v;
}
std::vector<char> bytes_of(size_t n, char fill = 7) { return std::vector<char>(16 + n, fill); }  // a kPixels payload: the 16-byte head, then n

// A read of `im` from position `pos` with pieces of `piece` rows, the slot table and a front-end that answers the kPulls between two passes
// of the scheduler, at once (`order` 0) or two at a time in reverse (`order` 1: image k+1 arrives before k). A unit whose first image is not
// here is pending (`waits` counts those passes) and the front-end answers before the next pass. Returns with `stalled` at a stall.
struct Walk {
  int asked = 0, max_held = 0, encoded = 0, waits = 0, dup_asks = 0, units = 0;
  size_t max_held_bytes = 0;  // the pixel bytes of the images holding a slot at once (each image's grid, not the test's 100-byte frames)
  std::vector<int> ask_order;
  bool stalled = false;
};
Walk walk(std::vector<Img> im, int pos, int piece, int order, double budget_ms = 1e18) {
  Walk w;
  pull::Slots sl;
  const uint64_t req = 9;
  std::deque<int> asks;
  std::set<int> seen;
  const vitsched::EncCost cost;
  vitsched::Mark mark;
  const int end = im.empty() ? pos : im.back().start + im.back().rows + 10;
  auto ask = [&](int i) {
    if (!sl.ask(req, (uint32_t)i, 100)) return;
    ++w.asked;
    w.dup_asks += seen.count(i) ? 1 : 0;
    seen.insert(i);
    w.ask_order.push_back(i);
    asks.push_back(i);
  };
  auto answer = [&] {
    if (order == 1 && asks.size() >= 2) {
      const int a = asks[0], b = asks[1];
      asks.pop_front(), asks.pop_front();
      sl.arrive(req, (uint32_t)b, bytes_of(100), 16);
      sl.arrive(req, (uint32_t)a, bytes_of(100), 16);
      return;
    }
    while (!asks.empty()) {
      sl.arrive(req, (uint32_t)asks.front(), bytes_of(100), 16);
      asks.pop_front();
    }
  };
  auto held_bytes = [&] {
    size_t b = 0;
    for (size_t i = 0; i < im.size(); ++i)
      if (sl.has(req, (uint32_t)i)) b += size_t(im[i].patches) * pixels::kPatchBytes;
    return b;
  };
  int guard = 0;
  while (pos < end && ++guard < 100000) {
    for (int i : pull::window(im, pos, pull::kWindowBytes, [&](int k) { return sl.has(req, (uint32_t)k); }, [&](int) { return false; })) ask(i);
    w.max_held = std::max(w.max_held, sl.held(req));
    w.max_held_bytes = std::max(w.max_held_bytes, held_bytes());
    const int R = std::min(piece, end - pos);
    const pull::Next nx = pull::pulled_unit(im, pos, R, budget_ms, cost, mark, req, [&](int k) { return sl.ready(req, (uint32_t)k); });
    const vitsched::Unit& u = nx.u;
    if (u.kind == vitsched::Unit::Rows) {
      pos += R;
      continue;
    }
    if (nx.pending) {  // the unit's first image is not here: asked if it is not (the old rules' only ask); the pass goes on, the front answers
      if (!sl.has(req, (uint32_t)u.first)) ask(u.first);
      ++w.waits;
      if (asks.empty()) {
        w.stalled = true;
        return w;
      }
      answer();
      continue;
    }
    ++w.units;
    for (int k = 0; k < u.count; ++k) {
      const int i = u.first + k;
      sl.consumed(req, (uint32_t)i);
      sl.done(req, (uint32_t)i);
      im[(size_t)i].written = true;
      ++w.encoded;
      for (int j : pull::window(im, pos, pull::kWindowBytes, [&](int x) { return sl.has(req, (uint32_t)x); }, [&](int) { return false; })) ask(j);
      w.max_held = std::max(w.max_held, sl.held(req));
      w.max_held_bytes = std::max(w.max_held_bytes, held_bytes());
    }
  }
  return w;
}
// A read in pieces beside decoders that take every number the count leaves them (each wants one more every pass, as a
// decoder whose reservation is used up asks again every pass). The prompt is `n_img` images of `span` rows back to back; a piece reads
// at most `cap` rows once every image it reaches is encoded (serve.cpp pf_piece: vit_step first). The store has `total` numbers; the
// read begins first and reserves its allowance (rows_allowance), as pf_begin does. Its rows are a model::imgrows::Ledger: takes come
// from the free numbers, trims give them back. The walk ends when the read is done, or after 500 passes in which it did not move
// (the read waits for room while the decoders wait to grow: nothing can end).
struct RoomWalk {
  bool done = false;
  int stuck_passes = 0;
  int64_t max_reserved_held = 0;  // the most numbers the read held and had reserved together
};
// `ahead`: the read's images are encoded ahead, then it is read whole (kAhead): no piece is read before every image is written.
RoomWalk room_walk(int n_img, size_t span, size_t cap, int64_t total, bool ahead = false) {
  RoomWalk w;
  model::imgrows::Ledger L;
  const size_t n = (size_t)n_img * span;
  const int64_t allow = pull::read_allowance(n, cap, span, ahead);
  int64_t free = total, resv = allow;
  size_t pos = 0, held = 0;
  int written = 0;
  auto take_fn = [&](size_t k, model::imgrows::Nums* out) {
    if ((int64_t)k > free) return false;
    free -= (int64_t)k;
    for (size_t i = 0; i < k; ++i) out->push_back(0);
    return true;
  };
  int idle = 0;
  while (pos < n && idle < 500) {
    bool moved = false;
    const size_t R = ahead && written < n_img ? n - pos : std::min(cap, n - pos);
    if (written < n_img && (size_t)written * span < pos + R) {  // the piece reaches an image not encoded: its rows first
      const size_t want = (size_t)(written + 1) * span;
      const int64_t add = (int64_t)model::imgrows::numbers_for(want) - (int64_t)model::imgrows::numbers_for(held);
      if (pull::grow_ask(add, resv) <= free - resv && L.take(1, want, take_fn) != model::imgrows::Take::kNoRoom) {
        ++written, held = want, moved = true;
        resv = written == n_img ? 0 : pull::resv_after_take(resv, add);
      }
    } else {  // every image the piece reaches is encoded: the piece is read, and the numbers wholly behind it go back
      pos += R, moved = true;
      const size_t below = std::min(pos / span, (size_t)n_img) * span;
      const size_t back = L.trim(1, below, [&](const model::imgrows::Nums& b) { free += (int64_t)b.size(); });
      resv = written == n_img ? 0 : pull::resv_after_trim(resv, (int64_t)back, allow);
    }
    const model::imgrows::Ledger::Rows* rw = L.find(1);
    w.max_reserved_held = std::max(w.max_reserved_held, resv + (rw ? (int64_t)rw->nums.size() : 0));
    while (free - resv >= 1) --free;  // the decoders take every number the count leaves them
    idle = moved ? 0 : idle + 1;
  }
  w.done = pos >= n;
  w.stuck_passes = idle;
  return w;
}
}  // namespace

int main() {
  const uint64_t r = 5;

  // ---- the slot table
  {
    pull::Slots sl;
    check(sl.arrive(r, 0, bytes_of(100), 16) == pull::Got::kDropped, "a frame for an image never asked for: dropped");
    check(sl.expects(r, 0) == 0, "an image never asked for is not expected (the reader skips its frame unallocated)");
    check(sl.ask(r, 0, 100) && !sl.ask(r, 0, 100), "an image is asked for once: a second ask while it has its slot is not one");
    check(sl.expects(r, 0) == 100 && sl.expects(r, 1) == 0 && sl.expects(r + 1, 0) == 0, "asked: expected at its grid's bytes; others not");
    check(!sl.ready(r, 0) && sl.data(r, 0) == nullptr, "asked, not here: not ready, no bytes");
    check(sl.arrive(r, 1, bytes_of(100), 16) == pull::Got::kDropped, "a frame for another image of the request, not asked for: dropped");
    check(sl.arrive(r + 1, 0, bytes_of(100), 16) == pull::Got::kDropped, "a frame for another request: dropped");
    check(sl.arrive(r, 0, bytes_of(100, 9), 16) == pull::Got::kTaken && sl.ready(r, 0) && sl.data(r, 0) && sl.data(r, 0)[0] == 9 && sl.held_bytes() == 100,
          "the asked frame is taken: ready, its bytes after the 16-byte head");
    check(sl.arrive(r, 0, bytes_of(100, 3), 16) == pull::Got::kDropped && sl.data(r, 0)[0] == 9, "a duplicate is dropped: the first frame's bytes stay");
    check(sl.expects(r, 0) == 0, "once here, a duplicate is not expected");
    sl.consumed(r, 0);
    check(sl.ready(r, 0) && sl.data(r, 0) == nullptr && sl.held_bytes() == 0 && sl.has(r, 0), "the first block ran: the bytes go, the slot stays (between its blocks)");
    check(sl.arrive(r, 0, bytes_of(100), 16) == pull::Got::kDropped, "a frame for an image between its blocks: dropped");
    sl.done(r, 0);
    check(!sl.has(r, 0) && sl.arrive(r, 0, bytes_of(100), 16) == pull::Got::kDropped, "the last block ran: the slot goes, a late frame is dropped");
    check(sl.ask(r, 2, 100) && sl.ask(r, 3, 50) && sl.held(r) == 2, "two asked: two held");
    check(sl.arrive(r, 3, bytes_of(49), 16) == pull::Got::kWrongLength && sl.failed(r).find("49 bytes, its grid takes 50") != std::string::npos,
          "a frame one byte short: the request's error, with both counts");
    check(sl.ask(r + 7, 0, 10) && sl.arrive(r + 7, 0, bytes_of(10), 16) == pull::Got::kTaken && sl.failed(r + 7).empty(),
          "another request on the connection is not touched by it (the connection lives)");
    check(sl.arrive(r, 2, bytes_of(101), 16) == pull::Got::kWrongLength && sl.failed(r).find("image 4") == 0, "a second wrong frame keeps the first error");
    sl.drop(r);
    check(!sl.has(r, 2) && sl.failed(r).empty() && sl.arrive(r, 2, bytes_of(100), 16) == pull::Got::kDropped && sl.requests() == 1,
          "the request ended: every slot goes, its frames are dropped from then on (the other request's stays)");
    sl.drop(r + 7);
    check(sl.held_bytes() == 0 && sl.requests() == 0, "nothing held once both ended");
    sl.ask(r, 0, 10);
    sl.fail(r, "image 1: too large");
    check(sl.failed(r) == "image 1: too large", "a frame the reader could not read (too large) fails its request");
    sl.fail(r + 50, "x");
    check(sl.failed(r + 50).empty() && sl.requests() == 1, "a failure for a request with no slot changes nothing");
  }

  // ---- the window
  {
    // the largest images (9,216 patches each): two fill a read's window of bytes
    std::vector<Img> im = imgs(5, 184, vit::kMaxPatches);  // spans at 10, 204, 398, 592, 786; each 184 rows
    auto none = [](int) { return false; };
    std::vector<int> w = pull::window(im, 0, pull::kWindowBytes, none, none);
    check(w == std::vector<int>({0, 1}), "red: at 0 the window is the first two images");
    w = pull::window(im, 0, pull::kWindowBytes, [](int k) { return k == 0; }, none);
    check(w == std::vector<int>({1}), "red: an image with its slot is not asked again; the window counts it");
    im[0].written = true;
    w = pull::window(im, 194, pull::kWindowBytes, [](int k) { return k == 1; }, none);
    check(w == std::vector<int>({2}), "red: image 0 written: the window moves on to 1 and 2 (1 asked already)");
    w = pull::window(im, 194, pull::kWindowBytes, none, [](int k) { return k == 1; });
    check(w == std::vector<int>({2, 3}), "red: an image between its blocks needs no bytes: the window takes the next two");
    w = pull::window(im, 600, pull::kWindowBytes, none, none);
    check(w == std::vector<int>({3, 4}), "red: a read from 600 (a restart inside image 3): images whose spans end at or before it are never asked");
    std::vector<Img> again = imgs(5, 184, vit::kMaxPatches);
    w = pull::window(again, 0, pull::kWindowBytes, none, none);
    check(w == std::vector<int>({0, 1}), "red: a read again from 0 (written cleared at the read's end) asks again for what it needs");
    for (Img& i : again) i.written = true;
    check(pull::window(again, 0, pull::kWindowBytes, none, none).empty(), "every image written: nothing to ask");
    check(pull::window(imgs(5), 5000, pull::kWindowBytes, none, none).empty(), "a read past every image asks for none");
  }

  // ---- the arrived prefix
  {
    auto here = [](std::set<int> s) { return [s](int k) { return s.count(k) > 0; }; };
    check(pull::arrived_prefix(3, 1, here({3})) == 1, "the unit's one image is here: it runs");
    check(pull::arrived_prefix(3, 2, here({4})) == 0, "image k+1 here before k: the unit waits (no image of it runs)");
    check(pull::arrived_prefix(3, 3, here({3, 5})) == 1, "red: a unit of three with the first and the third here: only the first runs (never the missing one)");
    check(pull::arrived_prefix(3, 3, here({3, 4})) == 2, "red: the run of images here from the first, at most the unit's count");
    check(pull::arrived_prefix(3, 2, here({3, 4, 5})) == 2, "never more than the unit's count");
  }

  // ---- the bound and the errors the reader thread sets
  {
    pull::Slots sl;
    check(sl.asked_ms(r, 0) == 0, "no slot: not asked, nothing overdue");
    sl.ask(r, 0, 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const double a0 = sl.asked_ms(r, 0);
    check(a0 >= 55 && a0 < 5000, "an asked image ages from its ask (the bound --pull-timeout-s counts from there)");
    sl.arrive(r, 0, bytes_of(10), 16);
    check(sl.asked_ms(r, 0) == 0, "here: nothing overdue");
    sl.consumed(r, 0);
    check(sl.asked_ms(r, 0) == 0, "between its blocks: nothing overdue");
    sl.ask(r, 1, 10), sl.ask(r + 1, 0, 10), sl.ask(r + 2, 0, 10);
    check(sl.fail(r + 2, "image 1: too large") && !sl.fail(r + 2, "again"), "a frame too large to read fails its request once");
    check(sl.fail_all("the version changed") == 2 && sl.failed(r) == "the version changed" && sl.failed(r + 1) == "the version changed" &&
              sl.failed(r + 2) == "image 1: too large",
          "the connection's version changed: every request with a slot fails (an earlier error kept)");
    check(sl.fail_all("again") == 0, "failed already: nothing more");
    check(pull::ready_step(false, !sl.failed(r).empty(), false, 0, 120000) == pull::Step::kFailed, "so its next unit ends it in an error");
    pull::Slots big;
    big.ask(r, 0xFFFFFFFFu, 10);
    check(big.arrive(r, 0xFFFFFFFFu, bytes_of(9), 16) == pull::Got::kWrongLength && big.failed(r).find("image 4294967296's") == 0,
          "the error names image 0xFFFFFFFF + 1 as 4294967296, not 0");
    // no wait on the table: an arrival from the reader thread is seen by the next look, whatever the main thread does meanwhile
    pull::Slots th;
    th.ask(r, 0, 10);
    std::thread front([&] { th.arrive(r, 0, bytes_of(10), 16); });
    front.join();
    check(th.ready(r, 0) && th.held_bytes() == 10, "a kPixels frame from the reader thread: ready at the next look");
  }

  // ---- a pulling read never waits for pixels on the engine's main thread and has a bound of its own
  {
    using pull::Step;
    const double bound = 120000;  // --pull-timeout-s 120
    check(pull::ready_step(false, false, false, 10, bound) == Step::kPending,
          "the unit's first image not here: pending at once (no wait on the main thread; nothing ran, nothing billed)");
    check(pull::ready_step(false, false, false, bound - 1, bound) == Step::kPending, "not here, asked within the bound: still pending");
    check(pull::ready_step(false, false, false, bound, bound) == Step::kTimedOut,
          "asked --pull-timeout-s ago and not here: the request ends (a hung front-end holds no room for ever)");
    check(pull::ready_step(true, false, false, 1e9, bound) == Step::kEncode, "here, however late: the unit runs");
    check(pull::ready_step(false, true, false, 0, bound) == Step::kFailed && pull::ready_step(true, true, false, 0, bound) == Step::kFailed,
          "a frame of the wrong length (or the connection's version changed): the request ends in an error, here or not");
    check(pull::ready_step(false, false, true, 0, bound) == Step::kCancelled, "a cancel, a dead connection or the stop: the request ends cancelled");
    check(pull::ready_step(true, false, true, 0, bound) == Step::kEncode, "here and cancelled: the encode runs (the cancel is taken between commands)");

    const std::vector<Img> im = imgs(4);  // spans at 10, 204, 398, 592; 184 rows each
    const vitsched::EncCost cost;
    const vitsched::Mark none;
    auto here = [](std::set<int> s) { return [s](int k) { return s.count(k) > 0; }; };
    pull::Next n = pull::pulled_unit(im, 0, 4096, 550, cost, none, r, here({}));
    check(n.pending && n.u.count == 0, "the unit's first image not here: pending, no unit sized or run (no unit waits inside its budget)");
    n = pull::pulled_unit(im, 0, 4096, 550, cost, none, r, here({1, 2}));
    check(n.pending && n.u.count == 0, "image k+1 here before k: pending (never the missing one, never a wait)");
    n = pull::pulled_unit(im, 0, 4096, 1e18, cost, none, r, here({0, 2}));
    check(!n.pending && n.u.kind == vitsched::Unit::Encode && n.u.first == 0 && n.u.count == 1, "the first here, the second not: a unit of the first only");
    n = pull::pulled_unit(im, 0, 4096, 1e18, cost, none, r, here({0, 1, 2, 3}));
    check(!n.pending && n.u.first == 0 && n.u.count == 4, "all four here: one unit of four");
    n = pull::pulled_unit(im, 0, 4096, 2.5 * cost.image_ms(39 * 39), cost, none, r, here({0, 1, 2, 3}));
    check(!n.pending && n.u.count == 2, "sized after its first image is here: as many as fit the whole budget (none of it spent waiting)");
    n = pull::pulled_unit(im, 0, 5, 1e18, cost, none, r, here({}));
    check(!n.pending && n.u.kind == vitsched::Unit::Rows, "a piece that reaches no image: rows, whatever is here");
    vitsched::Mark mid;
    mid.ran(r, 1, 8);  // image 1 of this request is between its blocks: its bytes went with its first block (the slot is ready)
    n = pull::pulled_unit(im, 204, 4096, 1e18, cost, mid, r, here({1}));
    check(!n.pending && n.u.first == 1 && n.u.b0 == 8, "an image between its blocks goes on from its next block");
  }

  // ---- a follow-up turn takes rows only for the images its restart reaches
  {
    const std::vector<fe::ImageSpan> sp{{10, 184, 1}, {300, 184, 2}, {600, 184, 3}};  // [10, 194), [300, 484), [600, 784)
    check(pull::reached_from(sp, 0) == 0 && pull::take_rows(sp, 0) == 552, "a read from 0 takes every image's rows");
    check(pull::reached_from(sp, 400) == 1 && pull::take_rows(sp, 400) == 368, "a read from 400 (inside image 2) takes images 2 and 3");
    check(pull::reached_from(sp, 500) == 2 && pull::take_rows(sp, 500) == 184,
          "a follow-up turn from 500 (past images 1 and 2) takes image 3's 184 rows, not the conversation's 552");
    check(pull::reached_from(sp, 784) == 3 && pull::take_rows(sp, 784) == 0, "a read past every image takes none");
  }

  // ---- read whole or in pieces
  {
    using pull::Read;
    check(pull::read_of(false, true, false) == Read::kWhole && pull::read_of(false, false, true) == Read::kPieces,
          "a request that does not pull: whole or in pieces, as its scheduler wants");
    check(pull::read_of(true, true, false) == Read::kAhead,
          "a pulling request wanted whole, its images not here: encoded ahead, then read whole (never a whole read that waits "
          "for pixels, whoever decodes, interleaving on or off; never pieces where a whole read was wanted)");
    check(pull::read_of(true, true, true) == Read::kWhole, "a pulling request wanted whole with every image it encodes here: read whole now");
    check(pull::read_of(true, false, false) == Read::kPieces, "a pulling request its scheduler reads in pieces: in pieces (never waiting)");
    std::vector<Img> im = imgs(3);
    check(pull::all_here(im, 0, [](int k) { return k < 3; }) && !pull::all_here(im, 0, [](int k) { return k != 1; }), "all here: every image the read encodes");
    check(pull::all_here(im, 600, [](int k) { return k == 2; }), "a read from 600 encodes only image 2");
    im[1].written = true;
    check(pull::all_here(im, 0, [](int k) { return k != 1; }), "a written image needs no bytes");
  }

  // ---- whether a read reaches an image
  {
    const std::vector<fe::ImageSpan> sp{{10, 184, 1}, {300, 184, 2}};
    check(pull::reaches_images(sp, 0) && pull::reaches_images(sp, 483) && !pull::reaches_images(sp, 484) && !pull::reaches_images({}, 0),
          "a read from q reaches an image while a span ends after q (a resume past them takes no rows)");
  }

  // ---- a whole read over 600 small images: every image asked once, at most 2 held, in span order; the answers in two orders
  for (int order = 0; order < 2; ++order) {
    const Walk w = walk(imgs(600), 0, 4096, order);
    char what[200];
    std::snprintf(what, sizeof what, "red: 600 images (answers %s): all encoded, each asked once (%d asks, %d repeated), at most %zu bytes held (%d images), %d waits",
                  order ? "two at a time, the second first" : "at once", w.asked, w.dup_asks, w.max_held_bytes, w.max_held, w.waits);
    check(!w.stalled && w.encoded == 600 && w.asked == 600 && w.dup_asks == 0 && w.max_held_bytes <= pull::kWindowBytes, what);
    bool in_order = true;
    for (size_t i = 0; i < w.ask_order.size(); ++i) in_order = in_order && w.ask_order[i] == (int)i;
    check(in_order, "the images are asked for in span order");
  }
  {
    // a read from a restart inside the 400th image: the first 399 are never asked
    std::vector<Img> im = imgs(600);
    const int q = im[399].start + 5;
    const Walk w = walk(im, q, 4096, 0);
    check(!w.stalled && w.encoded == 201 && w.asked == 201 && !w.ask_order.empty() && w.ask_order.front() == 399,
          "a read from inside image 400 asks for images 400 to 600 only (the restart covers the rest)");
  }
  {
    // one piece reaches many images (a piece of 16,384 rows over 184-row images): the window counted from the images, not the piece, never
    // deadlocks and never holds more than its bytes
    const Walk w = walk(imgs(100), 0, 16384, 0);
    check(!w.stalled && w.encoded == 100 && w.max_held_bytes <= pull::kWindowBytes, "a piece that reaches 80 images: within the window's bytes, no deadlock");
    const Walk big = walk(imgs(20, 184, vit::kMaxPatches), 0, 16384, 0);
    check(!big.stalled && big.encoded == 20 && big.max_held <= pull::kWindow, "the largest images: at most two held at once");
  }
  check(pull::kHeldBytesMax == 2u * 2u * 9216u * 588u, "the frames line's addition: two reads of two of the largest image");
  {
    // 600 tiny images (16 patches each, ~9 KB): the bytes would let some 1,150 be asked at once; the window asks at most
    // kWindowMaxImages, and a whole walk never holds more
    std::vector<Img> tiny = imgs(600, 12, 16);
    auto none = [](int) { return false; };
    const std::vector<int> w0 = pull::window(tiny, 0, pull::kWindowBytes, none, none);
    const Walk tw = walk(tiny, 0, 4096, 0, 570.0);
    char what[200];
    std::snprintf(what, sizeof what, "600 tiny images: at most %d asked at once (%zu at the start, %d held in a walk), all encoded",
                  pull::kWindowMaxImages, w0.size(), tw.max_held);
    check(w0.size() == (size_t)pull::kWindowMaxImages && tw.max_held <= pull::kWindowMaxImages && !tw.stalled && tw.encoded == 600, what);
  }
  {
    // an image request read late beside decoders: 40 images of 39 x 39 patches (39 ms each by EncCost) with a unit budget of 570 ms (the
    // gap less the run's edge). A unit runs only the images that are here, so a window of two images would make 20 units, each a switch
    // that costs the decoders a run edge; a window of bytes asks 12 of them ahead and the units fill their budget
    const Walk w = walk(imgs(40), 0, 16384, 0, 570.0);
    char what[200];
    std::snprintf(what, sizeof what, "late beside decoders: 40 small images under a 570 ms unit budget: at most 4 encode units (%d), within the window's bytes (%zu of %zu)",
                  w.units, w.max_held_bytes, pull::kWindowBytes);
    check(!w.stalled && w.encoded == 40 && w.units <= 4 && w.max_held_bytes <= pull::kWindowBytes, what);
  }

  // ---- a read in pieces beside decoders that wait to grow, in a full store, with or without a disk tier
  {
    const RoomWalk a = room_walk(60, 1000, 4096, 200);
    char what[200];
    std::snprintf(what, sizeof what, "60 images of 1,000 rows beside decoders that take every free number: the read ends (%s, %d passes unmoved)",
                  a.done ? "done" : "stuck", a.stuck_passes);
    check(a.done, what);
    const RoomWalk b = room_walk(600, 1024, 8192, 400);
    check(b.done, "600 of the largest images, pieces of 8,192 rows: the read ends");
    const RoomWalk c = room_walk(40, 184, 16384, 100);
    check(c.done, "40 of the smallest images, one piece reaching all of them: the read ends");
    const int64_t allow = pull::rows_allowance(60000, 4096, 1000);
    check(allow == (int64_t)model::imgrows::numbers_for(4096 + 2000) + 1 && a.max_reserved_held <= allow + 1,
          "the allowance: a piece and the two spans across its edges, +1; the read never holds and reserves much more than it");
    // the ahead read (no disk tier: nothing parks; one decoder growing is enough to take every free number)
    const RoomWalk d = room_walk(60, 1000, 4096, 200, true);
    std::snprintf(what, sizeof what, "ahead: a read whose 60 images are encoded ahead beside a decoder that grows: the read ends (%s, %d passes unmoved)",
                  d.done ? "done" : "stuck", d.stuck_passes);
    check(d.done, what);
    check(pull::read_allowance(60000, 4096, 1000, true) == (int64_t)model::imgrows::numbers_for(60000) &&
              pull::read_allowance(60000, 4096, 1000, false) == allow,
          "an ahead read reserves every row it takes; a read in pieces a piece's allowance");
    // the start floor holds one largest image request's rows, numbers_for(--max-image-rows) a rank (main.cpp
    // image_nums): an ahead read of that size must fit in it exactly (its rows start at a number's edge and are not trimmed before
    // its whole read, so they never straddle one: no +1)
    check(pull::read_allowance(614400, 8192, 1024, true) == (int64_t)model::imgrows::numbers_for(614400),
          "a largest ahead read (614,400 rows) reserves exactly the start floor's image term (751 numbers), not one more");
    check(pull::rows_allowance(0, 4096, 1000) == 0 && pull::rows_allowance(500, 4096, 500) == (int64_t)model::imgrows::numbers_for(500) + 1,
          "no rows left: no allowance; fewer rows than a piece: those rows' numbers");
    check(pull::grow_ask(3, 5) == 0 && pull::grow_ask(7, 5) == 2 && pull::resv_after_take(5, 3) == 2 && pull::resv_after_take(5, 7) == 0 &&
          pull::resv_after_trim(2, 4, 5) == 5 && pull::resv_after_trim(1, 2, 5) == 3,
          "a take asks the pool only beyond what is reserved; trims refill the reservation up to the allowance");
  }

  // ---- the encoder beside decode: what a read in pieces waits for (pull::beside_wait)
  {
    // 10 images of 184 rows from position 100; a piece [100, 100 + 1000) reaches images 0-5 (5 starts at 1020)
    std::vector<int> st, ln;
    for (int i = 0; i < 10; ++i) st.push_back(100 + 184 * i), ln.push_back(184);
    std::vector<char> enc(10, 2);  // every image queued beside decode
    pull::BesideWait w = pull::beside_wait(enc, st, ln, 0, 100, 1000);
    check(w.image == 5 && w.queued, "beside decode: a piece waits for the last queued image it reaches, so the decoders' run lasts until it can be read, not one image (else a run edge an image)");
    enc[0] = enc[1] = 1;
    w = pull::beside_wait(enc, st, ln, 0, 100, 1000);
    check(w.image == 5 && w.queued, "... the written ones before it change nothing");
    enc[4] = 0, enc[5] = 0;  // image 4's pixels are not here: nothing after it is queued
    w = pull::beside_wait(enc, st, ln, 0, 100, 1000);
    check(w.image == 4 && !w.queued, "an image not queued (its pixels or room not here) is waited for first");
    for (char& e : enc) e = 1;
    check(pull::beside_wait(enc, st, ln, 0, 100, 1000).image == -1, "every image the piece reaches written: the rows go on");
    enc.assign(10, 2);
    check(pull::beside_wait(enc, st, ln, 0, 1200, 300).image == 7, "a piece past the first images waits for the last of its own ([1200, 1500): images 5-7)");
  }
  // ---- the encoder beside decode: a read whose next job found no free output slot (model/vit_slots.h)
  {
    // 12 images of 184 rows from position 100; a piece [100, 100 + 1800) reaches images 0-9. Images 0-7 are queued (four jobs of two: the
    // four slots); image 8 found no slot
    std::vector<int> st, ln;
    for (int i = 0; i < 12; ++i) st.push_back(100 + 184 * i), ln.push_back(184);
    std::vector<char> enc(12, 0);
    for (int i = 0; i < 8; ++i) enc[(size_t)i] = 2;
    pull::BesideWait w = pull::beside_wait(enc, st, ln, 0, 100, 1800, 8);
    check(w.image == 7 && w.queued, "an image with no free output slot is not waited for itself: the read waits for the last image it has queued "
                                    "(its jobs' copies free the slots; the decoders' run ends once, not at every job)");
    w = pull::beside_wait(enc, st, ln, 0, 100, 1800);
    check(w.image == 8 && !w.queued, "... the same image not queued for its pixels or room is waited for itself");
    for (int i = 0; i < 8; ++i) enc[(size_t)i] = 1;  // nothing of this read is queued: the slots hold other jobs
    w = pull::beside_wait(enc, st, ln, 0, 100, 1800, 8);
    check(w.image == 8 && !w.queued, "with none of its own queued, the image with no slot is the one waited for (the reader waits for a slot)");
    // that reader's wait: until a slot is free, or a job in a slot is done. Its copy is issued by the next pass (beside_sweep), and that
    // pass comes only when the decoders' run given to the waiting reader ends, which this answer decides (pause_wanted)
    check(pull::slot_waits(0, false), "no slot free and no job in a slot done: the reader waits");
    check(!pull::slot_waits(1, false), "a slot free: it reads");
    check(!pull::slot_waits(0, true), "no slot free but a job in a slot is done: the wait ends, so the decoders' run ends and the next pass "
                                      "copies the job out (else the run lasts as long as the decoders do and the slot is never freed)");
  }
  // ---- the encoder beside decode: the images queued as one command (pull::beside_unit), two in flight from two images on
  {
    auto all = [](int) { return true; };
    check(pull::beside_unit(0, 5, all) == std::min(5, pull::kBesideUnitMax), "beside decode: images here go as one unit, up to its cap (two in flight)");
    check(pull::beside_unit(0, 40, all) == pull::kBesideUnitMax, "... at most kBesideUnitMax: a request that ends waits for its unit");
    check(pull::kBesideUnitMax == 2, "a unit beside decode is one pair (two in flight): the worker queues at most two images' launches at a time (with "
                                     "units of 8 queued at once a row piece beside one takes 1,058 ms for its 520)");
    check(pull::beside_unit(3, 5, [](int k) { return k != 4; }) == 1, "an image whose next is not here goes alone (the one-image command)");
    check(pull::beside_unit(0, 5, [](int k) { return k != 2; }) == 2, "the unit stops at the first image not here");
    check(pull::beside_unit(5, 5, all) == 0, "past the last image: none");
  }
  std::printf(fails ? "pull_test FAILED (%d)\n" : "pull_test passed\n", fails);
  return fails != 0;
}
