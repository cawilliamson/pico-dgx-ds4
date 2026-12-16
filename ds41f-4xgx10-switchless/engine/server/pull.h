// A pixel request whose images are pulled (fe::kFlagPixelsPull): the engine asks the front-end for each image with a kPull when it is about
// to encode it, and the front-end answers with a kPixels frame (host only; tested by tests/pull_test.cpp).
//
// The SUBMIT carries the spans and the grids only, so no request's pixels are held whole anywhere. Each front-end connection has a slot
// table (Slots): the reader thread puts an image's bytes in its slot (and wakes the main loop: Io::wake), the main thread encodes from it
// and frees it. A slot exists only for an image the engine asked for: a kPixels frame for a request that ended, for an image not asked
// for or for one already received is read and dropped; a frame whose length is not its grid's is that request's error (the request ends
// with DONE, the connection lives).
//
// The window: the next images the read still needs, in span order, by vitsched::next_unit's own predicate at the read's current position
// (not written, the span ends after the position), as many as their pixel bytes fit in kWindowBytes (two of the largest image; twelve of
// 39 x 39 patches): asked for at every refill, so an image is usually here before the piece that reaches it, and an encode unit, which runs
// only the images that are here, can fill its budget (with two images at a time, 40 small images would be 20 units, each a switch the
// decoders pay a run edge for). The engine never waits for pixels: a unit is sized only once its first image is here and runs the images
// from it that are here (pulled_unit); a read whose first image is not here is pending (ready_step): no unit runs, nothing is owed for
// it, and the scheduler gives the turn to the decoders, an arrival, or the loop's sleep until a frame comes. An image asked for longer
// ago than --pull-timeout-s ends its request in an error. A read whole (go()) of a pulling request starts only with every image it
// encodes here; else it is read in two phases, its images encoded ahead (read_of).
//
// PICO_OLD_RULES (never defined by the engine) builds the rules without the window: nothing is asked for ahead (an image is asked for
// only when the unit that encodes it is due) and a unit runs only when its whole run is here, so the tests can show the difference.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "model/img_rows.h"
#include "pixels.h"
#include "vit_sched.h"

namespace pull {

constexpr int kWindow = 2;          // the largest images a read's window holds (kWindowBytes)
// The reads that can hold slots at once: one image request read in pieces (two never read beside each other: il::may_begin_beside) and
// one read whole (go()) between two of its units; a read's slots go at its end.
constexpr int kReadsHolding = 2;
// The bytes the pulling reads hold at most in their slots: kWindow of the largest image (9,216 patches x 588 B) each. The frames line's
// addition for pulled pixels (server/main.cpp).
// One read's window in pixel bytes: kWindow of the largest image. The window asks ahead as many images as fit in it, so small images come
// many at a time and an encode unit can fill its budget (pull::window).
constexpr size_t kWindowBytes = size_t(kWindow) * size_t(vit::kMaxPatches) * pixels::kPatchBytes;
// ... and at most this many images: about what one encode unit's budget fits at the smallest images the front sends
// (39 x 39 patches, 39 ms each by EncCost, a 570-600 ms unit), so more ahead buys no unit nothing; without it a request of tiny images
// (16 patches: some 1,150 fit in the bytes) would have hundreds of pixel calls outstanding against a media worker's lane of one a request.
constexpr int kWindowMaxImages = 16;
constexpr size_t kHeldBytesMax = size_t(kReadsHolding) * kWindowBytes;

// What the reader did with a kPixels frame
enum class Got {
  kTaken,        // its slot was asked for and empty: the bytes are there now
  kDropped,      // no slot asked for it (its request ended, the image was not asked for, or it came already): read and dropped
  kWrongLength,  // its slot was asked for and the bytes are not its grid's: the request's error (Slots::failed), the frame dropped
};

// One connection's slots: (request, image) -> the image's bytes. Every member takes the table's lock; the reader thread calls arrive(),
// fail() and fail_all(), the main thread the rest. A slot's bytes stay where they are until the main thread frees them (consumed, done,
// drop), so a pointer from data() is good until then.
class Slots {
 public:
  // Image i of request r is asked for; its bytes will be `bytes` long. False: it has a slot already (asked, here, or between its blocks).
  bool ask(uint64_t r, uint32_t i, size_t bytes) {
    std::lock_guard<std::mutex> l(mu_);
    Req& q = m_[r];
    if (q.s.count(i)) return false;
    Slot& s = q.s[i];
    s.want = bytes;
    s.t_ask = std::chrono::steady_clock::now();
    return true;
  }
  // The reader: a kPixels frame for image i of request r whose bytes are `buf` from `off` on (the frame's buffer, moved in when taken).
  Got arrive(uint64_t r, uint32_t i, std::vector<char>&& buf, size_t off) {
    {
      std::lock_guard<std::mutex> l(mu_);
      const auto q = m_.find(r);
      if (q == m_.end()) return Got::kDropped;
      const auto it = q->second.s.find(i);
      if (it == q->second.s.end() || it->second.st != Slot::kAsked) return Got::kDropped;
      if (off > buf.size() || buf.size() - off != it->second.want) {
        if (q->second.err.empty())
          q->second.err = "image " + std::to_string(uint64_t(i) + 1) + "'s pixels came as " + std::to_string(off > buf.size() ? 0 : buf.size() - off) +
                          " bytes, its grid takes " + std::to_string(it->second.want);
        return Got::kWrongLength;
      }
      it->second.st = Slot::kHere, it->second.buf = std::move(buf), it->second.off = off;
      held_ += it->second.want;
    }
    return Got::kTaken;
  }
  // Request r's error from the reader (a kPixels frame of it too large to read): it ends in an error, as for a wrong length. Nothing when r
  // has no slot (it ended, or never asked). True: the error is set now.
  // The bytes image i of request r is asked for and not here yet (its grid's), else 0: the reader reads a kPixels frame whole only then
  // (never a buffer for a frame it then drops)
  uint64_t expects(uint64_t r, uint32_t i) const {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    if (q == m_.end()) return 0;
    const auto it = q->second.s.find(i);
    return it != q->second.s.end() && it->second.st == Slot::kAsked ? it->second.want : 0;
  }
  bool fail(uint64_t r, const std::string& why) {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    if (q == m_.end() || !q->second.err.empty()) return false;
    q->second.err = why;
    return true;
  }
  // Every request with a slot ends in an error (the connection no longer speaks the pull frames: its HELLO changed the version):
  // each one's next unit sees it (ready_step's kFailed); one that has not asked yet ends when its ask cannot go (ask_image). The
  // requests whose error is set now.
  int fail_all(const std::string& why) {
    std::lock_guard<std::mutex> l(mu_);
    int n = 0;
    for (auto& kv : m_)
      if (kv.second.err.empty()) kv.second.err = why, ++n;
    return n;
  }
  // Whether image i of request r is ready to run: its bytes are here, or it is between its blocks (its bytes went with its first block)
  bool ready(uint64_t r, uint32_t i) const {
    std::lock_guard<std::mutex> l(mu_);
    const Slot* s = find(r, i);
    return s && (s->st == Slot::kHere || s->st == Slot::kConsumed);
  }
  // Whether image i of request r has a slot (asked, here or between its blocks)
  bool has(uint64_t r, uint32_t i) const {
    std::lock_guard<std::mutex> l(mu_);
    return find(r, i) != nullptr;
  }
  // Image i's bytes when they are here, else nullptr (an image between its blocks has none: they went with its first block)
  const uint8_t* data(uint64_t r, uint32_t i) const {
    std::lock_guard<std::mutex> l(mu_);
    const Slot* s = find(r, i);
    return s && s->st == Slot::kHere ? reinterpret_cast<const uint8_t*>(s->buf.data() + s->off) : nullptr;
  }
  // Image i's first block ran (its bytes are copied out): the bytes are freed, the slot stays while the image is between its blocks
  void consumed(uint64_t r, uint32_t i) {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    if (q == m_.end()) return;
    const auto it = q->second.s.find(i);
    if (it == q->second.s.end()) return;
    if (it->second.st == Slot::kHere) held_ -= it->second.want;
    it->second.st = Slot::kConsumed;
    std::vector<char>().swap(it->second.buf);
  }
  // Image i is written (its last block ran): its slot goes
  void done(uint64_t r, uint32_t i) {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    if (q == m_.end()) return;
    const auto it = q->second.s.find(i);
    if (it == q->second.s.end()) return;
    if (it->second.st == Slot::kHere) held_ -= it->second.want;
    q->second.s.erase(it);
  }
  // Every slot of request r goes (its read ended, or the request): a frame for it is dropped from here on until it asks again
  void drop(uint64_t r) {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    if (q == m_.end()) return;
    for (const auto& kv : q->second.s)
      if (kv.second.st == Slot::kHere) held_ -= kv.second.want;
    m_.erase(q);
  }
  // The error of a frame of request r that was not its grid's length (empty: none)
  std::string failed(uint64_t r) const {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    return q == m_.end() ? std::string() : q->second.err;
  }
  // Slots of request r asked for or here (not between blocks): as many as fit in kWindowBytes
  int held(uint64_t r) const {
    std::lock_guard<std::mutex> l(mu_);
    const auto q = m_.find(r);
    int n = 0;
    if (q != m_.end())
      for (const auto& kv : q->second.s) n += kv.second.st != Slot::kConsumed;
    return n;
  }
  // Bytes in the slots now, every request's
  size_t held_bytes() const {
    std::lock_guard<std::mutex> l(mu_);
    return held_;
  }
  size_t requests() const {
    std::lock_guard<std::mutex> l(mu_);
    return m_.size();
  }
  // How long ago image i of request r was asked for, ms, while its bytes have not come (0: it is here, between its blocks, or has no slot)
  double asked_ms(uint64_t r, uint32_t i) const {
    std::lock_guard<std::mutex> l(mu_);
    const Slot* s = find(r, i);
    if (!s || s->st != Slot::kAsked) return 0;
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s->t_ask).count();
  }

 private:
  struct Slot {
    enum St { kAsked, kHere, kConsumed } st = kAsked;
    size_t want = 0;
    std::vector<char> buf;
    size_t off = 0;
    std::chrono::steady_clock::time_point t_ask;  // when it was asked for (the bound: --pull-timeout-s)
  };
  struct Req {
    std::map<uint32_t, Slot> s;
    std::string err;
  };
  const Slot* find(uint64_t r, uint32_t i) const {
    const auto q = m_.find(r);
    if (q == m_.end()) return nullptr;
    const auto it = q->second.s.find(i);
    return it == q->second.s.end() ? nullptr : &it->second;
  }
  mutable std::mutex mu_;
  std::map<uint64_t, Req> m_;
  size_t held_ = 0;
};

// The images to ask for now, at a read's position `pos`: the images in span order that the read still needs (not written, the span ends
// after pos: next_unit's predicate) and that still need their bytes (`between(i)`: image i is between its blocks, its bytes gone with its
// first block), as long as their pixel bytes together fit in `max_bytes` (the first one always) and they are at most kWindowMaxImages; of
// them, those with no slot (`has(i)`).
// The images holding a slot are among them, so a read never holds more than max_bytes (kHeldBytesMax: two reads of kWindowBytes). Without the rule: none ahead (the unit asks for its own, ask_now).
template <class Has, class Between>
std::vector<int> window(const std::vector<vitsched::Img>& im, int pos, size_t max_bytes, Has has, Between between) {
  std::vector<int> out;
#ifdef PICO_OLD_RULES
  (void)im, (void)pos, (void)max_bytes, (void)has, (void)between;
  return out;
#else
  size_t bytes = 0;
  int seen = 0;
  for (size_t i = 0; i < im.size() && seen < kWindowMaxImages; ++i) {
    if (im[i].written || im[i].start + im[i].rows <= pos || between((int)i)) continue;
    const size_t b = size_t(im[i].patches) * pixels::kPatchBytes;
    if (seen > 0 && bytes + b > max_bytes) break;  // the first image the read needs is always in it, whatever its size
    bytes += b, ++seen;
    if (!has((int)i)) out.push_back((int)i);
  }
  return out;
#endif
}

// The images of an encode unit that may run now: from `first`, the run of images that are ready (`ready(i)`), at most `count`. 0: the
// unit's first image is not here, the unit waits. Without the rule: the whole unit or nothing.
template <class Ready>
int arrived_prefix(int first, int count, Ready ready) {
  int k = 0;
  while (k < count && ready(first + k)) ++k;
#ifdef PICO_OLD_RULES
  return k == count ? count : 0;
#else
  return k;
#endif
}

// What a pulling read does with its unit's first image when the unit is due; the engine never waits for it. kEncode: the image
// is here; kPending: not yet, and nothing ends the request: no unit runs, nothing is owed or measured for it, the read stays at that image
// with its ask outstanding and the scheduler goes on (the decoders, an arrival, or the loop's sleep until a frame comes); kFailed: a frame
// of the request was not its grid's length, or its connection no longer speaks the pull frames (the request ends in an error);
// kCancelled: a cancel, a dead connection or the stop (the request ends cancelled); kTimedOut: the image was asked for `asked_ms` ago,
// at least --pull-timeout-s (`timeout_ms`; 0: no bound), and has not come (the request ends in an error and its room goes back).
enum class Step { kEncode, kPending, kFailed, kCancelled, kTimedOut };
inline Step ready_step(bool ready, bool failed, bool cancelled, double asked_ms, double timeout_ms) {
  if (failed) return Step::kFailed;
  if (ready) return Step::kEncode;
  if (cancelled) return Step::kCancelled;
  if (timeout_ms > 0 && asked_ms >= timeout_ms) return Step::kTimedOut;
  return Step::kPending;
}

// A pulling read's next unit at `pos` with a piece of `rows` rows: vitsched::next_unit's unit, sized to the budget only once its first
// image is here (`ready(i)`), then cut to the run of its images that are here (arrived_prefix). `pending`: its first image is not here
// (or, without the rule, its whole run is not): no unit is sized and nothing runs. Rows and Hold as next_unit gives them.
struct Next {
  vitsched::Unit u;
  bool pending = false;
};
template <class Ready>
Next pulled_unit(const std::vector<vitsched::Img>& im, int pos, int rows, double budget_ms, const vitsched::EncCost& c, const vitsched::Mark& mark,
                 uint64_t req, Ready ready) {
  Next n;
  n.u = vitsched::first_of(im, pos, rows, mark, req);
  if (n.u.kind != vitsched::Unit::Encode) return n;
  if (ready(n.u.first)) {
    n.u = vitsched::next_unit(im, pos, rows, budget_ms, c, mark, req);
    n.u.count = arrived_prefix(n.u.first, n.u.count, ready);
  }
  if (!ready(n.u.first) || n.u.count < 1) n.pending = true, n.u.count = 0;
  return n;
}

// How a request's read goes, given whether its scheduler wants it read whole (`whole`: interleaving off, or the gap rule) and, for a
// pulling request, whether every image its read encodes is here. kWhole: through go() now. kPieces: a reader in pieces. kAhead:
// a whole read whose images are not all here goes in two phases: phase 1 encodes each image as a unit of its own once its
// pixels are here (pending, nothing owed, while they are not: never a wait on the main thread), then phase 2 reads the prompt whole
// through go()'s own pieces, which encode nothing and wait for nothing: the same bytes as a whole read (the encoder's output does not
// depend on when it ran). A request that does not pull: whole or pieces as wanted.
enum class Read { kWhole, kAhead, kPieces };
inline Read read_of(bool pulling, bool whole, bool all_here) {
  if (!whole) return Read::kPieces;
#ifdef PICO_OLD_RULES
  (void)pulling, (void)all_here;
  return Read::kWhole;  // without the rule: read whole, its images waited for inside the read
#else
  return pulling && !all_here ? Read::kAhead : Read::kWhole;
#endif
}

// Whether every image a read from `pos` will encode is ready (`ready(i)`): those not written whose span ends after pos.
template <class Ready>
bool all_here(const std::vector<vitsched::Img>& im, int pos, Ready ready) {
  for (size_t i = 0; i < im.size(); ++i)
    if (!im[i].written && im[i].start + im[i].rows > pos && !ready((int)i)) return false;
  return true;
}

// Whether a read from `q` reaches any image (a span that ends after q). A pulling request whose read reaches none takes no image rows for
// it: a read again after its rows went at its read's end (Server::pf_end) takes them only when it needs them.
inline bool reaches_images(const std::vector<fe::ImageSpan>& spans, int q) {
  for (const fe::ImageSpan& s : spans)
    if ((int64_t)s.start + s.rows > q) return true;
  return false;
}

// The first span whose rows a pulling read from q takes: the first that ends after q (spans.size(): none), and the rows it takes, those of
// that span and every later one. A follow-up turn whose restart is past all but its newest image takes that image's rows,
// not the whole conversation's (a 599-image conversation's are about 8 GiB of the store). The spans are in position order and apart.
inline size_t reached_from(const std::vector<fe::ImageSpan>& spans, int q) {
  for (size_t i = 0; i < spans.size(); ++i)
    if ((int64_t)spans[i].start + spans[i].rows > q) return i;
  return spans.size();
}
inline size_t take_rows(const std::vector<fe::ImageSpan>& spans, int q) {
  size_t rows = 0;
  for (size_t i = reached_from(spans, q); i < spans.size(); ++i) rows += spans[i].rows;
  return rows;
}

// The image rows' allowance of a read in pieces. Its rows grow image by image and go back behind the
// read, so the read alone never needs more than the rows a piece reaches: at most a piece's rows (`cap_rows`, its set's cap) and the span
// that crosses each of its two edges (`span_max`, the largest span the read takes), in numbers that may start inside a number (+1). The
// read keeps that many numbers reserved for its rows from its begin on (counted at its begin, as admission counts a line): a take
// asks the pool only for what goes beyond the reserved numbers (grow_ask), the reserved count goes down by each take
// (resv_after_take) and up again, at most to the allowance, by each number given back behind the read (resv_after_trim). Rows held
// plus numbers reserved never drop below the allowance, so a read that waits for room still has unread rows to read, or has given
// them back and finds its next image's room in its own reservation: a full store never holds it while decoders wait to grow (else
// the two would wait for each other until a cancel, with or without a disk tier). `rest_rows`: the rows the read still takes.
inline int64_t rows_allowance(size_t rest_rows, size_t cap_rows, size_t span_max) {
  if (rest_rows == 0) return 0;
  return (int64_t)model::imgrows::numbers_for(std::min(rest_rows, cap_rows + 2 * span_max)) + 1;
}
// The allowance a pulling read keeps from its begin: a read in pieces, rows_allowance; a read whose images are encoded ahead (kAhead:
// interleaving off, --exact, or the gap rule while its images are not all here) holds every row until its whole read, so it reserves
// them all (as a whole read takes them at its begin), with its line, and waits unbegun until they fit: phase 1 then grows inside its
// own reservation and never waits for room (else, with no disk tier, it and a decoder that waits to
// grow would wait for each other). Its rows start at a number's edge and none goes back before its whole read, so they never straddle one:
// exactly numbers_for(rows). A read whose rows the store cannot
// give, with nothing in flight to free them, is refused.
inline int64_t read_allowance(size_t rest_rows, size_t cap_rows, size_t span_max, bool ahead) {
  return ahead ? (int64_t)model::imgrows::numbers_for(rest_rows) : rows_allowance(rest_rows, cap_rows, span_max);
}
inline int64_t grow_ask(int64_t add, int64_t resv) { return std::max<int64_t>(0, add - resv); }
inline int64_t resv_after_take(int64_t resv, int64_t add) { return std::max<int64_t>(0, resv - add); }
inline int64_t resv_after_trim(int64_t resv, int64_t given, int64_t allowance) { return std::min(allowance, resv + given); }

// The images queued for the encoder beside decode as one command (serve.cpp vit_beside): from `first`, the consecutive images of `n`
// whose pixels are here (here(k)), at most kBesideUnitMax. Two or more run two in flight (Model::vision_unit's overlap, inside the
// green context); one is the one-image command. A unit is the worker's to the end, and a request that ends meanwhile waits for it
// (img_free). One pair: vit::run_overlapped queues every launch of a unit at once, and the main thread's launches beside it must not
// wait behind thousands (with units of 8, a row piece of 520 ms takes 1,058 ms); two in flight is the overlap.
constexpr int kBesideUnitMax = 2;
template <class Here>
inline int beside_unit(int first, int n, Here here) {
  int c = 0;
  while (first + c < n && c < kBesideUnitMax && here(first + c)) ++c;
  return c;
}

// The image a read in pieces beside the encoder (serve.cpp vit_beside) waits for before its piece [pos, pos + rows): `enc` is each
// image's state (0 not queued, 1 written, 2 queued for the encoder beside decode), `start`/`len` its span; images before `first` are
// not the flight's. -1: every image the piece reaches is written. An image not queued (its pixels or its rows' room are not here) is
// waited for first; else the LAST queued one the piece reaches: the decoders' run lasts until the piece can be read, not one image
// (a run that ends at every image makes 40 run edges in a 10.5 s read and holds the decoders at 72 % of their rate). `queued`: the
// image is being encoded.
// `no_slot`: the image the queue stopped at because every output slot of the encoder holds a job not copied out yet (model/vit_slots.h;
// -1: none). It is not waited for itself while images of this read are queued before it: the LAST of those is, as above. When it is
// done the pass copies this read's jobs out, their slots are free and the next ones are queued: the decoders' run ends once for the
// slots' worth of jobs, not at every job. With none of its own queued (the slots hold other jobs) it is returned as not queued and the
// reader waits for a slot (slot_waits).
struct BesideWait {
  int image = -1;
  bool queued = false;
};
inline BesideWait beside_wait(const std::vector<char>& enc, const std::vector<int>& start, const std::vector<int>& len, int first, int pos,
                              int rows, int no_slot = -1) {
  BesideWait w;
  for (size_t i = 0; i < enc.size(); ++i) {
    if ((int)i < first || enc[i] == 1 || start[i] + len[i] <= pos || start[i] >= pos + rows) continue;
    if (enc[i] == 0) {
      if ((int)i == no_slot && w.queued) return w;  // no slot for it: this read's queued images end first (their copies free the slots)
      return {(int)i, false};                       // not queued: its pixels, room or slot first (the ones after it are not queued either)
    }
    w.image = (int)i, w.queued = true;  // queued: the last of these in the piece's reach
  }
  return w;
}

// Whether a reader that found no free output slot for its next job (serve.cpp vit_beside: slot_wait) still waits: until a slot is free,
// or a job in a slot is done (`copy_due`). A done job is copied out, and its slot freed, by the scheduler's next pass (beside_sweep),
// and that pass comes only when the decoders' run given to the waiting reader ends, which this answer decides (pause_wanted asks
// pixels_wait). Waiting for a free slot alone, the run would last as long as the decoders do and the copy that frees the slot would
// never be issued.
inline bool slot_waits(int free_slots, bool copy_due) { return free_slots == 0 && !copy_due; }

}  // namespace pull
