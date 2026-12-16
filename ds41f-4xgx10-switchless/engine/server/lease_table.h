// The leases of every front-end connection, as ONE state machine: the book (lease.h) and the
// tables around it (the ids by connection and request, the reader's E, the requests that may encode) change together, and a lease ends
// in exactly one place, lease_end(id, why): it leaves every table and its terminal frame is said once (kStagedClosed, or kStagedRefused
// with the reason the front-end maps to its HTTP status). Host only: no engine, no socket. The server applies the effects it returns
// (frames to send, the reader's E, a request's charge-bug error) and keeps its waiting requests; it asks admit() for each.
//
// A lease's states: Asked (staged, waiting) -> Granted -> FinalAsked -> FinalHeld -> Admitted (its SUBMIT admitted) -> Ended(why). A lease
// with no SUBMIT ends kNoRequestS after its first kStage or the last reconcile list that named it; a connection that dies ends its leases
// with no frame; a reconcile from the front-end ends the leases it no longer holds; a helper that is down ends the waiting asks with
// kStagedRefused (unavailable, 503).
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../common/frontend_protocol.h"
#include "lease.h"

namespace lease {

// Why a lease ended: its terminal frame, and for a refusal the front-end's HTTP status (413 over the largest lease, 503 unavailable)
// (NoMemory: the store has no memory for it and nothing in flight will free it: 503)
enum class Why { Closed, RequestEnded, OverMax, Unavailable, NoRequest, FrontGone, Dead, NoMemory };
inline bool refusal(Why w) { return w == Why::OverMax || w == Why::Unavailable || w == Why::NoMemory; }
// kStagedRefused's flags: unavailable (the memory cannot be lent now: 503) or not (over the largest lease: 413)
constexpr uint32_t kRefusedUnavailable = 2;
inline int http_of(const fe::Staged& s) {
  if (s.state != fe::kStagedRefused) return 0;
  return (s.flags & kRefusedUnavailable) ? 503 : 413;
}

constexpr double kNoRequestS = 120.0;  // a lease whose SUBMIT never comes ends after this
constexpr double kUnavailableAfterS = 5.0;  // an ask is refused for a down helper only after waiting this long (memlimit::kDownS)
constexpr size_t kEndedKept = 4096;    // the ended leases' ids kept for the checks (consistent(), the tests): the newest ones
constexpr double kOnItsWayMaxS = 900.0;

struct Effect {
  enum Kind { kFrame, kWaitNote, kSetE, kChargeBug, kReconciled } kind = kFrame;
  uint64_t id = 0, conn = 0, req = 0;
  fe::Staged st{};             // kFrame
  uint64_t e = 0;              // kSetE: the reader's E for (conn, req), 0: none
  bool terminal = false;       // kFrame: the lease's last frame
  Why why = Why::Closed;       // terminal: why it ended (Dead: no frame is sent)
  std::vector<uint64_t> reqs;  // kReconciled: the engine's open leases on the connection
};

enum class Admit { Go, Wait, NoLease, ChargeBug, SmallE };

class Table {
 public:
  explicit Table(uint64_t max_bytes, double no_request_s = kNoRequestS) : book_(max_bytes), no_request_s_(no_request_s) {}

  // ---- events ----
  // A kStage of request `req` on connection `conn`: its whole size (a zero size: closed)
  void stage(uint64_t conn, uint64_t req, const Size& s, bool final_size, double now) {
    const auto k = std::make_pair(conn, req);
    auto it = ids_.find(k);
    if (s.zero()) {
      if (it != ids_.end()) return lease_end(it->second, Why::Closed);
      fe::Staged x{};  // a close of no lease the engine holds (refused or ended before): answered closed, nothing else
      x.req_id = req, x.state = fe::kStagedClosed;
      push_frame(0, conn, req, x, true, Why::Closed);
      return;
    }
    uint64_t id;
    if (it == ids_.end()) {
      id = ++next_;
      ids_[k] = id, live_[id] = Entry{conn, req, now, now};
    } else {
      id = it->second;
    }
    live_[id].staged = now;
    switch (book_.stage(id, s, final_size)) {
      case Answer::Granted:
        say_granted(id);
        break;
      case Answer::Waits: {
        if (live_[id].wait_since == 0) live_[id].wait_since = now;
        Effect w;
        w.kind = Effect::kWaitNote, w.id = id, w.conn = conn, w.req = req;
        effects_.push_back(w);
        break;
      }
      case Answer::Refused:
        lease_end(id, Why::OverMax);
        break;
      case Answer::ChargeBug: {  // after its SUBMIT: the request ends with an error; its end ends the lease (request_end)
        Effect c;
        c.kind = Effect::kChargeBug, c.id = id, c.conn = conn, c.req = req;
        effects_.push_back(c);
        break;
      }
      case Answer::Closed:
        lease_end(id, Why::Closed);
        break;
    }
  }
  // A SUBMIT of a pixel request (and each look at one waiting): what becomes of it. `areas`: the encoder's work areas are held
  Admit admit(uint64_t conn, uint64_t req, bool pulling, uint64_t window_bytes, bool areas) {
    const auto it = ids_.find(std::make_pair(conn, req));
    if (it == ids_.end()) return Admit::NoLease;
    const uint64_t id = it->second;
    book_.submitted(id);
    live_[id].submitted = true;
    if (book_.charge_bug(id)) return Admit::ChargeBug;
    if (!book_.holds(id) || !areas) return Admit::Wait;
    if (pulling && !pull_covered(book_.find(id)->granted.e, window_bytes)) return Admit::SmallE;
    live_[id].may_encode = true;
    return Admit::Go;
  }
  // What admit() would answer now, changing nothing: a decoding run's look at the waiting requests (lend_pause_due)
  Admit peek(uint64_t conn, uint64_t req, bool pulling, uint64_t window_bytes, bool areas) const {
    const auto it = ids_.find(std::make_pair(conn, req));
    if (it == ids_.end()) return Admit::NoLease;
    const uint64_t id = it->second;
    if (book_.charge_bug(id)) return Admit::ChargeBug;
    if (!book_.holds(id) || !areas) return Admit::Wait;
    if (pulling && !pull_covered(book_.find(id)->granted.e, window_bytes)) return Admit::SmallE;
    return Admit::Go;
  }
  // No read's end: a lease's F, E and W, and the work areas through may_encode, are held to its request's DONE.
  // The request's DONE, whatever its end: its lease ends with it
  void request_end(uint64_t conn, uint64_t req) {
    const auto it = ids_.find(std::make_pair(conn, req));
    if (it != ids_.end()) lease_end(it->second, Why::RequestEnded);
  }
  // A connection that died: its leases end, no frame
  void conn_dead(uint64_t conn) {
    std::vector<uint64_t> ids;
    for (const auto& kv : live_)
      if (kv.second.conn == conn) ids.push_back(kv.first);
    for (const uint64_t id : ids) lease_end(id, Why::Dead);
  }
  // The engine stops: every lease still open ends with its terminal frame (closed), as a request's end would
  void stop() {
    std::vector<uint64_t> ids;
    for (const auto& kv : live_) ids.push_back(kv.first);
    for (const uint64_t id : ids) lease_end(id, Why::Closed);
  }
  // Tenant 2 lends `lent` bytes: the waiting asks granted in order (the oldest lease first) while they fit
  void grant(uint64_t lent) {
    for (const uint64_t id : book_.grant(lent)) say_granted(id);
  }
  // The borrowers' limits cannot be set (the helper is down): every waiting ask is refused, unavailable (503)
  // Only asks that waited kUnavailableAfterS: a helper reported down may have recovered since its last read, and the limits' side
  // thread reads it once a second and at once when given a new target, so an ask that came while the report was stale is granted
  // `down_since`: when the helper was first reported down. An ask is refused once both it and the helper's down report are that old:
  // an ask that waited long for tenant 2 is not refused on a single down reading (a raise refused once while pico-media restarted)
  void unavailable(double now, double down_since = 0) {
    for (const uint64_t id : book_.waiting_ids()) {
      const auto lv = live_.find(id);
      if (lv != live_.end() && now - std::max(lv->second.wait_since, down_since) >= kUnavailableAfterS) lease_end(id, Why::Unavailable);
    }
  }
  // The store has no memory for an image request: the oldest waiting ask is refused (503). False: none waits.
  bool refuse_oldest() {
    const std::vector<uint64_t> w = book_.waiting_ids();
    if (w.empty()) return false;
    lease_end(w.front(), Why::NoMemory);
    return true;
  }
  // The lease of (conn, req) is refused, 503. False: no such lease.
  bool refuse(uint64_t conn, uint64_t req) {
    const auto it = ids_.find(std::make_pair(conn, req));
    if (it == ids_.end()) return false;
    lease_end(it->second, Why::NoMemory);
    return true;
  }
  // The front-end's open leases on `conn` (kReconcile): an engine lease the list leaves out a second time in a row ends (once may be a
  // frame in flight: the grace agreed with the front-end); the answer lists what stays open (kReconciled)
  void reconcile(uint64_t conn, const std::vector<uint64_t>& reqs, double now) {
    const std::set<uint64_t> keep(reqs.begin(), reqs.end());
    std::vector<uint64_t> gone;
    for (auto& kv : live_) {
      if (kv.second.conn != conn) continue;
      if (keep.count(kv.second.req)) kv.second.missed = 0, kv.second.alive = now;  // named: the no-SUBMIT bound counts from here
      else if (++kv.second.missed >= 2) gone.push_back(kv.first);
    }
    for (const uint64_t id : gone) lease_end(id, Why::FrontGone);
    Effect r;
    r.kind = Effect::kReconciled, r.conn = conn;
    for (const auto& kv : live_)
      if (kv.second.conn == conn) r.reqs.push_back(kv.second.req);
    effects_.push_back(r);
  }
  // The clock: a lease whose SUBMIT has not come no_request_s after its first kStage or the last reconcile list that named it ends (the
  // front-end waits up to 900 s for a grant and lists its open leases every 5 s)
  void tick(double now) {
    for (auto& kv : live_) if (kv.second.wait_since > 0) kv.second.staged = now;
    std::vector<uint64_t> old;
    for (const auto& kv : live_)
      if (!kv.second.submitted && now - kv.second.alive >= no_request_s_) old.push_back(kv.first);
    for (const uint64_t id : old) lease_end(id, Why::NoRequest);
  }
  std::vector<Effect> take_effects() { return std::move(effects_); }

  // ---- what the server reads ----
  // The bytes granted to leases whose requests are coming: no SUBMIT yet, not waiting to grow, a recent ask.
  uint64_t granted_unsubmitted(double now) const {
    uint64_t b = 0;
    for (const auto& kv : live_) {
      const Lease* l = book_.find(kv.first);
      if (l && !l->submitted && l->order == 0 && now - kv.second.staged < no_request_s_ && now - kv.second.born < kOnItsWayMaxS)
        b += l->granted.sum();
    }
    return b;
  }
  // Whether a kStage not taken yet pauses a decoding run, as an arrival does: a growth ask a request waits on, whether tenant 2's bytes
  // cover it or tenant 2 must grow for it (the change an arrival needs too), with no other ask waiting ahead of it. A shrink, a close, an
  // ask the size already covers, one over the largest lease, or one queued behind a waiting ask waits for the run's end.
  bool stage_due(uint64_t conn, uint64_t req, const Size& s) const {
    if (s.zero() || s.over(book_.max_bytes()) || book_.waiting() > 0) return false;  // a close; a refusal; behind an ask that waits
    Size held{};
    const auto it = ids_.find(std::make_pair(conn, req));
    if (it != ids_.end())
      if (const Lease* l = book_.find(it->second)) held = l->granted;
    const Size to{std::max(held.f, s.f), std::max(held.e, s.e), std::max(held.w, s.w)};
    const uint64_t more = to.sum() - held.sum();
    return more > 0;  // no growth (a shrink, the same size): nothing to grant
  }
  bool has(uint64_t conn, uint64_t req) const { return ids_.count(std::make_pair(conn, req)) > 0; }
  bool any_may_encode() const {
    for (const auto& kv : live_)
      if (kv.second.may_encode) return true;
    return false;
  }
  const Book& book() const { return book_; }
  size_t open() const { return live_.size(); }
  uint64_t e_of(uint64_t conn, uint64_t req) const {
    const auto it = e_.find(std::make_pair(conn, req));
    return it == e_.end() ? 0 : it->second;
  }

  // ---- the invariants (the tables agree), for the tests ----
  bool consistent(std::string* why) const {
    auto bad = [&](const std::string& w) {
      if (why) *why = w;
      return false;
    };
    if (ids_.size() != live_.size()) return bad("ids and live differ in size");
    if (book_.open() != live_.size()) return bad("the book's open leases and the live ones differ in number");
    for (const auto& kv : live_) {
      const auto it = ids_.find(std::make_pair(kv.second.conn, kv.second.req));
      if (it == ids_.end() || it->second != kv.first) return bad("a live lease with no id entry");
      if (!book_.has(kv.first)) return bad("a live lease not in the book");
      if (ended_.count(kv.first)) return bad("an ended lease is live");
    }
    for (const auto& kv : e_) {
      const auto it = ids_.find(kv.first);
      if (it == ids_.end()) return bad("the reader's E for a lease that is not live");
      if (kv.second == 0) return bad("a zero E kept");
    }
    return true;
  }
  const std::set<uint64_t>& ended() const { return ended_; }

 private:
  struct Entry {
    uint64_t conn = 0, req = 0;
    double born = 0;
    double alive = 0;  // its first kStage, then the last reconcile list that named it (the no-SUBMIT bound counts from it)
    bool submitted = false, may_encode = false;
    int missed = 0;  // the front-end's reconcile lists that left it out, in a row
    double wait_since = 0;  // when its current ask began to wait (0: none waits)
    double staged = 0;
  };
  fe::Staged granted_of(uint64_t id) const {
    fe::Staged x{};
    const auto lv = live_.find(id);
    if (lv != live_.end()) x.req_id = lv->second.req;
    if (const Lease* l = book_.find(id)) x.f_bytes = l->granted.f, x.e_bytes = l->granted.e, x.w_bytes = l->granted.w;
    return x;
  }
  void say_granted(uint64_t id) {
    fe::Staged x = granted_of(id);
    x.state = fe::kStagedGranted;
    live_[id].wait_since = 0;
    set_e(id, x.e_bytes);  // first: the reader may read the request's frames before the front-end reads the grant
    push_frame(id, live_[id].conn, live_[id].req, x, false, Why::Closed);
  }
  void set_e(uint64_t id, uint64_t e) {
    const Entry& en = live_[id];
    const auto k = std::make_pair(en.conn, en.req);
    if (e) e_[k] = e;
    else e_.erase(k);
    Effect s;
    s.kind = Effect::kSetE, s.id = id, s.conn = en.conn, s.req = en.req, s.e = e;
    effects_.push_back(s);
  }
  void push_frame(uint64_t id, uint64_t conn, uint64_t req, const fe::Staged& x, bool terminal, Why why) {
    Effect f;
    f.kind = Effect::kFrame, f.id = id, f.conn = conn, f.req = req, f.st = x, f.terminal = terminal, f.why = why;
    effects_.push_back(f);
  }
  // The one end of a lease: out of every table, its terminal frame said once (none for a dead connection): kStagedRefused for a refusal
  // (flags: unavailable -> 503, else over the largest lease -> 413), kStagedClosed otherwise; the reader's E for it goes
  void lease_end(uint64_t id, Why why) {
    const auto lv = live_.find(id);
    if (lv == live_.end()) return;  // ended already: exactly once
    const Entry en = lv->second;
    if (why != Why::Dead) {
      fe::Staged x{};
      x.req_id = en.req;
      x.state = refusal(why) ? fe::kStagedRefused : fe::kStagedClosed;
      x.flags = why == Why::Unavailable || why == Why::NoMemory ? kRefusedUnavailable : 0;
      push_frame(id, en.conn, en.req, x, true, why);
    }
    const auto k = std::make_pair(en.conn, en.req);
    if (e_.erase(k)) {
      Effect s;
      s.kind = Effect::kSetE, s.id = id, s.conn = en.conn, s.req = en.req, s.e = 0;
      effects_.push_back(s);
    }
    book_.close(id);
    ids_.erase(k);
    live_.erase(lv);
    ended_.insert(id);
    ended_order_.push_back(id);
    if (ended_order_.size() > kEndedKept) {  // bounded: else the ids grow for the engine's life
      ended_.erase(ended_order_.front());
      ended_order_.pop_front();
    }
  }

  Book book_;
  double no_request_s_;
  uint64_t next_ = 0;
  std::map<std::pair<uint64_t, uint64_t>, uint64_t> ids_;  // (conn, req) -> id
  std::map<uint64_t, Entry> live_;                          // id -> its entry
  std::map<std::pair<uint64_t, uint64_t>, uint64_t> e_;    // the reader's E by (conn, req)
  std::set<uint64_t> ended_;
  std::deque<uint64_t> ended_order_;  // ended_'s ids in the order they ended
  std::vector<Effect> effects_;
};

}  // namespace lease
