// Image memory lent per request: rank 0's book of the leases. A lease is a request's F
// (dsfront's bytes on rank 0's Spark), E (rank 0's frame bytes) and W (its worker calls' bytes on each Spark), staged by the front-end with
// kStage before the request's SUBMIT, each kStage its whole size. The book answers each kStage, grants the waiting asks in the order
// they were staged as tenant 2 holds the bytes, says which request may be admitted (its final size held: the reader never waits for
// memory), and holds every part of a lease to its request's DONE (lease_table.h ends it there). The groups tenant 2 must hold are
// what the open leases ask or hold (want_bytes). Host only: no engine, no GPU.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace lease {

struct Size {
  uint64_t f = 0, e = 0, w = 0;
  uint64_t sum() const { return f + e + w; }
  // over `max` with no wrap: each part first, then their sum (each at most max <= 2^63, so the sum does not wrap)
  bool over(uint64_t max) const { return f > max || e > max || w > max || f + e > max || f + e + w > max; }
  bool zero() const { return f == 0 && e == 0 && w == 0; }
  bool covers(const Size& o) const { return f >= o.f && e >= o.e && w >= o.w; }
};

// What a kStage is answered with: kStaged granted (now), nothing yet (a kWait kWaitLease while it waits), kStaged refused (over the
// largest lease: nothing held), DONE kError (a charge bug: it grows after the SUBMIT, or a second final), kStaged closed (all 0)
enum class Answer { Granted, Waits, Refused, ChargeBug, Closed };

struct Lease {
  Size asked, granted;
  bool final_size = false;  // kStageFinal came: it never grows again
  bool submitted = false;   // its SUBMIT came
  bool charge_bug = false;  // a kStage after its SUBMIT grew it (or a second final): the request ends with an error
  uint64_t order = 0;       // 0: nothing waits; else the lease's age (born): a waiting ask is granted oldest lease first:
                            // a younger lease's growth never passes an older one's, so two growing leases cannot hold each other up)
  uint64_t born = 0;        // its first kStage's place among all leases
};

class Book {
 public:
  explicit Book(uint64_t max_bytes) : max_(max_bytes) {}
  Answer stage(uint64_t id, const Size& s, bool final_size) {
    if (s.zero()) {
      open_.erase(id);
      return Answer::Closed;
    }
    if (s.over(max_)) {  // over the largest lease: refused, and a lease it would grow is closed (what it held goes back);
      const auto it = open_.find(id);  // after the SUBMIT a growth is a charge bug: the request ends, and its end closes the lease
      if (it != open_.end() && it->second.submitted) {
        it->second.charge_bug = true;
        return Answer::ChargeBug;
      }
      if (it != open_.end()) open_.erase(it);
      return Answer::Refused;
    }
    Lease& l = open_[id];
    if (!l.born) l.born = ++seq_;
    const bool grows = !l.asked.covers(s);
    if ((l.submitted && (grows || final_size)) || (l.final_size && grows)) {
      l.charge_bug = true;  // the size stays: the request ends (now if it reads, else at its admission)
      return Answer::ChargeBug;
    }
    l.asked = s;
    l.final_size = l.final_size || final_size;
    if (!l.submitted)  // a smaller re-stage before the SUBMIT: the grant follows it down; after it, E is the reader's
      l.granted = Size{std::min(l.granted.f, s.f), std::min(l.granted.e, s.e), std::min(l.granted.w, s.w)};
    if (l.granted.covers(s)) {
      l.order = 0;
      return Answer::Granted;
    }
    if (l.order == 0) l.order = l.born;
    return Answer::Waits;
  }
  void submitted(uint64_t id) {
    const auto it = open_.find(id);
    if (it != open_.end()) it->second.submitted = true;
  }
  bool has(uint64_t id) const { return open_.count(id) > 0; }
  uint64_t max_bytes() const { return max_; }
  // a kStage after the SUBMIT grew the lease (Answer::ChargeBug), kept for the request's admission
  bool charge_bug(uint64_t id) const {
    const Lease* l = find(id);
    return l && l->charge_bug;
  }
  // the request may be admitted: its lease's final size is held
  bool holds(uint64_t id) const {
    const Lease* l = find(id);
    return l && l->final_size && l->granted.covers(l->asked);
  }
  const Lease* find(uint64_t id) const {
    const auto it = open_.find(id);
    return it == open_.end() ? nullptr : &it->second;
  }
  // The room kept for the oldest lease that may still grow: a lease with no SUBMIT whose
  // size is not final may grow to the largest lease, a final one not yet held to its final size. A younger ask is granted only beside that
  // room, so two leases that each hold part of their size never wait for each other when tenant 2 cannot grow (the grant stops at the
  // first ask that does not fit): the oldest always reaches its size, then the next one is the oldest. Not a pre-SUBMIT all-or-nothing:
  // the front-end waits for each growing ask's grant (dsfront engine.rs stage()), so a lease granted only whole would never be granted.
  // The room is kept inside what tenant 2 holds; tenant 2's goal adds it while a younger ask waits (reserve_want), so that ask waits for
  // a tenant change when the store has the room, and for the oldest's final size only when it has not.
  uint64_t kept_room(uint64_t* oldest) const {
    const Lease* o = nullptr;
    uint64_t oid = 0;
    for (const auto& [id, l] : open_) {
      if (l.submitted || (l.final_size && l.granted.covers(l.asked))) continue;
      if (!o || l.born < o->born) o = &l, oid = id;
    }
    if (oldest) *oldest = oid;
    if (!o) return 0;
    const uint64_t top = o->final_size ? std::max(o->granted.f, o->asked.f) + std::max(o->granted.e, o->asked.e) + std::max(o->granted.w, o->asked.w)
                                       : max_;
    const uint64_t g = o->granted.sum();
    return top > g ? top - g : 0;
  }
  // tenant 2 holds `lent` bytes: the waiting asks granted in the order they began to wait while they fit, a younger one beside the room
  // kept for the oldest (kept_room); the ids granted
  std::vector<uint64_t> grant(uint64_t lent) {
    std::vector<std::pair<uint64_t, uint64_t>> wait;  // (order, id)
    for (const auto& [id, l] : open_)
      if (l.order) wait.emplace_back(l.order, id);
    std::sort(wait.begin(), wait.end());
    std::vector<uint64_t> got;
    uint64_t held = held_bytes();
    for (const auto& [ord, id] : wait) {
      Lease& l = open_[id];
      const Size to{std::max(l.granted.f, l.asked.f), std::max(l.granted.e, l.asked.e), std::max(l.granted.w, l.asked.w)};
      const uint64_t more = to.sum() - l.granted.sum();
      uint64_t oldest = 0;
      const uint64_t room = kept_room(&oldest);
      if (held + more + (oldest == id ? 0 : room) > lent) break;  // in order: a later, smaller ask does not pass it
      held += more, l.granted = to, l.order = 0;
      got.push_back(id);
    }
    return got;
  }
  // whether grant(lent) would grant an ask now: the first waiting one (in the order asks began to wait) fits beside what is held and the
  // room kept for the oldest
  bool grantable(uint64_t lent) const {
    const Lease* first = nullptr;
    uint64_t first_id = 0;
    for (const auto& kv : open_)
      if (kv.second.order && (!first || kv.second.order < first->order)) first = &kv.second, first_id = kv.first;
    if (!first) return false;
    const Size to{std::max(first->granted.f, first->asked.f), std::max(first->granted.e, first->asked.e), std::max(first->granted.w, first->asked.w)};
    uint64_t oldest = 0;
    const uint64_t room = kept_room(&oldest);
    return held_bytes() + (to.sum() - first->granted.sum()) + (oldest == first_id ? 0 : room) <= lent;
  }
  void close(uint64_t id) { open_.erase(id); }
  uint64_t held_bytes() const {
    uint64_t b = 0;
    for (const auto& kv : open_) b += kv.second.granted.sum();
    return b;
  }
  // what tenant 2 must hold: each open lease's grant or its waiting ask, the larger part by part
  uint64_t want_bytes() const {
    uint64_t b = 0;
    for (const auto& kv : open_) {
      const Lease& l = kv.second;
      b += std::max(l.granted.f, l.asked.f) + std::max(l.granted.e, l.asked.e) + std::max(l.granted.w, l.asked.w);
    }
    return b;
  }
  // what tenant 2 must hold for the leases held and the FIRST waiting ask only (in grant order): its goal once the sum is refused for want
  // of room, so the asks are granted one at a time
  uint64_t want_first_bytes() const {
    uint64_t b = 0, first_order = 0;
    const Lease* first = nullptr;
    for (const auto& kv : open_) {
      const Lease& l = kv.second;
      if (!l.order) {
        b += std::max(l.granted.f, l.asked.f) + std::max(l.granted.e, l.asked.e) + std::max(l.granted.w, l.asked.w);
      } else if (!first || l.order < first_order) {
        first = &l, first_order = l.order;
      }
    }
    if (first) b += std::max(first->granted.f, first->asked.f) + std::max(first->granted.e, first->asked.e) + std::max(first->granted.w, first->asked.w);
    return b;
  }
  // What tenant 2 should hold beyond the asks (want_bytes) so that the room kept for the oldest lease (kept_room) does not hold a younger
  // lease's ask back: while an ask of another lease waits and the oldest is not final, what the oldest may still grow by past its own
  // ask (to the largest lease). 0 otherwise: a final oldest's room is its own ask, in the sum already. With the asks and this held, every
  // waiting ask fits beside the kept room (grant): a second image request then waits for one tenant change, not for the first one's
  // whole way to its SUBMIT (its parse, its URL fetches of up to 60 s each, its first looks: else a slow URL of one request holds the other up).
  // The store decides: when it has no room for it, tenant 2's goal falls back to the first ask (serve.cpp media_one_) and the younger
  // waits behind the kept room, which is what the room is for.
  uint64_t reserve_want() const {
    uint64_t oid = 0;
    if (kept_room(&oid) == 0) return 0;
    const auto it = open_.find(oid);
    if (it == open_.end() || it->second.final_size) return 0;
    bool younger_waits = false;
    for (const auto& [id, l] : open_) younger_waits = younger_waits || (l.order != 0 && id != oid);
    if (!younger_waits) return 0;
    const Lease& o = it->second;
    const uint64_t own = std::max(o.granted.f, o.asked.f) + std::max(o.granted.e, o.asked.e) + std::max(o.granted.w, o.asked.w);
    return max_ > own ? max_ - own : 0;
  }
  // rank 0's slice S's parts (memlimit::node1_split): the open and waiting leases' F + E, and the largest one's
  uint64_t fe_want() const {
    uint64_t b = 0;
    for (const auto& kv : open_) b += std::max(kv.second.granted.f, kv.second.asked.f) + std::max(kv.second.granted.e, kv.second.asked.e);
    return b;
  }
  uint64_t fe_held() const {  // the granted leases' F + E (rank 0's slice S holds these: memlimit::node1_split)
    uint64_t b = 0;
    for (const auto& kv : open_) b += kv.second.granted.f + kv.second.granted.e;
    return b;
  }
  uint64_t fe_largest() const {
    uint64_t b = 0;
    for (const auto& kv : open_)
      b = std::max(b, std::max(kv.second.granted.f, kv.second.asked.f) + std::max(kv.second.granted.e, kv.second.asked.e));
    return b;
  }
  size_t open() const { return open_.size(); }
  // the ids of the asks that wait, in the order they began to wait
  std::vector<uint64_t> waiting_ids() const {
    std::vector<std::pair<uint64_t, uint64_t>> w;
    for (const auto& kv : open_)
      if (kv.second.order) w.emplace_back(kv.second.order, kv.first);
    std::sort(w.begin(), w.end());
    std::vector<uint64_t> ids;
    for (const auto& p : w) ids.push_back(p.second);
    return ids;
  }
  size_t waiting() const {
    size_t n = 0;
    for (const auto& kv : open_) n += kv.second.order != 0;
    return n;
  }

 private:
  uint64_t max_;
  uint64_t seq_ = 0;
  std::map<uint64_t, Lease> open_;
};

// ---- the encoder's work areas, tenant 3, taken at first use ----

// Whether a request's images are refused at admission on a lease engine: pixels from a connection below protocol 9 (no lease runs them),
// and rows sent as rows from any connection (no lease accounts for them: a front-end of any version with its own encoder)
inline bool images_refused(bool leases, bool pixels, bool rows, bool conn_has_lease) { return leases && (rows || (pixels && !conn_has_lease)); }
// The settings images are served in: the leases, the helper that sets the media workers' limits (`helper`: --memlimit-socket) and the
// encoder beside decode (every other mode is untested and refused)
inline bool images_mode_ok(bool leases, int beside_sms, bool helper) { return leases && helper && beside_sms > 0; }
// The other settings images are not tested in: nullptr when the start's are the tested ones, else which is not (max_rows: the build's
// widest step, kMaxRows; wide_env: DSGB10_WIDE's value, 0 unset; kv_split_mode: 0 off, 1 tiered, 2 max). Tested on the Sparks: the
// 128-row build (CMake's default DSK_WIDE_ROWS, the one the encoder-freeze test runs), --kv-split tiered (served.h's default, which every
// GPU case starts with), not --exact (which reads every prompt whole, in place)
inline const char* images_untested(int max_rows, int wide_env, int kv_split_mode, bool exact) {
  if (max_rows != 128) return "a build of other than 128-row steps (DSK_WIDE_ROWS)";
  if (wide_env != 0 && wide_env != 128) return "DSGB10_WIDE other than 128";
  if (kv_split_mode != 1) return "--kv-split off or max";
  if (exact) return "--exact";
  return nullptr;
}


// What the server asks of the work areas: Take when a request that may encode is admitted or waits for them and they are not held;
// Keep while any may encode, or for `linger_s` after the last one stopped; GiveBack after that (or at once when idle and someone is
// short of room: the pool's give-way, not this). `low_since` is when the last request that may encode stopped (0: one may now).
enum class Areas { Keep, Take, GiveBack };
inline Areas areas_goal(bool any_may_encode, bool any_waits, bool held, double low_since, double now, double linger_s) {
  if (any_may_encode || any_waits) return held ? Areas::Keep : Areas::Take;
  if (held && low_since > 0 && now - low_since >= linger_s) return Areas::GiveBack;
  return Areas::Keep;
}

// ---- the request-frames line: the reader never waits, so what it reads for an image is lent first ----

// The most a SUBMIT with no lease may be: the text ids of the largest prompt (4 B a position of --max-ctx), the stop ids and the head. Two
// such frames (the payload and the request's copy) are what stays reserved; a larger frame with no lease is refused unread
inline uint64_t text_frame_max(uint64_t max_ctx) { return 4 * max_ctx + (64u << 10); }  // the ids, and 64 KiB for the head and the stop ids
// Whether the reader reads a SUBMIT of `frame_bytes` (its head read: its flags): a whole-frame pixel SUBMIT only within its lease's E (2 x
// its frame: the payload and the request's copy of its rows), anything else only within the text bound. false: refused with DONE,
// never read beyond its head, never waited for
inline bool frame_readable(uint64_t frame_bytes, bool pixels, bool pulling, uint64_t granted_e, uint64_t text_max) {
  if (pixels && !pulling) return 2 * frame_bytes <= granted_e;
  return frame_bytes <= text_max;
}
// A pulling request's E must hold its read's window (the pull slots it may fill: pull.h kWindowBytes); less is a charge bug
inline bool pull_covered(uint64_t granted_e, uint64_t window_bytes) { return granted_e >= window_bytes; }

// The whole groups of `group_bytes` that cover `bytes` (tenant 2 lends whole groups)
inline uint64_t groups_for(uint64_t bytes, uint64_t group_bytes) { return group_bytes ? (bytes + group_bytes - 1) / group_bytes : 0; }

}  // namespace lease
