// The media workers' and dsfront's kernel limits through the helper pico-memlimit: the lines it
// takes and answers, the limits each Spark's borrowers get from tenant 2's bytes, and the order of a change: a limit is raised only
// after the groups left the store, and lowered before they come back, never under what the worker's cgroup holds (anon + shmem, or the
// kernel kills inside it). Host only: the socket and the side thread are memlimit_client.h.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace memlimit {

constexpr uint64_t kPage = 4096;
constexpr double kTimeoutS = 2.0;  // every call: a hung dockerd fails it, never holds the engine

// The request lines (exactly these: the helper refuses anything else)
inline std::string set_line(const char* what, uint64_t bytes) { return std::string("set ") + what + " " + std::to_string(bytes) + "\n"; }
inline std::string read_line() { return "read\n"; }

// The answer to `read`: "ok worker_id=<id> worker_limit=<b> worker_max=<b|max> worker_anon_shmem=<b> [front_high=<b> front_cg_high=<b>]"
struct Read {
  bool ok = false;
  std::string worker_id;
  uint64_t worker_limit = 0, worker_anon_shmem = 0, front_high = 0;
  uint64_t front_anon_shmem = 0;
  uint64_t front_current = 0;
};
inline bool answer_ok(const std::string& line) { return line.rfind("ok", 0) == 0 && (line.size() == 2 || line[2] == ' ' || line[2] == '\n'); }
inline Read parse_read(const std::string& line) {
  Read r;
  if (!answer_ok(line)) return r;
  r.ok = true;
  size_t i = 2;
  while (i < line.size()) {
    while (i < line.size() && line[i] == ' ') ++i;
    const size_t e = line.find(' ', i), eq = line.find('=', i);
    const size_t end = e == std::string::npos ? line.size() : e;
    if (eq != std::string::npos && eq < end) {
      const std::string k = line.substr(i, eq - i), v = line.substr(eq + 1, end - eq - 1);
      const uint64_t n = std::strtoull(v.c_str(), nullptr, 10);
      if (k == "worker_id") r.worker_id = v;
      else if (k == "worker_limit") r.worker_limit = n;
      else if (k == "worker_anon_shmem") r.worker_anon_shmem = n;
      else if (k == "front_high") r.front_high = n;
      else if (k == "front_anon_shmem") r.front_anon_shmem = n;
      else if (k == "front_current") r.front_current = n;
    }
    i = end;
  }
  return r;
}

// Each Spark's worker limit: its idle line and tenant 2's bytes on that rank, less rank 0's front-and-engine slice S (rank 0 only),
// rounded up to the page
inline uint64_t page_up(uint64_t b) { return (b + kPage - 1) / kPage * kPage; }
inline uint64_t worker_limit(uint64_t idle, uint64_t tenant_bytes, uint64_t s_slice, bool node1) {
  const uint64_t t = node1 ? (tenant_bytes > s_slice ? tenant_bytes - s_slice : 0) : tenant_bytes;
  return page_up(idle + t);
}
// A lower goes to the target or to what the cgroup holds, whichever is larger (rounded up to the page): never under its anon + shmem
inline uint64_t lower_to(uint64_t target, uint64_t anon_shmem) { return page_up(target > anon_shmem ? target : anon_shmem); }
// The line dsfront's MemoryHigh goes to when the engine stops: --front-mib, never under what dsfront holds,
// taken from memory.current (front_current); an older helper gives anon + shmem.
inline uint64_t front_floor(uint64_t front_base, const Read& r) {
  if (!r.ok) return page_up(front_base);
  return lower_to(front_base, r.front_current ? r.front_current : r.front_anon_shmem);
}
// The top of the helper's range, from its refusal of a line past it; 0 for any other answer
inline uint64_t range_max(const std::string& answer) {
  const size_t a = answer.find("out of range ["), c = answer.find(',', a), e = answer.find(']', c);
  if (a == std::string::npos || c == std::string::npos || e == std::string::npos) return 0;
  return std::strtoull(answer.c_str() + c + 1, nullptr, 10);
}

// Rank 0's tenant-2 bytes T split between its front-and-engine slice S (the leases' F + E, dsfront and rank 0) and its worker (W), and
// what of T a grant may count on there (cover). fe_want: the open and waiting leases' F + E; fe_held: the granted ones'; held_all: every
// granted byte (F + E + W); fe_largest: one lease's largest F + E.
// S is the HELD F + E, and one largest F + E of headroom only while an ask waits for F + E and only out of what T holds beyond the held
// leases, so the worker part never falls under the held W (counting the waiting asks' F + E, which hold nothing, would leave rank 0's
// worker at its idle line under a granted W while T is short of its goal). The cover counts S only as far as it is held (a grant's F + E
// is counted against the worker part too: conservative), so a grant the cover allows fits both parts
struct Fe {
  uint64_t want = 0, held = 0, held_all = 0, largest = 0;  // node1_split's fe_want, fe_held, held_all, fe_largest (rank 0's book)
};
struct Node1Split {
  uint64_t s = 0, worker = 0, cover = 0;
};
inline Node1Split node1_split(uint64_t tenant, uint64_t fe_want, uint64_t fe_held, uint64_t held_all, uint64_t fe_largest) {
  Node1Split r;
  const uint64_t spare = tenant > held_all ? tenant - held_all : 0;
  r.s = fe_held + (fe_want > fe_held ? std::min(fe_largest, spare) : 0);
  r.worker = tenant > r.s ? tenant - r.s : 0;
  r.cover = r.worker + std::min(r.s, fe_held);
  return r;
}

// The bytes of tenant 2 a rank's worker limit covers: its limit over the idle line, and on rank 0 the slice S its front holds (0
// elsewhere), whatever the worker's limit (with T <= S rank 0's worker sits at its idle line and S is all the coverage)
inline uint64_t applied_tenant_of(uint64_t lim, uint64_t idle, uint64_t s) { return (lim > idle ? lim - idle : 0) + s; }
// whether rank 0's S counts as covered now without a front limit set: no front base (none to set), or the helper limits no front here
// (its config on rank 0's Spark has none); with a managed front only once its limit was set
inline bool s_counts(bool node1, uint64_t front_base, bool front_unmanaged) { return node1 && (front_base == 0 || front_unmanaged); }
// tenant 2's want: the leases' asks, and while the helper limits rank 0's Spark one largest F + E more, so its worker gets T - S >= its W
inline uint64_t tenant_want(uint64_t asks, uint64_t largest_fe, bool limited) { return asks + (limited ? largest_fe : 0); }
// Tenant 2's goal and the borrowers' limits' target, MiB, from what it holds
// (`have`), what it should hold (`want`) and, with a helper, the most any
// rank's limit still covers (`hold`). A shrink goes no lower than `hold`.
struct MediaSteer {
  int64_t goal_mib = 0, limit_mib = 0;
};
inline int64_t mib_up(uint64_t b) { return (int64_t)((b + (1u << 20) - 1) >> 20); }
inline MediaSteer media_steer(uint64_t have, uint64_t want, bool limited, uint64_t hold) {
  MediaSteer m;
  m.goal_mib = mib_up(want);
  if (limited && m.goal_mib < mib_up(have)) m.goal_mib = std::max<int64_t>(m.goal_mib, mib_up(std::min(have, hold)));
  m.limit_mib = std::min<int64_t>(mib_up(have), mib_up(want));
  return m;
}
// A helper that answered no read for kDownS, or refused a raise, is down: the server refuses what waits on it (the
// waiting asks; the groups go back), never lends groups no grant can use
constexpr double kDownS = 5.0;
// While a helper is reported down and asks wait, the limits are gathered again (kCmdLimits) at most this often, not on every pass
constexpr double kDownRereadS = 0.2;
inline bool down_reread_due(bool down, bool asks_wait, double now, double last) { return down && asks_wait && now - last >= kDownRereadS; }
// The next gather of the limits (kCmdLimits): an ask that waits only for the
// read-back of a raise is read again kCoverRereadS on, else once a second;
// each gather in a row that still lags doubles the wait, up to the second.
constexpr double kCoverRereadS = 0.05;
inline double limits_next_at(double now, bool cover_waits, int reads) {
  if (!cover_waits) return now + 1.0;
  double d = kCoverRereadS;
  for (int i = 0; i < reads && d < 1.0; ++i) d *= 2.0;
  return now + (d < 1.0 ? d : 1.0);
}
inline bool down(double since_read_s, double since_raise_refused_s, bool raise_refused) {
  (void)since_raise_refused_s;
  return since_read_s >= kDownS || raise_refused;
}
constexpr uint64_t kDown = ~0ull - 1;        // applied_tenant's answer while down after a refused raise (no rank answers more: ~0 is "no helper")
constexpr uint64_t kDownSilent = ~0ull - 2;  // ... while down because the helper answered no read for kDownS
inline bool is_down(uint64_t applied) { return applied == kDown || applied == kDownSilent; }
// A rank's answer to a gather of the limits, in bytes of tenant 2: what a grant may count on, and what the limit in force still holds (a
// shrink of tenant 2 waits for it). Both ~0 without a helper, both kDown or kDownSilent while it is down.
struct Applied {
  uint64_t cover = ~0ull, hold = ~0ull;
};
// The server's view of the helpers across its gathers of the limits: when they went down, and whether they are down now. A reading of
// kDownSilent says the helper went silent kDownS before it; one of kDown, at that reading.
constexpr int kUpSettle = 2;  // up readings in a row before a helper that went down counts as up again
struct DownClock {
  double since = 0;  // when the helpers went down (0: up)
  int ups = 0;
  void reading(bool down, bool silent, double now) {
    if (down) {
      const double at = silent ? now - kDownS : now;  // a silent helper's last answer was kDownS (or a read more) before this reading
      if (since == 0 || at < since) since = at;
      ups = 0;
      return;
    }
    if (since != 0 && ++ups >= kUpSettle) since = 0, ups = 0;  // a flapping helper keeps its down time until it stays up
  }
};
// The worker's idle line the engine assumes: the line pico-media.service starts the container at and the helper floors at
constexpr int kMediaIdleMibDefault = 128;

// A worker brought to its idle line (a start during a burst): its read-back limit at the idle line and what its
// cgroup holds under it
inline bool idle_settled(const Read& r, uint64_t idle) {
  return r.ok && r.worker_limit <= page_up(idle) && r.worker_anon_shmem <= page_up(idle);
}

}  // namespace memlimit
