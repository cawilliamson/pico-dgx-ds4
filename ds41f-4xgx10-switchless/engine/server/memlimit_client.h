// The side thread of each rank that sets its Spark's borrowers' kernel limits through the helper pico-memlimit: once a second, or when
// the target changes, it reads the helper (the read-back limit, the cgroup's anon + shmem, the container's id) and raises or lowers the
// worker's limit to the target (a lower never under anon + shmem), and on rank 0's Spark dsfront's MemoryHigh to 840 MiB + S. Each call
// has a 2 s timeout; the thread never waits on the engine and the engine never waits on it: the server reads what it last read back
// (applied). A new container id has its limit applied again. No helper (an empty socket path):
// nothing is set and applied() says "no limit" (every grant passes), as on a deployment without the media workers' limits.
#pragma once
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#include "server/memlimit.h"

namespace memlimit {

// One line to the helper and its one-line answer ("err ..." when it cannot be reached or does not answer in kTimeoutS)
inline std::string call(const std::string& sock, const std::string& line) {
  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return "err socket";
  timeval tv{};
  tv.tv_sec = (time_t)kTimeoutS, tv.tv_usec = (suseconds_t)((kTimeoutS - (double)(time_t)kTimeoutS) * 1e6);
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  std::strncpy(a.sun_path, sock.c_str(), sizeof a.sun_path - 1);
  std::string out;
  if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && write(fd, line.data(), line.size()) == (ssize_t)line.size()) {
    char b[512];
    for (ssize_t n; out.find('\n') == std::string::npos && (n = read(fd, b, sizeof b)) > 0;) out.append(b, (size_t)n);
  }
  close(fd);
  return out.empty() ? "err no answer" : out.substr(0, out.find('\n'));
}

// A start (during a burst too): the worker's limit brought to its idle line and waited for (its cgroup's use under
// it), at most timeout_s, before the store is sized from what the system has. True when settled; false (the helper does not answer, or
// the worker holds more for that long): the start goes on, and the leases learn of it from the limiter
inline bool settle_idle(const std::string& sock, uint64_t idle, double timeout_s) {
  if (sock.empty()) return true;
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    const Read r = parse_read(call(sock, read_line()));
    if (idle_settled(r, idle)) return true;
    if (r.ok && r.worker_limit > page_up(idle)) (void)call(sock, set_line("worker", lower_to(idle, r.worker_anon_shmem)));
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
}

class Limiter {
 public:
  Limiter(std::string socket, uint64_t idle, bool node1, uint64_t front_base) : sock_(std::move(socket)), idle_(idle), node1_(node1), front_base_(front_base) {
    if (!sock_.empty()) th_ = std::thread([this] { loop(); });
  }
  // The engine stops: the worker's limit goes back to its idle line and, on rank
  // 0, dsfront's MemoryHigh to --front-mib, each never under what its cgroup
  // holds, so no limit stays raised for memory the engine no longer lends.
  ~Limiter() {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (sock_.empty()) return;
    const Read r = parse_read(call(read_line()));
    (void)call(set_line("worker", lower_to(idle_, r.ok ? r.worker_anon_shmem : 0)));
    if (node1_ && front_base_ && !front_unmanaged_) {
      const uint64_t to = front_floor(front_base_, r);
      // a floor past the helper's range: the top, never the lent line left in place
      if (const std::string a = call(set_line("front", to)); !answer_ok(a))
        if (const uint64_t top = range_max(a) / kPage * kPage; top > 0 && top < to) (void)call(set_line("front", top));
    }
  }
  bool on() const { return !sock_.empty(); }
  // the target: tenant 2's bytes on this rank (T) and, rank 0 only, the leases' F + E (rank 0's slice S: node1_split)
  void want(uint64_t tenant_bytes, const Fe& fe) {
    {
      std::lock_guard<std::mutex> l(mu_);
      t_ = tenant_bytes, fe_ = fe;
      poke_ = true;  // the side thread reads the helper at once
      s_ = node1_ ? node1_split(tenant_bytes, fe.want, fe.held, fe.held_all, fe.largest).s : 0;
      ++gen_;
      const uint64_t target = worker_limit(idle_, t_, s_, node1_);
      if (target < target_) lower_gen_ = gen_;
      target_ = target;
    }
    cv_.notify_all();
  }
  // The bytes of tenant 2 this rank's worker limit covers now (read back). The hold is the limit in force. The cover is what the server may
  // grant on: never more than the target, which the side thread lowers the limit to by itself as the worker lets its memory go, and nothing
  // while a lowering sent earlier has not yet been made, since a raise sent after it may still meet the lowered limit.
  Applied applied_tenant() const {
    if (!on()) return {};
    if (down_.load()) {
      const uint64_t d = raise_refused_now_.load() ? kDown : kDownSilent;
      return {d, d};
    }
    std::lock_guard<std::mutex> l(mu_);
    const uint64_t now = applied_.load(), target = worker_limit(idle_, t_, s_, node1_);
    return {lowering_ || lower_gen_ > made_gen_ ? 0 : covered(std::min(now, target)), covered(now)};
  }

 private:
  // the bytes of tenant 2 a worker limit of `lim` covers (under mu_). Rank 0: S counts only as far as it is held, and while the front's
  // limit does not yet cover the S asked (its headroom for a waiting ask's F + E), no new grant counts on it
  uint64_t covered(uint64_t lim) const {
    if (!node1_) return applied_tenant_of(lim, idle_, 0);
    const uint64_t s = s_counts(node1_, front_base_, front_unmanaged_.load()) ? s_ : s_applied_.load();
    const uint64_t c = applied_tenant_of(lim, idle_, std::min(s, fe_.held));
    return s < s_ ? std::min(c, fe_.held_all) : c;
  }
  std::string call(const std::string& line) { return memlimit::call(sock_, line); }
  void loop() {
    std::string id;
    uint64_t set_front = 0;
    for (;;) {
      uint64_t t, s, gen;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait_for(l, std::chrono::seconds(1), [&] { return stop_ || poke_; });
        if (stop_) return;
        poke_ = false;
        t = t_, s = s_, gen = gen_;
      }
      const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      if (last_ok_ == 0) last_ok_ = now;
      const Read r = parse_read(call(read_line()));
      if (!r.ok) {  // the helper or dockerd did not answer in time: tried again next second; down after kDownS of it
        raise_refused_now_ = raise_refused_;
        down_ = down(now - last_ok_, 0, raise_refused_);
        continue;
      }
      last_ok_ = now;
      uint64_t now_at = r.worker_limit;
      bool made = true;
      const uint64_t want = worker_limit(idle_, t, s, node1_);
      const bool new_id = r.worker_id != id;
      if (new_id || want != r.worker_limit) {
        const bool raise = want > r.worker_limit;
        const uint64_t to = raise ? want : lower_to(want, r.worker_anon_shmem);  // a lower never under what it holds
        if (!raise) {  // nothing is granted on the old limit while it goes down; a target that came meanwhile is read first
          std::lock_guard<std::mutex> l(mu_);
          if (gen_ != gen) continue;
          lowering_ = true;
        }
        const bool ok = answer_ok(call(set_line("worker", to)));
        if (ok) now_at = to, id = r.worker_id;
        made = ok || raise;  // a lower that failed is still to come
        if (!raise) lower_failed_since_ = ok ? 0 : (lower_failed_since_ ? lower_failed_since_ : now);  // lowers refused for kDownS mean the helper is down, as if it had gone silent
        if (raise) raise_refused_ = !ok;  // a refused raise: down (the grant that needs it can never come)
      } else {
        raise_refused_ = false;
      }
      {
        std::lock_guard<std::mutex> l(mu_);
        applied_ = now_at, lowering_ = false;
        if (made) made_gen_ = gen;
      }
      if (node1_ && front_base_ && !front_unmanaged_ && set_front != front_base_ + s) {
        const std::string a = call(set_line("front", page_up(front_base_ + s)));
        if (answer_ok(a)) set_front = front_base_ + s, s_applied_ = s;
        else if (a.find("no front") != std::string::npos) front_unmanaged_ = true;  // the helper limits no front on this Spark: S counts as is
      }
      raise_refused_now_ = raise_refused_;
      down_ = down(lower_failed_since_ ? now - lower_failed_since_ : 0, 0, raise_refused_);
    }
  }
  std::string sock_;
  uint64_t idle_;
  bool node1_;
  uint64_t front_base_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  bool poke_ = false;  // under mu_: a new target came (want): read the helper now, not at the end of the second
  uint64_t t_ = 0, s_ = 0;
  uint64_t gen_ = 0, lower_gen_ = 0, made_gen_ = 0;     // under mu_: the targets sent, the last of them that lowers, the last one made
  bool lowering_ = false;                               // under mu_: the side thread is setting a lower limit
  uint64_t target_ = 0;                                 // under mu_: the worker's limit the last target asks
  Fe fe_;
  std::atomic<uint64_t> applied_{0}, s_applied_{0};
  std::atomic<bool> down_{false}, front_unmanaged_{false};
  bool raise_refused_ = false;
  std::atomic<bool> raise_refused_now_{false};  // raise_refused_ as the server reads it (kDown, not kDownSilent)
  double last_ok_ = 0;
  double lower_failed_since_ = 0;  // the first of the lowers the helper refused in a row (0 means none)
  std::thread th_;
};

}  // namespace memlimit
