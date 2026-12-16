// server/memlimit_client.h Limiter against a stand-in helper on a unix socket: the side thread raises the worker's limit to its idle
// line and what tenant 2 lends, and dsfront's MemoryHigh to --front-mib and S; when the engine stops (the Limiter is destroyed) both go
// back to their idle lines, so a stopped engine leaves no raised limit behind. Host only.
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "server/memlimit_client.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
constexpr uint64_t MiB = 1ull << 20;

// The stand-in helper: "read" answers the worker's and the front's limits; "set worker N" / "set front N" set them
struct Helper {
  std::string path;
  int fd = -1;
  std::atomic<bool> stop{false};
  std::mutex mu;
  uint64_t worker = 128 * MiB, front = 840 * MiB;
  uint64_t front_anon = 0;
  uint64_t front_current = 0;
  uint64_t front_max = 0;
  int reads = 0;
  std::thread th;
  explicit Helper(std::string p) : path(std::move(p)) {
    unlink(path.c_str());
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
    listen(fd, 8);
    th = std::thread([this] { loop(); });
  }
  ~Helper() {
    stop = true;
    shutdown(fd, SHUT_RDWR);
    close(fd);
    th.join();
    unlink(path.c_str());
  }
  void loop() {
    while (!stop) {
      const int c = accept(fd, nullptr, nullptr);
      if (c < 0) return;
      char b[256];
      const ssize_t n = read(c, b, sizeof b - 1);
      std::string line = n > 0 ? std::string(b, (size_t)n) : "", out;
      {
        std::lock_guard<std::mutex> l(mu);
        unsigned long long v = 0;
        if (line.rfind("read", 0) == 0) {
          ++reads;
          out = "ok worker_id=w1 worker_limit=" + std::to_string(worker) + " worker_max=" + std::to_string(worker) +
                " worker_anon_shmem=0 front_high=" + std::to_string(front) +
                (front_current ? " front_current=" + std::to_string(front_current) : std::string()) +
                (front_anon ? " front_anon_shmem=" + std::to_string(front_anon) : std::string()) + "\n";
        } else if (std::sscanf(line.c_str(), "set worker %llu", &v) == 1) {
          worker = v, out = "ok worker " + std::to_string(v) + "\n";
        } else if (std::sscanf(line.c_str(), "set front %llu", &v) == 1) {
          if (front_max && v > front_max) out = "err out of range [134217728, " + std::to_string(front_max) + "]\n";
          else front = v, out = "ok front " + std::to_string(v) + "\n";
        } else {
          out = "err what\n";
        }
      }
      (void)!write(c, out.data(), out.size());
      close(c);
    }
  }
  uint64_t w() {
    std::lock_guard<std::mutex> l(mu);
    return worker;
  }
  uint64_t f() {
    std::lock_guard<std::mutex> l(mu);
    return front;
  }
  int r() {
    std::lock_guard<std::mutex> l(mu);
    return reads;
  }
};

bool wait_for(const std::function<bool()>& ok, double s) {
  const auto t0 = std::chrono::steady_clock::now();
  while (!ok()) {
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > s) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return true;
}
}  // namespace

int main() {
  char dir[] = "/tmp/limiter_test.XXXXXX";
  if (!mkdtemp(dir)) return 2;
  Helper h(std::string(dir) + "/helper.sock");
  const uint64_t idle = 128 * MiB, front_base = 840 * MiB;
  {
    memlimit::Limiter l(h.path, idle, true, front_base);
    // tenant 2 lends 512 MiB; one held lease of 100 MiB of F + E: rank 0's slice S is 100 MiB
    l.want(512 * MiB, memlimit::Fe{100 * MiB, 100 * MiB, 100 * MiB, 100 * MiB});
    const memlimit::Node1Split s = memlimit::node1_split(512 * MiB, 100 * MiB, 100 * MiB, 100 * MiB, 100 * MiB);
    check(wait_for([&] { return h.w() == memlimit::page_up(idle + s.worker); }, 6.0),
          "the side thread raises the worker's limit to its idle line and what tenant 2 lends it (" + std::to_string(h.w() >> 20) + " MiB)");
    check(wait_for([&] { return h.f() == memlimit::page_up(front_base + s.s); }, 6.0),
          "and dsfront's MemoryHigh to --front-mib and S (" + std::to_string(h.f() >> 20) + " MiB)");
    // a new target wakes the side thread: it reads the helper at once, not at the end of its second (a helper that recovered is seen
    // before an ask waits on a stale "down")
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    int prompt = 0;
    for (int i = 0; i < 5; ++i) {
      const int r0 = h.r();
      l.want((uint64_t)(256 + 64 * i) * MiB, memlimit::Fe{});
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      prompt += h.r() > r0;
    }
    check(prompt >= 4, "a new target is read at once: " + std::to_string(prompt) + " of 5 within 150 ms");
  }  // the engine stops
  check(h.w() == memlimit::page_up(idle), "a stopped engine leaves the worker at its idle line (" + std::to_string(h.w() >> 20) + " MiB)");
  check(h.f() == memlimit::page_up(front_base), "and dsfront at --front-mib (" + std::to_string(h.f() >> 20) + " MiB)");
  {
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 1200 * MiB + 123;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(1200 * MiB + 123),
          "a stop with dsfront holding 1,200 MiB: its MemoryHigh at what it holds, not under it (" + std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 300 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(front_base), "a stop with dsfront under --front-mib: back to --front-mib (" + std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front_anon = 1200 * MiB, h.front_current = 1300 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == memlimit::page_up(1300 * MiB), "red: a stop with dsfront's memory.current at 1,300 MiB: its MemoryHigh at that, the counter the kernel holds it to (" +
                                                       std::to_string(h.f() >> 20) + " MiB)");
    {
      std::lock_guard<std::mutex> lk(h.mu);
      h.front = 2000 * MiB, h.front_current = 3000 * MiB, h.front_max = 2048 * MiB;
    }
    { memlimit::Limiter l(h.path, idle, true, front_base); }
    check(h.f() == 2048 * MiB, "red: a floor past the helper's range (3,000 MiB, top 2,048): the line goes to the top, not left where it was (" +
                                   std::to_string(h.f() >> 20) + " MiB)");
  }
  rmdir(dir);
  std::printf("limiter_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
