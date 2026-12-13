// server/held.h and kHeld's place at the connect: the reader waits for the server's first list (a front-end that connects while the
// kept sessions load never gets a list that lacks them), sends nothing when the engine stops before that list (the connection closes:
// no front-end forgets its sessions for a start that stopped), and the server rebuilds its list only when its session set changed.
// CAPS on a protocol-9 connection says that HELD follows. Host only.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "server/frames.h"
#include "server/held.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
}  // namespace

int main() {
  using namespace std::chrono_literals;
  {  // the reader waits for the first list, then answers with it, sorted and without duplicates
    held::List h;
    std::atomic<bool> got{false};
    std::optional<std::vector<uint64_t>> seen;
    std::thread rd([&] {
      seen = h.wait([] { return false; }, 10ms);
      got = true;
    });
    std::this_thread::sleep_for(150ms);
    check(!got, "the reader waits while the kept sessions load (no list yet)");
    h.publish(1, [] { return std::vector<uint64_t>{42, 7, 42, 9}; });
    rd.join();
    check(got && seen && *seen == std::vector<uint64_t>{7, 9, 42}, "then it answers with the server's list, sorted, no duplicates");
  }
  {  // the engine stops before its kept sessions are loaded: no HELD (the connection closes), never an empty list by accident
    held::List h;
    std::atomic<bool> stop{false};
    std::optional<std::vector<uint64_t>> seen{std::vector<uint64_t>{1}};
    std::thread rd([&] { seen = h.wait([&] { return stop.load(); }, 10ms); });
    std::this_thread::sleep_for(50ms);
    stop = true;
    rd.join();
    check(!seen.has_value(), "a stop before the first list: no HELD at all");
  }
  {  // the server rebuilds its list only when its session set changed (a generation counter)
    held::List h;
    int built = 0;
    auto ids = [&] {
      ++built;
      return std::vector<uint64_t>{3, 1, 2};
    };
    h.publish(5, ids);
    h.publish(5, ids);
    h.publish(5, ids);
    check(built == 1, "the same generation three times: the list built once (" + std::to_string(built) + ")");
    h.publish(6, ids);
    check(built == 2, "a new generation: built again");
  }
  {  // CAPS on protocol 9 says HELD follows; the v8 head carries no such field
    frames::LeaseCaps lc;
    const std::vector<char> c9 = frames::caps_frame(fe::kVersionLease, 1000, lc);
    fe::Caps x{};
    const bool ok = c9.size() == sizeof(fe::FrameHeader) + sizeof x;
    if (ok) std::memcpy(&x, c9.data() + sizeof(fe::FrameHeader), sizeof x);
    check(ok && (x.flags & fe::kCapsHeldFollows) != 0, "CAPS on protocol 9: the HELD-follows flag");
    check(frames::caps_frame(fe::kVersionPull, 1000, lc).size() == sizeof(fe::FrameHeader) + offsetof(fe::Caps, lease_max_bytes),
          "CAPS on protocol 8: the head alone, no flags field");
  }
  std::printf("held_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
