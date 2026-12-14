// server/held.h and kHeld's place at the connect: the reader waits for the server's first list (a front-end that connects while the
// kept sessions load never gets a list that lacks them), sends nothing when the engine stops before that list (the connection closes:
// no front-end forgets its sessions for a start that stopped), and the server rebuilds its list only when its session set changed.
// CAPS on a protocol-9 connection says that HELD follows; a front-end that asked for kDropped is told, at
// each rebuilt list, the ids its last list held and this one does not, never before its kHeld. Host only.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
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
  using Ids = std::vector<uint64_t>;
  const auto told = [](held::List& h, const std::shared_ptr<void>& sub, Ids* got) {
    return h.answer([] { return false; }, sub, [&](const Ids& ids) { *got = ids; }, std::chrono::milliseconds(10));
  };
  {
    held::List h;
    h.publish(1, [] { return Ids{1, 2, 3}; });
    auto sub = std::make_shared<int>(1);
    Ids got;
    check(told(h, sub, &got) && got == Ids{1, 2, 3}, "the connect: kHeld with the list");
    held::Notice n1;
    h.publish(2, [] { return Ids{2, 3, 4}; }, &n1);
    check(n1.dropped == Ids{1} && n1.to.size() == 1 && n1.to[0] == sub, "a rebuilt list without 1: kDropped {1} to the front-end that asked");
    held::Notice n2;
    h.publish(3, [] { return Ids{2, 3, 4, 5}; }, &n2);
    check(n2.dropped.empty(), "a list that only grew: nothing to send");
    held::Notice n3;
    h.publish(4, [] { return Ids{3, 4, 5}; }, &n3);
    check(n3.dropped == Ids{2}, "the next drop: {2} only, never 1 again");
    held::Notice n4;
    h.publish(5, [] { return Ids{5}; }, &n4);
    check(n4.dropped == (Ids{3, 4}), "a session added after the connect (4) is told when it goes too");
  }
  {
    held::List h;
    h.publish(1, [] { return Ids{1, 2}; });
    auto sub = std::make_shared<int>(1);
    Ids got;
    told(h, sub, &got);
    held::Notice n;
    const Ids reported{7, 2};  // 7: made, reported in its DONE and evicted in the same pass; 2: reported and still held
    h.publish(2, [] { return Ids{1, 2}; }, &n, &reported);
    check(n.dropped == Ids{7} && n.to.size() == 1, "red: a session reported kept and gone before the rebuild is in kDropped (7), one still held is not (2)");
    held::Notice n2;
    h.publish(3, [] { return Ids{1}; }, &n2);
    check(n2.dropped == Ids{2}, "and the next drop is the list's own (2), 7 not again");
  }
  {
    held::List h;
    h.publish(1, [] { return Ids{1, 2}; });
    Ids got;
    check(told(h, nullptr, &got) && got == Ids{1, 2}, "a connect that did not ask: kHeld as before");
    held::Notice n;
    h.publish(2, [] { return Ids{2}; }, &n);
    check(n.dropped == Ids{1} && n.to.empty(), "a drop with no front-end that asked: nobody to tell");
  }
  {
    held::List h;
    h.publish(1, [] { return Ids{1, 2, 3}; });
    auto sub = std::make_shared<int>(1);
    Ids got;
    told(h, sub, &got);
    sub.reset();
    held::Notice n;
    h.publish(2, [] { return Ids{3}; }, &n);
    check(n.to.empty(), "a closed connection is not told");
  }
  {
    held::List h;
    h.publish(1, [] { return Ids{1, 2}; });
    auto sub = std::make_shared<int>(1);
    Ids got;
    told(h, sub, &got);
    told(h, sub, &got);
    held::Notice n;
    h.publish(2, [] { return Ids{2}; }, &n);
    check(n.to.size() == 1, "a connection that said HELLO twice is told once (" + std::to_string(n.to.size()) + ")");
  }
  {
    int bad = 0, told_n = 0, missed = 0;
    for (int round = 0; round < 300; ++round) {
      held::List h;
      h.publish(1, [] { return Ids{10, 20, 30}; });
      auto sub = std::make_shared<int>(round);
      Ids got;
      std::thread rd([&] { told(h, sub, &got); });
      if (round % 3) std::this_thread::sleep_for(std::chrono::microseconds((round * 37) % 400));  // either may come first
      held::Notice n;
      h.publish(2, [] { return Ids{20, 30}; }, &n);
      rd.join();
      const bool in = !n.to.empty();
      const bool had10 = std::find(got.begin(), got.end(), 10) != got.end();
      if (in && !had10) ++bad;   // told of a drop it never heard of
      if (!in && had10) ++missed;  // heard of 10 and never told it went
      told_n += in;
    }
    check(told_n > 0 && told_n < 300, "the race ran both ways: " + std::to_string(told_n) + " of 300 connects came before the rebuild");
    check(bad == 0 && missed == 0, "a connect racing a rebuild: told of 10's drop exactly when its kHeld had 10 (300 rounds; " +
                                       std::to_string(told_n) + " told, " + std::to_string(bad) + " told wrongly, " + std::to_string(missed) + " missed)");
  }
  {
    const Ids ids{5, 9};
    const std::vector<char> b = frames::dropped_frame(fe::kVersionLease, ids);
    fe::FrameHeader fh{};
    fe::ReconcileHead rh{};
    const bool sized = b.size() == sizeof fh + sizeof rh + 16;
    if (sized) std::memcpy(&fh, b.data(), sizeof fh), std::memcpy(&rh, b.data() + sizeof fh, sizeof rh);
    uint64_t w[2] = {};
    if (sized) std::memcpy(w, b.data() + sizeof fh + sizeof rh, 16);
    check(sized && fh.type == fe::kDropped && fh.size == sizeof rh + 16 && rh.n == 2 && rh.reserved == 0 && w[0] == 5 && w[1] == 9,
          "kDropped: header, n and 0, then the ids");
    check(frames::dropped_frame(fe::kVersionPull, ids).empty(), "kDropped: nothing on protocol 8");
    frames::LeaseCaps lc;
    fe::Caps x{}, y{};
    const std::vector<char> ca = frames::caps_frame(fe::kVersionLease, 1000, lc, true), cn = frames::caps_frame(fe::kVersionLease, 1000, lc, false);
    if (ca.size() == sizeof(fe::FrameHeader) + sizeof x) std::memcpy(&x, ca.data() + sizeof(fe::FrameHeader), sizeof x);
    if (cn.size() == sizeof(fe::FrameHeader) + sizeof y) std::memcpy(&y, cn.data() + sizeof(fe::FrameHeader), sizeof y);
    check((x.flags & fe::kCapsDroppedFollows) && (x.flags & fe::kCapsHeldFollows), "CAPS to a HELLO that asked: kDropped follows (and HELD)");
    check(!(y.flags & fe::kCapsDroppedFollows) && (y.flags & fe::kCapsHeldFollows), "CAPS to a HELLO that did not ask: HELD only");
    const fe::HelloFe ask{fe::kVersionLease, fe::kHelloDropped}, old{fe::kVersionLease, 0}, v8{fe::kVersionPull, fe::kHelloDropped};
    check(frames::wants_dropped(ask.version, ask) && !frames::wants_dropped(old.version, old) && !frames::wants_dropped(v8.version, v8),
          "the HELLO's kHelloDropped asks for it on protocol 9 only; an older front-end's 0 never does");
  }
  std::printf("held_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
