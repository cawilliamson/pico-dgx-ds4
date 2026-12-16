// Two images in flight through RankRun (vit_overlap.h).
#include "vision/vit_overlap.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "common/check.h"
#include "vision/vit_chunk.h"

namespace vit {
namespace {

struct Slot {
  int image = -1;  // -1: empty
  std::vector<RankRun> runs;
  std::vector<std::pair<const char*, const char*>> areas;  // each run's work area [begin, end)
  int index = 0;          // the image's gathers issued so far
  bool pending = false;   // a gather of this image is queued and its compute must wait for it
  int held_on = -1;       // >= 0: this slot's image waits for that image (in the other slot) to issue `lead` gathers
  bool entered = false;   // on_image_enter has been called for the slot's image
  cudaEvent_t computed = nullptr, landed = nullptr;
  // An image with row chunks waits for the gathers its inputs come from, not for the one before: each
  // gather records the event ring[index % kRing], and a unit's wait names the index. The lookback is at
  // most 2 phases of chunks.
  std::vector<cudaEvent_t> ring;
  int chunks = 1;  // the image's row chunks
};
constexpr int kRing = kOverlapMaxChunks;

bool overlaps(const std::pair<const char*, const char*>& a, const std::pair<const char*, const char*>& b) {
  return a.first < b.second && b.first < a.second;
}

}  // namespace

void run_overlapped(const std::vector<OverlapImage>& images, const OverlapGather& gather, const OverlapSetup& s) {
  const int slots = s.in_flight;
  if (slots != 1 && slots != 2) die("run_overlapped: %d images in flight (1 or 2)", slots);
  if (!gather) die("run_overlapped: no gather");
  for (int k = 0; k < slots; k++)
    if (!s.compute[k] || s.compute[k] == s.comm) die("run_overlapped: slot %d's stream is null or the comm stream", k);
  if (!s.comm) die("run_overlapped: no comm stream");
  if (slots == 2 && s.compute[0] == s.compute[1]) die("run_overlapped: the two slots share one stream");
  if (s.slot_of) s.slot_of->assign(images.size(), -1);
  // A named work area (a range that continues an image) only for image 0: a later image could find it overwritten by an image
  // that ran in that area before it, or read it from another stream with no event between them. Image 0 starts after
  // everything queued on comm (the fork), in slot 0.
  for (size_t i = 1; i < images.size(); i++)
    for (size_t r = 0; r < images[i].runs.size(); r++)
      if (images[i].runs[r].work)
        die("run_overlapped: image %zu, run %zu names its work area: only image 0 may (a continuing range starts a sequence)", i, r);
  if (images.empty()) return;
  static const bool loaded = (load_kernels(), true);  // once a process
  (void)loaded;

  Slot sl[2];
  for (int k = 0; k < slots; k++) {
    CUDA_CHECK(cudaEventCreateWithFlags(&sl[k].computed, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&sl[k].landed, cudaEventDisableTiming));
  }
  auto ring_event = [](Slot& q, int index) {
    if (q.ring.empty()) {
      q.ring.resize(kRing);
      for (auto& e : q.ring) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    return q.ring[(size_t)(index % kRing)];
  };
  cudaEvent_t fork, join[2] = {};
  CUDA_CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  for (int k = 0; k < slots; k++) CUDA_CHECK(cudaEventCreateWithFlags(&join[k], cudaEventDisableTiming));
  // the slots begin after what the caller queued on comm
  CUDA_CHECK(cudaEventRecord(fork, s.comm));
  for (int k = 0; k < slots; k++) CUDA_CHECK(cudaStreamWaitEvent(s.compute[k], fork, 0));

  // the launch window (OverlapSetup::launch_window): a landing event for each of the last gathers, in a
  // ring of window + 1
  const int window = s.launch_window;
  if (window < 0) die("run_overlapped: launch_window %d", window);
  const int wring = window > 0 ? window + 1 : s.max_outstanding ? 64 : 0;
  std::vector<cudaEvent_t> wev((size_t)wring);
  for (auto& e : wev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  int gathers_queued = 0, outstanding_max = 0;
  int next = 0;
  const int total = (int)images.size();
  // Puts the next image of the sequence into slot k (or empties it).
  auto load = [&](int k) {
    Slot& q = sl[k];
    q.runs.clear(), q.areas.clear();
    q.index = 0, q.pending = false, q.held_on = -1, q.entered = false, q.chunks = 1;
    if (next >= total) {
      q.image = -1;
      return;
    }
    q.image = next++;
    if (s.slot_of) (*s.slot_of)[(size_t)q.image] = k;
    const OverlapImage& im = images[q.image];
    if (im.runs.empty()) die("run_overlapped: image %d has no runs", q.image);
    q.runs.reserve(im.runs.size());
    for (size_t r = 0; r < im.runs.size(); r++) {
      RankRunConfig c = im.runs[r];
      c.st = s.compute[k];
      if (!c.work) {
        if (r >= s.work[k].size() || !s.work[k][r]) die("run_overlapped: image %d, run %zu: no work area (none given, none in slot %d)", q.image, r, k);
        c.work = s.work[k][r];
      }
      const char* b = static_cast<const char*>(c.work);
      q.areas.push_back({b, b + rank_work_bytes(c.grid.patches(), c.grid.merged())});
      q.runs.emplace_back(c);
    }
    q.chunks = q.runs[0].chunks();
    if (q.chunks > kOverlapMaxChunks) die("run_overlapped: image %d has %d row chunks, the driver's event ring holds at most %d", q.image, q.chunks, kOverlapMaxChunks);
    for (const RankRun& r : q.runs)
      if (r.chunks() != q.chunks) die("run_overlapped: image %d's runs have different row chunks (%d and %d)", q.image, q.chunks, r.chunks());
    for (size_t i = 0; i < q.areas.size(); i++)
      for (size_t j = 0; j < i; j++)
        if (overlaps(q.areas[i], q.areas[j])) die("run_overlapped: image %d's runs %zu and %zu share a work area", q.image, j, i);
    const Slot& o = sl[1 - k];
    if (slots == 2 && s.lead > 0 && o.image >= 0) q.held_on = o.image;  // OverlapSetup::lead
    if (slots == 2 && o.image >= 0)
      for (const auto& a : q.areas)
        for (const auto& b : o.areas)
          if (overlaps(a, b)) die("run_overlapped: images %d and %d are in flight together on one work area", q.image, o.image);
  };
  // Slot k's turn: its image's compute up to the next gather, and that gather. An image that completes hands the slot to
  // the next image, which takes its first step in the same turn.
  std::vector<GatherPoint> gp;
  auto turn = [&](int k) {
    Slot& q = sl[k];
    while (q.image >= 0) {
      if (q.held_on >= 0) {
        const Slot& o = sl[1 - k];
        if (o.image == q.held_on && o.index < s.lead * o.chunks) return;
        q.held_on = -1;
      }
      if (!q.entered) {
        if (s.on_image_enter) s.on_image_enter(q.image, k, s.compute[k]);
        q.entered = true;
      }
      const bool chunked = q.chunks > 1;
      // the window: this step's units and gather are queued
      // only once the gather `window` before it has landed
      if (const int wq = window_wait_for(gathers_queued, window); wq >= 0) CUDA_CHECK(cudaEventSynchronize(wev[(size_t)(wq % wring)]));
      if (q.pending && !chunked) CUDA_CHECK(cudaStreamWaitEvent(s.compute[k], q.landed, 0));
      if (s.step_hook) s.step_hook(k, q.image, q.index, true, s.compute[k]);
      // chunks: each unit waits for the landing of the gathers it reads, queued in the step
      const WaitFn wf = chunked ? WaitFn([&, k](int j) { CUDA_CHECK(cudaStreamWaitEvent(s.compute[k], ring_event(q, j), 0)); }) : WaitFn();
      const int nr = (int)q.runs.size();
      gp.assign(nr, GatherPoint{});
      bool more0 = false;
      for (int r = 0; r < nr; r++) {
        const bool more = q.runs[r].step(&gp[r], wf);
        if (r == 0) more0 = more;
        else if (more != more0)
          die("run_overlapped: image %d, gather %d: run %d is %s, run 0 is not", q.image, q.index, r, more ? "gathering" : "done");
        else if (more && (gp[r].block_bytes != gp[0].block_bytes || std::strcmp(gp[r].what, gp[0].what) != 0))
          die("run_overlapped: image %d, gather %d: run %d stops at %s (%zu B), run 0 at %s (%zu B)", q.image, q.index, r,
              gp[r].what, gp[r].block_bytes, gp[0].what, gp[0].block_bytes);
      }
      if (s.step_hook) s.step_hook(k, q.image, q.index, false, s.compute[k]);
      if (more0) {
        CUDA_CHECK(cudaEventRecord(q.computed, s.compute[k]));
        CUDA_CHECK(cudaStreamWaitEvent(s.comm, q.computed, 0));  // the gather sends what the compute wrote
        gather(q.image, q.index, gp.data(), nr, s.comm);
        CUDA_CHECK(cudaEventRecord(chunked ? ring_event(q, q.index) : q.landed, s.comm));
        if (wring) {
          CUDA_CHECK(cudaEventRecord(wev[(size_t)(gathers_queued % wring)], s.comm));
          if (s.max_outstanding) {
            int out = 1;
            for (int k = gathers_queued - 1; k >= 0 && k > gathers_queued - wring; k--) out += cudaEventQuery(wev[(size_t)(k % wring)]) == cudaErrorNotReady;
            cudaGetLastError();
            outstanding_max = std::max(outstanding_max, out);
          }
        }
        gathers_queued++;
        if (s.order) s.order->push_back({q.image, q.index});
        q.index++, q.pending = true;
        return;
      }
      // the image's last work (its span) is queued on the slot's stream, after its last gather landed
      if (s.on_image_done) s.on_image_done(q.image, k, s.compute[k]);
      load(k);
    }
  };

  if (s.lead < 0) die("run_overlapped: lead %d", s.lead);
  if (!s.pattern.empty()) {
    if (slots != 2 || s.swap_turns || s.pattern.find_first_not_of("AB") != std::string::npos ||
        s.pattern.find('A') == std::string::npos || s.pattern.find('B') == std::string::npos)
      die("run_overlapped: turn pattern \"%s\" (A and B, both, with two in flight and no swap_turns)", s.pattern.c_str());
  }
  for (int k = 0; k < slots; k++) load(k);
  if (s.pattern.empty()) {
    for (;;) {
      bool any = false;
      for (int t = 0; t < slots; t++) {
        const int k = s.swap_turns && slots == 2 ? 1 - t : t;
        any |= sl[k].image >= 0;
        turn(k);
      }
      if (!any) break;
    }
  } else {
    for (size_t p = 0; sl[0].image >= 0 || sl[1].image >= 0; p = (p + 1) % s.pattern.size()) turn(s.pattern[p] == 'A' ? 0 : 1);
  }
  // the whole run joined into comm
  for (int k = 0; k < slots; k++) {
    CUDA_CHECK(cudaEventRecord(join[k], s.compute[k]));
    CUDA_CHECK(cudaStreamWaitEvent(s.comm, join[k], 0));
  }
  if (s.max_outstanding) *s.max_outstanding = outstanding_max;
  for (cudaEvent_t e : wev) CUDA_CHECK(cudaEventDestroy(e));
  // an event may be destroyed while recorded work is pending: its resources go once the device has completed it
  for (int k = 0; k < slots; k++) {
    CUDA_CHECK(cudaEventDestroy(sl[k].computed));
    CUDA_CHECK(cudaEventDestroy(sl[k].landed));
    for (cudaEvent_t e : sl[k].ring) CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaEventDestroy(join[k]));
  }
  CUDA_CHECK(cudaEventDestroy(fork));
}

}  // namespace vit
