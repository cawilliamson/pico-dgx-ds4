// A rank's own run of the split image encoder over the real fabric: vit::RankRun on every rank, each
// gather the in-place comm::allgather_multi. Every rank runs the same command (engine/comm/run4-vit.sh).
//
// usage: vit_ring_test [--fleet FILE] [--rank r] [--weights FMT] [--model DIR | --synthetic SEED [--layers N]]
//        [--blocks k] [--wrong swap-shard] [--raw FILE:HxW ...] [--repeats N] [--cap bytes] [--direct d] [tests...]
//        [--chunks N] [--chunk-split wave]   the row chunks of the images the driver tests run (vit_chunk.h)
//        [--ag-chunk BYTES]   the ring piece of the piece arms (default 1 MiB; comm/ag_chunk.h)
// [--skew-us D] [--skew-rank R]   probe's control: rank R spins D us before every gather (defaults 1, 100)
//        [--only control,time]   tests: correct control time pair pairtime quarter (default: these six) pairsweep probe; --only names a comma list
//   --weights FMT  this rank's vision weight file, "{rank}" replaced by the rank and a leading "~/" by $HOME
//                  (default ~/dsgb10/weights/vision.rank{rank}.dsw). The four files' set digest is compared.
//   --model DIR    the checkpoint's directory (rank 0 reads it for the unsplit reference; the others ignore it)
//   --synthetic S  no files: every rank cuts its quarter from make_synthetic(S); --layers N shortens the tower
//   --raw F:HxW    one more image: F holds the padded u8 pixels [H*14][W*14][3] (588 * H * W bytes), rank 0 reads it
//                  (the reference run's images are .png; convert them with the reference's image processor first)
//   --cap / --direct  the ring's per-rank collective size (default 4 MiB, the engine's) and its direct mode (default 2,
//                  as the engine runs the fleet)
// Run it with the engine stopped on all four Sparks (it takes the ring's port and the whole GPU; about 0.5 GiB of device
// memory a rank, 2 GiB more on rank 0 for the reference). Time (estimated, not measured): the load of the checkpoint's tower and
// the ring's start dominate; about 3 to 5 minutes. Exit status 0 only when every check passed on every rank.
#include <cuda_bf16.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "comm/collectives.h"
#include "comm/ring.h"
#include "common/check.h"
#include "vision/vit.h"
#include "vision/vit_device.h"
#include "comm/ag_chunk.h"
#include "vision/tests/probe_skew.h"
#include "vision/tests/ring_ref.h"
#include "vision/vit_overlap.h"
#include "vision/vit_rank.h"
#include "host_gather.h"

using namespace vit;

namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t fnv(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
  return h;
}

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

std::string expand(std::string s, int rank) {
  const std::string tag = "{rank}";
  for (size_t p; (p = s.find(tag)) != std::string::npos;) s.replace(p, tag.size(), std::to_string(rank));
  if (s.rfind("~/", 0) == 0) {
    const char* h = std::getenv("HOME");
    if (!h) die("--weights starts with ~/ and HOME is not set");
    s = std::string(h) + s.substr(1);
  }
  return s;
}

int g_fails = 0;
comm::Ring* g_ring = nullptr;
// A check every rank reaches the same verdict on (it is made from gathered data); rank 0 prints it.
void expect(bool ok, const std::string& what) {
  if (!ok) g_fails++;
  if (g_ring && g_ring->rank() != 0) return;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
}

struct Case {
  std::string name;
  int nh, nw;
  std::vector<uint8_t> px;  // rank 0 only: u8 [nh*14][nw*14][3]
  int patches() const { return nh * nw; }
};

// A deterministic image: noise whose amplitude varies along the rows of 29 pixels, so no two patches alike.
std::vector<uint8_t> gen_image(int nh, int nw, uint64_t seed) {
  std::vector<uint8_t> px((size_t)nh * 14 * nw * 14 * 3);
  uint64_t s = seed * 0x2545F4914F6CDD1Dull + 1;
  for (size_t i = 0; i < px.size(); i++) {
    const double u = (double)(int64_t)(splitmix(s) >> 11) / (double)(1ull << 52) - 1.0;  // [-1, 1)
    px[i] = (uint8_t)(128 + 127 * u * (0.4 + 0.6 * ((i / 3) % 29) / 29.0));
  }
  return px;
}

std::vector<uint8_t> read_raw(const std::string& path, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) die("--raw: cannot open %s", path.c_str());
  std::vector<uint8_t> v(bytes);
  const size_t got = std::fread(v.data(), 1, bytes, f);
  std::fseek(f, 0, SEEK_END);
  const long total = std::ftell(f);
  std::fclose(f);
  if (got != bytes || (size_t)total != bytes) die("--raw: %s holds %ld bytes, %zu expected (588 * H * W)", path.c_str(), total, bytes);
  return v;
}

template <class T>
T* to_dev(const std::vector<T>& h) {
  void* p;
  CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return (T*)p;
}

void sync_or_die(comm::Ring& ring, cudaStream_t st, double timeout_s, const char* what) {
  const double t0 = now_s();
  for (;;) {
    const cudaError_t e = cudaStreamQuery(st);
    if (e == cudaSuccess) return;
    if (e != cudaErrorNotReady) die("%s: %s", what, cudaGetErrorString(e));
    if (now_s() - t0 > timeout_s) {
      std::fprintf(stderr, "rank %d: %s timed out\n%s", ring.rank(), what, ring.describe().c_str());
      std::fflush(stderr);
      _exit(2);
    }
    usleep(50);
  }
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Run {
  comm::Ring& ring;
  const DevWeights& w;  // this rank's quarter
  cudaStream_t st;
  void* work;           // rank_work_bytes of the largest image
  bf16* span;           // rows of the largest image
  std::vector<cudaEvent_t> ev;  // two per gather and one at each end
};

int g_chunks = 1;
bool g_chunk_wave = false;
uint32_t g_ag_chunk = 1u << 20;
int g_skew_us = 100, g_skew_rank = 1;

struct Timing {
  double wall_ms = 0;   // host: begin to the stream's end
  double gpu_ms = 0;    // the stream: first to last event
  double gather_ms = 0; // the stream: inside the gathers, summed
  int gathers = 0;
};

// One range of blocks of one image: the RankRun, each gather the in-place all-gather. Returns when the stream is done.
void run_range(Run& R, const Case& c, const uint8_t* dpx, int b0, int b1, bool timed, Timing* t, bool quarter = false) {
  const int rank = R.ring.rank();
  RankRunConfig cfg;
  cfg.w = &R.w, cfg.rank = rank, cfg.grid = make_grid(c.nh, c.nw), cfg.work = R.work;
  cfg.pixels = rank == 0 ? dpx : nullptr;
  cfg.span = R.span, cfg.st = R.st, cfg.b0 = b0, cfg.b1 = b1, cfg.quarter_span = quarter;
  cfg.chunks = g_chunks, cfg.wave_split = g_chunk_wave;
  RankRun rr(cfg);
  GatherPoint g;
  size_t k = 0;
  const double t0 = now_s();
  if (timed) CUDA_CHECK(cudaEventRecord(R.ev[k++], R.st));
  int n = 0;
  while (rr.step(&g)) {
    const comm::AgSeg seg{(const char*)g.buf + (size_t)rank * g.block_bytes, g.buf, g.block_bytes};
    if (timed) {
      if (k + 2 >= R.ev.size()) die("vit_ring_test: out of timing events");
      CUDA_CHECK(cudaEventRecord(R.ev[k++], R.st));
    }
    comm::allgather_multi(R.ring.dev(), &seg, 1, R.st);
    if (timed) CUDA_CHECK(cudaEventRecord(R.ev[k++], R.st));
    n++;
  }
  if (timed) CUDA_CHECK(cudaEventRecord(R.ev[k++], R.st));
  sync_or_die(R.ring, R.st, 120, "an image's run");
  if (!timed) return;
  t->wall_ms = (now_s() - t0) * 1e3;
  t->gathers = n;
  t->gather_ms = 0;
  for (size_t j = 1; j + 1 < k; j += 2) {
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, R.ev[j], R.ev[j + 1]));
    t->gather_ms += ms;
  }
  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, R.ev[0], R.ev[k - 1]));
  t->gpu_ms = ms;
}

std::vector<uint8_t> span_to_host(Run& R, const Case& c) {
  const Grid gr = make_grid(c.nh, c.nw);
  std::vector<uint8_t> h((size_t)gr.rows() * kLm * 2);
  CUDA_CHECK(cudaMemcpy(h.data(), R.span, h.size(), cudaMemcpyDeviceToHost));
  return h;
}

struct Verdict {
  uint64_t mine, ref;  // this rank's span digest; rank 0's reference digest (the others' is not used)
};

// Every rank's span digest against rank 0's reference digest. All four ranks reach the same verdict.
// Returns {all equal, none equal}.
std::pair<bool, bool> compare(comm::Ring& ring, const std::vector<uint8_t>& span, const std::vector<uint8_t>* ref,
                              std::string* detail) {
  Verdict v{fnv(span.data(), span.size()), ref ? fnv(ref->data(), ref->size()) : 0}, all[4];
  ring.allgather_host(&v, all, sizeof v);
  int equal = 0;
  for (int r = 0; r < 4; r++) equal += all[r].mine == all[0].ref;
  if (detail) {
    *detail = "ranks equal to the reference:";
    for (int r = 0; r < 4; r++) *detail += all[r].mine == all[0].ref ? " " + std::to_string(r) : "";
    if (ref && span.size() == ref->size()) {  // rank 0 names the first differing byte
      size_t d = 0;
      while (d < span.size() && span[d] == (*ref)[d]) d++;
      if (d < span.size() && ring.rank() == 0) *detail += "; rank 0's first differing byte " + std::to_string(d) + " (row " + std::to_string(d / (kLm * 2)) + ")";
    }
  }
  return {equal == 4, equal == 0};
}

// Block 17's slices of ranks 1 and 2 exchanged over the ring's host sockets, in pieces under their size limit: the swap-shard control (vit_test's
// Wrong::SwapShard), made with the rank files alone. Done twice, it puts them back. Norms are whole on every rank
// and not exchanged.
void swap_shard(comm::Ring& ring, const DevWeights& w) {
  const DevBlock& b = w.blocks[17 % w.blocks.size()];
  struct T {
    bf16* p;
    size_t elems;
  } ts[] = {{b.wqkv, 768ull * kDim}, {b.bqkv, 768}, {b.wo, 256ull * kDim}, {b.bo, 256},
            {b.w1, 1408ull * kDim},  {b.w2, 256ull * kInter}};
  size_t total = 0;
  for (const T& t : ts) total += t.elems * 2;
  std::vector<uint8_t> mine(total), all(4 * total);
  size_t o = 0;
  for (const T& t : ts) {
    CUDA_CHECK(cudaMemcpy(mine.data() + o, t.p, t.elems * 2, cudaMemcpyDeviceToHost));
    o += t.elems * 2;
  }
  // the ring's host all-gather takes at most kHostGatherMax bytes a call: the slices go in pieces of that size
  chunked_host_allgather([&](const void* m, void* a, size_t c) { ring.allgather_host(m, a, c); }, mine.data(), all.data(), total);
  const int r = ring.rank();
  if (r != 1 && r != 2) return;
  o = 0;
  for (const T& t : ts) {
    CUDA_CHECK(cudaMemcpy(t.p, all.data() + (size_t)(3 - r) * total + o, t.elems * 2, cudaMemcpyHostToDevice));
    o += t.elems * 2;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// ---- two images in flight (vit::run_overlapped): each image's compute on a slot stream, every gather on one comm stream

struct PairRig {
  comm::Ring& ring;
  const DevWeights& w;
  cudaStream_t cs[2];
  cudaStream_t comm_hi, comm_lo;  // the comm stream at the greatest priority (the default) and at the normal one
  void* work[3];                  // the two slots' work areas, and one for a range carried into a pair
  std::vector<cudaEvent_t> ev;    // two per gather, two at the ends
  std::vector<cudaEvent_t> sev;   // two per compute step (the detail of pairsweep)
};

struct PairItem {
  const Case* c;
  const uint8_t* dpx;  // rank 0: the image's pixels on the device
  bf16* span;          // [rows][5120]: written when the range ends at the last block
  int b0 = 0, b1 = -1;
  void* work = nullptr;  // null: the slot's
};

// Per phase of a run (pairsweep): a phase is named by the gather a compute step ends in ("pixels", "o", "x1", "h", "x2",
// "g", "aligner"), or "span" for an image's last step. Sums over the runs added in.
struct PhaseAgg {
  int gathers = 0, steps = 0;
  double gather_ms = 0;   // the comm stream inside this phase's gathers (from the launch point, after its compute, to the end)
  double idle_ms = 0;     // the comm stream idle before this phase's gathers: from the previous gather's end (or the run's
                          // start) to this gather's launch point = waiting for the compute it sends
  double compute_ms = 0;  // the slot streams inside this phase's compute steps (from the step's start, after its own
                          // previous gather landed, to its last kernel's end)
};
using PhaseMap = std::vector<std::pair<std::string, PhaseAgg>>;  // in first-seen order
PhaseAgg& phase(PhaseMap& m, const std::string& what) {
  for (auto& e : m)
    if (e.first == what) return e.second;
  m.push_back({what, {}});
  return m.back().second;
}

__global__ void k_spin_ns(unsigned long long ns) {
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 >= ns) break;
  }
}

struct PairTiming {
  double wall_ms = 0, gpu_ms = 0;  // host begin to the comm stream's end; the comm stream's first to last event
  double gather_ms = 0;            // the comm stream inside the gathers, summed (it waits for each one's compute before)
  int gathers = 0;
  PhaseMap phases;                 // with PairOpts::detail
};

struct PairOpts {
  Wrong wrong = Wrong::None;  // a control build of RankRun
  int chunks = g_chunks;
  bool wave_split = g_chunk_wave;
  int in_flight = 2;
  bool swap_turns = false, low_prio = false, timed = false, quarter = false;
  int lead = kOverlapLead;               // OverlapSetup::lead
  int ag_blocks = kOverlapGatherBlocks;   // the all-gather's blocks (comm::allgather_multi)
  std::string pattern;                    // OverlapSetup::pattern ("": alternating)
  int quiet = -1;                         // >= 0: comm::allgather_multi_quiet with this sleep (ns); -1: allgather_multi
  uint32_t ag_chunk = 0;
  comm::AgShape shape = comm::AgShape::Wide;
  int skew_us = 0, skew_rank = 1;
  bool detail = false;    // timed: events around every compute step as well, the per-phase sums in PairTiming::phases
  std::vector<std::pair<int, int>>* order = nullptr;
  // a comm test-hooks build only: every gather's own split (comm::test_probe), one entry a gather in issue order
  struct Probe {
    const char* what;
    double start_ms, post_ms, wait_ms, rest_ms;  // stamp to block 0's start; start to its first post; post to all arrived; to its end
    size_t bytes;
    unsigned long long post_ns, arrive_ns, end_ns;
  };
  std::vector<Probe>* probe = nullptr;
};

#ifdef DSGB10_COMM_TEST_HOOKS
// The comm test-hooks probe's device buffers (vit_ring_test_probe only).
struct ProbeBufs {
  unsigned long long *rec = nullptr, *stamps = nullptr;
  unsigned int* count = nullptr;
  static constexpr unsigned kCap = 600;
};
ProbeBufs g_probe;
#endif

// Queues the items through run_overlapped and waits for the comm stream. Timed: events around the run and every gather.
void pair_run(PairRig& P, const std::vector<PairItem>& items, const PairOpts& o, PairTiming* t) {
  const int rank = P.ring.rank();
  cudaStream_t comm = o.low_prio ? P.comm_lo : P.comm_hi;
  std::vector<OverlapImage> images(items.size());
  for (size_t i = 0; i < items.size(); i++) {
    RankRunConfig c;
    c.w = &P.w, c.rank = rank, c.grid = make_grid(items[i].c->nh, items[i].c->nw), c.work = items[i].work;
    c.pixels = rank == 0 ? items[i].dpx : nullptr;
    c.span = items[i].span, c.b0 = items[i].b0, c.b1 = items[i].b1, c.quarter_span = o.quarter;
    c.chunks = o.chunks, c.wave_split = o.wave_split, c.wrong = o.wrong;
    images[i].runs.push_back(c);
  }
  OverlapSetup su;
  su.compute[0] = P.cs[0], su.compute[1] = P.cs[1], su.comm = comm, su.in_flight = o.in_flight, su.swap_turns = o.swap_turns;
  su.work[0] = {P.work[0]}, su.work[1] = {P.work[1]};
  su.order = o.order, su.lead = o.lead, su.pattern = o.pattern;
  std::vector<const char*> whats;  // every gather's kind, issue order
  std::vector<size_t> bytes_of;
#ifdef DSGB10_COMM_TEST_HOOKS
  if (o.probe) {
    CUDA_CHECK(cudaMemset(g_probe.count, 0, 8));
    comm::test_probe(g_probe.rec, g_probe.stamps, g_probe.count, ProbeBufs::kCap, comm);
  }
#else
  if (o.probe) die("vit_ring_test: the probe needs the comm test-hooks build (vit_ring_test_probe)");
#endif
  struct GRec {
    int image, index;
    const char* what;
    size_t e0;
  };
  struct SRec {
    int image, index;
    size_t e0;
  };
  std::vector<GRec> gr;
  std::vector<SRec> sr;
  const bool detail = o.timed && o.detail;
  size_t k = 0, j = 0;
  if (detail)
    su.step_hook = [&](int, int image, int index, bool begin, cudaStream_t st) {
      if (j + 2 >= P.sev.size()) die("vit_ring_test: out of step events");
      if (begin) sr.push_back({image, index, j});
      CUDA_CHECK(cudaEventRecord(P.sev[j++], st));
    };
  const double t0 = now_s();
  if (o.timed) CUDA_CHECK(cudaEventRecord(P.ev[k++], comm));
  int n = 0;
  run_overlapped(
      images,
      [&](int image, int index, const GatherPoint* gp, int, cudaStream_t cst) {
        const comm::AgSeg seg{(const char*)gp[0].buf + (size_t)rank * gp[0].block_bytes, gp[0].buf, gp[0].block_bytes};
        if (o.timed) {
          if (k + 3 >= P.ev.size()) die("vit_ring_test: out of timing events");
          gr.push_back({image, index, gp[0].what, k});
          CUDA_CHECK(cudaEventRecord(P.ev[k++], cst));
        }
#ifdef DSGB10_COMM_TEST_HOOKS
        if (o.probe) comm::test_stamp(cst);
#endif
        whats.push_back(gp[0].what);
        bytes_of.push_back(gp[0].block_bytes);
        if (o.skew_us > 0 && rank == o.skew_rank) k_spin_ns<<<1, 1, 0, cst>>>((unsigned long long)o.skew_us * 1000ull);
        if (o.quiet >= 0) comm::allgather_multi_quiet(P.ring.dev(), &seg, 1, cst, o.ag_blocks, (uint32_t)o.quiet);
        else comm::allgather_multi(P.ring.dev(), &seg, 1, cst, o.ag_blocks, o.ag_chunk, o.shape);
        if (o.timed) CUDA_CHECK(cudaEventRecord(P.ev[k++], cst));
        n++;
      },
      su);
  if (o.timed) CUDA_CHECK(cudaEventRecord(P.ev[k++], comm));
  sync_or_die(P.ring, comm, 240, "a pair's run");
#ifdef DSGB10_COMM_TEST_HOOKS
  if (o.probe) {
    comm::test_probe(nullptr, nullptr, nullptr, 0, comm);
    unsigned cnt[2];
    CUDA_CHECK(cudaMemcpy(cnt, g_probe.count, 8, cudaMemcpyDeviceToHost));
    if (cnt[0] != whats.size() || cnt[1] != whats.size() || cnt[0] > ProbeBufs::kCap)
      die("vit_ring_test: the probe recorded %u gathers and %u stamps for %zu gathers", cnt[0], cnt[1], whats.size());
    std::vector<unsigned long long> rec((size_t)cnt[0] * 6), stamps(cnt[1]);
    CUDA_CHECK(cudaMemcpy(rec.data(), g_probe.rec, rec.size() * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(stamps.data(), g_probe.stamps, stamps.size() * 8, cudaMemcpyDeviceToHost));
    o.probe->clear();
    for (size_t i = 0; i < whats.size(); i++) {
      const unsigned long long* r = &rec[i * 6];
      auto d = [](unsigned long long a, unsigned long long b) { return b >= a ? (double)(b - a) * 1e-6 : -(double)(a - b) * 1e-6; };
      o.probe->push_back({whats[i], d(stamps[i], r[0]), d(r[0], r[1]), d(r[1], r[2]), d(r[2], r[3]), bytes_of[i], r[1], r[2], r[3]});
    }
  }
#endif
  if (!o.timed) return;
  auto ms = [](cudaEvent_t a, cudaEvent_t b) {
    float x;
    CUDA_CHECK(cudaEventElapsedTime(&x, a, b));
    return (double)x;
  };
  t->wall_ms = (now_s() - t0) * 1e3;
  t->gathers = n;
  t->gather_ms = 0;
  for (size_t i = 1; i + 1 < k; i += 2) t->gather_ms += ms(P.ev[i], P.ev[i + 1]);
  t->gpu_ms = ms(P.ev[0], P.ev[k - 1]);
  t->phases.clear();
  if (!detail) return;
  for (size_t i = 0; i < gr.size(); i++) {
    PhaseAgg& a = phase(t->phases, gr[i].what);
    a.gathers++;
    a.gather_ms += ms(P.ev[gr[i].e0], P.ev[gr[i].e0 + 1]);
    a.idle_ms += ms(P.ev[i == 0 ? 0 : gr[i - 1].e0 + 1], P.ev[gr[i].e0]);
  }
  for (const SRec& x : sr) {
    const char* what = "span";
    for (const GRec& g : gr)
      if (g.image == x.image && g.index == x.index) what = g.what;
    PhaseAgg& a = phase(t->phases, what);
    a.steps++;
    a.compute_ms += ms(P.sev[x.e0], P.sev[x.e0 + 1]);
  }
}

// The overlap's defaults (kOverlapLead, kOverlapGatherBlocks) unless named.
void pair_run(PairRig& P, const std::vector<PairItem>& items, int in_flight, bool swap_turns, bool low_prio, bool timed,
              PairTiming* t, std::vector<std::pair<int, int>>* order = nullptr, bool quarter = false, int lead = kOverlapLead) {
  PairOpts o;
  o.in_flight = in_flight, o.swap_turns = swap_turns, o.low_prio = low_prio, o.timed = timed, o.order = order, o.quarter = quarter;
  o.lead = lead;
  pair_run(P, items, o, t);
}

// Which ranks' span digests equal rank 0's reference digest: bit r set for rank r. Every rank gets the same mask.
unsigned equal_ranks(comm::Ring& ring, const std::vector<uint8_t>& span, const std::vector<uint8_t>* ref) {
  if (ref && ref->empty()) die("vit_ring_test: a span is compared with an EMPTY reference: the test's unsplit reference was never computed (vision/tests/ring_ref.h lists the tests that need it)");
  Verdict v{fnv(span.data(), span.size()), ref ? fnv(ref->data(), ref->size()) : 0}, all[4];
  ring.allgather_host(&v, all, sizeof v);
  unsigned m = 0;
  for (int r = 0; r < 4; r++) m |= (all[r].mine == all[0].ref ? 1u : 0u) << r;
  return m;
}

std::string ranks_of(unsigned m) {
  std::string s;
  for (int r = 0; r < 4; r++)
    if (m >> r & 1) s += (s.empty() ? "" : " ") + std::to_string(r);
  return s.empty() ? "none" : s;
}

std::vector<uint8_t> dev_to_host(const bf16* p, const Case& c) {
  std::vector<uint8_t> h((size_t)make_grid(c.nh, c.nw).rows() * kLm * 2);
  CUDA_CHECK(cudaMemcpy(h.data(), p, h.size(), cudaMemcpyDeviceToHost));
  return h;
}

// Every rank's quarter span ([rows][1280] on the device) gathered over the ring's host sockets and set side by side:
// [rows][5120] bytes, the quarters in rank order (swap12: ranks 1 and 2's quarters exchanged, the control). Every rank
// gets the same bytes.
std::vector<uint8_t> joined_quarters(comm::Ring& ring, const bf16* qspan, const Case& c, bool swap12) {
  const size_t rows = (size_t)make_grid(c.nh, c.nw).rows(), qb = (size_t)kSpanQuarter * 2, bytes = rows * qb;
  std::vector<uint8_t> mine(bytes), all(4 * bytes), joined(rows * kLm * 2);
  CUDA_CHECK(cudaMemcpy(mine.data(), qspan, bytes, cudaMemcpyDeviceToHost));
  chunked_host_allgather([&](const void* m, void* a, size_t n) { ring.allgather_host(m, a, n); }, mine.data(), all.data(), bytes);
  const int order[4] = {0, swap12 ? 2 : 1, swap12 ? 1 : 2, 3};
  for (size_t r = 0; r < rows; r++)
    for (int k = 0; k < 4; k++) std::memcpy(joined.data() + r * kLm * 2 + k * qb, all.data() + order[k] * bytes + r * qb, qb);
  return joined;
}

// The engine's way through run_overlapped over the ring (the driver's hooks): quarter output and no span in the configs; rank 0's
// pixels written by on_image_enter into the slot's pixel slot (pixels_staged); each rank's quarter rows written by
// on_image_done out of the slot's work area into spans[i] ([rows][1280]); every image's g1_sum into g1_dev[i]. g1_fault: at that
// image's "g" gather, rank 2 overwrites 16 bytes of rank 0's block after the gather (the vote's control).
void hooks_run(PairRig& P, const std::vector<const Case*>& cs, const std::vector<const uint8_t*>& dpx, bf16* const* spans,
               uint64_t* g1_dev, int in_flight, int g1_fault, std::vector<int>* slots) {
  const int rank = P.ring.rank();
  std::vector<OverlapImage> images(cs.size());
  for (size_t i = 0; i < cs.size(); i++) {
    RankRunConfig c;
    c.w = &P.w, c.rank = rank, c.grid = make_grid(cs[i]->nh, cs[i]->nw), c.quarter_span = true, c.g1_sum = g1_dev + i;
    c.pixels_staged = rank == 0;
    images[i].runs.push_back(c);
  }
  OverlapSetup su;
  su.compute[0] = P.cs[0], su.compute[1] = P.cs[1], su.comm = P.comm_hi, su.in_flight = in_flight;
  su.work[0] = {P.work[0]}, su.work[1] = {P.work[1]};
  su.slot_of = slots;
  su.on_image_enter = [&](int i, int slot, cudaStream_t s) {
    if (rank != 0) return;
    const Grid g = make_grid(cs[(size_t)i]->nh, cs[(size_t)i]->nw);
    uint8_t* pix = pixel_slot(P.work[slot], g.patches(), g.merged());
    CUDA_CHECK(cudaMemsetAsync(pix, 0, pixel_block_bytes(g.patches()), s));
    CUDA_CHECK(cudaMemcpyAsync(pix, dpx[(size_t)i], (size_t)g.patches() * kPatchK, cudaMemcpyDeviceToDevice, s));
  };
  su.on_image_done = [&](int i, int slot, cudaStream_t s) {
    const Grid g = make_grid(cs[(size_t)i]->nh, cs[(size_t)i]->nw);
    const int rows = g.rows(), cut = rows / 3;
    write_span_rows_quarter(P.w, P.work[slot], g, rank, 0, cut, spans[i], s);
    write_span_rows_quarter(P.w, P.work[slot], g, rank, cut, rows - cut, spans[i] + (size_t)cut * kSpanQuarter, s);
  };
  run_overlapped(
      images,
      [&](int image, int, const GatherPoint* gp, int, cudaStream_t cst) {
        const comm::AgSeg seg{(const char*)gp[0].buf + (size_t)rank * gp[0].block_bytes, gp[0].buf, gp[0].block_bytes};
        comm::allgather_multi(P.ring.dev(), &seg, 1, cst, kOverlapGatherBlocks);
        if (image == g1_fault && rank == 2 && std::strcmp(gp[0].what, "g") == 0) CUDA_CHECK(cudaMemsetAsync(gp[0].buf, 0x5A, 16, cst));
      },
      su);
  sync_or_die(P.ring, P.comm_hi, 240, "a hooks run");
}

}  // namespace

int main(int argc, char** argv) {
  comm::Options o;
  o.bootstrap_timeout_s = 120;  // run4-vit.sh starts all ranks within seconds
  o.cap = 4u << 20;             // the engine's ring cap (--ring-cap's default)
  o.direct = 2;                 // as the engine runs this fleet (DSGB10_RING_DIRECT=2)
  std::string weights = "~/dsgb10/weights/vision.rank{rank}.dsw", model, wrong = "swap-shard", dump_spans;
  long synthetic = -1;
  int layers = kLayers, blocks_split = 13, repeats = 5;
  bool blocks_given = false;
  std::vector<std::string> raws, tests;
  // pairsweep's arms (defaults: the driver's default settings): blocks x leads x turn patterns ("" alternating)
  // for each gather of --sweep-quiet (-1: allgather_multi; n >= 0: allgather_multi_quiet sleeping n ns)
  std::vector<int> sweep_blocks = {8}, sweep_quiet = {-1, 0, 300, 2000};
  bool sweep_phases = false;  // --sweep-phases: every arm's phase table, not only seq / ovl / best
  // the turns: LEAD or LEAD:PATTERN (OverlapSetup::lead and ::pattern). AABABBAB with lead 3 is the interleave the overlap model
  // finds best in the driver's semantics (184.7 / 327.5 ms against 197.0 / 346.9 for
  // alternating at lead 2, 75x75 / 93x93, no interference); ABBABAAB at lead 2 the model predicts worse (232.9 / 402.9)
  std::vector<std::pair<int, std::string>> sweep_turns = {{2, ""}, {3, "AABABBAB"}, {2, "ABBABAAB"}};
  std::vector<std::string> probe_pairs = {"75x75", "93x93"};
  std::vector<int> probe_quiet = {-1};
  std::vector<std::string> sweep_pairs = {"39x39", "55x55", "75x75", "93x93", "3x3063", "93x93+39x39"};
  auto split_list = [](const std::string& v) {
    std::vector<std::string> out;
    for (size_t p = 0; p <= v.size();) {
      size_t q = v.find(',', p);
      if (q == std::string::npos) q = v.size();
      if (q > p) out.push_back(v.substr(p, q - p));
      p = q + 1;
    }
    return out;
  };
  auto int_list = [&](const std::string& v) {
    std::vector<int> out;
    for (const std::string& x : split_list(v)) out.push_back(std::atoi(x.c_str()));
    if (out.empty()) die("an empty list");
    return out;
  };
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--fleet") o.fleet = next();
    else if (a == "--rank") o.rank = std::atoi(next().c_str());
    else if (a == "--weights") weights = next();
    else if (a == "--model") model = next();
    else if (a == "--synthetic") synthetic = std::atol(next().c_str());
    else if (a == "--layers") layers = std::atoi(next().c_str());
    else if (a == "--blocks") blocks_split = std::atoi(next().c_str()), blocks_given = true;
    else if (a == "--only") {
      const std::string v = next();
      for (size_t p = 0; p <= v.size();) {
        size_t q = v.find(',', p);
        if (q == std::string::npos) q = v.size();
        if (q > p) tests.push_back(v.substr(p, q - p));
        p = q + 1;
      }
    }
    else if (a == "--chunks") g_chunks = std::atoi(next().c_str());
    else if (a == "--chunk-split") g_chunk_wave = next() == "wave";
    else if (a == "--ag-chunk") g_ag_chunk = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
    else if (a == "--skew-us") g_skew_us = std::atoi(next().c_str());
    else if (a == "--skew-rank") g_skew_rank = std::atoi(next().c_str());
    else if (a == "--pdl") vit::set_pdl(std::atoi(next().c_str()) != 0);
    else if (a == "--wrong") wrong = next();
    else if (a == "--raw") raws.push_back(next());
    else if (a == "--dump-spans") dump_spans = next();
    else if (a == "--repeats") repeats = std::atoi(next().c_str());
    else if (a == "--sweep-blocks") sweep_blocks = int_list(next());
    else if (a == "--sweep-quiet") sweep_quiet = int_list(next());
    else if (a == "--sweep-phases") sweep_phases = true;
    else if (a == "--sweep-turns") {
      sweep_turns.clear();
      for (const std::string& x : split_list(next())) {
        const size_t c = x.find(':');
        sweep_turns.push_back({std::atoi(x.substr(0, c).c_str()), c == std::string::npos ? "" : x.substr(c + 1)});
      }
    }
    else if (a == "--probe-pairs") probe_pairs = split_list(next());
    else if (a == "--probe-quiet") probe_quiet = int_list(next());
    else if (a == "--sweep-pairs") sweep_pairs = split_list(next());
    else if (a == "--cap") o.cap = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--direct") o.direct = std::atoi(next().c_str());
    else if (a == "--bootstrap-timeout") o.bootstrap_timeout_s = std::atoi(next().c_str());
    else if (a.rfind("--", 0) == 0) die("unknown option %s", a.c_str());
    else tests.push_back(a);
  }
  if (tests.empty()) tests = {"correct", "control", "time", "pair", "pairtime", "quarter"};  // pairsweep: by name only
  for (const std::string& t : tests)
    if (t != "correct" && t != "control" && t != "time" && t != "pair" && t != "pairtime" && t != "quarter" && t != "pairsweep" && t != "chunktime" &&
        t != "chunkmore" && t != "probe")
      die("unknown test %s (correct, control, time, pair, pairtime, quarter, pairsweep, chunktime, chunkmore, probe)", t.c_str());
  for (int b : sweep_blocks)
    if (b < 1 || b > 48) die("--sweep-blocks: %d (1 to 48: every block of the all-gather must be resident)", b);
  for (const auto& tu : sweep_turns) {
    const std::string& pt = tu.second;
    if (tu.first < 0 || (!pt.empty() && (pt.find_first_not_of("AB") != std::string::npos || pt.find('A') == std::string::npos ||
                                         pt.find('B') == std::string::npos)))
      die("--sweep-turns: %d:%s (LEAD >= 0, or LEAD:PATTERN of A and B, both)", tu.first, pt.c_str());
  }
  for (int q : sweep_quiet)
    if (q < -1) die("--sweep-quiet: %d (-1: allgather_multi; 0 or more: the quiet gather's sleep in ns)", q);
  if (wrong != "swap-shard") die("--wrong %s: only swap-shard is made with the rank files alone", wrong.c_str());
  if (repeats < 1) die("--repeats at least 1");
  if (layers != kLayers && synthetic < 0) die("--layers needs --synthetic: the weight files hold all %d blocks", kLayers);
  if (!blocks_given && blocks_split >= layers) blocks_split = layers / 2;  // the default 13 does not fit a short synthetic tower
  if (blocks_split < 0 || blocks_split >= layers) die("--blocks k with 0 <= k < %d", layers);

  CUDA_CHECK(cudaSetDevice(0));
  comm::Ring ring(o);
  g_ring = &ring;
  const int rank = ring.rank();
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // ---- weights: this rank's quarter; rank 0 also the whole set for the unsplit reference
  std::unique_ptr<VisionWeights> vw;
  DevWeights own, whole_dev;
  const DevWeights* w;
  Weights whole;
  const bool ref_here = rank == 0;
  if (synthetic >= 0) {
    whole = make_synthetic((uint64_t)synthetic, layers);
    own = upload(slice_rank(whole, rank));
    w = &own;
  } else {
    const std::string path = expand(weights, rank);
    vw = std::make_unique<VisionWeights>(path, rank);
    uint64_t d = vw->digest(), all[4];
    ring.allgather_host(&d, all, sizeof d);
    for (int r = 1; r < 4; r++)
      if (all[r] != all[0]) die("the four vision weight files are not one set (digests differ at rank %d)", r);
    const dsw::LoadStats ls = vw->load();
    (void)ls;
    w = &vw->weights();
    if (rank == 0 && model.empty()) die("rank 0 needs --model DIR (or --synthetic) for the unsplit reference");
    if (rank == 0) whole = load_checkpoint(model);
  }
  if (ref_here) whole_dev = upload(whole);
  if (rank == 0) std::printf("vit_ring_test: %zu blocks a rank, weights %s, ring cap %zu, direct %d\n", w->blocks.size(),
                             synthetic >= 0 ? "synthetic" : "from the files", (size_t)o.cap, o.direct);

  // ---- images
  std::vector<Case> cases;
  auto add = [&](const std::string& name, int nh, int nw, uint64_t seed) {
    Case c{name, nh, nw, {}};
    if (rank == 0) c.px = gen_image(nh, nw, seed);
    cases.push_back(std::move(c));
  };
  add("39x39", 39, 39, 1), add("55x55", 55, 55, 2), add("73x55", 73, 55, 3), add("75x75", 75, 75, 4),
      add("93x93", 93, 93, 5), add("3x3063", 3, 3063, 6), add("1533x3", 1533, 3, 7),
      add("74x74", 74, 74, 8);
  for (const std::string& r : raws) {
    const size_t colon = r.rfind(':'), x = r.rfind('x');
    int h, wd;
    if (colon == std::string::npos || x == std::string::npos || x < colon ||
        std::sscanf(r.c_str() + colon + 1, "%dx%d", &h, &wd) != 2 || h * wd > kMaxPatches || h < 1 || wd < 1)
      die("--raw FILE:HxW with H * W <= %d", kMaxPatches);
    Case c{r.substr(0, colon), h, wd, {}};
    if (rank == 0) c.px = read_raw(r.substr(0, colon), (size_t)h * wd * kPatchK);
    cases.push_back(std::move(c));
  }
  int max_patches = 0, max_merged = 0;
  size_t max_rows = 0;
  for (const Case& c : cases) {
    const Grid g = make_grid(c.nh, c.nw);
    max_patches = std::max(max_patches, g.patches()), max_merged = std::max(max_merged, g.merged());
    max_rows = std::max(max_rows, (size_t)g.rows());
  }
  Run R{ring, *w, st, nullptr, nullptr, std::vector<cudaEvent_t>(2 * 140 + 4)};
  // the work area is sized for the largest image: a smaller image's layout is a prefix-compatible one of its own sizes
  CUDA_CHECK(cudaMalloc(&R.work, rank_work_bytes(max_patches, max_merged)));
  CUDA_CHECK(cudaMalloc((void**)&R.span, max_rows * kLm * 2));
  for (auto& e : R.ev) CUDA_CHECK(cudaEventCreate(&e));

  std::vector<std::vector<uint8_t>> ref(cases.size());
  std::vector<uint8_t*> dpx(cases.size(), nullptr);
  auto reference = [&](size_t i) {  // rank 0: the unsplit run on the whole weights
    const Case& c = cases[i];
    const Grid g = make_grid(c.nh, c.nw);
    void* work;
    CUDA_CHECK(cudaMalloc(&work, unsplit_work_bytes(g.patches(), g.merged())));
    bf16* span;
    CUDA_CHECK(cudaMalloc((void**)&span, (size_t)g.rows() * kLm * 2));
    run_unsplit(whole_dev, Image{g, dpx[i]}, work, RunOut{span}, st);
    ref[i].resize((size_t)g.rows() * kLm * 2);
    CUDA_CHECK(cudaMemcpy(ref[i].data(), span, ref[i].size(), cudaMemcpyDeviceToHost));
    cudaFree(span);
    cudaFree(work);
  };
  auto is_on = [&](const char* t) { return std::find(tests.begin(), tests.end(), t) != tests.end(); };
  if (rank == 0)
    for (size_t i = 0; i < cases.size(); i++) {
      dpx[i] = to_dev(cases[i].px);
      if (ring_test_needs_reference(tests, i)) reference(i);
      if (!dump_spans.empty() && !ref[i].empty()) {  // the unsplit run's span rows of each image: the engine's tests compare what it writes to them
        const std::string base = cases[i].name.substr(cases[i].name.find_last_of('/') + 1);
        if (FILE* f = std::fopen((dump_spans + "/" + base + ".span.bin").c_str(), "wb")) {
          std::fwrite(ref[i].data(), 1, ref[i].size(), f);
          std::fclose(f);
        } else {
          die("--dump-spans: cannot write %s/%s.span.bin", dump_spans.c_str(), base.c_str());
        }
      }
    }

  // ---- correct
  if (is_on("correct")) {
    if (rank == 0) std::printf("== correct\n");
    for (size_t i = 0; i < cases.size(); i++) {
      const Case& c = cases[i];
      const std::string tag = c.name + " (" + std::to_string(c.patches()) + " patches)";
      ring.barrier();
      Timing t;
      run_range(R, c, dpx[i], 0, -1, false, &t);
      std::string detail;
      auto v = compare(ring, span_to_host(R, c), rank == 0 ? &ref[i] : nullptr, &detail);
      expect(v.first, tag + ": every rank's span rows equal the unsplit run's, bytes (" + detail + ")");
      if (blocks_split > 0) {
        ring.barrier();
        run_range(R, c, dpx[i], 0, blocks_split, false, &t);
        RankRun::poison_all_but_state(R.work, make_grid(c.nh, c.nw), st);
        run_range(R, c, dpx[i], blocks_split, -1, false, &t);
        auto v2 = compare(ring, span_to_host(R, c), rank == 0 ? &ref[i] : nullptr, &detail);
        expect(v2.first, tag + ": blocks [0, " + std::to_string(blocks_split) + ") then [" + std::to_string(blocks_split) +
                             ", " + std::to_string(layers) + ") equal too (" + detail + ")");
      }
    }
  }

  // ---- control
  if (is_on("control")) {
    if (rank == 0) std::printf("== control: %s\n", wrong.c_str());
    if (rank == 0 && !is_on("correct")) std::printf("(the reference of each image is computed here: correct is not run)\n");
    swap_shard(ring, *w);
    for (size_t i = 0; i < 2; i++) {
      const Case& c = cases[i];
      ring.barrier();
      Timing t;
      run_range(R, c, dpx[i], 0, -1, false, &t);
      std::string detail;
      auto v = compare(ring, span_to_host(R, c), rank == 0 ? &ref[i] : nullptr, &detail);
      expect(v.second, c.name + ": with block 17's slices of ranks 1 and 2 exchanged, no rank's span equals the unsplit run's (control detected; " + detail + ")");
    }
    swap_shard(ring, *w);  // back
    {
      const Case& c = cases[0];
      ring.barrier();
      Timing t;
      run_range(R, c, dpx[0], 0, -1, false, &t);
      std::string detail;
      auto v = compare(ring, span_to_host(R, c), rank == 0 ? &ref[0] : nullptr, &detail);
      expect(v.first, c.name + ": swapped back, every rank's span equals the unsplit run's again (" + detail + ")");
    }
  }

  // ---- time
  if (is_on("time")) {
    if (rank == 0) {
      std::printf("== time: an image through RankRun and the ring, rank 0's stream, ms; one uncounted run then %d\n", repeats);
      std::printf("%-8s %8s | %8s %8s %8s %6s | %8s %6s | %7s | each rank's median wall\n", "image", "patches", "median", "min",
                  "max", "spr %", "gathers", "of it", "gathers");
    }
    for (int target : {1521, 3025, 5476, 5625, 8649, 9189}) {
      size_t i = 0;
      while (i < cases.size() && cases[i].patches() != target) i++;
      if (i == cases.size()) {
        if (rank == 0) std::printf("(no image of %d patches in the set)\n", target);
        continue;
      }
      const Case& c = cases[i];
      Timing t;
      ring.barrier();
      run_range(R, c, dpx[i], 0, -1, false, &t);  // uncounted
      std::vector<double> wall, gath, ngat;
      for (int rep = 0; rep < repeats; rep++) {
        ring.barrier();
        run_range(R, c, dpx[i], 0, -1, true, &t);
        wall.push_back(t.wall_ms), gath.push_back(t.gather_ms), ngat.push_back(t.gathers);
      }
      const double mine = median(wall);
      double each[4];
      ring.allgather_host(&mine, each, sizeof mine);
      if (rank == 0) {
        const double med = median(wall), lo = *std::min_element(wall.begin(), wall.end()), hi = *std::max_element(wall.begin(), wall.end());
        const double gm = median(gath);
        std::printf("%-8s %8d | %8.1f %8.1f %8.1f %6.1f | %8.1f %5.0f%% | %7d | %.1f %.1f %.1f %.1f\n", c.name.c_str(),
                    c.patches(), med, lo, hi, 100.0 * (hi - lo) / med, gm, 100.0 * gm / med, (int)ngat[0], each[0], each[1],
                    each[2], each[3]);
        std::fflush(stdout);
      }
    }
  }

  // ---- quarter: each rank only its quarter of every span row, no aligner gather
  if (is_on("quarter")) {
    if (rank == 0) std::printf("== quarter: each rank's 1280 columns of every span row; the four side by side against the unsplit run\n");
    for (int target : {1521, 3025, 5625, 8649, 9189}) {
      size_t i = 0;
      while (i < cases.size() && cases[i].patches() != target) i++;
      if (i == cases.size()) continue;
      const Case& c = cases[i];
      const std::string tag = "quarter " + c.name + " (" + std::to_string(c.patches()) + " patches)";
      CUDA_CHECK(cudaMemset(R.span, 0xFF, max_rows * kLm * 2));
      CUDA_CHECK(cudaDeviceSynchronize());  // the run's stream does not wait for the legacy stream
      ring.barrier();
      Timing t;
      run_range(R, c, dpx[i], 0, -1, false, &t, true);
      const unsigned m = equal_ranks(ring, joined_quarters(ring, R.span, c, false), rank == 0 ? &ref[i] : nullptr);
      expect(m == 0xFu, tag + ": the four quarters side by side equal the unsplit run's span, bytes (ranks that see it: " + ranks_of(m) + ")");
      const unsigned x = equal_ranks(ring, joined_quarters(ring, R.span, c, true), rank == 0 ? &ref[i] : nullptr);
      expect(x == 0u, tag + ": ranks 1 and 2's quarters swapped: no rank sees the unsplit run's span (control)");
      if (blocks_split > 0) {  // the image as blocks [0, k) then [k, 32), as a split image runs, the second in quarter output
        CUDA_CHECK(cudaMemset(R.span, 0xFF, max_rows * kLm * 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        ring.barrier();
        run_range(R, c, dpx[i], 0, blocks_split, false, &t, true);
        RankRun::poison_all_but_state(R.work, make_grid(c.nh, c.nw), st);
        run_range(R, c, dpx[i], blocks_split, -1, false, &t, true);
        const unsigned m2 = equal_ranks(ring, joined_quarters(ring, R.span, c, false), rank == 0 ? &ref[i] : nullptr);
        expect(m2 == 0xFu, tag + ": blocks [0, " + std::to_string(blocks_split) + ") then [" + std::to_string(blocks_split) +
                               ", end), quarters side by side equal too (" + ranks_of(m2) + ")");
      }
    }
  }

  // ---- pair, pairtime: two images in flight through vit::run_overlapped
  if (is_on("pair") || is_on("pairtime") || is_on("pairsweep") || is_on("chunktime") || is_on("chunkmore") || is_on("probe")) {
    const bool pair_on = is_on("pair");
    // a second image of each timed size: the same grid, other pixels
    std::vector<Case> twins;
    for (const auto& t : {std::make_tuple("39x39b", 39, 39, 11), std::make_tuple("55x55b", 55, 55, 12),
                          std::make_tuple("75x75b", 75, 75, 14), std::make_tuple("93x93b", 93, 93, 15),
                          std::make_tuple("3x3063b", 3, 3063, 16), std::make_tuple("74x74b", 74, 74, 17), std::make_tuple("64x64", 64, 64, 18), std::make_tuple("32x32", 32, 32, 19),
                          std::make_tuple("24x24", 24, 24, 20)}) {
      Case c{std::get<0>(t), std::get<1>(t), std::get<2>(t), {}};
      if (rank == 0) c.px = gen_image(c.nh, c.nw, std::get<3>(t));
      twins.push_back(std::move(c));
    }
    std::vector<uint8_t*> tpx(twins.size(), nullptr);
    std::vector<std::vector<uint8_t>> tref(twins.size());
    if (rank == 0)
      for (size_t i = 0; i < twins.size(); i++) {
        tpx[i] = to_dev(twins[i].px);
        if (pair_on || is_on("chunkmore") || (is_on("chunktime") && twins[i].name == "64x64")) {
          const Grid g = make_grid(twins[i].nh, twins[i].nw);
          void* work;
          CUDA_CHECK(cudaMalloc(&work, unsplit_work_bytes(g.patches(), g.merged())));
          bf16* span;
          CUDA_CHECK(cudaMalloc((void**)&span, (size_t)g.rows() * kLm * 2));
          run_unsplit(whole_dev, Image{g, tpx[i]}, work, RunOut{span}, st);
          tref[i].resize((size_t)g.rows() * kLm * 2);
          CUDA_CHECK(cudaMemcpy(tref[i].data(), span, tref[i].size(), cudaMemcpyDeviceToHost));
          cudaFree(span);
          cudaFree(work);
        }
      }
    struct Img {
      const Case* c;
      const uint8_t* dpx;
      const std::vector<uint8_t>* ref;  // rank 0's
    };
    auto img = [&](const std::string& name) -> Img {
      for (size_t i = 0; i < cases.size(); i++)
        if (cases[i].name == name) return {&cases[i], dpx[i], &ref[i]};
      for (size_t i = 0; i < twins.size(); i++)
        if (twins[i].name == name) return {&twins[i], tpx[i], &tref[i]};
      die("vit_ring_test: no image %s", name.c_str());
    };
    int maxp = max_patches, maxm = max_merged;
    size_t maxr = max_rows;
    for (const Case& c : twins) {
      const Grid g = make_grid(c.nh, c.nw);
      maxp = std::max(maxp, g.patches()), maxm = std::max(maxm, g.merged()), maxr = std::max(maxr, (size_t)g.rows());
    }
    PairRig P{ring, *w, {}, nullptr, nullptr, {}, std::vector<cudaEvent_t>(4 * 300 + 8), std::vector<cudaEvent_t>(4 * 300 + 8)};
    int prio_lo, prio_hi;  // greatest priority = the lowest number
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    for (auto& s : P.cs) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithPriority(&P.comm_hi, cudaStreamNonBlocking, prio_hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&P.comm_lo, cudaStreamNonBlocking, prio_lo));
    for (auto& wk : P.work) CUDA_CHECK(cudaMalloc(&wk, rank_work_bytes(maxp, maxm)));
    for (auto& e : P.ev) CUDA_CHECK(cudaEventCreate(&e));
    for (auto& e : P.sev) CUDA_CHECK(cudaEventCreate(&e));
    bf16* pspan[5];
    for (auto& p : pspan) CUDA_CHECK(cudaMalloc((void**)&p, maxr * kLm * 2));
    auto items_of = [&](const std::vector<Img>& v) {
      std::vector<PairItem> it;
      for (size_t i = 0; i < v.size(); i++) it.push_back(PairItem{v[i].c, v[i].dpx, pspan[i]});
      return it;
    };
    auto patches_of = [](const std::vector<Img>& v) {
      std::string s;
      for (const Img& x : v) s += (s.empty() ? "" : " + ") + std::to_string(x.c->patches());
      return s;
    };

    if (pair_on) {
      if (rank == 0) std::printf("== pair: images through vit::run_overlapped, each span against the unsplit run's\n");
      // every image of `v` through the driver; each must give every rank the unsplit run's bytes (want: the ranks that
      // must be equal, a bit each)
      auto check = [&](const std::string& tag, const std::vector<Img>& v, int in_flight, bool swap_here, unsigned want,
                       std::vector<PairItem> it = {}, int lead = kOverlapLead) {
        if (it.empty()) it = items_of(v);
        for (size_t i = 0; i < it.size(); i++)
          if (it[i].span) CUDA_CHECK(cudaMemset(it[i].span, 0, maxr * kLm * 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        ring.barrier();
        std::vector<std::pair<int, int>> order;
        pair_run(P, it, in_flight, swap_here, false, false, nullptr, &order, false, lead);
        for (size_t i = 0; i < v.size(); i++) {
          const unsigned m = equal_ranks(ring, dev_to_host(it[i].span, *v[i].c), rank == 0 ? v[i].ref : nullptr);
          expect(m == want, tag + ": image " + std::to_string(i) + " (" + v[i].c->name + "): ranks equal to the unsplit run: " +
                                ranks_of(m) + (want == 0xFu ? "" : " (must be " + ranks_of(want) + ")"));
        }
        // the issue order is the same on every rank (a digest of it, gathered)
        uint64_t h = fnv(order.data(), order.size() * sizeof order[0]), all[4];
        ring.allgather_host(&h, all, sizeof h);
        if (want == 0xFu)
          expect(all[1] == all[0] && all[2] == all[0] && all[3] == all[0],
                 tag + ": every rank issued the same " + std::to_string(order.size()) + " gathers in the same order");
      };
      const Img s39 = img("39x39"), l93 = img("93x93"), e75 = img("75x75"), e75b = img("75x75b");
      check("small + large, two in flight", {s39, l93}, 2, false, 0xFu);
      check("large + small, two in flight", {l93, s39}, 2, false, 0xFu);
      check("75x75 + 75x75b, two in flight", {e75, e75b}, 2, false, 0xFu);
      check("small + large, one in flight", {s39, l93}, 1, false, 0xFu);
      check("five of mixed sizes, two in flight", {s39, img("3x3063"), img("55x55"), img("1533x3"), img("73x55")}, 2, false, 0xFu);
      {  // quarter output through the driver, two in flight
        std::vector<PairItem> it = items_of({s39, l93});
        for (auto& x : it) CUDA_CHECK(cudaMemset(x.span, 0xFF, maxr * kLm * 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        ring.barrier();
        pair_run(P, it, 2, false, false, false, nullptr, nullptr, true);
        for (size_t i = 0; i < 2; i++) {
          const Img& v = i == 0 ? s39 : l93;
          const unsigned m = equal_ranks(ring, joined_quarters(ring, it[i].span, *v.c, false), rank == 0 ? v.ref : nullptr);
          expect(m == 0xFu, "small + large, quarter output, two in flight: image " + std::to_string(i) + " (" + v.c->name +
                                "): quarters side by side equal the unsplit run's span (" + ranks_of(m) + ")");
        }
      }
      if (blocks_split > 0) {  // a large image split by block ranges: its second range beside the next image's first blocks
        const Img m55 = img("55x55");
        ring.barrier();
        pair_run(P, {PairItem{l93.c, l93.dpx, nullptr, 0, blocks_split, P.work[2]}}, 1, false, false, false, nullptr);
        RankRun::poison_all_but_state(P.work[2], make_grid(l93.c->nh, l93.c->nw), P.cs[0]);
        CUDA_CHECK(cudaStreamSynchronize(P.cs[0]));
        check("93x93 [" + std::to_string(blocks_split) + ", end) after [0, " + std::to_string(blocks_split) + ") + 55x55", {l93, m55}, 2,
              false, 0xFu, {PairItem{l93.c, l93.dpx, pspan[0], blocks_split, -1, P.work[2]}, PairItem{m55.c, m55.dpx, pspan[1]}});
      }
      {  // the engine's way (the driver's hooks): quarter output, pixels by on_image_enter, rows by on_image_done, the vote on G1
        const std::vector<Img> v{s39, img("3x3063"), img("55x55"), img("1533x3"), img("73x55")};
        std::vector<const Case*> cs;
        std::vector<const uint8_t*> px;
        for (const Img& x : v) cs.push_back(x.c), px.push_back(x.dpx);
        const size_t n = v.size();
        uint64_t* g1_dev;
        CUDA_CHECK(cudaMalloc(&g1_dev, n * 8));
        // rank 0: the unsplit run's merger 1 output digest of each image (its tap "g")
        std::vector<uint64_t> refg(n, 0);
        if (rank == 0)
          for (size_t i = 0; i < n; i++) {
            const Grid g = make_grid(cs[i]->nh, cs[i]->nw);
            void* work;
            CUDA_CHECK(cudaMalloc(&work, unsplit_work_bytes(g.patches(), g.merged())));
            bf16* span;
            CUDA_CHECK(cudaMalloc((void**)&span, (size_t)g.rows() * kLm * 2));
            uint64_t* scratch;
            CUDA_CHECK(cudaMalloc(&scratch, digest_scratch_bytes(g.merged())));
            RunOut ro{span};
            ro.tap = [&](const char* point, const bf16* rows, int nrows, int ncols) {
              if (std::strcmp(point, "g") == 0) refg[i] = digest(rows_view(rows, ncols), nrows, ncols, scratch, st);
            };
            run_unsplit(whole_dev, Image{g, px[i]}, work, ro, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaFree(scratch), cudaFree(span), cudaFree(work);
          }
        // every rank's g1 sums and rank 0's references, gathered: every rank reaches the same verdict
        struct G1v {
          uint64_t mine[5], ref[5];
        };
        auto vote = [&](unsigned* equal_ref, int* agree_with_rank0) {
          G1v g{}, all[4];
          CUDA_CHECK(cudaMemcpy(g.mine, g1_dev, n * 8, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < n; i++) g.ref[i] = refg[i];
          ring.allgather_host(&g, all, sizeof g);
          *equal_ref = 0, *agree_with_rank0 = 0;
          for (int r = 0; r < 4; r++) {
            bool eq = true, ag = true;
            for (size_t i = 0; i < n; i++) eq &= all[r].mine[i] == all[0].ref[i], ag &= all[r].mine[i] == all[0].mine[i];
            *equal_ref |= (eq ? 1u : 0u) << r;
            *agree_with_rank0 += ag;
          }
        };
        for (int in_flight : {2, 1}) {
          const std::string tag = "hooks, five images, " + std::to_string(in_flight) + " in flight";
          for (size_t i = 0; i < n; i++) CUDA_CHECK(cudaMemset(pspan[i], 0xFF, maxr * kLm * 2));
          CUDA_CHECK(cudaMemset(g1_dev, 0, n * 8));
          CUDA_CHECK(cudaDeviceSynchronize());
          ring.barrier();
          std::vector<int> slots;
          hooks_run(P, cs, px, pspan, g1_dev, in_flight, -1, &slots);
          unsigned rows_all = 0xFu;
          for (size_t i = 0; i < n; i++) rows_all &= equal_ranks(ring, joined_quarters(ring, pspan[i], *cs[i], false), rank == 0 ? v[i].ref : nullptr);
          expect(rows_all == 0xFu, tag + ": each image's quarters (on_image_done) side by side equal the unsplit run's span (" +
                                       ranks_of(rows_all) + ")");
          unsigned eq;
          int agree;
          vote(&eq, &agree);
          expect(eq == 0xFu && agree == 4, tag + ": every rank's g1_sum equals the unsplit run's merger 1 digest, every image (" + ranks_of(eq) + ")");
        }
        {  // control: rank 2's G1 of image 1 changed after its gather: the vote must see it
          CUDA_CHECK(cudaMemset(g1_dev, 0, n * 8));
          CUDA_CHECK(cudaDeviceSynchronize());
          ring.barrier();
          hooks_run(P, cs, px, pspan, g1_dev, 2, 1, nullptr);
          unsigned eq;
          int agree;
          vote(&eq, &agree);
          expect(eq == 0xBu && agree == 3, "control: rank 2's merger 1 output of image 1 changed after the gather: only rank 2's "
                                           "sums differ (ranks equal to the reference: " + ranks_of(eq) + ")");
        }
        cudaFree(g1_dev);
      }
      // control: rank 1 alone takes the turns the other way round. Its contributions go to the other image's collectives
      // (equal grids, so the collectives keep their sizes): its runs compute the image the other ranks pair them with, and
      // each image's span on rank 1 is the other image's. Every other rank stays right.
      if (rank == 0) std::printf("== pair control: rank 1 takes the two images' turns in the order 1, 0\n");
      for (int quiet : {0, 300}) {  // the quiet gather (allgather_multi_quiet): the same bytes
        std::vector<PairItem> it = items_of({s39, l93});
        for (auto& x : it) CUDA_CHECK(cudaMemset(x.span, 0xFF, maxr * kLm * 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        ring.barrier();
        PairOpts o;
        o.quiet = quiet;
        pair_run(P, it, o, nullptr);
        for (size_t i = 0; i < 2; i++) {
          const Img& v = i == 0 ? s39 : l93;
          const unsigned m = equal_ranks(ring, dev_to_host(it[i].span, *v.c), rank == 0 ? v.ref : nullptr);
          expect(m == 0xFu, "small + large, the quiet gather (" + std::to_string(quiet) + " ns sleeps): image " + std::to_string(i) +
                                " equal to the unsplit run (" + ranks_of(m) + ")");
        }
      }
      {  // the turn pattern over the ring: every rank the same order, the spans exact
        std::vector<PairItem> it = items_of({e75, e75b, s39});
        for (auto& x : it) CUDA_CHECK(cudaMemset(x.span, 0xFF, maxr * kLm * 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        ring.barrier();
        PairOpts o;
        o.pattern = "AABABBAB", o.lead = 3;
        std::vector<std::pair<int, int>> order;
        o.order = &order;
        pair_run(P, it, o, nullptr);
        const std::vector<Img> v{e75, e75b, s39};
        for (size_t i = 0; i < v.size(); i++) {
          const unsigned m = equal_ranks(ring, dev_to_host(it[i].span, *v[i].c), rank == 0 ? v[i].ref : nullptr);
          expect(m == 0xFu, "turn pattern AABABBAB, lead 3: image " + std::to_string(i) + " (" + v[i].c->name +
                                ") equal to the unsplit run (" + ranks_of(m) + ")");
        }
        uint64_t h = fnv(order.data(), order.size() * sizeof order[0]), all[4];
        ring.allgather_host(&h, all, sizeof h);
        expect(all[1] == all[0] && all[2] == all[0] && all[3] == all[0], "turn pattern: every rank issued the same order");
      }
      // (lead 0: with a lead, turns taken the other way round would pair collectives of other sizes and stop the ring)
      check("control 75x75 + 75x75b (lead 0)", {e75, e75b}, 2, rank == 1, 0xDu, {}, 0);
      check("75x75 + 75x75b again, every rank in one order", {e75, e75b}, 2, false, 0xFu);
      check("small + large, lead 0 (in step)", {s39, l93}, 2, false, 0xFu, {}, 0);
      check("small + large, lead 3", {s39, l93}, 2, false, 0xFu, {}, 3);
    }

    if (is_on("pairtime")) {
      if (rank == 0) {
        std::printf("== pairtime: two images, ms of wall time on rank 0 (median of %d after one uncounted run of each arm)\n", repeats);
        std::printf("   alone x2: the one-image path (one stream), the two images one after the other; seq: the driver, one in flight;\n"
                    "   ovl: the driver, two in flight (comm stream at the greatest priority); ovl-n: the comm stream at normal priority\n"
                    "   gathers: the comm stream's time inside the gathers (seq / ovl); hidden: (seq - ovl) / (seq - seq's gathers),\n"
                    "   the share of the compute that the overlap hid\n");
        std::printf("   seq, ovl and ovl-n at the driver's defaults: lead %d, all-gather %d blocks\n", kOverlapLead, kOverlapGatherBlocks);
        std::printf("%-16s %-11s | %8s %8s %8s %6s %8s | %7s %6s | %8s %8s | %6s | each rank's ovl\n", "pair", "patches", "alone x2",
                    "seq", "ovl", "spr %", "ovl-n", "saved", "%", "gath seq", "gath ovl", "hidden");
      }
      std::vector<std::vector<Img>> pairs;
      for (const char* n : {"39x39", "55x55", "75x75", "93x93", "3x3063"}) pairs.push_back({img(n), img(std::string(n) + "b")});
      pairs.push_back({img("93x93"), img("39x39")});
      Run R2{ring, *w, st, P.work[2], pspan[4], std::vector<cudaEvent_t>(2 * 140 + 4)};
      for (auto& e : R2.ev) CUDA_CHECK(cudaEventCreate(&e));
      for (const auto& v : pairs) {
        const std::vector<PairItem> it = items_of(v);
        std::vector<double> alone, seq, ovl, ovln, gseq, govl;
        for (int rep = -1; rep < repeats; rep++) {  // rep -1: uncounted, each arm once
          const bool timed = rep >= 0;
          Timing ta, tb;
          PairTiming t1, t2, t3;
          ring.barrier();
          run_range(R2, *v[0].c, v[0].dpx, 0, -1, timed, &ta);
          run_range(R2, *v[1].c, v[1].dpx, 0, -1, timed, &tb);
          ring.barrier();
          pair_run(P, it, 1, false, false, timed, &t1);
          ring.barrier();
          pair_run(P, it, 2, false, false, timed, &t2);
          ring.barrier();
          pair_run(P, it, 2, false, true, timed, &t3);
          if (!timed) continue;
          alone.push_back(ta.wall_ms + tb.wall_ms), seq.push_back(t1.wall_ms), ovl.push_back(t2.wall_ms), ovln.push_back(t3.wall_ms);
          gseq.push_back(t1.gather_ms), govl.push_back(t2.gather_ms);
        }
        const double mine = median(ovl);
        double each[4];
        ring.allgather_host(&mine, each, sizeof mine);
        if (rank == 0) {
          const double s = median(seq), o = median(ovl), gs = median(gseq);
          const double lo = *std::min_element(ovl.begin(), ovl.end()), hi = *std::max_element(ovl.begin(), ovl.end());
          const std::string name = v[0].c->name + " + " + v[1].c->name;
          std::printf("%-16s %-11s | %8.1f %8.1f %8.1f %6.1f %8.1f | %7.1f %5.1f%% | %8.1f %8.1f | %5.0f%% | %.1f %.1f %.1f %.1f\n",
                      name.c_str(), patches_of(v).c_str(), median(alone), s, o, 100.0 * (hi - lo) / o, median(ovln), s - o,
                      100.0 * (s - o) / s, gs, median(govl), s > gs ? 100.0 * (s - o) / (s - gs) : 0.0, each[0], each[1], each[2],
                      each[3]);
          std::fflush(stdout);
        }
      }
    }

    if (is_on("chunktime")) {
      if (rank == 0) {
        std::printf("== chunktime: one image through the driver, one in flight, ms of wall time on rank 0 (median of %d after one uncounted, checked run of each arm)\n", repeats);
        std::printf("   C1: one chunk; C2: two chunks cut at the multiple of 128 nearest the middle; C2w: the wave-aware cut; C3: three; C1k and C2k: one and two chunks with the all-gather's ring\n"
                    "   piece at --ag-chunk (%u bytes; the engine's is the 4 MiB cap: a half of an image's h is then one piece and its copy-out is exposed). gath: the comm stream inside the gathers.\n"
                    "   Every arm's spans must equal the unsplit run's on every rank AND the C1 arm's of this run (a reference that was never computed made r3 print NO for all).\n", g_ag_chunk);
        std::printf("%-9s %-8s | %8s %8s %8s %8s %8s %8s | %7s %6s | %7s %7s %7s %7s %7s %7s | %s\n", "image", "patches", "C1", "C2", "C2w", "C3", "C1k", "C2k", "C2 - C1", "%", "gath C1",
                    "gath C2", "gath C2w", "gath C3", "gath C1k", "gath C2k", "spans equal");
      }
      struct CArm {
        int chunks;
        bool wave;
        uint32_t chunk;
        std::vector<double> wall, gath;
        bool equal = true;
        RepeatHashes rep_hash;
      };
      std::vector<uint8_t> c1span;
      bool all_equal = true;
      for (const char* n : {"39x39", "55x55", "74x74", "75x75", "93x93", "3x3063"}) {
        const Img v = img(n);
        if (rank == 0 && v.ref->empty()) die("vit_ring_test chunktime: no unsplit reference of %s (ring_ref.h's rule does not list chunktime?)", n);
        const std::vector<PairItem> it = items_of({v});
        std::vector<CArm> arms = {{1, false, 0, {}, {}}, {2, false, 0, {}, {}}, {2, true, 0, {}, {}}, {3, false, 0, {}, {}}, {1, false, g_ag_chunk, {}, {}}, {2, false, g_ag_chunk, {}, {}}};
        for (int rep = -1; rep < repeats; rep++) {
          for (CArm& a : arms) {
            PairOpts o;
            o.in_flight = 1, o.timed = rep >= 0, o.chunks = a.chunks, o.wave_split = a.wave, o.ag_chunk = a.chunk;
            PairTiming t;
            if (rep < 0) CUDA_CHECK(cudaMemset(it[0].span, 0, maxr * kLm * 2));
            CUDA_CHECK(cudaDeviceSynchronize());
            ring.barrier();
            pair_run(P, it, o, &t);
            if (rep < 0) {
              const std::vector<uint8_t> mine = dev_to_host(it[0].span, *v.c);
              const bool first = &a == &arms[0];
              if (first && rank == 0) c1span = mine;
              a.equal = equal_ranks(ring, mine, rank == 0 ? v.ref : nullptr) == 0xFu && equal_ranks(ring, mine, rank == 0 ? &c1span : nullptr) == 0xFu;
              a.rep_hash.run(false, mine);
            } else {
              a.wall.push_back(t.wall_ms), a.gath.push_back(t.gather_ms);
              a.rep_hash.run(true, dev_to_host(it[0].span, *v.c));
            }
          }
        }
        bool eq = true;
        int rep_differ = 0, rep_n = 0;
        for (const CArm& a : arms) eq &= a.equal && a.rep_hash.differing == 0, rep_differ += a.rep_hash.differing, rep_n += a.rep_hash.repeats;
        all_equal &= eq;
        if (rank == 0) {
          const double c1 = median(arms[0].wall), c2 = median(arms[1].wall);
          std::printf("%-9s %-8d | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %7.1f %5.1f%% | %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f | %s\n", n, v.c->patches(), c1, c2, median(arms[2].wall),
                      median(arms[3].wall), median(arms[4].wall), median(arms[5].wall), c2 - c1, 100.0 * (c2 - c1) / c1, median(arms[0].gath), median(arms[1].gath),
                      median(arms[2].gath), median(arms[3].gath), median(arms[4].gath), median(arms[5].gath), eq ? "yes" : "NO");
          std::fflush(stdout);
        }
        expect(eq, std::string("chunktime ") + n + ": every arm's spans equal the unsplit run's and the C1 arm's, on every rank, and each of the " + std::to_string(rep_n) +
                       " timed repeats of this rank equals its first run (" + std::to_string(rep_differ) + " differ)");
      }
      {
        const Img v = img("64x64");
        if (rank == 0 && v.ref->empty()) die("vit_ring_test chunktime: no unsplit reference of 64x64");
        const std::vector<PairItem> it = items_of({v});
        auto run_arm = [&](Wrong w) {
          PairOpts o;
          o.in_flight = 1, o.chunks = 2, o.wrong = w;
          PairTiming t;
          CUDA_CHECK(cudaMemset(it[0].span, 0, maxr * kLm * 2));
          CUDA_CHECK(cudaDeviceSynchronize());
          ring.barrier();
          pair_run(P, it, o, &t);
          return equal_ranks(ring, dev_to_host(it[0].span, *v.c), rank == 0 ? v.ref : nullptr);
        };
        const unsigned right = run_arm(Wrong::None), bad = run_arm(Wrong::ChunkOrder);
        expect(right == 0xFu, "chunktime control 64x64 in two equal chunks: ranks equal to the unsplit run: " + ranks_of(right));
        expect(bad != 0xFu, "chunktime control 64x64, rank 1 issuing o(1) before o(0): other bytes (ranks equal to the unsplit run: " + ranks_of(bad) + "): the check sees an order");
        ring.barrier();
      }
      if (rank == 0 && !all_equal) std::printf("   chunktime: A SPAN DIFFERS (see NO above)\n");
    }

    if (is_on("chunkmore")) {
      struct XArm {
        int chunks;
        bool wave;
        uint32_t piece;
        int in_flight;
        std::vector<double> wall;
        bool equal = true;
        bool thin = false;
        bool carve = false;
        std::vector<RepeatHashes> rep_hash;
      };
      auto run_arms = [&](const std::vector<Img>& v, std::vector<XArm>& arms) {
        const std::vector<PairItem> it = items_of(v);
        for (int rep = -1; rep < repeats; rep++)
          for (XArm& a : arms) {
            PairOpts o;
            o.in_flight = a.in_flight, o.timed = rep >= 0, o.chunks = a.chunks, o.wave_split = a.wave, o.ag_chunk = a.piece;
            o.shape = a.thin ? (a.carve ? comm::AgShape::ThinCarve : comm::AgShape::Thin) : comm::AgShape::Wide;
            PairTiming t;
            if (rep < 0)
              for (const PairItem& x : it) CUDA_CHECK(cudaMemset(x.span, 0, maxr * kLm * 2));
            CUDA_CHECK(cudaDeviceSynchronize());
            ring.barrier();
            pair_run(P, it, o, &t);
            if (a.rep_hash.size() < v.size()) a.rep_hash.resize(v.size());
            if (rep < 0) {
              for (size_t k = 0; k < v.size(); k++) {
                const std::vector<uint8_t> mine = dev_to_host(it[k].span, *v[k].c);
                a.equal &= equal_ranks(ring, mine, rank == 0 ? v[k].ref : nullptr) == 0xFu;
                a.rep_hash[k].run(false, mine);
              }
            } else {
              a.wall.push_back(t.wall_ms);
              for (size_t k = 0; k < v.size(); k++) a.rep_hash[k].run(true, dev_to_host(it[k].span, *v[k].c));
            }
          }
      };
      if (rank == 0)
        std::printf("== chunkmore (a) one image in flight, ms of wall on rank 0 (median of %d after one checked run of each arm): C1 C2 C1k C2k as in chunktime (k = %u bytes);\n"
                    "   C2wk: the wave-aware cut with k pieces; C1m and C2m: 2 MiB pieces;\n   C1kt and C2kt: k pieces with the thin all-gather blocks (256 threads, comm/ag_shape.h); C2ktc: C2kt and the largest shared-memory split asked for\n%-9s %-8s | %8s %8s %8s %8s %8s %8s %8s %8s %8s %8s | %s\n",
                    repeats, g_ag_chunk, "image", "patches", "C1", "C2", "C1k", "C2k", "C2wk", "C1m", "C2m", "C1kt", "C2kt", "C2ktc", "spans equal");
      for (const char* n : {"24x24", "32x32", "39x39", "55x55", "74x74", "75x75", "93x93", "3x3063"}) {
        const Img v = img(n);
        if (rank == 0 && v.ref->empty()) die("vit_ring_test chunkmore: no unsplit reference of %s", n);
        std::vector<XArm> arms = {{1, false, 0, 1, {}}, {2, false, 0, 1, {}}, {1, false, g_ag_chunk, 1, {}}, {2, false, g_ag_chunk, 1, {}}, {2, true, g_ag_chunk, 1, {}},
                                  {1, false, 2u << 20, 1, {}}, {2, false, 2u << 20, 1, {}},
                                  {1, false, g_ag_chunk, 1, {}, true, true}, {2, false, g_ag_chunk, 1, {}, true, true}, {2, false, g_ag_chunk, 1, {}, true, true, true}};
        run_arms({v}, arms);
        bool eq = true;
        for (const XArm& a : arms) {
          eq &= a.equal;
          for (const RepeatHashes& h : a.rep_hash) eq &= h.differing == 0;
        }
        if (rank == 0) {
          std::printf("%-9s %-8d | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %s\n", n, v.c->patches(), median(arms[0].wall), median(arms[1].wall), median(arms[2].wall),
                      median(arms[3].wall), median(arms[4].wall), median(arms[5].wall), median(arms[6].wall), median(arms[7].wall), median(arms[8].wall), median(arms[9].wall), eq ? "yes" : "NO");
          std::fflush(stdout);
        }
        expect(eq, std::string("chunkmore (a) ") + n + ": every arm's spans equal the unsplit run's, on every rank, and every timed repeat equals its arm's first run");
      }
      if (rank == 0)
        std::printf("== chunkmore (b) two images in flight (a unit), ms an image (the pair's wall / 2): P1 one chunk and the cap's piece; P1k, P1m: 1 chunk with k, 2 MiB pieces;\n"
                    "   P2k: two chunks with k pieces; P2: two chunks, the cap's piece; P1kt: P1k with the thin all-gather blocks; P1ktc: and the largest shared-memory split\n%-9s %-8s | %8s %8s %8s %8s %8s %8s %8s | %s\n",
                    "image", "patches", "P1", "P1k", "P1m", "P2k", "P2", "P1kt", "P1ktc", "spans equal");
      for (const char* n : {"39x39", "55x55", "74x74", "75x75", "93x93", "3x3063"}) {
        const Img v = img(n), w2 = img(std::string(n) + "b");
        std::vector<XArm> arms = {{1, false, 0, 2, {}}, {1, false, g_ag_chunk, 2, {}}, {1, false, 2u << 20, 2, {}}, {2, false, g_ag_chunk, 2, {}}, {2, false, 0, 2, {}},
                                  {1, false, g_ag_chunk, 2, {}, true, true}, {1, false, g_ag_chunk, 2, {}, true, true, true}};
        run_arms({v, w2}, arms);
        bool eq = true;
        for (const XArm& a : arms) {
          eq &= a.equal;
          for (const RepeatHashes& h : a.rep_hash) eq &= h.differing == 0;
        }
        if (rank == 0) {
          std::printf("%-9s %-8d | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %s\n", n, v.c->patches(), median(arms[0].wall) / 2, median(arms[1].wall) / 2, median(arms[2].wall) / 2,
                      median(arms[3].wall) / 2, median(arms[4].wall) / 2, median(arms[5].wall) / 2, median(arms[6].wall) / 2, eq ? "yes" : "NO");
          std::fflush(stdout);
        }
        expect(eq, std::string("chunkmore (b) ") + n + " pair: every arm's spans of both images equal the unsplit run's, on every rank, and every timed repeat equals its arm's first run");
      }
    }

    // ---- pairsweep: where the overlap's time goes. Arms: seq (one in flight) and ovl (two in flight) at each all-gather
    // block count of --sweep-blocks, ovl also at each lead of --sweep-lead (image B starting that many gathers behind A, so
    // other phases meet); per phase the comm stream's time in the gathers, its idle time before them, and the compute.
    if (is_on("pairsweep")) {
      if (rank == 0) {
        std::printf("== pairsweep: medians of %d (wall, ms, rank 0) after one uncounted run of every arm; the arms in turn each repeat;\n"
                    "   gath / idle / compute: the run's sums, averaged over the repeats: gath = the comm stream inside the gathers,\n"
                    "   idle = the comm stream waiting for the compute a gather sends, compute = both slot streams inside the steps\n"
                    "   (overlapped steps add up past the wall). bN = all-gather blocks, LN = B starts N gathers behind A.\n"
                    "   Phase table: a phase = the gather a compute step ends in (o: rmsnorm, qkv, rope, attention; x1: wo + add;\n"
                    "   h: rmsnorm, w1, swiglu; x2: w2 + add; g: final norm, unfold, merger 1; aligner: merger 2; span: the rows).\n"
                    "   With L0 image A's gather of phase p runs beside B's compute of phase p, B's gather of p beside A's of p + 1.\n",
                    repeats);
      }
      struct Arm {
        bool ovl;
        int blocks, lead;
        std::string pattern;  // "": alternating
        int quiet;            // -1: allgather_multi; else allgather_multi_quiet's sleep (ns)
        std::vector<double> wall;
        double gath = 0, idle = 0, comp = 0;
        PhaseMap ph;
        std::string name() const {
          return std::string(ovl ? "ovl" : "seq") + " b" + std::to_string(blocks) + (ovl ? " L" + std::to_string(lead) : "") +
                 (ovl && !pattern.empty() ? " " + pattern : "") + (quiet >= 0 ? " q" + std::to_string(quiet) : "");
        }
      };
      std::vector<std::vector<Img>> pairs;
      for (const std::string& n : sweep_pairs) {
        const size_t plus = n.find('+');
        if (plus == std::string::npos) pairs.push_back({img(n), img(n + "b")});
        else pairs.push_back({img(n.substr(0, plus)), img(n.substr(plus + 1))});
      }
      for (const auto& v : pairs) {
        const std::vector<PairItem> it = items_of(v);
        std::vector<Arm> arms;
        for (int q : sweep_quiet) {
          for (int b : sweep_blocks) arms.push_back({false, b, 0, "", q, {}});
          for (int b : sweep_blocks)
            for (const auto& tu : sweep_turns) arms.push_back({true, b, tu.first, tu.second, q, {}});
        }
        for (int rep = -1; rep < repeats; rep++) {
          for (Arm& a : arms) {
            PairOpts o;
            o.in_flight = a.ovl ? 2 : 1, o.lead = a.lead, o.ag_blocks = a.blocks, o.pattern = a.ovl ? a.pattern : "", o.quiet = a.quiet;
            o.timed = rep >= 0, o.detail = true;
            PairTiming t;
            ring.barrier();
            pair_run(P, it, o, &t);
            if (rep < 0) continue;
            a.wall.push_back(t.wall_ms);
            for (const auto& e : t.phases) {
              PhaseAgg& d = phase(a.ph, e.first);
              d.gathers += e.second.gathers, d.steps += e.second.steps;
              d.gather_ms += e.second.gather_ms, d.idle_ms += e.second.idle_ms, d.compute_ms += e.second.compute_ms;
              a.gath += e.second.gather_ms, a.idle += e.second.idle_ms, a.comp += e.second.compute_ms;
            }
          }
        }
        if (rank != 0) continue;
        const std::string name = v[0].c->name + " + " + v[1].c->name;
        std::printf("-- %s (%s patches)\n", name.c_str(), patches_of(v).c_str());
        std::printf("   %-28s %8s %6s %7s | %8s %8s %8s\n", "arm", "wall", "spr %", "saved", "gath", "idle", "compute");
        const Arm* seq16 = nullptr;  // allgather_multi's seq arm (16 blocks when swept)
        for (const Arm& a : arms)
          if (!a.ovl && a.quiet < 0 && (!seq16 || a.blocks == 16)) seq16 = &a;
        const Arm *ovl0 = nullptr, *best = nullptr;
        for (const Arm& a : arms) {
          const double m = median(a.wall), lo = *std::min_element(a.wall.begin(), a.wall.end()),
                       hi = *std::max_element(a.wall.begin(), a.wall.end());
          const Arm* base = &a;  // the seq arm of the same block count and gather
          for (const Arm& s2 : arms)
            if (!s2.ovl && s2.blocks == a.blocks && s2.quiet == a.quiet) base = &s2;
          const double r = repeats;
          std::printf("   %-28s %8.1f %6.1f %6.1f%% | %8.1f %8.1f %8.1f\n", a.name().c_str(), m, 100.0 * (hi - lo) / m,
                      a.ovl ? 100.0 * (median(base->wall) - m) / median(base->wall) : 0.0, a.gath / r, a.idle / r, a.comp / r);
          if (a.ovl && a.quiet < 0 && a.pattern.empty() && (!ovl0 || (a.blocks == 16 && a.lead == 0))) ovl0 = &a;
          if (a.ovl && (!best || m < median(best->wall))) best = &a;
        }
        if (!ovl0) ovl0 = best;
        if (seq16 && ovl0 && best) {
          std::printf("   phases: %s | %s | %s (best): per gather ms, comm idle ms a run, per step ms\n", seq16->name().c_str(),
                      ovl0->name().c_str(), best->name().c_str());
          std::printf("   %-8s %4s | %7s %7s %7s | %7s %7s %7s | %7s %7s %7s\n", "phase", "n", "g seq", "g ovl", "g best", "i seq",
                      "i ovl", "i best", "c seq", "c ovl", "c best");
          for (const auto& e : seq16->ph) {
            const PhaseAgg& s1 = e.second;
            PhaseAgg z;
            auto find = [&](const Arm* a) -> const PhaseAgg& {
              for (const auto& f : a->ph)
                if (f.first == e.first) return f.second;
              return z;
            };
            const PhaseAgg &o1 = find(ovl0), &b1 = find(best);
            auto per = [](double x, int n) { return n ? x / n : 0.0; };
            const double r = repeats;
            std::printf("   %-8s %4.0f | %7.3f %7.3f %7.3f | %7.1f %7.1f %7.1f | %7.3f %7.3f %7.3f\n", e.first.c_str(),
                        s1.gathers / r, per(s1.gather_ms, s1.gathers), per(o1.gather_ms, o1.gathers), per(b1.gather_ms, b1.gathers),
                        s1.idle_ms / r, o1.idle_ms / r, b1.idle_ms / r, per(s1.compute_ms, s1.steps), per(o1.compute_ms, o1.steps),
                        per(b1.compute_ms, b1.steps));
          }
        }
        if (sweep_phases)  // every arm's phases: per gather ms, comm idle ms a run, per step ms
          for (const Arm& a : arms) {
            std::printf("   phases of %s: %-8s %7s %7s %7s\n", a.name().c_str(), "phase", "g", "i", "c");
            for (const auto& e : a.ph) {
              const PhaseAgg& x = e.second;
              const double r = repeats;
              std::printf("   %*s  %-8s %7.3f %7.1f %7.3f\n", (int)a.name().size() + 10, "", e.first.c_str(),
                          x.gathers ? x.gather_ms / x.gathers : 0.0, x.idle_ms / r, x.steps ? x.compute_ms / x.steps : 0.0);
            }
          }
        std::fflush(stdout);
      }
    }

    // ---- probe (vit_ring_test_probe, the comm test-hooks build): every gather's own split, seq against overlapped, per phase
    if (is_on("probe")) {
#ifndef DSGB10_COMM_TEST_HOOKS
      die("vit_ring_test: the probe test needs vit_ring_test_probe (the comm test-hooks build)");
#else
      CUDA_CHECK(cudaMalloc((void**)&g_probe.rec, (size_t)ProbeBufs::kCap * 6 * 8));
      CUDA_CHECK(cudaMalloc((void**)&g_probe.stamps, (size_t)ProbeBufs::kCap * 8));
      CUDA_CHECK(cudaMalloc((void**)&g_probe.count, 8));
      if (rank == 0)
        std::printf("== probe: each gather's own time, block 0 of the all-gather kernel by globaltimer, rank 0, ms a gather (mean over %d runs\n"
                    "   after one uncounted): start = the comm stream reaching the gather (a one-thread stamp kernel queued before it) to\n"
                    "   the kernel's first instruction; post = to its first post (the copy into the send buffer); wait = to the four\n"
                    "   contributions of its first collective arrived (the peers' posts and the transfer); rest = to its end (the copy-out\n"
                    "   and any further chunk). Arms: seq (one in flight) and ovl at the driver's defaults (lead %d, %d blocks), and ovl\n"
                    "   with the quiet gather at each --probe-quiet sleep (ns)\n",
                    repeats, kOverlapLead, kOverlapGatherBlocks);
      struct SkewAgg {
        std::vector<std::pair<std::string, std::array<double, 6>>> ph;
        double rank_skew[4] = {0, 0, 0, 0}, rank_n = 0;
        int latest[4] = {0, 0, 0, 0};
      };
      struct PArm {
        bool ovl;
        int quiet;
        uint32_t chunk;  // the ring piece (0: the cap)
        int skew_us;
        std::vector<std::pair<std::string, std::array<double, 5>>> ph;  // what -> n, start, post, wait, rest (sums)
        std::vector<double> wall;
        double probe_sum = 0, event_sum = 0;  // the probe's split against the events around the same gathers (the instrument's check)
        SkewAgg sk;
      };
      constexpr double kLineGBs = 24.25;
      for (const std::string& pn : probe_pairs) {
        const std::vector<Img> v{img(pn), img(pn + "b")};
        const std::vector<PairItem> it = items_of(v);
        std::vector<PArm> arms{{false, -1, 0, 0, {}, {}, 0, 0, {}}, {true, -1, 0, 0, {}, {}, 0, 0, {}}};
        for (int q : probe_quiet)
          if (q >= 0) arms.push_back({true, q, 0, 0, {}, {}, 0, 0, {}});
        if (g_ag_chunk > 0) {
          arms.push_back({false, -1, g_ag_chunk, 0, {}, {}, 0, 0, {}});
          arms.push_back({true, -1, g_ag_chunk, 0, {}, {}, 0, 0, {}});
        }
        const size_t control = arms.size();
        if (g_skew_us > 0) arms.push_back({false, -1, 0, g_skew_us, {}, {}, 0, 0, {}});
        for (int rep = -1; rep < repeats; rep++)
          for (PArm& a : arms) {
            std::vector<PairOpts::Probe> pr;
            PairOpts o2;
            o2.in_flight = a.ovl ? 2 : 1, o2.quiet = a.quiet, o2.ag_chunk = a.chunk, o2.timed = true, o2.probe = &pr;
            o2.skew_us = a.skew_us, o2.skew_rank = g_skew_rank;
            PairTiming t;
            ring.barrier();
            pair_run(P, it, o2, &t);
            std::vector<unsigned long long> mine(3 * pr.size()), all(4 * mine.size());
            for (size_t i = 0; i < pr.size(); i++) mine[3 * i] = pr[i].post_ns, mine[3 * i + 1] = pr[i].arrive_ns, mine[3 * i + 2] = pr[i].end_ns;
            ring.allgather_host(mine.data(), all.data(), mine.size() * 8);
            if (rep < 0) continue;
            std::array<std::vector<GatherStamp>, 4> st;
            for (int r = 0; r < 4; r++)
              for (size_t i = 0; i < pr.size(); i++) {
                const unsigned long long* q = &all[(size_t)r * mine.size() + 3 * i];
                st[(size_t)r].push_back({q[0], q[1], q[2]});
              }
            for (int view = 0; view < 4; view++) {
              const std::vector<SkewRow> rows = skew_split(st, view);
              for (size_t g = 0; g < rows.size(); g++) {
                if (!rows[g].valid) continue;
                a.sk.rank_skew[view] += rows[g].skew_ms;
                if (view != 0) continue;
                a.sk.rank_n += 1, a.sk.latest[rows[g].latest]++;
                const uint32_t piece = comm::ag_chunk_bytes((uint32_t)o.cap, a.chunk);
                const double wire = 3.0 * (double)std::min<size_t>(pr[g].bytes, piece) / (kLineGBs * 1e9) * 1e3;
                auto f = std::find_if(a.sk.ph.begin(), a.sk.ph.end(), [&](const auto& e) { return e.first == pr[g].what; });
                if (f == a.sk.ph.end()) a.sk.ph.push_back({pr[g].what, {0, 0, 0, 0, 0, 0}}), f = a.sk.ph.end() - 1;
                f->second[0] += 1, f->second[1] += rows[g].wait_ms, f->second[2] += rows[g].skew_ms, f->second[3] += rows[g].transfer_ms, f->second[4] += wire;
                f->second[5] += rows[g].transfer_ms < 0;
              }
            }
            a.wall.push_back(t.wall_ms);
            a.event_sum += t.gather_ms;
            for (const PairOpts::Probe& x : pr) {
              a.probe_sum += x.start_ms + x.post_ms + x.wait_ms + x.rest_ms;
              auto f = std::find_if(a.ph.begin(), a.ph.end(), [&](const auto& e) { return e.first == x.what; });
              if (f == a.ph.end()) a.ph.push_back({x.what, {0, 0, 0, 0, 0}}), f = a.ph.end() - 1;
              f->second[0] += 1, f->second[1] += x.start_ms, f->second[2] += x.post_ms, f->second[3] += x.wait_ms, f->second[4] += x.rest_ms;
            }
          }
        // the instrument: on every rank and arm, the probe's four parts add up to the events' time around the same gathers within
        // 10 % (the events also hold the stamp kernel and the launch); else the split is not to be read
        int ok = 1, all_ok[4];
        for (const PArm& a : arms) ok &= std::fabs(a.probe_sum - a.event_sum) <= 0.10 * a.event_sum;
        ring.allgather_host(&ok, all_ok, sizeof ok);
        expect(all_ok[0] && all_ok[1] && all_ok[2] && all_ok[3],
               "probe " + pn + ": every rank's probe parts add up to its events' gather time within 10 % (the instrument agrees)");
        if (g_skew_us > 0) {
          const PArm &base = arms[0], &inj = arms[control];
          const double late = g_skew_us * 1e-3, n = std::max(1.0, base.sk.rank_n);
          bool ok_c = true;
          std::string seen;
          for (int r = 0; r < 4; r++) {
            const double d = inj.sk.rank_skew[r] / std::max(1.0, inj.sk.rank_n) - base.sk.rank_skew[r] / n;
            const bool me = r == g_skew_rank;
            ok_c &= me ? d < 0.3 * late : (d > 0.6 * late && d < 1.4 * late);
            seen += " " + std::to_string(r) + ":" + std::to_string((int)std::lround(d * 1e3)) + "us";
          }
          expect(ok_c, "probe " + pn + " control: rank " + std::to_string(g_skew_rank) + " " + std::to_string(g_skew_us) +
                           " us late before every gather: the split shows it in the other ranks' skew (change of the mean skew per rank:" + seen + ")");
        }
        if (rank != 0) continue;
        std::printf("-- %s + %sb\n", pn.c_str(), pn.c_str());
        for (const PArm& a : arms) {
          std::printf("   %s%s%s%s: wall %.1f ms; probe %.1f against events %.1f ms of gathers a run\n", a.ovl ? "ovl" : "seq",
                      a.quiet >= 0 ? (" quiet " + std::to_string(a.quiet) + " ns").c_str() : "",
                      a.chunk ? (" piece " + std::to_string(a.chunk)).c_str() : "", a.skew_us ? (" CONTROL rank " + std::to_string(g_skew_rank) + " +" + std::to_string(a.skew_us) + " us").c_str() : "",
                      median(a.wall), a.probe_sum / repeats, a.event_sum / repeats);
          std::printf("   %-8s %5s | %8s %8s %8s %8s | %8s\n", "phase", "n", "start", "post", "wait", "rest", "sum");
          for (const auto& e : a.ph) {
            const double n = e.second[0];
            const double st0 = e.second[1] / n, po = e.second[2] / n, wa = e.second[3] / n, re = e.second[4] / n;
            std::printf("   %-8s %5.0f | %8.3f %8.3f %8.3f %8.3f | %8.3f\n", e.first.c_str(), n / repeats, st0, po, wa, re, st0 + po + wa + re);
          }
          std::printf("   skew     %5s | %8s %8s %8s %8s | %8s   (rank 0's view; the wait split by probe_skew.h; wire = 3 x the first piece at %.2f GB/s)\n", "n", "wait", "skew", "transfer", "wire",
                      "xfer-wire", kLineGBs);
          for (const auto& e : a.sk.ph) {
            const double n = e.second[0];
            if (n < 1) continue;
            std::printf("   %-8s %5.0f | %8.3f %8.3f %8.3f %8.3f | %8.3f\n", e.first.c_str(), n / repeats, e.second[1] / n, e.second[2] / n, e.second[3] / n, e.second[4] / n,
                        (e.second[3] - e.second[4]) / n);
          }
          const double rn = std::max(1.0, a.sk.rank_n);
          std::printf("   skew by rank (mean ms a gather, the gap to the latest rank): %.3f %.3f %.3f %.3f; the rank that posted last: %.0f%% %.0f%% %.0f%% %.0f%%\n",
                      a.sk.rank_skew[0] / rn, a.sk.rank_skew[1] / rn, a.sk.rank_skew[2] / rn, a.sk.rank_skew[3] / rn, 100.0 * a.sk.latest[0] / rn, 100.0 * a.sk.latest[1] / rn,
                      100.0 * a.sk.latest[2] / rn, 100.0 * a.sk.latest[3] / rn);
        }
        std::fflush(stdout);
      }
      cudaFree(g_probe.rec), cudaFree(g_probe.stamps), cudaFree(g_probe.count);
#endif
    }
  }

  std::printf("rank %d: %s\n", rank, g_fails ? "FAILED" : "passed");
  return g_fails ? 1 : 0;
}
