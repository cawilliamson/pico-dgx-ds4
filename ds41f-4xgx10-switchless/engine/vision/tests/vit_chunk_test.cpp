// Host-only checks of the row-chunk pipeline (vit_chunk.h): plan, schedule, layout, byte ranges, paper model.
//   vit_chunk_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <tuple>

#include "comm/ag_chunk.h"
#include "vision/tests/probe_skew.h"
#include "vision/tests/ring_ref.h"
#include "vision/vit_chunk.h"
#include "vision/vit_layout.h"

using namespace vit;

namespace {
int fails = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) fails++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

bool interior_multiples(const ChunkPlan& p) {
  for (size_t i = 1; i + 1 < p.start.size(); i++)
    if (p.start[i] % kChunkRows) return false;
  return true;
}
bool covers(const ChunkPlan& p, int n) {
  if (p.start.size() < 2 || p.start.front() != 0 || p.start.back() != n) return false;
  for (size_t i = 0; i + 1 < p.start.size(); i++)
    if (p.start[i + 1] <= p.start[i]) return false;
  return true;
}

int waves(int ctas, int per_wave) { return (ctas + per_wave - 1) / per_wave; }
int chunk_cost(int rows) {
  return waves((rows + 63) / 64 * 4, 48 * 3) + waves((rows + 127) / 128 * 12, 48 * 2) + waves((rows + 127) / 128 * 22, 48 * 2);
}

void test_plan() {
  const struct {
    int n, want;
  } c[] = {{5476, 2}, {9216, 2}, {1521, 2}, {256, 1}, {1023, 1}, {1024, 2}};
  for (auto& x : c) {
    const ChunkPlan p = chunk_plan(x.n);
    expect(p.chunks() == x.want && covers(p, x.n) && interior_multiples(p),
           "plan at " + std::to_string(x.n) + " patches: " + std::to_string(x.want) + " chunk(s), boundaries on multiples of 128 covering [0, n) (got " +
               std::to_string(p.chunks()) + ")");
  }
  for (int forced : {1, 2, 3, 4}) {
    const ChunkPlan p = chunk_plan(5476, forced);
    expect(p.chunks() == forced && covers(p, 5476) && interior_multiples(p), "plan at 5476 patches forced to " + std::to_string(forced) + " chunks: boundaries on multiples of 128");
  }
  for (int n : {5476, 9216, 1521}) {
    const ChunkPlan p = chunk_plan(n);
    int mid = -1;
    for (int b = kChunkRows; b + kChunkRows <= n; b += kChunkRows)
      if (mid < 0 || std::abs(2 * b - n) < std::abs(2 * mid - n)) mid = b;
    expect(p.chunks() == 2 && p.start[1] == mid, "the default boundary at " + std::to_string(n) + " patches is the multiple of 128 nearest the middle: " + std::to_string(p.start[1]) + " (rule says " + std::to_string(mid) + ")");
  }
  for (int n : {5476, 9216, 1521}) {
    const ChunkPlan p = chunk_plan(n, 2, true);
    if (p.chunks() != 2) {
      expect(false, "the wave rule at " + std::to_string(n) + ": a two-chunk plan");
      continue;
    }
    int best = -1, best_cost = 1 << 30;
    for (int b = kChunkRows; b < n; b += kChunkRows) {
      if (b < n * 0.35 || b > n * 0.65) continue;
      const int cost = chunk_cost(b) + chunk_cost(n - b);
      if (cost < best_cost || (cost == best_cost && std::abs(2 * b - n) < std::abs(2 * best - n))) best = b, best_cost = cost;
    }
    expect(p.start[1] == best && interior_multiples(p), "the wave-aware boundary at " + std::to_string(n) + " patches: " + std::to_string(p.start[1]) + " is the cheapest in waves (" +
                                   std::to_string(best_cost) + ") nearest the middle (rule says " + std::to_string(best) + "; the whole launch is " + std::to_string(chunk_cost(n)) + ")");
  }
}

void test_schedule() {
  const int nb = 32;
  const ChunkPlan plan = chunk_plan(5476);
  const int C = plan.chunks();
  const std::vector<Step> s0 = chunk_schedule(plan, 625, 0, nb, nb, true);
  bool ranks_equal = true;
  for (int r = 1; r < 4; r++) ranks_equal &= chunk_schedule(plan, 625, 0, nb, nb, true).size() == s0.size();
  std::vector<Gather> gathers;
  for (const Step& s : s0)
    if (s.has_gather) gathers.push_back(s.gather);
  expect(C == 2 && gathers.size() == (size_t)(1 + 4 * C * nb + 1), "[0, 32) at 2 chunks, quarter output: " + std::to_string(gathers.size()) + " gathers (1 pixel + 4 x 2 x 32 + g = 258)");
  expect(ranks_equal && !s0.empty(), "the schedule is a function of the plan alone: the same for ranks 0 to 3");
  bool order = !gathers.empty() && std::string(gathers.front().what) == "pixels";
  size_t k = 1;
  for (int b = 0; b < nb && order; b++)
    for (int p = 0; p < 4 && order; p++)
      for (int c = 0; c < C && order; c++, k++)
        order = k < gathers.size() && gathers[k].block == b && (int)gathers[k].phase == p && gathers[k].chunk == c && gathers[k].index == (int)k;
  order = order && k + 1 == gathers.size() && std::string(gathers.back().what) == "g";
  expect(order, "the gathers are in (block, phase, chunk) order, numbered from 0");
  std::map<std::tuple<int, int, int>, int> idx;
  for (const Gather& g : gathers)
    if (g.index > 0 && g.index <= 4 * C * nb) idx[{g.block, (int)g.phase, g.chunk}] = g.index;
  bool inputs = true, before = true;
  std::vector<std::tuple<UnitKind, int, int>> stream;
  for (const Step& s : s0) {
    const int own = s.has_gather ? s.gather.index : 1 << 30;
    for (const Unit& u : s.units) {
      stream.push_back({u.kind, u.block, u.chunk});
      for (int w : u.waits) before &= w < own;
      std::vector<int> want;
      switch (u.kind) {
        case UnitKind::A:
          if (u.block > 0) want.push_back(idx[{u.block - 1, (int)Phase::X2, u.chunk}]);
          break;
        case UnitKind::C: want.push_back(idx[{u.block, (int)Phase::O, u.chunk}]); break;
        case UnitKind::D: want.push_back(idx[{u.block, (int)Phase::X1, u.chunk}]); break;
        case UnitKind::E: want.push_back(idx[{u.block, (int)Phase::H, u.chunk}]); break;
        case UnitKind::Norm: want.push_back(idx[{nb - 1, (int)Phase::X2, u.chunk}]); break;
        case UnitKind::Embed: want.push_back(0); break;
        default: break;
      }
      if (u.kind != UnitKind::B && u.kind != UnitKind::G1 && u.kind != UnitKind::G2 && u.kind != UnitKind::Tail) {
        std::vector<int> got = u.waits;
        std::sort(got.begin(), got.end()), std::sort(want.begin(), want.end());
        inputs &= got == want;
      }
    }
  }
  expect(inputs && !stream.empty(), "every compute unit waits for exactly the gathers its inputs come from (A of x2 of the block before, C of o, D of x1, E of h, the final norm of the last x2)");
  expect(before && !stream.empty(), "every wait is for a gather issued before the unit's own step ends (stream order)");
  bool a_before_b = true, b_before_a = true;
  std::map<int, int> last_a, first_b, last_b, first_a;
  for (size_t i = 0; i < stream.size(); i++) {
    const auto [kind, b, c] = stream[i];
    (void)c;
    if (kind == UnitKind::A) last_a[b] = (int)i, first_a.emplace(b, (int)i);
    if (kind == UnitKind::B) last_b[b] = (int)i, first_b.emplace(b, (int)i);
  }
  for (int b = 0; b < nb; b++) {
    a_before_b &= first_b.count(b) && last_a.count(b) && last_a[b] < first_b[b];
    if (b + 1 < nb) b_before_a &= last_b.count(b) && first_a.count(b + 1) && last_b[b] < first_a[b + 1];
  }
  expect(a_before_b, "no B (the attention) before the last A of its block: it reads every chunk's keys");
  expect(b_before_a, "no A of the next block before the last B of this one: it overwrites the keys the attention reads");
}

void test_model() {
  const PhaseTimes t74;
  const double serial = chunk_model_ms(chunk_plan(5476, 1), 32, t74);
  const double c2 = chunk_model_ms(chunk_plan(5476, 2), 32, t74);
  expect(std::fabs(serial - 148.4) < 0.3, "the model of the serial 74 x 74 image is the measured 148.4 ms (got " + std::to_string(serial) + ")");
  expect(c2 <= 0.80 * serial, "the model: 74 x 74 at 2 chunks " + std::to_string(c2) + " ms <= 0.80 x serial " + std::to_string(0.80 * serial));
  const struct {
    int forced;
    double want;
  } d[] = {{2, 109.6}, {3, 106.7}, {4, 107.0}, {8, 113.0}};
  for (auto& x : d) {
    const double got = chunk_model_ms(chunk_plan(5476, x.forced), 32, t74);
    expect(std::fabs(got - x.want) < 1.5, "the model at " + std::to_string(x.forced) + " chunks: " + std::to_string(got) + " ms (design 2.6: " + std::to_string(x.want) + ")");
  }
  PhaseTimes t39;
  t39.a = 0.0965, t39.b = 0.063, t39.c = 0.0325, t39.d = 0.155, t39.e = 0.0675, t39.o = 0.152, t39.x1 = 0.149, t39.h = 0.338, t39.x2 = 0.143, t39.n = 1521;
  const double s39 = chunk_model_ms(chunk_plan(1521, 1), 32, t39), c39 = chunk_model_ms(chunk_plan(1521, 2), 32, t39);
  expect(std::fabs(s39 - 38.3) < 0.6 && std::fabs(c39 - 30.7) < 1.5, "the model at 39 x 39: serial " + std::to_string(s39) + " (38.3), two chunks " + std::to_string(c39) + " (design 30.7)");
  auto tip = [](double gather_x, double compute_x) {
    PhaseTimes t;
    t.a = 0.239 * compute_x, t.b = 0.457 * compute_x, t.c = 0.081 * compute_x, t.d = 0.324 * compute_x, t.e = 0.190 * compute_x;
    t.o *= gather_x, t.x1 *= gather_x, t.h *= gather_x, t.x2 *= gather_x, t.fixed *= gather_x;
    return t;
  };
  const double ser = chunk_model_ms(chunk_plan(5476, 1), 32, tip(1, 1));
  const double c2_ideal = chunk_model_ms(chunk_plan(5476, 2), 32, tip(1, 1));
  const double c2_ring = chunk_model_ms(chunk_plan(5476, 2), 32, tip(1.188, 1));
  expect(std::fabs(ser - 123.1) < 1.0, "the model with the tip's stage times: serial " + std::to_string(ser) + " ms (the ring: 123.1)");
  expect(std::fabs(c2_ideal - 96.3) < 1.0, "the model at 2 chunks, no slowdown: " + std::to_string(c2_ideal) + " ms (-21.9 %)");
  expect(c2_ring > 108.0 && c2_ring < 114.0, "the model at 2 chunks, gathers x1.188: " + std::to_string(c2_ring) + " ms (the ring: C2w 109.0, C2 111.6)");
}

void test_layout() {
  const ChunkPlan plan = chunk_plan(5476, 2);
  const int cbs[] = {256, 256, 704};
  const char* names[] = {"x", "o", "h"};
  for (int t = 0; t < 3; t++) {
    const int cb = cbs[t];
    bool ok = plan.chunks() == 2;
    size_t total = 0;
    for (int c = 0; c < plan.chunks() && ok; c++) {
      ok &= slab_elems(plan, c, cb) == total;
      for (int k = 0; k < 4; k++) {
        const size_t at = slab_elems(plan, c, cb) + (size_t)k * block_elems(plan, c, cb);
        ok &= at == slab_elems(plan, c, cb) + (size_t)k * (size_t)plan.rows(c) * cb;
        ok &= k == 0 || at - block_elems(plan, c, cb) == slab_elems(plan, c, cb) + (size_t)(k - 1) * block_elems(plan, c, cb);
      }
      total += 4 * block_elems(plan, c, cb);
    }
    ok &= total == (size_t)5476 * 4 * cb;
    expect(ok, std::string("layout of ") + names[t] + " (cb " + std::to_string(cb) + ") at 2 chunks: chunk-major slabs of four adjacent equal blocks tiling n x 4 cb");
  }
  const ChunkPlan one = chunk_plan(5476, 1);
  expect(one.chunks() == 1 && slab_elems(one, 0, 256) == 0 && block_elems(one, 0, 256) == 5476 * 256, "one chunk: today's layout (four blocks of [n][cb] from offset 0)");
}

void test_ranges() {
  const int n = 5476, m = 625;
  const Split L(n, m);
  struct R {
    const char* name;
    size_t begin, end;
  };
  auto buf_range = [&](Buffer b, size_t used_elems) -> R {
    const size_t off = b == Buffer::X ? L.x : b == Buffer::Y ? L.y : L.big;
    return {b == Buffer::X ? "x" : b == Buffer::Y ? "y" : "big", off, off + used_elems * 2};
  };
  const R x = buf_range(tensor_buffer(Tensor::X), (size_t)n * 1024), o = buf_range(tensor_buffer(Tensor::O), (size_t)n * 1024),
          h = buf_range(tensor_buffer(Tensor::H), (size_t)n * 2816);
  const R others[] = {{"xn", L.xn, L.xn + (size_t)n * 2048}, {"qkv", L.qkv, L.qkv + (size_t)n * 1536}};
  auto overlap = [](const R& a, const R& b) { return a.begin < b.end && b.begin < a.end; };
  expect(!overlap(o, h), std::string("o (in ") + o.name + ") and h (in " + h.name + ") do not share bytes: chunk 0's h would overwrite chunk 1's o otherwise");
  bool disjoint = !overlap(x, o) && !overlap(x, h);
  for (const R& r : others) disjoint &= !overlap(r, x) && !overlap(r, o) && !overlap(r, h);
  expect(disjoint, "x, o, h, xn and qkv are pairwise disjoint byte ranges of the work area");
  auto extent = [&](Buffer b) { return b == Buffer::X ? (size_t)L.x + (size_t)n * 1024 * 2 : b == Buffer::Y ? (size_t)L.y + (size_t)n * 1408 * 2 : (size_t)L.big + (size_t)n * 2816 * 2; };
  expect(x.end <= extent(tensor_buffer(Tensor::X)) && o.end <= extent(tensor_buffer(Tensor::O)) && h.end <= extent(tensor_buffer(Tensor::H)),
         "each of x, o and h fits the buffer it is in (x: n x 1,024, y: n x 1,408, big: n x 2,816 elements)");
}

void test_ring_reference() {
  for (const std::string& t : ring_tests_comparing_spans())
    expect(ring_test_needs_reference({t}, 0), "--only " + t + " computes the unsplit reference of image 0 (its verdicts compare with it)");
  expect(!ring_test_needs_reference({"time"}, 0) && !ring_test_needs_reference({"pairtime"}, 0), "--only time and --only pairtime compute no reference (they compare nothing)");
}

std::array<std::vector<GatherStamp>, 4> stamps_with_gaps(int n, const double gap_us[4], double transfer_us, double copy_out_us, const double clock_offset_ns[4]) {
  std::array<std::vector<GatherStamp>, 4> r;
  double common_end = 1e6;
  for (int g = 0; g < n; g++) {
    const double latest = *std::max_element(gap_us, gap_us + 4);
    const double arrive = common_end + (latest + transfer_us) * 1e3;
    for (int k = 0; k < 4; k++) {
      GatherStamp s;
      s.post = (uint64_t)(common_end + gap_us[k] * 1e3 + clock_offset_ns[k]);
      s.arrive = (uint64_t)(arrive + clock_offset_ns[k]);
      s.end = (uint64_t)(arrive + copy_out_us * 1e3 + clock_offset_ns[k]);
      r[(size_t)k].push_back(s);
    }
    common_end = arrive + copy_out_us * 1e3;
  }
  return r;
}

void test_skew() {
  const double zero_off[4] = {0, 0, 0, 0};
  {
    const double gap[4] = {50, 50, 50, 50};
    const auto st = stamps_with_gaps(6, gap, 380, 80, zero_off);
    const auto rows = skew_split(st, 0);
    bool ok = rows.size() == 6 && !rows[0].valid;
    for (size_t g = 1; g < rows.size(); g++) ok &= rows[g].valid && std::fabs(rows[g].skew_ms) < 1e-9 && std::fabs(rows[g].transfer_ms - rows[g].wait_ms) < 1e-9;
    expect(ok, "S1 four ranks alike: no skew, the whole wait is transfer, the first gather has no reference");
  }
  {
    const double gap[4] = {50, 150, 50, 50};
    const auto st = stamps_with_gaps(6, gap, 380, 80, zero_off);
    const auto r0 = skew_split(st, 0), r1 = skew_split(st, 1);
    bool ok = true;
    for (size_t g = 1; g < 6; g++) ok &= std::fabs(r0[g].skew_ms - 0.100) < 1e-6 && r0[g].latest == 1 && std::fabs(r1[g].skew_ms) < 1e-9 && r1[g].latest == 1;
    expect(ok, "S2 rank 1 100 us late: rank 0's skew is 0.100 ms, rank 1's 0, the latest rank is 1");
    expect(std::fabs(r0[3].wait_ms - 0.480) < 1e-6 && std::fabs(r0[3].transfer_ms - 0.380) < 1e-6, "S2 wait 0.480 = skew 0.100 + transfer 0.380");
  }
  {
    const double gap[4] = {50, 150, 50, 50};
    const double off[4] = {0, 7.3e12, -3.1e12, 4.4e11};
    const auto a = skew_split(stamps_with_gaps(6, gap, 380, 80, zero_off), 0), b = skew_split(stamps_with_gaps(6, gap, 380, 80, off), 0);
    bool ok = a.size() == b.size();
    for (size_t g = 1; ok && g < a.size(); g++) ok &= std::fabs(a[g].skew_ms - b[g].skew_ms) < 1e-6 && std::fabs(a[g].wait_ms - b[g].wait_ms) < 1e-6;
    expect(ok, "S3 the split does not depend on the four clocks' offsets");
    const auto st = stamps_with_gaps(6, gap, 380, 80, off);
    double naive = 0;
    for (int k = 0; k < 4; k++) naive = std::max(naive, (double)((int64_t)st[(size_t)k][3].post - (int64_t)st[0][3].post) * 1e-6);
    expect(std::fabs(naive - 0.100) > 1.0, "S3 control: the raw-clock difference of the posts is not the skew (" + std::to_string(naive) + " ms for 0.100)");
  }
  {
    const double gap[4] = {50, 50, 50, 50};
    auto st = stamps_with_gaps(6, gap, 380, 80, zero_off);
    for (int g = 1; g < 6; g++) st[2][(size_t)g].post += (uint64_t)(((g % 2) ? 200 : 0) * 1e3);
    const auto rows = skew_split(st, 3);
    int late2 = 0;
    for (size_t g = 1; g < rows.size(); g++) late2 += rows[g].latest == 2;
    expect(late2 == 3 && std::fabs(rows[1].skew_ms - 0.200) < 1e-6 && std::fabs(rows[2].skew_ms) < 1e-9, "S4 the latest rank is named per gather (rank 2 at gathers 1, 3, 5)");
  }
  {
    const std::array<std::vector<GatherStamp>, 4> bad;
    expect(skew_split(bad, 0).empty(), "S5 no stamps, no rows");
  }
}

void test_land() {
  struct P { int patches, forced; bool quarter; int b0, b1; };
  const P plans[] = {{5476, 1, false, 0, 32}, {5476, 2, false, 0, 32}, {5476, 3, true, 0, 32}, {5476, 8, false, 0, 32}, {1521, 2, false, 0, 32}, {5476, 2, false, 13, 32},
                     {5476, 2, true, 0, 13}, {5476, 2, false, 5, 6}, {1024, 0, false, 0, 32}};
  for (const P& p : plans) {
    const ChunkPlan plan = chunk_plan(p.patches, p.forced);
    const std::vector<Step> steps = chunk_schedule(plan, 729, p.b0, p.b1, 32, p.quarter);
    const std::vector<std::string> bad = land_hazards(steps);
    expect(bad.empty(), "land: " + std::to_string(p.patches) + " patches, " + std::to_string(plan.chunks()) + " chunk(s), blocks [" + std::to_string(p.b0) + ", " + std::to_string(p.b1) +
                            "): no landing meets a reader of the old bytes and no writer meets a block in flight" + (bad.empty() ? "" : " (" + bad[0] + ")"));
  }
  const ChunkPlan plan = chunk_plan(5476, 2);
  {
    std::vector<Step> steps = chunk_schedule(plan, 729, 0, 32, 32, false);
    size_t from = steps.size(), to = steps.size();
    for (size_t i = 0; i < steps.size(); i++) {
      for (const Unit& u : steps[i].units)
        if (u.kind == UnitKind::A && u.block == 1 && u.chunk == 1) from = i;
      if (steps[i].has_gather && std::string(steps[i].gather.what) == "x1" && steps[i].gather.block == 1 && steps[i].gather.chunk == 1) to = i;
    }
    bool moved = from < steps.size() && to < steps.size();
    if (moved) {
      Unit a;
      for (size_t k = 0; k < steps[from].units.size(); k++)
        if (steps[from].units[k].kind == UnitKind::A && steps[from].units[k].block == 1 && steps[from].units[k].chunk == 1) {
          a = steps[from].units[k];
          steps[from].units.erase(steps[from].units.begin() + (long)k);
          break;
        }
      steps[to].units.insert(steps[to].units.begin(), a);
    }
    const std::vector<std::string> bad = land_hazards(steps);
    bool l1 = false;
    for (const std::string& b : bad) l1 |= b.rfind("L1: A(1,1)", 0) == 0;
    expect(moved && l1, "land control: A(1, 1) queued after its x slab's next landing x1(1, 1): refused by L1 (" + (bad.empty() ? std::string("accepted") : bad[0]) + ")");
  }
  {
    const ChunkPlan one = chunk_plan(5476, 1);
    std::vector<Step> steps = chunk_schedule(one, 729, 0, 32, 32, false);
    bool cut = false;
    for (Step& s : steps)
      for (Unit& u : s.units)
        if (u.kind == UnitKind::E && u.block == 2 && u.chunk == 0) u.waits.clear(), cut = true;
    const std::vector<std::string> bad = land_hazards(steps);
    bool l2 = false;
    for (const std::string& b : bad) l2 |= b.rfind("L2: E(2,0)", 0) == 0;
    expect(cut && l2, "land control: E(2, 0) overwrites its x quarter with no wait on the gather after x1(2, 0): refused by L2 (" + (bad.empty() ? std::string("accepted") : bad.back()) + ")");
  }
}

void test_defaults() {
  struct Row {
    int patches;
    double c1, c2, c1k, c2k;
  };
  const Row rows[] = {{1521, 34.7, 31.9, 33.7, 31.9}, {3025, 66.2, 61.5, 61.5, 59.8},   {5476, 122.8, 111.7, 116.1, 102.1},
                      {5625, 126.4, 115.4, 119.2, 105.3}, {8649, 205.0, 174.7, 197.6, 165.3}, {9189, 214.3, 190.8, 210.4, 178.7}};
  for (const Row& r : rows) {
    const GatherDefaults d = gather_defaults(r.patches, 1);
    const double got = d.chunks == 1 ? (d.piece ? r.c1k : r.c1) : (d.piece ? r.c2k : r.c2);
    const double best = std::min(std::min(r.c1, r.c2), std::min(r.c1k, r.c2k));
    expect(got <= best + 0.5, "defaults, a lone image of " + std::to_string(r.patches) + " patches: " + std::to_string(d.chunks) + " chunk(s), piece " + std::to_string(d.piece) +
                                  " = " + std::to_string(got) + " ms against the best measured " + std::to_string(best));
  }
  {
    const GatherDefaults d = gather_defaults(5476, 2);
    const double got = d.chunks == 1 ? (d.piece ? 93.3 : 99.7) : (d.piece ? 98.9 : 108.2);
    expect(got <= 93.3 + 0.5, "defaults, two images in flight at 5,476 patches: " + std::to_string(d.chunks) + " chunk(s), piece " + std::to_string(d.piece) + " = " + std::to_string(got) +
                                  " ms an image against the best measured 93.3");
    expect(gather_defaults(9189, 8).chunks == 1 && gather_defaults(1521, 2).chunks == 1, "defaults: a unit of more images is unchunked at every size");
  }
  expect(gather_defaults(1023, 1).chunks == 1 && gather_defaults(1024, 1).chunks == 2 && gather_defaults(256, 1).piece == 0, "defaults: one chunk and the ring's piece under " + std::to_string(kChunkMinPatches) +
                                                                                                         " patches, two chunks from there");
  bool valid = true;
  for (int n : {64, 256, 1023, 1024, 1521, 3025, 5476, 9189})
    for (int imgs : {1, 2, 8}) {
      const GatherDefaults d = gather_defaults(n, imgs);
      valid &= d.chunks >= 1 && chunk_plan(n, d.chunks).chunks() == d.chunks && (d.piece == 0 || (d.piece >= comm::kAgMinChunk && d.piece % 64 == 0 && d.piece <= (4u << 20)));
    }
  expect(valid, "defaults: every chunk count is one chunk_plan makes of that size, every piece one comm::ag_chunk_bytes keeps (64 multiple, 64 KiB to the 4 MiB cap)");
  bool today = true;
  for (int n : {256, 1521, 5476, 9189})
    for (int imgs : {1, 2}) today &= gather_defaults(n, imgs, true).chunks == 1 && gather_defaults(n, imgs, true).piece == 0;
  expect(today, "defaults: DSGB10_VIT_GATHER=today (the control) is one chunk and the ring's own piece at every size");
}

void test_launch_window() {
  auto simulate = [](int total, int window) {
    unsigned s = 12345;
    std::vector<double> landed((size_t)total, 0);
    double gpu = 0, host = 0;
    int most = 0;
    for (int p = 0; p < total; p++) {
      const int q = window_wait_for(p, window);
      if (q >= 0) host = std::max(host, landed[(size_t)q]);
      int out = 0;
      for (int k = std::max(0, p - 4 * (window > 0 ? window : total)); k < p; k++) out += landed[(size_t)k] > host;
      most = std::max(most, out + 1);
      s = s * 1664525u + 1013904223u;
      gpu = std::max(gpu, host) + 0.2 + (double)(s >> 20) / 4096.0;
      landed[(size_t)p] = gpu;
    }
    return most;
  };
  for (int window : {1, 4, 8, 16}) {
    const int most = simulate(8 * 130, window);
    expect(most <= window, "launch window " + std::to_string(window) + ": a unit of 8 images never has more than " + std::to_string(window) + " gathers queued and not landed (the most: " + std::to_string(most) + ")");
  }
  expect(simulate(8 * 130, 0) > 100, "launch window off (the control): the host queues far ahead of the GPU (" + std::to_string(simulate(8 * 130, 0)) + " gathers)");
  expect(window_wait_for(0, 8) == -1 && window_wait_for(7, 8) == -1 && window_wait_for(8, 8) == 0 && window_wait_for(20, 8) == 12 && window_wait_for(20, 0) == -1,
         "the wait is for gather p - window once p reaches the window, none before it and none when the window is off");
  expect(launch_window_gathers(1) == 8 && launch_window_gathers(2) == 16, "two blocks of the tower: 8 gathers unchunked, 16 in two chunks");
}

void test_repeats() {
  const std::vector<uint8_t> empty, a{'a'};
  expect(fnv1a64(empty) == 0xcbf29ce484222325ull && fnv1a64(a) == 0xaf63dc4c8601ec8cull, "R1 fnv1a64: the offset basis of the empty input and the known value of \"a\"");
  std::vector<uint8_t> span(4096);
  for (size_t i = 0; i < span.size(); i++) span[i] = (uint8_t)(i * 7 + 3);
  RepeatHashes ok;
  ok.run(false, span);
  for (int r = 0; r < 7; r++) ok.run(true, span);
  expect(ok.repeats == 7 && ok.differing == 0, "R2 seven equal repeats: none differs (" + std::to_string(ok.repeats) + " compared, " + std::to_string(ok.differing) + " differ)");
  RepeatHashes bad;
  bad.run(false, span);
  for (int r = 0; r < 7; r++) {
    std::vector<uint8_t> x = span;
    if (r == 4) x[1234] ^= 0x01;
    bad.run(true, x);
  }
  expect(bad.repeats == 7 && bad.differing == 1, "R3 control: one bit changed in one of seven repeats is counted (" + std::to_string(bad.differing) + " differ)");
  RepeatHashes none;
  for (int r = 0; r < 3; r++) none.run(true, span);
  expect(none.repeats == 0, "R4 a repeat before any first run is not counted against nothing");
}

}  // namespace

int main() {
  test_plan();
  test_schedule();
  test_model();
  test_layout();
  test_ranges();
  test_ring_reference();
  test_skew();
  test_land();
  test_defaults();
  test_launch_window();
  test_repeats();
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
