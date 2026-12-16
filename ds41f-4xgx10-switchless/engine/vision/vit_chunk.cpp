// The row-chunk plan, its schedule, layout and paper model (vit_chunk.h). Host only.
#include "vision/vit_chunk.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>

namespace vit {
namespace {

// The waves a chunk of `rows` takes in the three large kernels, at the CTAs they put on an SM (read from
// the launch shapes, not measured): what a boundary is chosen by.
int waves(int ctas, int per_wave) { return (ctas + per_wave - 1) / per_wave; }
int chunk_cost(int rows) {
  return waves((rows + 63) / 64 * 4, 48 * 3) + waves((rows + 127) / 128 * 12, 48 * 2) + waves((rows + 127) / 128 * 22, 48 * 2);
}

}  // namespace

ChunkPlan chunk_plan(int n, int forced, bool wave_aware) {
  int C = forced > 0 ? forced : (n >= kChunkMinPatches ? 2 : 1);
  if (n < 2 * kChunkRows) C = 1;
  ChunkPlan p;
  p.start = {0};
  if (C == 2) {
    int best = -1, best_cost = 1 << 30;
    for (int b = kChunkRows; b + kChunkRows <= n; b += kChunkRows) {
      if (wave_aware && (b < n * 0.35 || b > n * 0.65)) continue;
      const int cost = wave_aware ? chunk_cost(b) + chunk_cost(n - b) : 0;
      if (cost < best_cost || (cost == best_cost && std::abs(2 * b - n) < std::abs(2 * best - n))) best = b, best_cost = cost;
    }
    if (best < 0) best = kChunkRows;
    p.start.push_back(best);
  } else if (C > 2) {
    for (int k = 1; k < C; k++) {
      int b = (int)std::lround((double)n * k / C / kChunkRows) * kChunkRows;
      if (b <= p.start.back()) b = p.start.back() + kChunkRows;
      if (b >= n) break;
      p.start.push_back(b);
    }
  }
  p.start.push_back(n);
  return p;
}

const char* phase_name(Phase p) {
  switch (p) {
    case Phase::O: return "o";
    case Phase::X1: return "x1";
    case Phase::H: return "h";
    case Phase::X2: return "x2";
  }
  return "?";
}

std::vector<Step> chunk_schedule(const ChunkPlan& plan, int merged, int b0, int b1, int nblocks, bool quarter_span) {
  std::vector<Step> out;
  const int C = plan.chunks();
  const bool starts = b0 == 0, ends = b1 == nblocks;
  int idx = 0;
  if (starts) {
    Step s;
    s.has_gather = true;
    s.gather = Gather{idx++, "pixels", 0, 0, Phase::O, 0};
    out.push_back(s);
  }
  const int pix = starts ? 1 : 0;
  auto at = [&](int block, Phase ph, int c) { return pix + 4 * C * (block - b0) + (int)ph * C + c; };
  const size_t cbs[4] = {256, 256, 704, 256};
  for (int b = b0; b < b1; b++) {
    for (int ph = 0; ph < 4; ph++) {
      for (int c = 0; c < C; c++) {
        Step s;
        if (ph == 0 && c == 0) {
          if (starts && b == b0)
            for (int e = 0; e < C; e++) s.units.push_back({UnitKind::Embed, b, e, {0}});
          for (int e = 0; e < C; e++) {
            Unit u{UnitKind::A, b, e, {}};
            if (b > b0) u.waits.push_back(at(b - 1, Phase::X2, e));
            s.units.push_back(u);
          }
        }
        switch ((Phase)ph) {
          case Phase::O: s.units.push_back({UnitKind::B, b, c, {}}); break;
          case Phase::X1: s.units.push_back({UnitKind::C, b, c, {at(b, Phase::O, c)}}); break;
          case Phase::H: s.units.push_back({UnitKind::D, b, c, {at(b, Phase::X1, c)}}); break;
          case Phase::X2: s.units.push_back({UnitKind::E, b, c, {at(b, Phase::H, c)}}); break;
        }
        s.has_gather = true;
        s.gather = Gather{at(b, (Phase)ph, c), phase_name((Phase)ph), b, c, (Phase)ph, (size_t)plan.rows(c) * cbs[ph]};
        out.push_back(s);
      }
    }
  }
  if (ends) {
    Step g;
    for (int c = 0; c < C; c++) g.units.push_back({UnitKind::Norm, b1 - 1, c, {at(b1 - 1, Phase::X2, c)}});
    g.units.push_back({UnitKind::G1, b1 - 1, 0, {}});
    g.has_gather = true;
    const int gi = pix + 4 * C * (b1 - b0);
    g.gather = Gather{gi, "g", b1 - 1, 0, Phase::X2, (size_t)merged * 1280};
    out.push_back(g);
    Step h;
    h.units.push_back({UnitKind::G2, b1 - 1, 0, {gi}});
    if (!quarter_span) {
      h.has_gather = true;
      h.gather = Gather{gi + 1, "aligner", b1 - 1, 0, Phase::X2, (size_t)merged * 1280};
    }
    out.push_back(h);
    if (!quarter_span) {
      Step t;
      t.units.push_back({UnitKind::Tail, b1 - 1, 0, {gi + 1}});
      out.push_back(t);
    }
  }
  return out;
}

int window_wait_for(int issued, int window) { return window > 0 && issued >= window ? issued - window : -1; }

GatherDefaults gather_defaults(int patches, int images_in_flight, bool today) {
  if (today) return {1, 0};
  // under kChunkMinPatches nothing was measured: one chunk and the ring's own piece; from there 1 MiB pieces
  const uint32_t piece = patches >= kChunkMinPatches ? kGatherPiece : 0;
  const int chunks = images_in_flight >= 2 ? 1 : chunk_plan(patches).chunks();
  return {chunks, piece};
}

namespace {
struct Slab {
  Buffer b;
  int chunk;
  bool operator<(const Slab& o) const { return b != o.b ? b < o.b : chunk < o.chunk; }
};
bool landing_slab(const Gather& g, Slab* out) {
  const std::string w = g.what;
  if (w == "o") *out = {Buffer::Y, g.chunk};
  else if (w == "x1" || w == "x2") *out = {Buffer::X, g.chunk};
  else if (w == "h") *out = {Buffer::Big, g.chunk};
  else return false;
  return true;
}
const char* slab_name(Buffer b) { return b == Buffer::X ? "x" : b == Buffer::Y ? "y" : "big"; }
}  // namespace

std::vector<std::string> land_hazards(const std::vector<Step>& steps) {
  std::vector<std::string> bad;
  std::map<Slab, std::vector<std::pair<int, int>>> lands;
  std::map<int, Slab> slab_of;  // gather index -> its slab
  for (size_t i = 0; i < steps.size(); i++) {
    Slab sl;
    if (steps[i].has_gather && landing_slab(steps[i].gather, &sl)) lands[sl].push_back({steps[i].gather.index, (int)i}), slab_of[steps[i].gather.index] = sl;
  }
  auto name = [](const Unit& u) {
    static const char* k[] = {"Embed", "A", "B", "C", "D", "E", "Norm", "G1", "G2", "Tail"};
    return std::string(k[(int)u.kind]) + "(" + std::to_string(u.block) + "," + std::to_string(u.chunk) + ")";
  };
  int run_wait = -1;
  for (size_t j = 0; j < steps.size(); j++)
    for (const Unit& u : steps[j].units) {
      for (int w : u.waits) run_wait = std::max(run_wait, w);
      Slab rd, wr;
      bool reads = false, writes = false;
      switch (u.kind) {
        case UnitKind::A: rd = {Buffer::X, u.chunk}, reads = true; break;
        case UnitKind::B: wr = {Buffer::Y, u.chunk}, writes = true; break;
        case UnitKind::C: rd = {Buffer::Y, u.chunk}, reads = true, wr = {Buffer::X, u.chunk}, writes = true; break;
        case UnitKind::D: rd = {Buffer::X, u.chunk}, reads = true, wr = {Buffer::Big, u.chunk}, writes = true; break;
        case UnitKind::E: rd = {Buffer::Big, u.chunk}, reads = true, wr = {Buffer::X, u.chunk}, writes = true; break;
        default: break;
      }
      if (reads) {
        int version = -1;
        for (int w : u.waits) {
          auto f = slab_of.find(w);
          if (f != slab_of.end() && !(f->second < rd) && !(rd < f->second)) version = std::max(version, w);
        }
        for (const auto& l : lands[rd])
          if (l.first > version) {
            if ((int)j >= l.second)
              bad.push_back("L1: " + name(u) + " (step " + std::to_string(j) + ") reads " + slab_name(rd.b) + " slab " + std::to_string(rd.chunk) + " whole, where gather " +
                            std::to_string(l.first) + " (the step " + std::to_string(l.second) + ") lands the next bytes");
            break;
          }
      }
      if (writes) {
        int last = -1;
        for (const auto& l : lands[wr])
          if (l.second < (int)j) last = std::max(last, l.first);
        if (last >= 0 && run_wait < last + 1)
          bad.push_back("L2: " + name(u) + " (step " + std::to_string(j) + ") writes its quarter of " + slab_name(wr.b) + " slab " + std::to_string(wr.chunk) +
                        " that gather " + std::to_string(last) + " sent, having waited for no gather after it (the last it waited for: " + std::to_string(run_wait) + ")");
      }
    }
  return bad;
}

Buffer tensor_buffer(Tensor t) {
  switch (t) {
    case Tensor::X: return Buffer::X;
    case Tensor::O: return Buffer::Y;
    case Tensor::H: return Buffer::Big;
  }
  return Buffer::X;
}

double chunk_model_ms(const ChunkPlan& plan, int nblocks, const PhaseTimes& t) {
  const int n = plan.n();
  const double scale = (double)n / t.n;
  const std::vector<Step> steps = chunk_schedule(plan, 0, 0, nblocks, nblocks, true);
  std::map<int, double> landed;
  double tc = 0, tw = 0;
  for (const Step& s : steps) {
    for (const Unit& u : s.units) {
      double stage = 0;
      switch (u.kind) {
        case UnitKind::A: stage = t.a; break;
        case UnitKind::B: stage = t.b; break;
        case UnitKind::C: stage = t.c; break;
        case UnitKind::D: stage = t.d; break;
        case UnitKind::E: stage = t.e; break;
        default: break;
      }
      if (stage == 0) continue;
      for (int w : u.waits) tc = std::max(tc, landed[w]);
      tc += stage * scale * plan.rows(u.chunk) / n;
    }
    if (!s.has_gather) continue;
    const std::string what = s.gather.what;
    double g = 0;
    if (what == "o") g = t.o;
    else if (what == "x1") g = t.x1;
    else if (what == "h") g = t.h;
    else if (what == "x2") g = t.x2;
    else {
      landed[s.gather.index] = 0;
      continue;
    }
    const double f = (double)plan.rows(s.gather.chunk) / n;
    tw = std::max(tw, tc) + t.fixed + f * (g * scale - t.fixed);
    landed[s.gather.index] = tw;
  }
  return std::max(tc, tw);
}

}  // namespace vit
