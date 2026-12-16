// A rank's own run of the split tower (vit_rank.h): the phases of vit_tower.cu's run_split for one rank, and the one-GPU
// driver that steps four of them with the copy gather.
#include "vision/vit_rank.h"

#include <string>

#include "common/check.h"
#include "vision/vit_layout.h"

namespace vit {
namespace {

constexpr int Q = kDim / kRanks, MQ = kInter / kRanks, AQ = kLm / kRanks;  // 256, 704, 1280

size_t align256(size_t b) { return (b + 255) & ~size_t(255); }

}  // namespace

size_t pixel_block_bytes(int patches) { return ((size_t)patches * kPatchK + 15) & ~size_t(15); }

size_t land_bytes(int patches) { return Land(patches).total; }

namespace {
struct Gathered {
  bf16 *x, *big, *y;
};
Gathered gathered(const RankRunConfig& c, const Split& L, int n) {
  if (!c.land) return {ptr<bf16>(c.work, L.x), ptr<bf16>(c.work, L.big), ptr<bf16>(c.work, L.y)};
  const Land A(n);
  return {ptr<bf16>(c.land, A.x), ptr<bf16>(c.land, A.big), ptr<bf16>(c.land, A.y)};
}
}  // namespace

size_t rank_work_bytes(int patches, int merged) {
  return Split(patches, merged).total + align256(kRanks * pixel_block_bytes(patches));
}

uint8_t* pixel_slot(void* work, int patches, int merged) { return ptr<uint8_t>(work, Split(patches, merged).total); }

void write_span_rows(const DevWeights& w, void* work, const Grid& g, int first, int count, bf16* dst, cudaStream_t st) {
  const Split L(g.patches(), g.merged());
  span_rows(blocks_view(ptr<bf16>(work, L.g2), g.merged(), AQ), w.start, w.newline, w.end, g.lh, g.lw, first, count, dst, st);
}

void write_span_rows_quarter(const DevWeights& w, void* work, const Grid& g, int rank, int first, int count, bf16* dst,
                             cudaStream_t st) {
  if (rank < 0 || rank >= kRanks) die("write_span_rows_quarter: rank %d", rank);
  const Split L(g.patches(), g.merged());
  // this rank's own block of the aligner's output: [m][1280], span columns [1280 rank, 1280 rank + 1280)
  span_rows_cols(rows_view(ptr<bf16>(work, L.g2) + (size_t)rank * g.merged() * AQ, AQ), w.start, w.newline, w.end, g.lh, g.lw,
                 first, count, rank * AQ, AQ, dst, st);
}

int RankRun::gather_count(int b0, int b1, int nblocks, bool quarter_span, int chunks) {
  if (b1 < 0) b1 = nblocks;
  return (b0 == 0 ? 1 : 0) + 4 * chunks * (b1 - b0) + (b1 == nblocks ? (quarter_span ? 1 : 2) : 0);
}

RankRun::RankRun(const RankRunConfig& c) : c_(c) {
  if (!c.w || !c.work) die("RankRun: no weights or no work area");
  if (c.rank < 0 || c.rank >= kRanks) die("RankRun: rank %d", c.rank);
  n_ = c.grid.patches(), m_ = c.grid.merged();
  if (n_ < 1 || n_ > kMaxPatches) die("RankRun: %d patches (1 to %d)", n_, kMaxPatches);
  nblocks_ = (int)c.w->blocks.size();
  b1_ = c_.b1 < 0 ? nblocks_ : c_.b1;
  if (c_.b0 < 0 || c_.b0 >= b1_ || b1_ > nblocks_) die("RankRun: blocks [%d, %d) of %d", c_.b0, b1_, nblocks_);
  if (c_.b0 == 0 && c_.rank == 0 && !c_.pixels && !c_.pixels_staged) die("RankRun: rank 0 needs the image's pixels to begin at block 0");
  plan_ = chunk_plan(n_, c.chunks, c.wave_split);
  steps_ = chunk_schedule(plan_, m_, c_.b0, b1_, nblocks_, c_.quarter_span);
}

void RankRun::flush_trace() {
  if (!trace_pending_) return;
  trace_pending_ = false;
  const Split L(n_, m_);
  CUDA_CHECK(cudaStreamSynchronize(c_.st));  // x is complete after the gather the digest follows
  uint64_t sum = 0;
  for (int c = 0; c < plan_.chunks(); c++)
    sum += digest_rows(blocks_view(gathered(c_, L, n_).x + slab_elems(plan_, c, Q), plan_.rows(c), Q), plan_.start[(size_t)c], plan_.rows(c), kDim,
                       ptr<uint64_t>(c_.work, L.dig), c_.st);
  c_.trace->push_back(sum);
}

// One compute unit of the schedule: the kernels of stage A, B, C, D or E of one chunk, the embedding, the
// final norm, a merger or the tail.
void RankRun::run_unit(const Unit& u) {
  const Split L(n_, m_);
  void* const work = c_.work;
  const int i = c_.rank, n = n_, m = m_;
  const DevWeights& w = *c_.w;
  const Grid& gr = c_.grid;
  cudaStream_t st = c_.st;
  const Gathered gt = gathered(c_, L, n_);
  bf16 *X = gt.x, *XN = ptr<bf16>(work, L.xn), *QKV = ptr<bf16>(work, L.qkv), *BIG = gt.big,
       *Y = gt.y, *PATCH = ptr<bf16>(work, L.patch), *UNF = ptr<bf16>(work, L.unf), *G1 = ptr<bf16>(work, L.g1),
       *G2 = ptr<bf16>(work, L.g2);
  float *COS = ptr<float>(work, L.cos), *SIN = ptr<float>(work, L.sin);
  uint8_t* const PIX = ptr<uint8_t>(work, L.total);
  const int c = u.chunk, r0 = plan_.start[(size_t)c], rows = plan_.rows(c);
  bf16* const xs = X + slab_elems(plan_, c, Q);
  bf16* const os = Y + slab_elems(plan_, c, Q);
  bf16* const hs = BIG + slab_elems(plan_, c, MQ);
  bf16* const xown = xs + (size_t)i * rows * Q;
  const int variant =
      c_.wrong == Wrong::UnfoldWindow ? 1 : c_.wrong == Wrong::UnfoldOrder ? 2 : c_.wrong == Wrong::PadGrey ? 3 : 0;
  switch (u.kind) {
    case UnitKind::Embed:
      if (c == 0) patchify(PIX, gr.nh, gr.nw, w.table, PATCH, st);
      gemm(rows_view(PATCH + (size_t)r0 * kPatchKPad, kPatchKPad), w.patch_w, w.patch_b, blocks_out(xs, rows, Q), rows, kDim, kPatchKPad, st);
      if (c == 0) rope_table(gr.nh, gr.nw, inv_freq_host(), COS, SIN, c_.wrong == Wrong::RopeAxes, st);
      break;
    case UnitKind::A: {
      const DevBlock& b = w.blocks[(size_t)u.block];
      rmsnorm(blocks_view(xs, rows, Q), b.norm1, XN + (size_t)r0 * kDim, rows, st);
      gemm_rope(rows_view(XN + (size_t)r0 * kDim, kDim), b.wqkv, b.bqkv, rows_out(QKV + (size_t)r0 * 3 * Q, 3 * Q), rows, 3 * Q, kDim, 2 * Q,
                COS + (size_t)r0 * 32, SIN + (size_t)r0 * 32, st);
      break;
    }
    case UnitKind::B:
      attention_rows(QKV + (size_t)r0 * 3 * Q, 3 * Q, QKV + Q, 3 * Q, QKV + 2 * Q, 3 * Q, os + (size_t)i * rows * Q, Q, rows, n, kHeads / kRanks, st);
      break;
    case UnitKind::C: {
      const DevBlock& b = w.blocks[(size_t)u.block];
      gemm_add(blocks_view(os, rows, Q), b.wo, b.bo, xown, Q, rows_out(xown, Q), rows, Q, kDim, st);
      break;
    }
    case UnitKind::D: {
      const DevBlock& b = w.blocks[(size_t)u.block];
      rmsnorm(blocks_view(xs, rows, Q), b.norm2, XN + (size_t)r0 * kDim, rows, st);
      gemm_swiglu(rows_view(XN + (size_t)r0 * kDim, kDim), b.w1, rows_out(hs + (size_t)i * rows * MQ, MQ), rows, MQ, kDim, st);
      break;
    }
    case UnitKind::E: {
      const DevBlock& b = w.blocks[(size_t)u.block];
      gemm_add(blocks_view(hs, rows, MQ), b.w2, nullptr, xown, Q, rows_out(xown, Q), rows, Q, kInter, st);
      break;
    }
    case UnitKind::Norm: rmsnorm(blocks_view(xs, rows, Q), w.norm, XN + (size_t)r0 * kDim, rows, st); break;
    case UnitKind::G1: {
      unfold3(XN, gr.nh, gr.nw, UNF, variant, st);
      bf16* own = G1 + i * (size_t)m * AQ;
      gemm(rows_view(UNF, kMergeIn), w.a1w, w.a1b, rows_out(own, AQ), m, AQ, kMergeIn, st);
      gelu(own, AQ, own, AQ, m, AQ, st);
      break;
    }
    case UnitKind::G2:
      if (c_.g1_sum) digest_to(blocks_view(G1, m, AQ), m, kLm, ptr<uint64_t>(work, L.dig), c_.g1_sum, st);  // G1 landed
      gemm(blocks_view(G1, m, AQ), w.a2w, w.a2b, rows_out(G2 + i * (size_t)m * AQ, AQ), m, AQ, kLm, st);
      if (c_.quarter_span && c_.span)
        span_rows_cols(rows_view(G2 + i * (size_t)m * AQ, AQ), w.start, w.newline, w.end, gr.lh, gr.lw, 0, gr.rows(), i * AQ, AQ, c_.span, st);
      break;
    case UnitKind::Tail:
      if (c_.span) span_rows(blocks_view(G2, m, AQ), w.start, w.newline, w.end, gr.lh, gr.lw, 0, gr.rows(), c_.span, st);
      break;
  }
}

bool RankRun::step(GatherPoint* g, const WaitFn& wait) {
  flush_trace();
  if (next_ >= steps_.size()) return false;
  const Step& s = steps_[next_++];
  const Split L(n_, m_);
  const bool waits = wait && c_.wrong != Wrong::ChunkNoWait;
  if (s.has_gather && std::string(s.gather.what) == "pixels") {
    uint8_t* const PIX = ptr<uint8_t>(c_.work, L.total);
    const size_t pb = pixel_block_bytes(n_);
    if (!(c_.rank == 0 && (c_.pixels_staged || c_.pixels == PIX))) {
      CUDA_CHECK(cudaMemsetAsync(PIX + (size_t)c_.rank * pb, 0, pb, c_.st));
      if (c_.rank == 0) CUDA_CHECK(cudaMemcpyAsync(PIX, c_.pixels, (size_t)n_ * kPatchK, cudaMemcpyDeviceToDevice, c_.st));
    }
    *g = {PIX, pb, "pixels", issued_, 0};
    issued_++;
    return true;
  }
  for (const Unit& u : s.units) {
    if (waits)
      for (int idx : u.waits) wait(idx);
    run_unit(u);
  }
  if (!s.has_gather) return false;
  const Gather& q = s.gather;
  int c = q.chunk;
  if (c_.wrong == Wrong::ChunkOrder && c_.rank == 1 && q.phase == Phase::O && std::string(q.what) == "o" && q.block == 0 && plan_.chunks() == 2) c = 1 - c;
  void* buf = nullptr;
  size_t bytes = 0;
  const std::string what = q.what;
  const Gathered gt = gathered(c_, L, n_);
  if (what == "o") buf = gt.y + slab_elems(plan_, c, Q), bytes = block_elems(plan_, c, Q) * 2;
  else if (what == "x1" || what == "x2") buf = gt.x + slab_elems(plan_, c, Q), bytes = block_elems(plan_, c, Q) * 2;
  else if (what == "h") buf = gt.big + slab_elems(plan_, c, MQ), bytes = block_elems(plan_, c, MQ) * 2;
  else if (what == "g") buf = ptr<bf16>(c_.work, L.g1), bytes = (size_t)m_ * AQ * 2;
  else buf = ptr<bf16>(c_.work, L.g2), bytes = (size_t)m_ * AQ * 2;  // "aligner"
  if (what == "x2" && q.chunk == plan_.chunks() - 1) trace_pending_ = c_.trace != nullptr;
  *g = {buf, bytes, q.what, issued_, q.chunk};
  issued_++;
  return true;
}

void RankRun::poison_all_but_state(void* work, const Grid& g, cudaStream_t st) {
  const Split L(g.patches(), g.merged());
  const size_t total = rank_work_bytes(g.patches(), g.merged());
  CUDA_CHECK(cudaMemsetAsync(ptr<char>(work, L.xn), 0xFF, L.cos - L.xn, st));  // xn, qkv, big, y
  CUDA_CHECK(cudaMemsetAsync(ptr<char>(work, L.inv), 0xFF, total - L.inv, st));  // inv .. pixel slot
}

void run_lockstep(const DevWeights* w, const Image& img, void* const works[kRanks], bf16* const spans[kRanks],
                  Wrong wrong, const LockstepOpts& opts, cudaStream_t st) {
  std::vector<RankRun> runs;
  runs.reserve(kRanks);
  for (int r = 0; r < kRanks; r++) {
    RankRunConfig c;
    c.w = &w[r], c.rank = r, c.grid = img.grid, c.work = works[r];
    c.pixels = r == 0 ? img.pixels : nullptr;
    c.span = spans ? spans[r] : nullptr;
    c.wrong = wrong, c.st = st, c.b0 = opts.b0, c.b1 = opts.b1, c.quarter_span = opts.quarter_span;
    c.chunks = opts.chunks, c.wave_split = opts.wave_split;
    c.land = opts.lands ? opts.lands[r] : nullptr;
    c.trace = r == 0 ? opts.trace : nullptr;
    runs.emplace_back(c);
  }
  for (int index = 0;; index++) {
    GatherPoint gp[kRanks];
    bool more[kRanks];
    for (int r = 0; r < kRanks; r++) more[r] = runs[r].step(&gp[r]);
    for (int r = 1; r < kRanks; r++) {
      if (more[r] != more[0]) die("lockstep: rank %d is %s at gather %d, rank 0 is not", r, more[r] ? "gathering" : "done", index);
      if (more[0] && (gp[r].block_bytes != gp[0].block_bytes || std::string(gp[r].what) != gp[0].what))
        die("lockstep: rank %d stops at %s (%zu B), rank 0 at %s (%zu B), gather %d", r, gp[r].what, gp[r].block_bytes,
            gp[0].what, gp[0].block_bytes, index);
    }
    if (!more[0]) break;
    if (index == opts.skip_gather) continue;
    const size_t bb = gp[0].block_bytes;
    for (int src = 0; src < kRanks; src++)
      for (int dst = 0; dst < kRanks; dst++)
        if (dst != src)
          CUDA_CHECK(cudaMemcpyAsync((char*)gp[dst].buf + src * bb, (char*)gp[src].buf + src * bb, bb,
                                     cudaMemcpyDefault, st));
  }
  if (opts.gathers) *opts.gathers = runs[0].gathers_issued();
  CUDA_CHECK(cudaStreamSynchronize(st));
}

}  // namespace vit
