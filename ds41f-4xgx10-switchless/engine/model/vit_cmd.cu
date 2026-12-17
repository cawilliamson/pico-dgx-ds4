// The image encoder's command on a rank: one range of blocks of one image through vit::RankRun over the ring (the in-place
// all-gather of comm::allgather_multi, on the model's stream), the pixels of rank 0 through the pinned staging buffer into block 0
// of the pixel slot, and at the last block this rank's quarter of the image's span (vit::write_span_rows_quarter: its 1280 columns of
// every row, the encoder's quarter output) written straight into the flight's store numbers (in runs that do not
// cross a number's edge), then one vote: merger 1's output (G1) after its all-gather, the last tensor every rank holds whole and the
// same, is summed on every rank and the four sums are compared in one host all-gather. A rank whose inputs, weights or compute
// diverged before the aligner shows there; the aligner's quarters are each one rank's own and have no second copy to compare (the
// byte tests cover them). PICO_NO_G1_VOTE (a test control: never defined by the engine) builds no vote.
//
// One image at a time: from an image's block 0 to its last block the work area is that image's. A range that is not the next of the
// image between its blocks, or an image that starts while one is, stops the engine. A mark whose flight's rows are gone (its
// request ended between two ranges) is stale: the next image starts at block 0 over it.
//
// DSGB10_VIT_FAIL=rank:R,at:vote (fault builds): one value of rank R's G1 is changed before the vote reads it (a rank that diverged).
// DSGB10_VIT_DUMP=DIR (fault builds): every rank writes its quarter of an encoded image's span rows ([rows][1280]) to
// DIR/rank<R>-key<K>-span<S>.bin; the four side by side, rank order, are the span (the tests that compare it with the unsplit run).
#include <cuda.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

#include "comm/grid_blocks.h"
#include "common/stream_prio.h"
#include "model/impl.h"
#include "vision/vit_chunk.h"
#include "vision/vit_layout.h"
#include "vision/vit_overlap.h"
#include "vision/vit_rank.h"

namespace model {

using namespace detail;

namespace {
// DSGB10_VIT_GATHER=today: one chunk and the ring's own piece (test control); main's start-up vote carries it
bool vit_gather_today() {
  static const bool today = [] {
    const char* e = std::getenv("DSGB10_VIT_GATHER");
    return e && std::strcmp(e, "today") == 0;
  }();
  return today;
}

}  // namespace

#ifdef DSGB10_TEST_FAULTS
namespace {
// DSGB10_VIT_FAIL=rank:R,at:green: rank R has no green context; the ring-wide vote must refuse the start.
bool vit_start_fault(int rank) {
  static bool fired = false;
  const char* env = std::getenv("DSGB10_VIT_FAIL");
  int r = -1;
  char w[16] = {};
  if (fired || !env || std::sscanf(env, "rank:%d,at:%15s", &r, w) != 2 || r != rank || std::strcmp(w, "green") != 0) return false;
  fired = true;
  std::printf("rank %d: vision fault injected at green\n", rank);
  return true;
}

bool vit_vote_fault(int rank) {
  static bool fired = false;
  const char* env = std::getenv("DSGB10_VIT_FAIL");
  int r = -1;
  char w[16] = {};
  if (fired || !env || std::sscanf(env, "rank:%d,at:%15s", &r, w) != 2 || r != rank || std::strcmp(w, "vote") != 0) return false;
  fired = true;
  std::printf("rank %d: vision fault injected at vote\n", rank);
  return true;
}
}  // namespace
#endif

bool Model::Impl::vit_span_written(int key, size_t span) const {
  std::lock_guard<std::mutex> l(vit.mu);
  const auto it = vit.written.find(key);
  return it == vit.written.end() || span >= it->second.size() || it->second[span] != 0;
}

// A flight's images to be encoded here: one written mark a span, dropped with the flight's rows (img_free). A pulling read registers its
// key before its first image's rows are taken (they grow image by image).
void Model::vision_register(int key, int n) {
  std::lock_guard<std::mutex> l(d_->vit.mu);
  d_->vit.written[key].assign((size_t)std::max(0, n), 0);
}

int Model::vision_run(int key, int span, int row0, int nh, int nw, int b0, int b1, const uint8_t* pixels) {
  return d_->vit_run(key, span, row0, nh, nw, b0, b1, pixels);
}

int Model::vision_unit(int key, const VitUnitImage* im, int n, const uint8_t* const* pixels, int* bad) {
  return d_->vit_unit(key, im, n, pixels, bad);
}

// An image in place, on the model's stream and the ring: what was queued beside decode goes first (one image in the work area at a time)
int Model::Impl::vit_run(int key, int span, int row0, int nh, int nw, int b0, int b1, const uint8_t* pixels) {
  if (vit.w && b0 == 0 && b1 == (int)vit.w->blocks.size() && vit_one_as_unit(nh, nw)) {
    const Model::VitUnitImage im{span, row0, nh, nw};
    const uint8_t* px = pixels;
    int bad = -1;
    return vit_unit(key, &im, 1, &px, &bad);  // stores its rows itself (below)
  }
  vit_drain(0, true);  // the encode jobs queued beside decode end first; a stored image's load is not waited for
  const int stt = vit_run_on(key, span, row0, nh, nw, b0, b1, pixels, st, ch, host_ring, nullptr);
  if (stt == Model::kVitOk && vit.w && b1 == (int)vit.w->blocks.size()) res_save(key, span, row0, vit::make_grid(nh, nw).rows(), nullptr, true);  // this is the image's last block, so its rows are written
  return stt;
}

int Model::Impl::vit_run_on(int key, int span, int row0, int nh, int nw, int b0, int b1, const uint8_t* pixels, cudaStream_t s,
                            const comm::DevChannel& c, comm::Ring* hr, const std::vector<Vit::RowDst>* dst, cudaStream_t gs) {
  Vit& V = vit;
  if (!V.w || !V.area) die("model: an image command on rank %d, which holds no image encoder work area", rank);
  const vit::Grid g = vit::make_grid(nh, nw);
  const int nb = (int)V.w->blocks.size();
  if (nh < 1 || nw < 1 || g.patches() > vit::kMaxPatches || g.rows() > 1024 || b0 < 0 || b0 >= b1 || b1 > nb)
    die("model: image %d of flight %d: %d x %d patches, blocks [%d, %d) of %d", span, key, nh, nw, b0, b1, nb);
  if (!dst) {  // in place: the store is read here (beside decode it was read when the image was queued)
    const imgrows::Ledger::Rows* fr = core->img_find(key);
    if (!fr || row0 < 0 || (size_t)row0 + (size_t)g.rows() > fr->rows)
      die("model: image %d of flight %d: its %d rows from row %d are not among the flight's %zu", span, key, g.rows(), row0, fr ? fr->rows : 0);
    if (V.mid_key && !core->img_find(V.mid_key)) V.mid_key = 0, V.mid_span = -1, V.mid_next = 0;  // its request ended between two ranges
  }
  if (V.mid_key) {
    if (key != V.mid_key || span != V.mid_span || b0 != V.mid_next)
      die("model: image %d of flight %d, blocks [%d, %d), while image %d of flight %d is between its blocks (its next is block %d)", span, key, b0,
          b1, V.mid_span, V.mid_key, V.mid_next);
  } else if (b0 != 0) {
    die("model: image %d of flight %d, blocks [%d, %d): no image is between its blocks, so a range starts at block 0", span, key, b0, b1);
  }
  const int n = g.patches();
  uint8_t* const pix = vit::pixel_slot(V.area, n, g.merged());
#ifdef DSGB10_TEST_FAULTS
  if (std::getenv("DSGB10_VIT_POISON")) {  // every buffer a range does not carry over is NaN, so a read of a stale or unused one shows in the bytes
    if (b0 == 0) CUDA_CHECK(cudaMemsetAsync(V.area, 0xFF, Model::vision_area_bytes(), s));
    else vit::RankRun::poison_all_but_state(V.area, g, s);
  }
#endif
  if (b0 == 0 && rank == 0) {  // the padded image into block 0 of the pixel slot, through the pinned staging buffer
    const size_t bytes = (size_t)n * vit::kPatchK;
    if (!pixels || bytes > Model::kVitStageBytes) die("model: image %d of flight %d: %zu bytes of pixels (%s), the staging buffer holds %zu", span, key, bytes,
                                              pixels ? "given" : "none", Model::kVitStageBytes);
    // the last image's copy out of it: in place, its event; beside decode the worker's stream was synchronized at that image's end
    if (!dst) CUDA_CHECK(cudaEventSynchronize(V.stage_ev));
    std::memcpy(V.stage, pixels, bytes);
    CUDA_CHECK(cudaMemsetAsync(pix, 0, vit::pixel_block_bytes(n), s));  // the padding up to 16 bytes
    CUDA_CHECK(cudaMemcpyAsync(pix, V.stage, bytes, cudaMemcpyHostToDevice, s));
    if (!dst) CUDA_CHECK(cudaEventRecord(V.stage_ev, s));
  }
  vit::RankRunConfig cfg;
  cfg.w = V.w, cfg.rank = rank, cfg.grid = g, cfg.work = V.area;
  cfg.pixels = b0 == 0 && rank == 0 ? pix : nullptr;
  cfg.st = s, cfg.b0 = b0, cfg.b1 = b1;
  cfg.quarter_span = true;  // every rank: the gathers' count must match (130 an image)
  vit::RankRun run(cfg);
  vit::GatherPoint gp;
  // the all-gather's blocks all resident at once (its grid barrier): beside decode at most one an SM of the green context, in place
  // the whole GPU's 16. The count only splits the copy: the bytes are the same
  const int gblocks = comm::grid_blocks(dst ? V.bsms : 1 << 30);
  const uint32_t piece = vit::gather_defaults(n, 1, vit_gather_today()).piece;
  while (run.step(&gp)) {
    const comm::AgSeg seg{static_cast<const char*>(gp.buf) + (size_t)rank * gp.block_bytes, gp.buf, gp.block_bytes};
    if (gs) {
      CUDA_CHECK(cudaEventRecord(V.bfork, s));
      CUDA_CHECK(cudaStreamWaitEvent(gs, V.bfork, 0));
      comm::allgather_multi(c, &seg, 1, gs, gblocks, piece);
      CUDA_CHECK(cudaEventRecord(V.bjoin, gs));
      CUDA_CHECK(cudaStreamWaitEvent(s, V.bjoin, 0));
    } else {
      comm::allgather_multi(c, &seg, 1, s, gblocks, piece);
    }
  }
  bool ok = true;
  if (b1 == nb) {
    if (dst) {
      for (const Vit::RowDst& d : *dst) vit::write_span_rows_quarter(*V.w, V.area, g, rank, d.r, d.cnt, static_cast<bf16*>(d.dst), s);
    } else {
      imgrows::runs((size_t)row0, (size_t)row0 + (size_t)g.rows(), [&](size_t r, size_t cnt) {
        bf16* to = reinterpret_cast<bf16*>(const_cast<uint8_t*>(img_row(key, r)));
        vit::write_span_rows_quarter(*V.w, V.area, g, rank, (int)(r - (size_t)row0), (int)cnt, to, s);
      });
    }
#ifdef DSGB10_TEST_FAULTS
    if (const char* dir = std::getenv("DSGB10_VIT_DUMP")) {
      CUDA_CHECK(cudaStreamSynchronize(s));
      char path[512];
      std::snprintf(path, sizeof path, "%s/rank%d-key%d-span%d.bin", dir, rank, key, span);
      if (FILE* f = std::fopen(path, "wb")) {
        std::vector<uint8_t> h(imgrows::kQuarterBytes);
        auto row_at = [&](int r) -> const void* {  // the row's place: queued with the image beside decode, else the store's
          if (!dst) return img_row(key, (size_t)row0 + (size_t)r);
          for (const Vit::RowDst& d : *dst)
            if (r >= d.r && r < d.r + d.cnt) return static_cast<const char*>(d.dst) + (size_t)(r - d.r) * imgrows::kQuarterBytes;
          die("model: image %d of flight %d: row %d has no place", span, key, r);
        };
        for (int r = 0; r < g.rows(); ++r) {
          CUDA_CHECK(cudaMemcpy(h.data(), row_at(r), h.size(), cudaMemcpyDeviceToHost));
          std::fwrite(h.data(), 1, h.size(), f);
        }
        std::fclose(f);
      }
    }
#endif
#ifndef PICO_NO_G1_VOTE
    bf16* const g1 = vit::ptr<bf16>(V.area, vit::Split(g.patches(), g.merged()).g1);  // [4 blocks][m][1280], the same bytes on every rank
#ifdef DSGB10_TEST_FAULTS
    if (vit_vote_fault(rank)) CUDA_CHECK(cudaMemsetAsync(g1, 0x3c, 2, s));  // one value of this rank's G1 differs
#endif
    uint64_t* const scratch = reinterpret_cast<uint64_t*>(static_cast<char*>(V.area) + (Model::vision_one_area_bytes() - vit::digest_scratch_bytes(1024)));
    const uint64_t vote = vit::digest(vit::rows_view(g1, vit::kLm), g.merged(), vit::kLm, scratch, s);  // syncs the stream
    uint64_t all[4] = {};
    hr->allgather_host(&vote, all, sizeof vote, comm::kCallVit);
    ok = all[0] == all[1] && all[1] == all[2] && all[2] == all[3];
    if (!ok && rank == 0)
      std::printf("model: image %d of flight %d: the four ranks' merger outputs differ (sums %016llx %016llx %016llx %016llx)\n", span, key,
                  (unsigned long long)all[0], (unsigned long long)all[1], (unsigned long long)all[2], (unsigned long long)all[3]);
#endif
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (b1 < nb) {
    V.mid_key = key, V.mid_span = span, V.mid_next = b1;
  } else {
    if (!dst) V.mid_key = 0, V.mid_span = -1, V.mid_next = 0;  // beside decode no image is between its blocks: the command thread reads them
    std::lock_guard<std::mutex> l(V.mu);
    const auto it = V.written.find(key);
    if (ok && !dst && it != V.written.end() && (size_t)span < it->second.size()) it->second[(size_t)span] = 1;  // beside: at its copy
  }
  return ok ? Model::kVitOk : Model::kVitVote;
}

// Two or more whole images in one command, two in flight (vit::run_overlapped, vision/vit_overlap.h): the work area's two areas,
// each image's compute on its slot's stream (vs), every gather on vcomm in the driver's turn order (lead 2: kOverlapLead), forked from
// st and joined back into it, so the ring sees st's work, then the unit's gathers in one order every rank computes from the images
// alone, then st's again. Each image is the one-image command's kernels in its order: its quarter rows are vision_run's bytes.
//   on_image_enter: rank 0's pixels into the slot's pixel slot (the slot's staging buffer; RankRunConfig::pixels_staged);
//   on_image_done: the image's quarter rows into the flight's numbers out of the slot's area, before the next image there;
//   g1_sum: merger 1's digest on the device after its gather, one word an image after the two areas; one host all-gather votes on all.
int Model::Impl::vit_unit(int key, const Model::VitUnitImage* im, int n, const uint8_t* const* pixels, int* bad) {
  vit_drain(0, true);  // in place: what was queued beside decode goes first (the work area belongs to one encoder at a time); a stored image's load is not waited for
  UnitEnv e;
  e.base = st, e.vs0 = vit.vs[0], e.vs1 = vit.vs[1], e.comm = vit.vcomm;
  e.fork = vit.fork_ev, e.join = vit.join_ev, e.stage0 = vit.stage_ev, e.stage1 = vit.stage1_ev;
  e.ch = &ch, e.hr = host_ring, e.gather_blocks = vit::kOverlapGatherBlocks;
  const int stt = vit_unit_on(key, im, n, pixels, bad, e);
  if (stt == Model::kVitOk)
    for (int i = 0; i < n; ++i) res_save(key, im[i].span, im[i].row0, vit::make_grid(im[i].nh, im[i].nw).rows(), nullptr, true);
  return stt;
}

int Model::Impl::vit_unit_on(int key, const Model::VitUnitImage* im, int n, const uint8_t* const* pixels, int* bad, const UnitEnv& env) {
  Vit& V = vit;
  if (bad) *bad = -1;
  if (!V.w || !V.area) die("model: an image unit on rank %d, which holds no image encoder work area", rank);
  if (V.area_bytes < Model::vision_area_bytes()) die("model: an image unit on rank %d, whose work area holds %llu bytes of the %llu two images need", rank,
                                                     (unsigned long long)V.area_bytes, (unsigned long long)Model::vision_area_bytes());
  if (n < 1 || n > Model::kVitUnitMax) die("model: an image unit of %d images (1 to %d)", n, Model::kVitUnitMax);
  // in place the store is read here; beside decode it was read when the unit was queued (the worker reads nothing of it)
  const imgrows::Ledger::Rows* fr = env.dst ? nullptr : core->img_find(key);
  if (!env.dst && !fr) die("model: an image unit of flight %d, which holds no rows", key);
  if (!env.dst && V.mid_key && !core->img_find(V.mid_key)) V.mid_key = 0, V.mid_span = -1, V.mid_next = 0;  // its request ended between two ranges
  if (V.mid_key)
    die("model: an image unit of flight %d while image %d of flight %d is between its blocks (its next is block %d)", key, V.mid_span, V.mid_key, V.mid_next);
  std::vector<vit::Grid> grids((size_t)n);
  for (int i = 0; i < n; ++i) {
    const Model::VitUnitImage& u = im[i];
    const vit::Grid g = vit::make_grid(u.nh, u.nw);
    if (u.nh < 1 || u.nw < 1 || g.patches() > vit::kMaxPatches || g.rows() > 1024)
      die("model: image %d of flight %d (unit image %d): %d x %d patches", u.span, key, i, u.nh, u.nw);
    if (fr && (u.row0 < 0 || (size_t)u.row0 + (size_t)g.rows() > fr->rows))
      die("model: image %d of flight %d: its %d rows from row %d are not among the flight's %zu", u.span, key, g.rows(), u.row0, fr ? fr->rows : 0);
    if (rank == 0 && (!pixels || !pixels[i] || (size_t)g.patches() * vit::kPatchK > Model::kVitStageBytes))
      die("model: image %d of flight %d: no pixels, or more than the staging buffer holds", u.span, key);
    grids[(size_t)i] = g;
  }
  const uint64_t stride = (Model::vision_one_area_bytes() + 255) / 256 * 256;
  void* const area[2] = {V.area, static_cast<char*>(V.area) + stride};
  uint64_t* const sums = reinterpret_cast<uint64_t*>(static_cast<char*>(V.area) + Model::kVitAreas * stride);
#ifdef DSGB10_TEST_FAULTS
  if (std::getenv("DSGB10_VIT_POISON")) CUDA_CHECK(cudaMemsetAsync(V.area, 0xFF, Model::kVitAreas * stride, env.base));  // every stale read shows
#endif
  std::vector<vit::OverlapImage> imgs((size_t)n);
  std::vector<uint32_t> pieces((size_t)n, 0);
  for (int i = 0; i < n; ++i) {
    vit::RankRunConfig c;
    c.w = V.w, c.rank = rank, c.grid = grids[(size_t)i];
    c.pixels_staged = rank == 0;  // on_image_enter writes block 0 of the slot's pixel slot
    c.quarter_span = true;
    c.g1_sum = sums + i;
    const vit::GatherDefaults gd = vit::gather_defaults(grids[(size_t)i].patches(), std::min(n, 2), vit_gather_today());
    c.chunks = gd.chunks;
    pieces[(size_t)i] = gd.piece;
    imgs[(size_t)i].runs.push_back(c);
  }
  vit::OverlapSetup su;
  su.compute[0] = env.vs0, su.compute[1] = env.vs1, su.comm = env.comm;
  su.in_flight = n >= 2 ? 2 : 1;
  // beside decode the worker queues at most two blocks of gathers ahead of the GPU; in place there is none.
  su.launch_window = env.dst && !vit_gather_today() ? vit::launch_window_gathers(imgs[0].runs[0].chunks) : 0;
  su.work[0] = {area[0]}, su.work[1] = {area[1]};
  uint8_t* const stage[2] = {V.stage, V.stage1};
  cudaEvent_t const stage_ev[2] = {env.stage0, env.stage1};
  su.on_image_enter = [&](int i, int slot, cudaStream_t s) {
    if (rank != 0) return;
    const vit::Grid& g = grids[(size_t)i];
    const size_t bytes = (size_t)g.patches() * vit::kPatchK;
    CUDA_CHECK(cudaEventSynchronize(stage_ev[slot]));  // the slot's last copy out of its staging buffer
    std::memcpy(stage[slot], pixels[i], bytes);
    uint8_t* const pix = vit::pixel_slot(su.work[slot][0], g.patches(), g.merged());  // the setup's own pointer
    CUDA_CHECK(cudaMemsetAsync(pix, 0, vit::pixel_block_bytes(g.patches()), s));  // the padding up to 16 bytes
    CUDA_CHECK(cudaMemcpyAsync(pix, stage[slot], bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(stage_ev[slot], s));
  };
  su.on_image_done = [&](int i, int slot, cudaStream_t s) {  // every image is whole here (b1 = the last block): its rows exist
    const vit::Grid& g = grids[(size_t)i];
    if (env.dst) {  // beside decode: the places read when the unit was queued
      for (const Vit::RowDst& d : (*env.dst)[(size_t)i])
        vit::write_span_rows_quarter(*V.w, su.work[slot][0], g, rank, d.r, d.cnt, static_cast<bf16*>(d.dst), s);
      return;
    }
    const size_t row0 = (size_t)im[i].row0;
    imgrows::runs(row0, row0 + (size_t)g.rows(), [&](size_t r, size_t cnt) {
      bf16* dst = reinterpret_cast<bf16*>(const_cast<uint8_t*>(img_row(key, r)));
      vit::write_span_rows_quarter(*V.w, su.work[slot][0], g, rank, (int)(r - row0), (int)cnt, dst, s);
    });
  };
  CUDA_CHECK(cudaEventRecord(env.fork, env.base));  // the unit begins after everything queued on its base stream
  CUDA_CHECK(cudaStreamWaitEvent(env.comm, env.fork, 0));
  vit::run_overlapped(
      imgs,
      [&](int image, int, const vit::GatherPoint* gp, int, cudaStream_t cs) {
        const comm::AgSeg seg{static_cast<const char*>(gp[0].buf) + (size_t)rank * gp[0].block_bytes, gp[0].buf, gp[0].block_bytes};
        comm::allgather_multi(*env.ch, &seg, 1, cs, env.gather_blocks, pieces[(size_t)image]);
      },
      su);
  CUDA_CHECK(cudaEventRecord(env.join, env.comm));  // the run is joined into vcomm (run_overlapped); st follows it
  CUDA_CHECK(cudaStreamWaitEvent(env.base, env.join, 0));
  std::vector<uint64_t> mine((size_t)n, 0);
  // the run first, then the copy: a copy into pageable memory queued behind the run waits for it inside the driver, holding the driver's
  // lock for the whole run (150-250 ms an image), and every other thread's CUDA call waits as long (the engine thread at a request's end)
  CUDA_CHECK(cudaStreamSynchronize(env.base));
  CUDA_CHECK(cudaMemcpyAsync(mine.data(), sums, (size_t)n * 8, cudaMemcpyDeviceToHost, env.base));  // the stream is idle: done at once
#ifdef DSGB10_TEST_FAULTS
  if (vit_vote_fault(rank)) mine[0] ^= 1;  // rank R's first image's merger output differs
  if (const char* dir = std::getenv("DSGB10_VIT_DUMP")) {
    for (int i = 0; i < n; ++i) {
      char path[512];
      std::snprintf(path, sizeof path, "%s/rank%d-key%d-span%d.bin", dir, rank, key, im[i].span);
      if (FILE* f = std::fopen(path, "wb")) {
        std::vector<uint8_t> h(imgrows::kQuarterBytes);
        for (int r = 0; r < grids[(size_t)i].rows(); ++r) {
          const void* from = nullptr;  // the row's place: queued with the unit beside decode, else the store's
          if (env.dst) {
            for (const Vit::RowDst& d : (*env.dst)[(size_t)i])
              if (r >= d.r && r < d.r + d.cnt) from = static_cast<const char*>(d.dst) + (size_t)(r - d.r) * imgrows::kQuarterBytes;
          } else {
            from = img_row(key, (size_t)im[i].row0 + (size_t)r);
          }
          CUDA_CHECK(cudaMemcpy(h.data(), from, h.size(), cudaMemcpyDeviceToHost));
          std::fwrite(h.data(), 1, h.size(), f);
        }
        std::fclose(f);
      }
    }
  }
#endif
  int first_bad = -1;
#ifndef PICO_NO_G1_VOTE
  std::vector<uint64_t> all(4 * (size_t)n, 0);
  env.hr->allgather_host(mine.data(), all.data(), (size_t)n * 8, comm::kCallVit);
  for (int i = 0; i < n && first_bad < 0; ++i) {
    const uint64_t a0 = all[(size_t)i], a1 = all[(size_t)n + i], a2 = all[2 * (size_t)n + i], a3 = all[3 * (size_t)n + i];
    if (!(a0 == a1 && a1 == a2 && a2 == a3)) {
      first_bad = i;
      if (rank == 0)
        std::printf("model: image %d of flight %d: the four ranks' merger outputs differ (sums %016llx %016llx %016llx %016llx)\n", im[i].span, key,
                    (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3);
    }
  }
#endif
  {
    std::lock_guard<std::mutex> l(V.mu);
    const auto it = V.written.find(key);
    for (int i = 0; i < n; ++i)
      if (first_bad < 0 && !env.dst && it != V.written.end() && (size_t)im[i].span < it->second.size()) it->second[(size_t)im[i].span] = 1;
  }
  if (bad) *bad = first_bad;
  return first_bad < 0 ? Model::kVitOk : Model::kVitVote;
}

// ---- the encoder beside decode (measured at 8 SMs: decode steps up to 6.9 % slower, decode's and the encoder's bits equal) ----

#define VIT_CU_CHECK(x)                                                                     \
  do {                                                                                      \
    const CUresult e_ = (x);                                                                \
    if (e_ != CUDA_SUCCESS) {                                                               \
      const char* s_ = nullptr;                                                             \
      cuGetErrorString(e_, &s_);                                                            \
      std::printf("rank %d: image encoder beside decode: %s: %s\n", rank, #x, s_ ? s_ : "?"); \
      return false;                                                                         \
    }                                                                                       \
  } while (0)

bool Model::vision_gather_today() { return vit_gather_today(); }

namespace {
// The encoder's streams are at the least priority, decode's main stream one above (common/stream_prio.h).
int vit_encoder_priority() {
  static const int prio = [] {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    return streamprio::stream_prios(lo, hi).encoder;
  }();
  return prio;
}
}  // namespace

// Whether a lone whole image runs as a unit of one in row chunks (from the grid alone: every rank agrees).
bool Model::Impl::vit_one_as_unit(int nh, int nw) const {
  return !vit_gather_today() && vit.w && vit::gather_defaults(vit::make_grid(nh, nw).patches(), 1).chunks > 1;
}

bool Model::vision_beside_start(int sms, comm::Ring& ring) {
  Impl& I = *d_;
  const int rank = I.rank;
#ifdef DSGB10_TEST_FAULTS
  if (vit_start_fault(rank)) return false;
#endif
  if (!I.vit.w || sms <= 0) return false;
  VIT_CU_CHECK(cuInit(0));
  CUdevice dev;
  VIT_CU_CHECK(cuDeviceGet(&dev, I.vit.device));
  CUdevResource all{}, part{}, rest{};
  unsigned nb = 1;
  VIT_CU_CHECK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  VIT_CU_CHECK(cuDevSmResourceSplitByCount(&part, &nb, &all, &rest, 0, (unsigned)sms));
  CUdevResourceDesc desc;
  VIT_CU_CHECK(cuDevResourceGenerateDesc(&desc, &part, 1));
  // each handle is kept as soon as it exists, so vision_beside_off destroys what a start that failed partway made
  CUgreenCtx g;
  VIT_CU_CHECK(cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  I.vit.bgreen = (void*)g;
  // The encoder's compute runs in the primary context at the least priority; decode's main stream is above.
  // DSGB10_VIT_COMPUTE=green puts it in the green context (control, fallback). Its gathers stay in the green
  // context either way, at most one block an SM.
  const char* ce = std::getenv("DSGB10_VIT_COMPUTE");
  if (ce && std::strcmp(ce, "green") != 0 && std::strcmp(ce, "primary") != 0) {
    std::printf("rank %d: image encoder beside decode: DSGB10_VIT_COMPUTE=%s: green or primary\n", rank, ce);
    return false;
  }
  I.vit.bcompute_green = ce && std::strcmp(ce, "green") == 0;
  CUcontext ctx;
  VIT_CU_CHECK(cuCtxFromGreenCtx(&ctx, g));
  I.vit.bctx = ctx;
  if (I.vit.bcompute_green) {
    CUstream cs;
    VIT_CU_CHECK(cuGreenCtxStreamCreate(&cs, g, CU_STREAM_NON_BLOCKING, vit_encoder_priority()));
    I.vit.bst = (cudaStream_t)cs;
    cudaStream_t* us[2] = {&I.vit.bvs[0], &I.vit.bvs[1]};
    for (cudaStream_t* x : us) {
      CUstream c;
      VIT_CU_CHECK(cuGreenCtxStreamCreate(&c, g, CU_STREAM_NON_BLOCKING, vit_encoder_priority()));
      *x = (cudaStream_t)c;
    }
  } else {
    CUDA_CHECK(cudaSetDevice(I.vit.device));
    for (cudaStream_t* x : {&I.vit.bst, &I.vit.bvs[0], &I.vit.bvs[1]}) {
      if (const cudaError_t e = cudaStreamCreateWithPriority(x, cudaStreamNonBlocking, vit_encoder_priority()); e != cudaSuccess) {
        std::printf("rank %d: image encoder beside decode: cudaStreamCreateWithPriority: %s\n", rank, cudaGetErrorString(e));
        return false;
      }
    }
  }
  {
    CUstream c;
    VIT_CU_CHECK(cuGreenCtxStreamCreate(&c, g, CU_STREAM_NON_BLOCKING, vit_encoder_priority()));
    I.vit.bcomm = (cudaStream_t)c;
  }
  I.vit.bctx = ctx, I.vit.bch = ring.dev(), I.vit.bring = &ring, I.vit.bsms = (int)part.sm.smCount;
  // the main streams' grid-barrier collectives take at most the SMs the encoder's gathers leave, from here on and for good: their
  // 1024-thread blocks are then all resident while an encoder gather spins on its SMs (comm/grid_blocks.h: 48
  // blocks on 40 SMs hang). One static ceiling, set before the worker starts and before anything is served
  for (cudaEvent_t& e : I.vit.out_ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));  // the slots' copy events
  comm::set_main_grid_full((int)all.sm.smCount);
  I.vit.bcap = (int)all.sm.smCount - (int)part.sm.smCount;
  // every main collective takes this ceiling, launched now or captured into a step graph; a graph captured before now goes
  comm::set_main_grid_beside(I.vit.bcap);
  I.graphs_drop();
  if (!I.vit.bcompute_green) {  // every kernel the encoder launches, loaded now: a lazy load beside decode's spinning collectives deadlocks
    vit::load_kernels();
    comm::load_kernels();
  }
  I.vit.bth = std::thread([&I] { I.vit_beside_loop(); });
  {  // its kernels are loaded in its context before anything decodes (vit_beside_loop)
    std::unique_lock<std::mutex> l(I.vit.mu);
    I.vit.cv.wait(l, [&] { return I.vit.bready; });
  }
  std::printf("rank %d: image encoder beside decode: %s, its gathers in a green context of %u SMs (of %u; asked %d), its streams at the least priority (decode's main stream is one above), "
              "its own ring; the main collectives at most %d blocks from here on\n", rank,
              I.vit.bcompute_green ? "its compute in the green context too (DSGB10_VIT_COMPUTE=green)" : "its compute in the primary context on every SM",
              part.sm.smCount, all.sm.smCount, sms, I.vit.bcap);
  return true;
}

int Model::vision_beside_sms() const { return d_->vit.bsms; }
const std::atomic<double>* Model::vision_job_clock() const { return &d_->vit.job_t0; }
pthread_t Model::vision_worker_thread() { return d_->vit.bth.native_handle(); }

void Model::vision_beside_off(comm::Ring& ring) {
  Impl::Vit& V = d_->vit;
  {
    std::lock_guard<std::mutex> l(V.mu);
    V.bstop = true;
  }
  V.cv.notify_all();
  if (V.bth.joinable()) V.bth.join();
  V.bsms = 0;
  // its streams and its green context go (the worker ended, nothing of it is on the GPU): its SMs are the main streams' again
  auto said = [&](CUresult e, const char* what) {  // a failure is said, never fatal: the process goes on without the encoder beside decode
    if (e == CUDA_SUCCESS) return;
    const char* m = nullptr;
    cuGetErrorString(e, &m);
    std::printf("rank %d: image encoder beside decode: %s: %s\n", d_->rank, what, m ? m : "?");
  };
  for (cudaStream_t* s : {&V.bvs[0], &V.bvs[1], &V.bcomm, &V.bst}) {
    if (!*s) continue;
    said(cuStreamDestroy((CUstream)*s), "cuStreamDestroy");
    *s = nullptr;
  }
  if (V.bgreen) {
    said(cuGreenCtxDestroy((CUgreenCtx)V.bgreen), "cuGreenCtxDestroy");
    V.bgreen = nullptr, V.bctx = nullptr;
  }
  for (size_t i = 0; i < std::size(V.out_ev); ++i)  // the output slots' copy events
    if (V.out_ev[i]) cudaEventDestroy(V.out_ev[i]), V.out_ev[i] = nullptr, V.out_ev_set[i] = false;
  // the main collectives' ceiling is the whole GPU again only once every rank released its SMs: a full-width grid-barrier collective
  // beside a rank whose green context still holds them would never be all resident there
  uint64_t mine = 1, all[comm::kRanks];
  ring.allgather_host(&mine, all, sizeof mine, comm::kCallMain0 + 7);
  comm::set_main_grid_full(comm::main_grid().full.load());
}

void Model::vision_run_beside_unit(int key, const VitUnitImage* im, int n, const uint8_t* const* pixels) {
  Impl& I = *d_;
  Impl::Vit& V = I.vit;
  if (!V.bsms) die("model: an image unit beside decode on rank %d, which has no green context for it", I.rank);
  if (!V.w || !V.area || V.area_bytes < Model::vision_area_bytes()) die("model: an image unit beside decode on rank %d, which holds no two work areas", I.rank);
  if (n < 2 || n > kVitUnitMax) die("model: an image unit of %d images beside decode (2 to %d)", n, kVitUnitMax);
  const imgrows::Ledger::Rows* fr = I.core->img_find(key);
  if (!fr) die("model: an image unit of flight %d beside decode, which holds no rows", key);
  if (n > 2) die("model: an image unit of %d images beside decode: its output slot holds two (pull::kBesideUnitMax)", n);
  Impl::Vit::Job j;
  j.key = key, j.unit.assign(im, im + n);
  for (int i = 0; i < n; ++i) j.save.push_back(V.arm.count({key, im[i].span}) ? 1 : 0);  // an armed image's rows are copied out of the slot by the worker
  Impl::Vit::OutJob oj;
  oj.keep.assign((size_t)n, nullptr);
  {
    std::lock_guard<std::mutex> l(V.mu);
    j.slot = oj.slot = V.out.take(&j.use);
  }
  // rank 0 queues a job only when a slot is free (vision_out_free), and every rank's slots change by the same commands in the same order
  if (j.slot < 0) die("model: BUG: a job beside decode queued on rank %d with no output slot free (flight %d)", I.rank, key);
  size_t off = 0;
  for (int i = 0; i < n; ++i) {
    const vit::Grid g = vit::make_grid(im[i].nh, im[i].nw);
    if (im[i].nh < 1 || im[i].nw < 1 || g.patches() > vit::kMaxPatches || g.rows() > 1024 || im[i].row0 < 0 ||
        (size_t)im[i].row0 + (size_t)g.rows() > fr->rows)
      die("model: image %d of flight %d (unit image %d beside decode): %d x %d patches, rows from %d of the flight's %zu", im[i].span, key, i,
          im[i].nh, im[i].nw, im[i].row0, fr->rows);
    if (I.rank == 0) {
      if (!pixels || !pixels[i]) die("model: image %d of flight %d beside decode: rank 0 has no pixels", im[i].span, key);
      j.upx.emplace_back(pixels[i], pixels[i] + (size_t)g.patches() * vit::kPatchK);
    }
    // its rows go to the job's output slot: the engine copies them into the store when the job is done (vision_copy)
    j.udst.push_back({Impl::Vit::RowDst{0, g.rows(), I.out_place(j.slot, off)}});
    oj.imgs.push_back({im[i].span, im[i].row0, g.rows()}), oj.off.push_back(off);
    off += (size_t)g.rows() * imgrows::kQuarterBytes;
  }
  {
    std::lock_guard<std::mutex> l(V.mu);
    for (int i = 0; i < n; ++i) V.bdone.erase({key, im[i].span});
    V.inflight[key] += n;
    V.out_jobs[{key, im[0].span}] = std::move(oj);
    V.q.push_back(std::move(j));
  }
  V.cv.notify_all();
}

void Model::vision_run_beside(int key, int span, int row0, int nh, int nw, const uint8_t* pixels) {
  Impl& I = *d_;
  Impl::Vit& V = I.vit;
  if (!V.bsms) die("model: an image beside decode on rank %d, which has no green context for it", I.rank);
  if (!V.w || !V.area || V.area_bytes < Model::vision_area_bytes())
    die("model: an image beside decode on rank %d, which holds no image encoder work area of its size", I.rank);
  if (V.mid_key && I.core->img_find(V.mid_key)) die("model: image %d of flight %d beside decode while image %d of flight %d is between its blocks", span, key, V.mid_span, V.mid_key);
  const vit::Grid g = vit::make_grid(nh, nw);
  if (nh < 1 || nw < 1 || g.patches() > vit::kMaxPatches || g.rows() > 1024)
    die("model: image %d of flight %d: %d x %d patches", span, key, nh, nw);
  const imgrows::Ledger::Rows* fr = I.core->img_find(key);
  if (!fr || row0 < 0 || (size_t)row0 + (size_t)g.rows() > fr->rows)
    die("model: image %d of flight %d: its %d rows from row %d are not among the flight's %zu", span, key, g.rows(), row0, fr ? fr->rows : 0);
  Impl::Vit::Job j;
  j.key = key, j.span = span, j.row0 = row0, j.nh = nh, j.nw = nw;
  j.save.push_back(V.arm.count({key, span}) ? 1 : 0);  // an armed image's rows are copied out of the slot by the worker
  if (I.rank == 0) {
    if (!pixels) die("model: image %d of flight %d beside decode: rank 0 has no pixels", span, key);
    j.px.assign(pixels, pixels + (size_t)g.patches() * vit::kPatchK);
  }
  // its rows go to the job's output slot: the worker writes nothing of the store; the engine copies them in when the job is done
  Impl::Vit::OutJob oj;
  oj.keep.assign(1, nullptr);
  {
    std::lock_guard<std::mutex> l(V.mu);
    j.slot = oj.slot = V.out.take(&j.use);
  }
  // rank 0 queues a job only when a slot is free (vision_out_free), and every rank's slots change by the same commands in the same order
  if (j.slot < 0) die("model: BUG: a job beside decode queued on rank %d with no output slot free (flight %d)", I.rank, key);
  j.dst.push_back({0, g.rows(), I.out_place(j.slot, 0)});
  oj.imgs.push_back({span, row0, g.rows()}), oj.off.push_back(0);
  {
    std::lock_guard<std::mutex> l(V.mu);
    V.bdone.erase({key, span});
    ++V.inflight[key];
    V.out_jobs[{key, span}] = std::move(oj);
    V.q.push_back(std::move(j));
  }
  V.cv.notify_all();
}

int Model::vision_span_state(int key, int span, double* ms) const {
  const Impl::Vit& V = d_->vit;
  std::lock_guard<std::mutex> l(V.mu);
  const auto it = V.bdone.find({key, span});
  if (it == V.bdone.end()) return 0;
  if (ms) *ms = it->second.second;
  return it->second.first == kVitOk ? 1 : it->second.first == kVitLoadBad ? 2 : -1;  // 2 means a stored image's load said no, so the image is to be encoded
}

void Model::vision_drain(int key, bool encodes_only) { d_->vit_drain(key, encodes_only); }
void Model::vision_on_done(std::function<void()> f) { d_->vit.on_done = std::move(f); }

bool Model::vision_busy() const {
  std::lock_guard<std::mutex> l(d_->vit.mu);
  return !d_->vit.inflight.empty();
}

uint8_t* Model::Impl::out_place(int slot, size_t off) {
  return static_cast<uint8_t*>(vit.area) + Model::vision_out_off() + (size_t)slot * Model::kVitOutSlotBytes + off;
}
static_assert(Model::kVitOutSlotBytes == 2 * 1024 * imgrows::kQuarterBytes, "an output slot holds two images of 1,024 quarter rows");

// kCmdVitCopy on every rank, in order: the job whose first image is (key, span) is done on rank 0, so its collectives ended on every
// rank; what is left of it here is local (a few ms at most). Its rows go from its slot into the flight's numbers as they are NOW (a move
// since it was queued changed nothing for it), on the engine's stream ahead of any later read; the slot is free once that copy ran
void Model::Impl::vit_copy(int key, int span) {
  Vit::OutJob oj;
  {
    std::unique_lock<std::mutex> l(vit.mu);
    const auto it = vit.out_jobs.find({key, span});
    if (it == vit.out_jobs.end()) return;  // its flight was freed (vit_out_drop), or it was never queued here
    oj = std::move(it->second);
    vit.out_jobs.erase(it);
    vit.cv.wait(l, [&] { return vit.bdone.count({key, span}) > 0; });
  }
  bool ok = true;
  {
    std::lock_guard<std::mutex> l(vit.mu);
    for (const auto& im : oj.imgs) {
      const auto b = vit.bdone.find({key, im[0]});
      ok = ok && b != vit.bdone.end() && b->second.first == Model::kVitOk;
    }
  }
  // a stored image's load ends here, on every rank in the same command: its vote was the same on every rank, so the entry is released (read: free to be a victim
  // again) or, when any rank's rows were not whole, dropped on all of them
  if (oj.load) core->result_release(oj.rkey, ok);
  const uint8_t* base = out_place(oj.slot, 0);
  if (ok)
    for (size_t i = 0; i < oj.imgs.size(); ++i) {
      const size_t row0 = (size_t)oj.imgs[i][1], rows = (size_t)oj.imgs[i][2];
      imgrows::runs(row0, row0 + rows, [&](size_t r, size_t cnt) {
        CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(img_row(key, r)), base + oj.off[i] + (r - row0) * imgrows::kQuarterBytes,
                                   cnt * imgrows::kQuarterBytes, cudaMemcpyDeviceToDevice, st));
      });
    }
  CUDA_CHECK(cudaEventRecord(vit.out_ev[oj.slot], st));
  if (ok && !oj.load)
    for (size_t i = 0; i < oj.imgs.size(); ++i)  // armed images: their rows are in the store now; the worker copied them out of the slot for the writer (when it could)
      res_save(key, oj.imgs[i][0], oj.imgs[i][1], oj.imgs[i][2], i < oj.keep.size() ? oj.keep[i] : nullptr, false);
  {
    std::lock_guard<std::mutex> l(vit.mu);
    vit.out_ev_set[oj.slot] = true;
    vit.out.release(oj.slot);
    const auto w = vit.written.find(key);
    if (ok && w != vit.written.end())
      for (const auto& im : oj.imgs)
        if ((size_t)im[0] < w->second.size()) w->second[(size_t)im[0]] = 1;
  }
  vit.cv.notify_all();
}

// ---- stored image results (img_results.h, result_io.h) -----------------------------------------------------------------------------------
// The file side and the writer's thread, made with the tier (there is no buffer: an image's rows are copied into heap memory when it is handled). Returns false when there is no tier or no file.
bool Model::Impl::res_open() {
  Vit& V = vit;
  if (V.rw) return true;
  if (V.ropen_tried || !core->g.results) return false;
  V.ropen_tried = true;
  const std::string path = core->disk_path();
  if (path.empty()) return false;
  auto io = std::make_unique<resio::ResultIO>(path, (uint32_t)rank);
  if (!io->ok()) {
    std::printf("model: rank %d: the stored image results cannot open %s: none is stored or read on this rank\n", rank, path.c_str());
    return false;
  }
  V.rio = std::move(io);
  V.rw = std::make_shared<resio::ResultWriter>(V.rio.get(), Vit::kKeepCap, [this](size_t n) { file_note_written(n); });
  file_set_gate(V.rw->gate());
  core->on_result_free = [w = std::weak_ptr<resio::ResultWriter>(V.rw)](uint64_t save) {  // when an entry is dropped, its write is cancelled and its outcome forgotten
    if (const auto rw = w.lock()) rw->cancel(save);
  };
  if (rank == 0) std::printf("model: stored image results: %s is read and written with %s I/O\n", path.c_str(), V.rio->direct() ? "direct" : "buffered");
  return true;
}

// A heap buffer of `bytes` for rows on their way to the writer, counted against kKeepCap and freed when the last holder lets go (the write's end, or a job dropped).
// Null when over the cap or out of memory; the image is then not stored (never a wait, never an error of the request).
Model::Impl::Vit::Keep Model::Impl::res_keep(size_t bytes) {
  Vit& V = vit;
  if (V.kept_bytes.load() + bytes > Vit::kKeepCap) return nullptr;
  try {
    auto* v = new std::vector<uint8_t>(bytes);
    V.kept_bytes += bytes;
    return Vit::Keep(v, [&V](std::vector<uint8_t>* p) {
      V.kept_bytes -= p->size();
      delete p;
    });
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

void Model::result_arm(int key, int span, const imgres::Key& rk) {
  if (!d_->core->has_disk_tier() || !d_->core->g.results) return;
  d_->vit.arm[{key, span}] = rk;
}

void Model::results_open() {
  if (d_->core->has_disk_tier()) (void)d_->res_open();
}

bool Model::result_has(const imgres::Key& rk) { return d_->core->result_find(rk) != nullptr; }

bool Model::results_on() { return d_->vit.bsms > 0 && !d_->core->disk_path().empty() && d_->core->g.results; }

Model::ResultStats Model::result_stats() const {
  ResultStats r;
  const StoreCore& c = *d_->core;
  r.entries = c.result_count(), r.blocks = c.result_blocks();
  r.lookups = c.res_counts.lookups, r.hits = c.res_counts.hits, r.loaded = c.res_counts.loaded, r.begun = c.res_counts.begun, r.refused = c.res_counts.refused;
  r.dropped_for_room = c.res_counts.dropped_for_room, r.dropped_bad = c.res_counts.dropped_bad, r.dropped_cut = c.res_counts.dropped_cut, r.recovered = c.res_counts.recovered;
  if (d_->vit.rw) {
    const auto w = d_->vit.rw->stats();
    r.written = w.written, r.write_failed = w.failed, r.write_refused = w.refused, r.bytes_written = w.bytes;
  }
  return r;
}

// Armed image `span` of flight `key` is in the store: its entry is begun (the same on every rank) and its rows go to the writer's thread in a heap buffer: the one the
// worker copied out of the job's slot (`keep`), or, in place (`in_place`: the stream is idle after the vote), copied now. If there is none, the entry is marked failed and a load says no at its vote.
void Model::Impl::res_save(int key, int span, int row0, int rows, Vit::Keep keep, bool in_place) {
  Vit& V = vit;
  const auto it = V.arm.find({key, span});
  if (it == V.arm.end()) return;
  const imgres::Key rk = it->second;
  V.arm.erase(it);
  if (rk.rows != (uint32_t)rows) die("model: image %d of flight %d: %d rows armed, %d written", span, key, (int)rk.rows, rows);
  const StoreCore::ResultPlan p = core->result_begin(rk);
  if (!p.ok) return;
  core->result_ready(rk);
  const bool open = res_open();
  const size_t n = imgres::bytes_of((size_t)rows);
  if (!keep && open && in_place && (keep = res_keep(n))) {
    imgrows::runs((size_t)row0, (size_t)row0 + (size_t)rows, [&](size_t r, size_t cnt) {
      CUDA_CHECK(cudaMemcpyAsync(keep->data() + (r - (size_t)row0) * imgrows::kQuarterBytes, img_row(key, r), cnt * imgrows::kQuarterBytes, cudaMemcpyDeviceToHost, st));
    });
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
  if (!open) return;
  if (!keep || keep->size() != n || !V.rw->submit(rk, p.save, p.used, p.blocks, keep->data(), n, nullptr, [keep] {})) V.rw->mark_failed(p.save);
}

// kCmdVitLoad on every rank: the stored image `rk`, as a job of the worker in the order the commands came, into an output slot like an encode's. The entry is
// held (its use number moves and it is not a victim) until the job's copy or the flight's end releases it. Nothing here waits for the file.
void Model::vision_load(int key, int span, int row0, const imgres::Key& rk) {
  Impl& I = *d_;
  Impl::Vit& V = I.vit;
  if (!V.bsms) die("model: a stored image beside decode on rank %d, which has no green context for it", I.rank);
  if (!V.area || V.area_bytes < Model::vision_area_bytes()) die("model: a stored image on rank %d, which holds no image encoder work area", I.rank);
  const imgrows::Ledger::Rows* fr = I.core->img_find(key);
  const int rows = (int)rk.rows;
  if (!fr || row0 < 0 || rows < 3 || rows > 1024 || (size_t)row0 + (size_t)rows > fr->rows)
    die("model: stored image %d of flight %d: its %d rows from row %d are not among the flight's %zu", span, key, rows, row0, fr ? fr->rows : 0);
  Impl::Vit::Job j;
  j.key = key, j.span = span, j.row0 = row0, j.load = true;
  if (const imgres::Entry* e = I.core->result_peek(rk)) j.ent = *e;  // if there is none (it was dropped meanwhile), the job's vote says no
  else j.ent.key = rk;
  I.core->result_use(rk);
  Impl::Vit::OutJob oj;
  oj.load = true, oj.rkey = rk;
  {
    std::lock_guard<std::mutex> l(V.mu);
    j.slot = oj.slot = V.out.take(&j.use);
  }
  if (j.slot < 0) die("model: BUG: a stored image queued on rank %d with no output slot free (flight %d)", I.rank, key);
  j.dst.push_back({0, rows, I.out_place(j.slot, 0)});
  oj.imgs.push_back({span, row0, rows}), oj.off.push_back(0);
  {
    std::lock_guard<std::mutex> l(V.mu);
    V.bdone.erase({key, span});
    ++V.inflight[key];
    ++V.loads[key];
    V.out_jobs[{key, span}] = std::move(oj);
    V.q.push_back(std::move(j));
  }
  V.cv.notify_all();
}

// The worker's load job: the entry's write has ended (it is a hit right after its save), its blocks are read and every head, zone and sum checked, and the rows
// go to the slot; then one vote on the same host all-gather an encode's vote uses: every rank says whether its quarter is whole, and any no becomes every rank's answer.
int Model::Impl::vit_load_on(const Vit::Job& j) {
  Vit& V = vit;
  bool ok = V.rio && V.rw && !j.ent.blocks.empty();
  const size_t n = imgres::bytes_of((size_t)j.ent.key.rows);
  std::vector<uint8_t> rows;
  if (ok) ok = V.rw->wait(j.ent.save);  // false means this rank's write failed or was never made
  if (ok) {
    rows.resize(n);
    ok = V.rio->read(j.ent, rows.data()) == resio::Verdict::kOk;
  }
  if (ok && (j.dst.size() != 1 || (size_t)j.dst[0].cnt * imgrows::kQuarterBytes != n)) ok = false;
  if (ok) {
    CUDA_CHECK(cudaMemcpyAsync(j.dst[0].dst, rows.data(), n, cudaMemcpyHostToDevice, V.bst));
    CUDA_CHECK(cudaStreamSynchronize(V.bst));
  }
  uint64_t vote = ok ? 1 : 0, all[comm::kRanks] = {};
  V.bring->allgather_host(&vote, all, sizeof vote, comm::kCallVit);
  bool all_ok = true;
  for (int r = 0; r < comm::kRanks; ++r) all_ok = all_ok && all[r] == 1;
  if (!all_ok && rank == 0) std::printf("model: stored image %d of flight %d: not whole on every rank (votes %llu %llu %llu %llu): it is encoded\n", j.span, j.key, (unsigned long long)all[0], (unsigned long long)all[1], (unsigned long long)all[2], (unsigned long long)all[3]);
  return all_ok ? Model::kVitOk : Model::kVitLoadBad;
}

// A flight's rows freed (img_free; key 0: every flight's): its jobs never reach the store, and their slots are free now (one still queued
// or running writes only its slot, before any later job of that slot: the queue's order); nothing waits for the encoder
void Model::Impl::vit_out_drop(int key) {
  std::vector<imgres::Key> held;  // the loads that will never reach their copy: their entries are released (read: unpinned, kept)
  {
    std::lock_guard<std::mutex> l(vit.mu);
    for (auto it = vit.out_jobs.begin(); it != vit.out_jobs.end();) {
      if (key != 0 && it->first.first != key) {
        ++it;
        continue;
      }
      if (it->second.load) held.push_back(it->second.rkey);
      vit.out.release(it->second.slot);  // free at once: a job queued into it later runs after this one (vit_slots.h)
      it = vit.out_jobs.erase(it);
    }
  }
  for (const imgres::Key& k : held) core->result_release(k, true);
  for (auto it = vit.arm.begin(); it != vit.arm.end();) it = key == 0 || it->first.first == key ? vit.arm.erase(it) : std::next(it);  // its images will not be written
  vit.cv.notify_all();
}

void Model::vision_copy(int key, int span) { d_->vit_copy(key, span); }

int Model::vision_out_free() const {
  std::lock_guard<std::mutex> l(d_->vit.mu);
  return d_->vit.out.free_count();
}

// Whether a job whose rows wait in an output slot is done (out_jobs: queued, not yet copied out nor dropped; bdone: the worker ended it):
// its copy is due. The server's next pass issues it (beside_sweep) and its slot is free; a reader waiting for a slot stops waiting on
// this, so that pass comes (pull::slot_waits)
bool Model::vision_out_due() const {
  std::lock_guard<std::mutex> l(d_->vit.mu);
  for (const auto& kv : d_->vit.out_jobs)
    if (d_->vit.bdone.count(kv.first)) return true;
  return false;
}


// Waits until no job of flight `key` (0 means any flight) is queued or running. With `encodes_only`, a stored image's load is not waited for (it writes only its slot,
// and the engine's loop never waits for the SSD); a stop or a change of the work area waits for all.
void Model::Impl::vit_drain(int key, bool encodes_only) {
  std::unique_lock<std::mutex> l(vit.mu);
  vit.cv.wait(l, [&] {
    if (!encodes_only) return key == 0 ? vit.inflight.empty() : vit.inflight.count(key) == 0;
    int jobs = 0, loads = 0;
    for (const auto& [k, n] : vit.inflight)
      if (key == 0 || k == key) jobs += n;
    for (const auto& [k, n] : vit.loads)
      if (key == 0 || k == key) loads += n;
    return jobs <= loads;
  });
}

void Model::Impl::vit_beside_loop() {
  CUDA_CHECK(cudaSetDevice(vit.device));
  // the primary context stays current: launches on bcomm stay on the green context's SMs whatever is current
  if (vit.bcompute_green && cuCtxSetCurrent(static_cast<CUcontext>(vit.bctx)) != CUDA_SUCCESS) die("model: rank %d: the image encoder's green context could not be made current", rank);
  // every kernel this thread launches, loaded in its context now, while nothing runs: CUDA loads a kernel lazily at its first launch and
  // the load waits for the running kernels, which beside decode include collectives that spin for the other ranks, whose next step this
  // rank's main thread cannot launch while the load holds the driver's lock (a deadlock at the first image). A memset too
  // (rank 0's pixel padding)
  vit::load_kernels();
  comm::load_kernels();
  for (cudaEvent_t* e : {&vit.bfork, &vit.bjoin, &vit.bstage_ev[0], &vit.bstage_ev[1]})  // a unit's events, in this context
    CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  {
    void* scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, 4096));
    CUDA_CHECK(cudaMemsetAsync(scratch, 0, 4096, vit.bst));
    CUDA_CHECK(cudaStreamSynchronize(vit.bst));
    CUDA_CHECK(cudaFree(scratch));
  }
  {
    std::lock_guard<std::mutex> l(vit.mu);
    vit.bready = true;
  }
  vit.cv.notify_all();
  for (;;) {
    Vit::Job j;
    {
      std::unique_lock<std::mutex> l(vit.mu);
      vit.cv.wait(l, [&] { return vit.bstop || !vit.q.empty(); });
      if (vit.q.empty()) return;
      j = std::move(vit.q.front());
      vit.q.pop_front();
    }
    // the watchdog's deadline counts the whole job, from here
    const auto t0 = std::chrono::steady_clock::now();
    vit.job_t0 = std::chrono::duration<double>(t0.time_since_epoch()).count();
    if (j.slot >= 0) {  // its output slot: free when it was queued (vit_slots.h), so the worker never waits for a copy, only for the
                        // last copy's reads on the GPU (its event), which wait for nothing of the encoder
      bool ok = false, ev = false;
      {
        std::lock_guard<std::mutex> l(vit.mu);
        ok = vit.out.ready(j.slot, j.use), ev = vit.out_ev_set[j.slot];
      }
      if (!ok) die("model: BUG: rank %d's encoder worker found output slot %d still in use (flight %d)", rank, j.slot, j.key);
      if (ev) CUDA_CHECK(cudaEventSynchronize(vit.out_ev[j.slot]));  // the last copy out of it has read it
    }
#ifdef DSGB10_TEST_FAULTS
    // DSGB10_VIT_FREEZE=rank:R,ms:M (a fault test): rank R's worker waits M ms before its first job, its peers' gathers
    // spinning meanwhile on their green contexts; decode must not notice (main never waits on the encoder)
    if (static bool frozen = false; !frozen) {
      int fr = -1, fms = 0;
      if (const char* e = std::getenv("DSGB10_VIT_FREEZE"); e && std::sscanf(e, "rank:%d,ms:%d", &fr, &fms) == 2 && fr == rank) {
        frozen = true;
        std::printf("rank %d: image encoder beside decode: frozen %d ms before its first job (DSGB10_VIT_FREEZE)\n", rank, fms);
        std::this_thread::sleep_for(std::chrono::milliseconds(fms));
      }
    }
#endif
    if (j.load) {  // a stored image: it is read and checked, its rows go into the slot, and there is one vote (no GPU work of the encoder's)
      const int lst = vit_load_on(j);
      const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      {
        std::lock_guard<std::mutex> l(vit.mu);
        vit.bdone[{j.key, j.span}] = {lst, lms};
        if (--vit.inflight[j.key] <= 0) vit.inflight.erase(j.key);
        if (--vit.loads[j.key] <= 0) vit.loads.erase(j.key);
      }
      vit.job_t0 = 0;
      vit.cv.notify_all();
      if (vit.on_done) vit.on_done();
      continue;
    }
    const int n = j.unit.empty() ? 1 : (int)j.unit.size();
    int stt;
    const bool unit1 = n == 1 && vit_one_as_unit(j.nh, j.nw);
    if (n >= 2 || unit1) {
      UnitEnv e;
      e.base = vit.bst, e.vs0 = vit.bvs[0], e.vs1 = vit.bvs[1], e.comm = vit.bcomm;
      e.fork = vit.bfork, e.join = vit.bjoin, e.stage0 = vit.bstage_ev[0], e.stage1 = vit.bstage_ev[1];
      e.ch = &vit.bch, e.hr = vit.bring, e.gather_blocks = std::min(vit::kOverlapGatherBlocks, comm::grid_blocks(vit.bsms));
      e.dst = &j.udst;
      std::vector<const uint8_t*> px;
      for (const auto& p : j.upx) px.push_back(p.data());
      int bad = -1;
      if (unit1) {
        const Model::VitUnitImage im1{j.span, j.row0, j.nh, j.nw};
        const std::vector<std::vector<Vit::RowDst>> ud1{j.dst};
        const uint8_t* px1 = j.px.empty() ? nullptr : j.px.data();
        e.dst = &ud1;
        stt = vit_unit_on(j.key, &im1, 1, &px1, &bad, e);
      } else {
        stt = vit_unit_on(j.key, j.unit.data(), n, px.empty() ? nullptr : px.data(), &bad, e);
      }
    } else {
      stt = vit_run_on(j.key, j.span, j.row0, j.nh, j.nw, 0, (int)vit.w->blocks.size(), j.px.empty() ? nullptr : j.px.data(), vit.bst, vit.bch,
                       vit.bring, &j.dst, vit.bcompute_green ? nullptr : vit.bcomm);
    }
    // the rows of an armed image go to heap memory now, from the slot, by this thread (the engine's thread never waits for the GPU for them); none when over the cap
    std::vector<Vit::Keep> kept((size_t)n);
    if (stt == Model::kVitOk)
      for (int i = 0; i < n && i < (int)j.save.size(); ++i) {
        if (!j.save[(size_t)i]) continue;
        const Vit::RowDst& d = n >= 2 ? j.udst[(size_t)i][0] : j.dst[0];
        const size_t bytes = (size_t)d.cnt * imgrows::kQuarterBytes;
        if ((kept[(size_t)i] = res_keep(bytes))) {
          CUDA_CHECK(cudaMemcpyAsync(kept[(size_t)i]->data(), d.dst, bytes, cudaMemcpyDeviceToHost, vit.bst));
          CUDA_CHECK(cudaStreamSynchronize(vit.bst));
        }
      }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
      std::lock_guard<std::mutex> l(vit.mu);
      if (const auto oj = vit.out_jobs.find({j.key, n >= 2 ? j.unit[0].span : j.span}); oj != vit.out_jobs.end() && oj->second.keep.size() == (size_t)n) oj->second.keep = std::move(kept);
      if (n >= 2) {
        for (const Model::VitUnitImage& u : j.unit) vit.bdone[{j.key, u.span}] = {stt, ms / n};  // a failed vote fails every image of it
      } else {
        vit.bdone[{j.key, j.span}] = {stt, ms};
      }
      vit.inflight[j.key] -= n;
      if (vit.inflight[j.key] <= 0) vit.inflight.erase(j.key);
    }
    vit.job_t0 = 0;
    vit.cv.notify_all();
    if (vit.on_done) vit.on_done();
  }
}

}  // namespace model
