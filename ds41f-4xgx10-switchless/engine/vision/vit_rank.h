// One rank's own run of the split tower, as a phase machine, and the one-GPU driver that steps four of them.
//
// run_split (vit.h) is a sequence of phases, each "all four ranks compute, then one gather": it cannot be cut into
// four calls a rank after another. A RankRun is the same sequence seen from one rank: step() runs this rank's compute
// up to the next gather and says what to gather; whoever drives it (the ring, or run_lockstep's copies) gathers and
// calls step() again. The arithmetic is the split run's, kernel for kernel, so the bytes are the same.
//
// The gathers of one image, in the order every rank must issue them:
//   pixels            (only when the range starts at block 0) four blocks of pixel_block_bytes(n)
//   per block         o, x after wo, h, x after w2: four blocks of n * 256, n * 256, n * 704, n * 256 elements
//   aligner           (only when the range ends at the last block) g and the aligner's output: four blocks of m * 1280
// 4 per block x 32 + 2 + the pixel gather = 131 for a whole image.
//
// Quarter output (RankRunConfig::quarter_span): the aligner's output is not gathered (130 gathers for a whole image) and each
// rank writes only its quarter of the span: rank r writes columns [1280 r, 1280 r + 1280) of every span row, row-major
// [rows][1280] (rows = grid.rows(): the start row, each aligner row's lw tokens and its newline, the end row; the start,
// newline and end rows are rank r's quarter of those weight rows). The four quarters side by side, rank order, are the
// whole span's [rows][5120] bytes (vit_test --quarter, vit_ring_test quarter).
//
// Row chunks (vit_chunk.h): RankRunConfig::chunks (1: none; 0: the default rule) cuts an image's rows into
// chunks; a block then makes C gathers per phase, laid out chunk-major, and step() takes a WaitFn to wait
// for the gathers a unit reads.
//
// A gather is in place: `buf` holds four equal blocks, this rank's own at buf + rank * block_bytes already written;
// after the gather every block is there. Block sizes are multiples of 16 bytes.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "vision/vit.h"
#include "vision/vit_chunk.h"

namespace vit {

// What to gather next.
struct GatherPoint {
  void* buf;           // four blocks of block_bytes each, device memory inside the rank's work area
  size_t block_bytes;  // one rank's block
  const char* what;    // "pixels", "o", "x1", "h", "x2", "g", "aligner": equal on the four ranks at each point
  int index = 0;
  int chunk = 0;
};
using WaitFn = std::function<void(int index)>;

struct RankRunConfig {
  const DevWeights* w = nullptr;  // this rank's quarter of the weights (slice_rank / its weight file)
  int rank = 0;
  Grid grid{};
  void* work = nullptr;  // rank_work_bytes(grid.patches(), grid.merged()) of device memory
  // When set, x, big and y (the all-gathers' targets) are in this area of device or registered host memory
  // instead of the work area's.
  void* land = nullptr;
  // The image's padded pixels, u8 [nh*14][nw*14][3] on the device: rank 0 only (the other ranks pass null; their
  // copy of the image arrives with the pixel gather). Needed when the range starts at block 0. When it is
  // pixel_slot(work, ...) itself, the caller has already written block 0 of the pixel slot (the image, then zeros up to
  // pixel_block_bytes) and the run neither clears nor copies it.
  const uint8_t* pixels = nullptr;
  // Rank 0, a range from block 0: the caller writes block 0 of the pixel slot itself (the image, then zeros up to
  // pixel_block_bytes) on the run's stream before the run's first step, as with pixels == pixel_slot(work, ...), for a caller
  // that does not know the work area when it makes the config (run_overlapped's slot areas: OverlapSetup::on_image_enter).
  bool pixels_staged = false;
  bf16* span = nullptr;  // [grid.rows()][5120] on the device ([rows][1280] with quarter_span): written when the range ends at
                         // the last block; may be null
  bool quarter_span = false;  // no aligner gather; this rank's quarter of every span row (see the top of this file)
  // Device: when set and the range runs the aligner (it ends at the last block), the step after the "g" gather landed first
  // queues vit::digest_to of merger 1's whole output (G1, [m][5120] as four blocks of 1280; identical on the four ranks once
  // gathered) into *g1_sum, with no stream sync: a vote compares the four ranks' sums (the last all-gather of a quarter-output
  // run). Uses the work area's digest scratch.
  uint64_t* g1_sum = nullptr;
  Wrong wrong = Wrong::None;  // the test errors that live in the run (as run_split's)
  cudaStream_t st = nullptr;
  // Blocks [b0, b1) of the tower; b1 < 0: through the last block. A range that starts at 0 begins with the pixel
  // gather and the patch embedding; one that ends at the last block ends with the aligner and the span.
  int b0 = 0, b1 = -1;
  // When set (rank 0 of a test): a digest of x after every block of the range, layout independent (blocks the stream:
  // test use only).
  std::vector<uint64_t>* trace = nullptr;
  // The row chunks: 1 = none; 0 = the default rule (the same on all ranks: a function of the grid); n >= 2
  // = that many. Every rank must agree.
  int chunks = 1;
  bool wave_split = false;
};

class RankRun {
 public:
  explicit RankRun(const RankRunConfig& c);

  // Runs this rank's compute up to the next gather and returns true with it in *g; the caller gathers, in place and
  // on the same stream, and calls step() again. Returns false (nothing to gather) once the range is complete: the
  // work is queued on the stream, the caller synchronizes. Every call only queues work.
  bool step(GatherPoint* g, const WaitFn& wait = {});
  bool done() const { return next_ >= steps_.size(); }
  int gathers_issued() const { return issued_; }
  int chunks() const { return plan_.chunks(); }
  const ChunkPlan& plan() const { return plan_; }

  static int gather_count(int b0, int b1, int nblocks, bool quarter_span = false, int chunks = 1);

  // What persists between two calls of one image (a RankRun for [0, k) and another for [k, nblocks)): the work area's
  // x (all four blocks, gathered) and the rotary table. Nothing else is read before it is written; every other buffer
  // is rewritten by the range that uses it, and the RankRun itself keeps nothing the next one needs.
  // Test use: sets every other buffer of the work area to 0xFF (bf16 NaN) so a later range that read one would show it.
  static void poison_all_but_state(void* work, const Grid& g, cudaStream_t st);

 private:
  void flush_trace();
  void run_unit(const Unit& u);

  RankRunConfig c_;
  int n_, m_, nblocks_, b1_, issued_ = 0;
  ChunkPlan plan_;
  std::vector<Step> steps_;
  size_t next_ = 0;
  bool trace_pending_ = false;
};

// Bytes of one block of the pixel gather for n patches: 588 n rounded up to 16 (the padding is zero).
size_t pixel_block_bytes(int patches);
// One rank's work area for a RankRun: split_work_bytes plus the pixel slot (four pixel blocks).
size_t rank_work_bytes(int patches, int merged);
size_t land_bytes(int patches);
// The pixel slot inside a work area made for (patches, merged): four blocks of pixel_block_bytes(patches), block 0 first.
uint8_t* pixel_slot(void* work, int patches, int merged);
// After a range that ended at the last block: rows [first, first + count) of the image's span (the aligner's output in the
// work area, with the start, newline and end rows) written to dst [count][5120] on the device. The caller cuts the span into
// the runs it needs (rows of one store number), so the rows go to their place with no copy.
void write_span_rows(const DevWeights& w, void* work, const Grid& g, int first, int count, bf16* dst, cudaStream_t st);
// Never after a quarter_span range: the other three ranks' blocks of the aligner's output were not gathered and hold whatever
// the work area's last gathered image left there (identical on the four ranks, so a vote over whole rows agrees on them).
// The same after a quarter_span range: rank `rank`'s quarter of rows [first, first + count), dst [count][1280] (columns
// [1280 rank, 1280 rank + 1280) of the whole span; the layout at the top of this file). Valid after a whole range too.
void write_span_rows_quarter(const DevWeights& w, void* work, const Grid& g, int rank, int first, int count, bf16* dst,
                             cudaStream_t st);
constexpr int kSpanQuarter = kLm / kRanks;  // 1280 columns of a span row on each rank

// What the one-GPU driver does beyond a plain run.
struct LockstepOpts {
  int b0 = 0, b1 = -1;                       // the blocks to run (as RankRunConfig)
  int skip_gather = -1;                      // test only (a negative control): do not perform the gather of this index
  std::vector<uint64_t>* trace = nullptr;    // rank 0's digests of x after each block
  int* gathers = nullptr;                    // out: the gathers rank 0 issued
  bool quarter_span = false;                 // spans[r] get rank r's quarter, [rows][1280] (RankRunConfig::quarter_span)
  int chunks = 1;
  bool wave_split = false;
  void* const* lands = nullptr;
};

// Steps four RankRuns on one GPU, in lockstep: every rank computes to its next gather point, then the four blocks
// are copied into every rank's buffer (what run_split does), until all four are done. Dies when the four ranks do
// not stop at the same gather. works[r] holds rank_work_bytes(); spans[r] (may be null) gets rank r's span rows.
// Rank 0 takes the pixels from `img`, the others get them from the pixel gather.
void run_lockstep(const DevWeights* w /*[4]*/, const Image& img, void* const works[kRanks], bf16* const spans[kRanks],
                  Wrong wrong, const LockstepOpts& opts, cudaStream_t st);

}  // namespace vit
