// Row chunks of one image: the plan, the schedule of compute units and gathers, the paper model. Host only.
//
// A block of the tower is five compute stages, four of them ending in a gather:
// A(c)  norm1 + wqkv with rope, rows of chunk c          reads x of chunk c (from x2(c) of the block before)
//   B(c)  attention, query rows of chunk c, all keys       reads A of EVERY chunk (the keys)  -> gather o(c)
//   C(c)  wo with the residual add                         reads o(c)                         -> gather x1(c)
//   D(c)  norm2 + w1 with swiglu                           reads x1(c)                        -> gather h(c)
//   E(c)  w2 with the residual add                         reads h(c)                         -> gather x2(c)
// The compute stream runs A0 .. A(C-1) B0 | B1 | .. and the comm stream the gathers in (block, phase, chunk)
// order, the same on every rank: computed from the image's grid alone.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "vision/vit_weights.h"

namespace vit {

constexpr int kChunkRows = 128;
constexpr int kChunkMinPatches = 1024;

struct ChunkPlan {
  std::vector<int> start;
  int chunks() const { return (int)start.size() - 1; }
  int rows(int c) const { return start[(size_t)c + 1] - start[(size_t)c]; }
  int n() const { return start.back(); }
};
// forced 0: 2 chunks from kChunkMinPatches patches; forced >= 1: that many. The boundary is the multiple of
// 128 nearest the middle; wave_aware picks the one within 0.35 n .. 0.65 n with the fewest waves.
ChunkPlan chunk_plan(int patches, int forced = 0, bool wave_aware = false);

enum class Phase { O = 0, X1 = 1, H = 2, X2 = 3 };
const char* phase_name(Phase p);

enum class UnitKind { Embed, A, B, C, D, E, Norm, G1, G2, Tail };

struct Unit {
  UnitKind kind;
  int block = 0, chunk = 0;
  std::vector<int> waits;
};
struct Gather {
  int index;
  const char* what;
  int block = 0, chunk = 0;
  Phase phase = Phase::O;
  size_t elems = 0;
};
struct Step {
  std::vector<Unit> units;
  bool has_gather = false;
  Gather gather;
};

// The steps of the range [b0, b1) of the tower for an image of `patches` patches and `merged` aligner tokens.
std::vector<Step> chunk_schedule(const ChunkPlan& plan, int merged, int b0, int b1, int nblocks, bool quarter_span);

// What the engine runs an image with: two chunks and 1 MiB ring pieces for a lone image from
// kChunkMinPatches, unchunked for two images in flight. DSGB10_VIT_GATHER=today: one chunk.
constexpr uint32_t kGatherPiece = 1u << 20;
struct GatherDefaults {
  int chunks;
  uint32_t piece;
};
GatherDefaults gather_defaults(int patches, int images_in_flight, bool today = false);

// Beside decode the worker's driver queues gather p's step only once gather p - window has landed, so main's
// launches do not wait behind a unit's. In place the window is off.
constexpr int kLaunchWindowBlocks = 2;
inline int launch_window_gathers(int chunks) { return kLaunchWindowBlocks * 4 * (chunks < 1 ? 1 : chunks); }
// The gather whose landing the host waits for before it queues gather p's step; -1 = none.
int window_wait_for(int issued, int window);

// Checks that no landing reaches a reader of the old bytes and no writer touches a block still being sent.
// L1  a unit that reads a slab whole is queued before the step that ends with the next gather landing in it;
// L2  a unit that writes its own quarter of a slab has waited for a gather issued after the last one that
// sent it. Returns one line per violation.
std::vector<std::string> land_hazards(const std::vector<Step>& steps);

// Which buffer holds each gathered tensor and where chunk c's slab starts: chunk-major, four adjacent blocks
// of [rows_c][cb] at element start[c] * 4 * cb, so a chunk's gather is an all-gather over a smaller block.
enum class Tensor { X, O, H };
enum class Buffer { X, Y, Big };
Buffer tensor_buffer(Tensor t);
inline size_t slab_elems(const ChunkPlan& p, int c, int cb) { return (size_t)p.start[(size_t)c] * 4 * (size_t)cb; }
inline size_t block_elems(const ChunkPlan& p, int c, int cb) { return (size_t)p.rows(c) * (size_t)cb; }

// Per block times of a 74 x 74 image (n = 5,476), ms: the compute stages and the gathers.
struct PhaseTimes {
  double a = 0.346, b = 0.813, c = 0.116, d = 0.555, e = 0.243;
  double o = 0.484, x1 = 0.475, h = 1.152, x2 = 0.454;
  double fixed = 0.024;    // a gather's fixed latency, ms
  int n = 5476;            // patches these were measured at
};
// The block part of one image's time, ms: one compute stream, one wire; a chunk of fraction f costs f of a
// stage and fixed + f * (gather - fixed) of a gather.
double chunk_model_ms(const ChunkPlan& plan, int nblocks, const PhaseTimes& t = PhaseTimes());

}  // namespace vit
