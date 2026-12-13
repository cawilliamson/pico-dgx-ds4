// The image encoder's output slots beside decode: a job queued beside decode writes its images' quarter rows into
// one slot of the encoder's work area, and the engine copies them into the store when the job is done (kCmdVitCopy). A slot is used, then
// released (copied out, or dropped with its flight's rows), then used again. Every change is made by a command, in the same order on every
// rank (a job queued, copied, or dropped with its flight), so every rank's slots are the same at every command. Host-testable: no CUDA.
// A job is queued only into a free slot (take() refuses when none is): the worker, which runs the jobs in order, then never waits for a
// copy, so a wait for the worker (a drain) always ends. Were slots given in turn whatever their state, the fifth job of five not copied
// would wait for the first's copy, which the engine issues only after its drain: every rank would hang. A slot dropped with its flight is
// free at once: a job queued into it later runs after the dropped one (the queue's order), which wrote only the slot.
#pragma once

#include <cstdint>

namespace model::vitslots {

// How many output slots the encoder beside decode has (Model::kVitOutSlots), and the jobs `images` images make (two a job: serve.cpp's
// units, pull::kBesideUnitMax). Sixteen: a prompt piece's images are then all queued at once (40 images are read in pieces of
// 13-14 images, 7 jobs; a 5,000-row piece of the smallest images is 28 images, 14 jobs), so the read waits once a piece, for its last
// image, and the decoders' run beside it ends once a piece, as with no slots. With four slots the read would run again every four jobs: one
// to three more run edges a piece (vit_slots_test). Their cost: 16 x 5.0 MiB = 80 MiB of the encoder's work area on each rank, lent
// only while image requests run (ESTIMATED with the areas' 391.6 MiB: 471.6 MiB, inside the area's 3 groups of 534 MiB).
constexpr int kOutSlots = 16;
constexpr int jobs_for(int images) { return (images + 1) / 2; }

template <int N>
struct Slots {
  uint64_t uses[N] = {}, freed[N] = {};  // each slot's uses given out and released
  int next = 0;                          // where the next take() looks first

  bool is_free(int s) const { return freed[s] == uses[s]; }
  int free_count() const {
    int n = 0;
    for (int s = 0; s < N; ++s) n += is_free(s) ? 1 : 0;
    return n;
  }
  // a free slot for a new job, from `next` on, and its use of it (1, 2, ...); -1: none is free (the job may not be queued)
  int take(uint64_t* use) {
    for (int k = 0; k < N; ++k) {
      const int s = (next + k) % N;
      if (!is_free(s)) continue;
      next = (s + 1) % N;
      *use = ++uses[s];
      return s;
    }
    return -1;
  }
  // its use copied into the store, or dropped with its flight's rows
  void release(int s) { ++freed[s]; }
  // whether the job holding use `use` of slot s may write it: every use before it was released
  bool ready(int s, uint64_t use) const { return freed[s] + 1 >= use; }
};

}  // namespace model::vitslots
