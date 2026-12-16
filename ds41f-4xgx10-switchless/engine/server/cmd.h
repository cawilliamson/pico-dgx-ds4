// Rank 0's commands to every rank (docs/engine.md): what the golden modes and the server (serve.cpp)
// tell the followers, and the parts every rank runs alike (the decode loop, prefill chunks, the
// sessions' state operations).
#pragma once
#include <pthread.h>
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "comm/ring.h"
#include "common/log_detail.h"
#include "model/copy.h"
#include "model/model.h"
#include "server/mem_watch.h"
#include "server/pmirror.h"

namespace srv {

double now_s();
void pin_self(int cpu);

// Aborts the process when a step hangs (a collective waiting on a dead peer spins forever).
struct Watchdog {
  std::atomic<double> started{0};
  std::atomic<bool> stop{false};
  // the image encoder beside decode: its job's start (0: idle), the threads whose stacks are asked for past the
  // deadline (the main thread, the worker) and the vision ring's state; set once at the start
  const std::atomic<double>* unit_started = nullptr;
  std::vector<pthread_t> unit_threads;
  comm::Ring* unit_ring = nullptr;
  static constexpr int kUnitDeadlineS = 60;  // a unit is ~0.2-0.6 s; one 60 s long is stuck
  std::thread th;
  Watchdog(int timeout_s, comm::Ring& ring);
  ~Watchdog();
};

// A session's state operation (model.h state_*), applied by every rank in order.
enum : int32_t {
  kStSave = 1,     // state_save(h, a, b)
  kStSnapEnd,      // state_snap_end(h, a)
  kStLoad,         // state_load(h, a)
  kStRestore,      // state_restore(h, a)
  kStRestoreEnd,   // state_restore_end(h)
  kStDrop,         // state_drop(h, a)
  kStFree,         // state_free(h)
  kStCopySnaps,    // state_copy_snaps(h, a, b): h's snapshots at <= b into session a
  kStDropSnap,     // state_drop_snap(h, a)
  kStSnap,         // state_snap(h, a)
  kStSpill,        // state_spill(h)
  kStUnspill,      // state_unspill(h, a, b): at most a numbers taken (0: no limit; < 0: none left, it cuts); b > 0: one unit of a return, the pieces below
                   // position b, at most --kv-join-pieces of them (0: the whole conversation)
  kStKeep,         // state_keep(gen): a planned stop's kept sessions (gen = a | b << 32)
  kStReserve,      // slot_reserve(a, b, h): slot a's memory committed for b positions (the request's prompt and every token), and h
                   // numbers reserved to its image rows (0: none); h names no session here
  kStRelease,      // slot_release(a): slot a's session has left (its state saved first): its memory back to the pool
  kStPin,          // nothing: names session h, which the command's operations (and the store, when it gives chunks back) leave alone
  kStAttach,       // slot_attach(a, h, b): slot a's unit holds session h from now on (its rows are h's chunk lists, no copy); b > 0: only what is split below position b comes back (the restart point), 0: all
  kStFlush,        // state_flush(h): an idle session's pieces in the pool that have no image get one
  kStDiskSize,     // state_disk_resize(a * 64 KiB): the disk tier's file made that long (the dashboard's SSD size)
  kStCheckpoint,   // state_checkpoint(gen): the index a crash comes back to (gen = a | b << 32)
  kStFactor,       // set_slot_factor(a, b): slot a rotates with YaRN factor b (16, 32, 64) from its next step; the store's
                   // session h (when > 0) is tagged with b (state_set_factor)
  kStUnreserve,    // slot_unreserve(a): slot a's reservation to 0 (its request has finished: no reservation held for anyone)
  kStImgTake,      // image_take(h, a, b): flight h's image rows reach a rows (the first take, or a pulling read's growth image by image:
                   // img_rows.h); slot b's reservation for them is spent (h is the flight's key, not a session: nothing is pinned for it)
  kStImgFree,      // image_free(h): flight h's image numbers back to the pool (h = 0: every flight's)
  kStSplit,        // state_split(h, a): at most a of h's whole pieces become quarter slots (never evicts); names no session to pin: the
                   // command is its own, issued by the server between requests (a command's own sessions are pinned, and a pinned one is not split)
  kStJoin,         // state_join(h, a, b): h's pieces below position a that are slots become whole numbers again, at most b numbers
                   // taken (0: no limit) and at most --kv-join-pieces pieces; pins h as any operation does
  kStLast,         // nothing: names session h, which the command's operations evict after every other session (not pinned)
  kStRide,         // the imager's ride with nothing in flight: every rank settles what the four ranks' image streams have finished
                   // and, when h > 0, queues at most a of h's plain pieces' images on its image stream; names no session to pin; the command's live
                   // list is the sessions a request is in flight on. The same function a decoding run's ride calls (split_ride)
  kStMemWatch,     // the memory watch (mem_watch.h): every rank reads MemAvailable and its heap, one host all-gather, rank 0 keeps
                   // the four (mem_watch_view) and prints a line at each new low under the memory kept free; names no session
  kStLossy,        // model::lossy_set(a != 0): the expert re-route on or off on every rank alike; the server issues it between two
                   // commands, requests in flight or not (the dashboard's switch); names no session
  kStPark,         // state_park(h, a, b): slot a's line holds session h at position b: its end bookmark is taken there, the line released, h spilled
                   // (names session h: pinned; acts on slot a, which the command's slot names too)
  kStImgTrim,      // image_trim(h, a): flight h's leading image numbers whose rows are all below row a back to the pool (a pulling read past
                   // them: img_rows.h); names no session
  kStImage,        // state_image(h, a): at most a units of session h that have no image get one now (its plain pieces, its window bookmarks, its
                   // end bookmark), and this rank's image stream is waited for before the next operation: the copy of a conversation that came to
                   // rest, made in the command of its request's end (Server::rest_copy). No exchange between the ranks: each waits for its own stream
                   // at the same place in the same command, and the jobs are settled there
  kStClean,        // state_clean(a): about a numbers' worth of the cache at rest that has no image (the least recently used conversations no line
                   // holds and no request runs on) imaged now, the image stream waited for, the jobs settled: a consumer was short and only
                   // uncopied cache was left (Server::give_back). Names no session itself; the command's kStPin operations name the consumer's own
                   // conversation and its fork base, which are not copied for it
};
struct StateOp {
  int32_t op = 0, h = -1, a = 0, b = 0;
};
void apply_state(model::Model& m, const StateOp& o);

// The memory watch. mem_watch_init (every rank, before the first command): the ring the watch's all-gather runs on and the
// memory left to the host (--pool-free-gib, bytes; 0: the watch reads and reports nothing). mem_watch_note
// (rank 0): the lines the server knows to be over their cap now, named in the report's line, and the bytes of the server's token ids,
// which live in the glibc heap but are a line of their own (--ids-host-mib): rank 0's heap line is its heap less them, so the two lines
// are not counted twice against their caps. mem_watch_view (rank 0): what STATS shows.
void mem_watch_init(comm::Ring* ring, uint64_t keep_bytes);
void mem_watch_note(const std::string& over, uint64_t ids_bytes = 0);
bool mem_watch_on();  // the watch has a floor to watch (--pool-free-gib): without one no watch command is issued
struct MemWatchView {
  uint64_t min_bytes = 0;   // the smallest of the four ranks' latest readings (0: none yet)
  uint64_t low_count = 0;   // new lows under --pool-free-gib reported since the start
  uint64_t avail[4] = {};   // the four ranks' latest readings, rank order
  uint64_t seq = 0;         // the number of watches rank 0 has read (0: none); a run's ride is done when it moves
};
MemWatchView mem_watch_view();

// What rank 0 tells every rank to do next (Ring::allgather_host on the bootstrap sockets, ~0.1-2 ms:
// once per request or chunk, never per decode step).
constexpr int kMaxStop = 32;
constexpr int kMaxSnaps = 16;
constexpr int kMaxOps = 12;
enum : int32_t {
  kCmdStop = 0,     // leave the command loop
  kCmdStep = 1,     // a golden-mode step (model::Ctl)
  kCmdDecode = 2,   // decode_loop
  kCmdTokens = 3,   // set_tokens: n tokens of positions pos0 .. follow as a payload
  kCmdPrefill = 4,  // a prefill chunk (run_prefill)
  kCmdState = 5,    // nothing but the state operations (every command applies ops[0 .. n_ops) first)
  kCmdRows = 6,     // a step of `rows` rows with explicit tokens, sampled with sp, then snaps[] from the ring
  kCmdBatch = 7,    // batch_loop: n sessions decoding together, their BatchEntry's follow as a payload
  // batch_tf_loop: n sessions' teacher-forced rows, `rows` of each per step (the checks and the bench); the
  // BatchEntry's and then their tokens follow as payloads. (20: clear of the batch commands added beside it.)
  kCmdBatchTf = 20,
  kCmdSpecBatch = 8,  // spec_batch_loop: the same with drafts; the Cmd's spec_* fields as kCmdDecode's
  // vision (docs/vision.md): n image spans for the prefill chunks that follow, whose rows are flight pos0's in the store
  // (Model::set_images; n = 0 clears the view and leaves the rows); their bounds (int32 lo[n], hi[n]) follow as a payload,
  // and, when rows = 1 (the flight's first go, after its kStImgTake), the rows (bf16 [sum][5120]) in pieces of at most
  // Model::kImgStageRows rows, each a payload that every rank writes into the store (Model::image_fill)
  kCmdImages = 21,
  // a factor's window (Model::window_open / window_close): rows = the YaRN factor (0: only settle what a closed window
  // owes the pool), pos0 = 0 to open it, 1 to close it. Every rank runs run_window and gets the same status
  kCmdWindow = 22,
  // a tenant's hand-over of the pool's groups (Model::tenant_lend; the Engram row cache is tenant 1, the default): rows =
  // Model::kLendBegin (pos0 = the size to go to, MiB) or Model::kLendPoll (finishes a change once every rank's body has),
  // `tenant` = the tenant's id. Every rank runs run_lend and gets the same status. Windows are never a kCmdLend: they are kCmdWindow
  kCmdLend = 23,
  // the image encoder (Model::vision_run): blocks [vit_b0, vit_b1) of image vit_span of flight vit_key (vit_nh x vit_nw patches; its
  // span's first row among the flight's rows is vit_row0); rank 0 reads the image's pixels from the request's frame (run_vit's
  // argument). Every rank runs run_vit and gets the same status (Model::VitStatus). Nothing follows as a payload.
  kCmdVit = 24,
  // two or more whole images of flight vit_key in one command, two in flight (Model::vision_unit): `n` images whose
  // Model::VitUnitImage records follow as the payload (bcast_payload, 16 bytes each); rank 0 passes their pixels. Every rank runs
  // run_vit_unit and gets the same status (and the same first image whose vote failed).
  kCmdVitUnit = 25,
  // the borrowers' limits (memlimit_client.h, --leases): every rank's side thread is given tenant 2's bytes pos0 MiB as its target (rank 0
  // adds its slice S), and the four ranks' read-back coverage is all-gathered (run_limits): rank 0 grants only what every rank's limit
  // covers, and a shrink goes no lower than what any rank's limit still holds
  kCmdLimits = 26,
  // the encoder beside decode's job whose first image is image vit_span of flight vit_key is done (rank 0 saw it): every rank copies its
  // rows from the encoder's output slot into the flight's numbers on the engine's stream (Model::vision_copy)
  kCmdVitCopy = 27,
};
// kPfCed: a CED chunk (Model::prefill's ced, docs/ced.md). kPfWatch: after queuing the chunk every rank runs the memory watch's reading and
// joins its one host all-gather while the device computes (run_prefill; rank 0 asks for it when the period has passed: mem_watch.h chunk_ride_due).
enum : uint32_t { kPfSample = 1, kPfCed = 2, kPfWatch = 4 };
struct Cmd {
  int32_t op = kCmdStop;
  int32_t rows = 0, pos0 = 0;  // kCmdStep, kCmdRows, kCmdPrefill: the rows; kCmdDecode: the first position
  uint32_t flags = 0;
  // >= 0: the session slot (Model::use_slot) this command and the ones after it act on, from its state
  // operations on; -1: the one before
  int32_t slot = -1;
  // the store's handles of the sessions live in the slots (0: none): pinned like the command's own, so
  // that no allocation evicts the stored part of a session whose working state a slot holds
  int32_t live[model::kMaxSlots] = {};
  int32_t tokens[model::kMaxRows] = {};  // kCmdDecode: tokens[0] is the first step's
  model::Sampling sp{};
  int32_t max_new = 0;  // kCmdDecode: tokens to sample (the loop may compute one more position)
  int32_t limit = 0;    // kCmdDecode: positions below this may be computed
  int32_t n_stop = 0;   // kCmdDecode: ids that end the loop
  int32_t stop[kMaxStop] = {};
  int32_t ahead = 1;       // kCmdDecode: queue the next step before the current one ends (0: diagnostics)
  int32_t n = 0;           // kCmdTokens; kCmdBatch: the entries
  int32_t next = 0;        // kCmdPrefill: rows of the chunk after this one (its Engram lookups start now)
  // kCmdPrefill: the set of row-sized buffers the chunk and its look-ahead run on: 0 the standing set (--prefill-rows), 1 the
  // set lent by the pool (--prefill-rows-max). One value for a request's every piece, the same on every rank.
  int32_t rows_set = 0;
  int32_t handle = -1;     // the session whose window snapshots are taken
  int32_t snap_every = 0;  // kCmdDecode: a window snapshot at every multiple of this position (0: none)
  int32_t n_snaps = 0;     // kCmdPrefill: snapshots inside the chunk; kCmdRows: after the step
  int32_t snaps[kMaxSnaps] = {};
  int32_t n_ops = 0;
  StateOp ops[kMaxOps] = {};
  // DSpark (every rank bound it): kCmdDecode runs the speculative loop, kCmdRows a spec step
  int32_t spec = 0;
  int32_t spec_drafts = 5;   // drafts verified per step, at most
  float spec_thresh = -1.f;  // verify d_j while survival[j - 1] >= this; < 0: lambda * dC (SpecRate)
  float spec_cost[3] = {16.06f, 2.77f, 2.73f};  // ms: a step of one row, each further row (dC), a draft pass
  int32_t spec_force = -1;   // kCmdRows: draft from this token, not the sampled one (teacher-forced checks)
  int32_t spec_probe[model::ops::kDrafts] = {-1, -1, -1, -1, -1, -1, -1};  // kCmdRows, EXPERIMENT: SpecCfg::probe
  // the gate (model::ops kGate*): kGateThresh uses spec_thresh / spec_cost, the others spec_row_ms, the
  // ms of a step verifying 0..5 drafts with its draft pass (measured at 1k of context, docs/engine.md)
  int32_t spec_gate = model::ops::kGateThresh;
  float spec_row_ms[model::ops::kDrafts + 1] = {21.10f, 25.38f, 29.26f, 32.76f, 35.61f, 38.70f, 41.70f, 44.70f};
  // kCmdDecode: the drafts' rate (SpecRate) to start from: a request decoded in slices goes on with the
  // last slice's (DecodeEnd::spec_tok, spec_ms)
  double spec_tok = 1, spec_ms = 0;
  // kCmdLend: the tenant's id (lend.h: 1 the Engram cache, 15 a test build's dummy block)
  int32_t tenant = 1;
  // kCmdVit: the image (see kCmdVit); kCmdImages: vit_reg 1 = the flight's n spans are pixel images, their rows still to be written
  int32_t vit_key = 0, vit_span = 0, vit_row0 = 0, vit_nh = 0, vit_nw = 0, vit_b0 = 0, vit_b1 = 0, vit_reg = 0;
  // kCmdVit, kCmdVitUnit: 1 = the whole image (the unit) is queued beside decode (Model::vision_run_beside: every rank goes on at once; rank 0 reads its state
  // with vision_span_state), 0 = run in place (vision_run)
  int32_t vit_beside = 0, vit_pad = 0;
  // kCmdSpecBatch: the run is a turn of this many steps, the same for every entry (0: no turn, the run goes on to its ends). Every
  // rank stops launching at that many steps, with no step in flight, and ends the entries still decoding with kEndTurn: the count is
  // in the command, so no clock is read on any rank and every rank stops at the same step.
  int32_t turn_steps = 0;
  // kCmdSpecBatch: the groups of entries that take the steps in turn (turns::step_groups; 1: every entry in every step). Rank 0 decides it
  // when the run is formed, from the entries and the row limit, and the command carries it, so every rank takes the same entries in the same
  // step. Entry k is in group k % groups. The run's first step (a given step, one row each) takes every entry.
  int32_t groups = 1;
  // kCmdTokens under copy drafting with DSGB10_COPY_DELTA (pmirror.h; all 0: the tokens as ever). mir_gen: the number of this set
  // of the slot's tokens, which every rank records with the slot. mir_base != 0: the payload is the prompt's tail from pos0,
  // meant for mirrors that hold set mir_base's tokens below pos0: every rank first says whether its record of the slot agrees
  // (tokens_first), and when one does not the payload is the whole prompt [0, pos0 + n) instead. mir_audit (DSGB10_COPY_DELTA=2, a
  // test instrument): the tail goes and is set as with 1, then the whole prompt follows and every rank compares the state the tail
  // left with the whole prompt's set from 0 (tokens_audit).
  uint64_t mir_gen = 0, mir_base = 0;
  int32_t mir_audit = 0;
};

Cmd bcast(comm::Ring& ring, const Cmd& mine);
// c's state operations, on every rank before c's own work, with the sessions c uses pinned in the
// store until the next command: its operations', its handle and the slots' (model.h state_pin)
void apply_ops(model::Model& m, const Cmd& c);
// rank 0's payload of nbytes, to every rank (in pieces of 64 KiB, the bootstrap sockets' limit)
void bcast_payload(comm::Ring& ring, void* data, size_t nbytes, int rank);
// The copy mirrors' records (pmirror.h), kept by every rank from the commands it runs: c's slot, and the steps c runs from
// c.pos0 (the mirror is theirs from there on); a batch's entries, each in its slot from its pos0.
struct BatchEntry;
void mirror_note(pmirror::Book& b, const Cmd& c);
void mirror_note(pmirror::Book& b, const std::vector<BatchEntry>& e);
// kCmdTokens, every rank, after c's state operations and before the payload: the first position of the payload. c.pos0, unless
// c names a set the mirrors must hold (mir_base) and a rank's record of the slot does not agree (one host all-gather of every
// rank's answer; rank 0 says which rank's): then 0, the whole prompt (pmirror::tokens_plan).
struct TokensFirst {
  int from = 0;
  bool agreed = false;  // c.mir_base, and every rank's record agrees
  bool tail = false;    // the payload is a tail onto the mirror (Model::set_tokens' mirror_whole)
  bool audit = false;   // c.mir_audit on that tail: tokens_audit follows tokens_set
};
TokensFirst tokens_first(comm::Ring& ring, const Cmd& c, const pmirror::Book& b, int rank);
// kCmdTokens, every rank, with the payload t (positions [f.from, c.pos0 + c.n)): the tokens set (Model::set_tokens; a tail makes the
// mirror's table as the whole prompt's), the slot's record.
void tokens_set(model::Model& m, const Cmd& c, const TokensFirst& f, const int32_t* t, pmirror::Book& b);
// kCmdTokens, every rank, after tokens_set, only when f.audit (DSGB10_COPY_DELTA=2): rank 0's request id `req` and whole prompt
// `whole` (positions [0, c.pos0 + c.n), -1 at images; both read on rank 0 only) to every rank as a second payload, then
// pmirror::audit_tail on this rank's device: the state the tail left against the whole prompt's set from 0, one pmirror-audit line
// naming the request. Nothing at all without f.audit.
void tokens_audit(comm::Ring& ring, model::Model& m, const Cmd& c, const TokensFirst& f, const int32_t* whole, uint64_t req,
                  const pmirror::Book& b, int rank);
model::Ctl to_ctl(const Cmd& c);

// kCmdWindow on this rank: Model::window_open / window_close's status (the same on every rank), once the command's state
// operations were applied. The sessions it evicts are the store's evicted list, as for any command.
int run_window(model::Model& m, const Cmd& c);
// kCmdLend on this rank: Model::engram_lend's status (the same on every rank), once the command's state operations were applied.
int run_lend(model::Model& m, const Cmd& c);
// kCmdVit on this rank: Model::vision_run's status (the same on every rank). Rank 0 passes the image's pixels, the others null.
int run_vit(model::Model& m, const Cmd& c, const uint8_t* pixels);
// kCmdVitUnit on this rank (the payload already received): Model::vision_unit's status; *bad the first image whose vote failed.
int run_vit_unit(model::Model& m, const Cmd& c, const model::Model::VitUnitImage* im, const uint8_t* const* pixels, int* bad);

// A prefill chunk on this rank (every rank alike): positions [pos0, pos0 + rows) of the tokens set
// before; with kPfSample the last row is sampled (the step's number), else ~0.
uint64_t run_prefill(model::Model& m, const Cmd& c);
// kCmdRows on this rank: the step's number (wait() for it); the snapshots are queued behind it.
uint64_t run_rows(model::Model& m, const Cmd& c);

// The decode loop, run by every rank alike. Step i feeds token tok_i at position pos0 + i (tok_0 =
// c.tokens[0]) and samples tok_{i+1}; step i + 1 is queued before step i ends, with its token left
// to the device. Every rank sees the same samples and the same control word (rank 0's, e.g. a cancel),
// so all stop after the same step; the step queued behind it still runs, which only adds the KV of the
// last sampled token.
// With c.spec, steps are DSpark's (model.h launch_spec / launch_verify): the first feeds tok_0, each
// emits its accepted drafts and the token after them, and chooses the next step's rows, which is queued
// before it ends with its rows left to the device. Stops act per token: what follows a stop token in
// its step is dropped.
// kEndTurn: kCmdSpecBatch's turn of Cmd::turn_steps steps is over (the entries' own ends and a pause come first)
enum : uint32_t { kEndStop, kEndLength, kEndCancel, kEndContext, kEndPause, kEndTurn };
struct DecodeEnd {
  int sampled = 0;     // tokens sampled: tok_1 .. tok_sampled
  int fed = 0;         // positions pos0 .. pos0 + fed - 1 hold the KV of tok_0 .. tok_{fed-1} now
  int32_t last = 0;    // the token the last of them fed
  uint32_t why = kEndStop;
  int written = 0;     // positions [fed, written) past them were written too (the queued step, rejected
                       // drafts; the draft module's windows hold its block keys up to 5 past the anchor)
  // DSpark: verify steps, the drafts they verified and accepted, and how many verified 0..5
  int vsteps = 0, verified = 0, accepted = 0;
  int rows_hist[model::ops::kDrafts + 1] = {};
  double gpu_ms[model::kMaxRows + 1] = {};  // spec steps' GPU time (rows, draft pass) by rows, summed
  int gpu_n[model::kMaxRows + 1] = {};
  // the verify-length gate: the threshold each spec step was given (lambda * dC, or --spec-thresh)
  double gate_sum = 0;
  float gate_min = 0, gate_max = 0;
  int gate_n = 0;
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) at the end: the next slice's start
  // copy drafting's learner (copy::kAdapt), from the gate's record of each step: proposals made, proposals scored, of them the first
  // copy token right, copy rows verified and accepted, the conversation's ratio at its last step (1/256) and the shared first-token
  // chances (1/65535) as the last step left them
  int copy_proposals = 0, copy_scored = 0, copy_first_right = 0, copy_rows_verified = 0, copy_rows_accepted = 0, copy_rho256 = 0;
  uint32_t copy_chance[4] = {};
  void copy_obs(uint32_t word, const uint32_t* chance) {
    const model::copy::Obs b = model::copy::unpack_obs(word);
    copy_proposals += b.proposed ? 1 : 0;
    if (b.taken) {
      ++copy_scored, copy_first_right += b.landed >= 1 || b.fr == 1 ? 1 : 0;
      copy_rows_verified += b.verified, copy_rows_accepted += b.landed;
    }
    copy_rho256 = (int)(word >> 16);
    for (int i = 0; i < 4; ++i) copy_chance[i] = chance[i];
  }
  void gate(float t) {
    gate_min = gate_n ? std::min(gate_min, t) : t, gate_max = gate_n ? std::max(gate_max, t) : t;
    gate_sum += t, ++gate_n;
  }
};
using OnSample = std::function<void(int i, const model::SampleOut& o, int row)>;  // tok_{i+1} is o.row[row]
// OnStep: once a step, at the end of the loop's turn, after the next step was queued and the ride (a watch or split flip) done: rank 0's own
// bookkeeping for the run (the server's step_hook) goes here, beside the device's work, not in the token callback that runs for every row. Not
// called on the loop's return paths. Every loop below takes one as its last argument; the other ranks pass none.
using OnStep = std::function<void()>;
DecodeEnd decode_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on, const OnStep& step = {});
// The threshold the loop gives a spec step: c.spec_thresh, or lambda * dC with lambda the tokens per ms
// of the steps so far (their emitted tokens over their modelled times, spec_cost; the same on every rank).
// With the other gates, lambda itself, the steps' times modelled by spec_row_ms (kGateRatio ignores it).
struct SpecRate {
  double tok = 1, ms = 0;
  void add(const Cmd& c, int emitted, int rows);
  float thresh(const Cmd& c) const;
};

// kCmdBatch (docs/batching.md): sessions decoding together, each in its own session slot with its own
// stop ids, sampling and snapshots, one row each per step (Model::launch_batch). Entry k's step j feeds
// tok_j at pos0 + j (tok_0 = token) and samples tok_{j+1}; as in decode_loop, the next step is queued
// before a step ends, with its tokens left to the device, and a session that ends keeps its row in the
// step already queued, which only adds the KV of its last sampled token.
// Rank 0's control word (64 bits, ctl_word.h): bit 32 + k ends entry k (its place in this run, below kMaxSess = 32, never its slot: slots
// go to 64) after the step that reads it (a cancel); the low half keeps the controls: bit 31 is kCtlPause (bits 29 and 30, once the rides' toggles, are free);
// kCtlPause ends every session there that its stop ids and max_new do not end (kEndPause), and with
// kBatchSolo the last session decoding pauses too (for the speculative loop). A paused session's row in
// the queued step is sampled too, within max_new: its tok_sampled, not fed yet, is the next to feed, at
// pos0 + fed. With drafts (kCmdSpecBatch) and kBatchKeep a pause launches no step more and the step already
// queued runs and counts: its tokens are the entries' own, and they stop after it.
struct BatchEntry {
  int32_t slot = 0;
  int32_t handle = -1;     // the session whose window snapshots are taken (snap_every, as kCmdDecode's)
  int32_t pos0 = 0, token = 0;
  int32_t max_new = 0;     // tokens to sample (the loop may compute one more position)
  int32_t limit = 0;       // positions below this may be computed
  int32_t snap_every = 0;
  int32_t n_stop = 0;
  int32_t stop[kMaxStop] = {};
  model::Sampling sp{};
  double spec_tok = 1, spec_ms = 0;  // kCmdSpecBatch: the entry's drafts' rate (SpecRate) to start from
};
constexpr uint32_t kCtlPause = 1u << 31;
// The ride (every rank, at the same point of the command stream): one host all-gather of each rank's reading of its image stream (the
// highest command whose work has ended: no wait) and of the pieces its staging takes now; then, on every rank alike, settle up to the
// smallest reading and queue the images rank 0 asked for, at most as many pieces as the smallest staging room. `live`: from rank 0.
struct RideReq {
  int32_t h = 0, budget = 0;                // h <= 0: settle only
  int32_t live[model::kMaxSlots] = {};      // the sessions a request is in flight on, on a line or not (0: none)
};
void split_ride_init(comm::Ring* ring);
void split_ride_set(const RideReq& r);      // rank 0: what the next ride asks for
uint64_t split_ride_count();                // rank 0: rides run so far
void split_ride_take_longest(uint64_t* ns); // rank 0: the longest ride since the last call, ns (reset)
void split_ride_run(model::Model& m, const RideReq& mine);
// kCmdBatch's and kCmdSpecBatch's flags. kBatchKeep (kCmdSpecBatch, the turn rule): a pause launches no step more and the step already
// queued runs and counts (its tokens are the entries'); without it a pause ends the entries at once and the queued step's tokens are dropped
// kBatchWindow (kCmdSpecBatch, with turn_steps): the count is the decoders' window between a reader's units;
// the entries it ends end as paused (kEndPause)
enum : uint32_t { kBatchSolo = 1, kBatchKeep = 2, kBatchWindow = 4 };
struct BatchEnd {
  int sampled = 0;  // tokens sampled: tok_1 .. tok_sampled
  int fed = 0;      // positions pos0 .. pos0 + fed - 1 hold the KV of tok_0 .. tok_{fed-1} now
  uint32_t why = kEndStop;
};
using OnBatch = std::function<void(int k, const model::SampleOut& o, int row)>;  // entry k's next token: o.row[row]
std::vector<BatchEnd> batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                 const OnBatch& on, const OnStep& step = {});

// kCmdBatchTf (docs/batching.md): the entries' rows teacher-forced, in steps of up to c.rows rows of each
// (1..model::kMaxSessRows; a step of at most kMaxRows rows in all). Entry k feeds tokens[k] (e[k].max_new of
// them) at positions e[k].pos0 .., its next c.rows per step in slot e[k].slot, sampled with e[k].sp; a step
// holds the entries with tokens left, in entry order (Model::launch_batch). Every rank runs it alike: the
// tokens go with the command (bcast_tf_tokens). c.flags and sink are the steps' (model::Batch: kFlagDump with
// rank 0's sink, an eager step with its dumps, e.g. the bench's routed experts); no step is queued ahead.
// on(k, o, row): entry k's sample for the row's position (o.row[row]). Returns each step's GPU time, ms.
std::vector<float> batch_tf_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e,
                                 const std::vector<std::vector<int32_t>>& tokens, Watchdog& wd, const OnBatch& on,
                                 model::Sink* sink = nullptr);
// kCmdBatchTf's payloads after bcast: the entries (c.n of them), then every entry's e[k].max_new tokens in entry
// order; rank 0 sends them, the others receive them.
void bcast_tf(comm::Ring& ring, const Cmd& c, std::vector<BatchEntry>& e, std::vector<std::vector<int32_t>>& tokens,
              int rank);
// kCmdSpecBatch (docs/batching.md): the sessions decoding together with drafts, a batch spec step
// each step (Model::launch_spec_batch, launch_verify_batch). Entry k's rows of a step are its bonus
// token and the drafts the step before chose for it, at most cap = min(spec_drafts, (kMaxRows - S) / S)
// with S entries on, so that the step fits kMaxRows; each entry emits, verifies and ends as a session
// alone does in decode_loop with drafts (its stop ids, max_new, context; its slot's cancel bit, after
// the token that read it; kCtlPause after its tokens of the step, and with kBatchSolo the last entry
// decoding pauses). The next step is queued before a step ends when every entry's rows fit (as the
// speculative loop's); an entry that ends keeps its rows in the step already queued (their KV counts,
// their tokens are dropped) and is off from the step after; one whose last token has no step queued
// gets it fed by the next step launched (not on a pause: its next run feeds it). Per entry a DecodeEnd
// as decode_loop's (sampled, fed, last, written, why, its draft statistics and SpecRate); the run's
// figures in st, when given.
struct SpecBatchStats {
  int steps = 0;    // steps run
  int rows = 0;     // their rows, summed
  int emitted = 0;  // tokens emitted, every entry's
  double gpu_ms[model::kMaxRows + 1] = {};  // the steps' GPU ms by their rows, summed (past the first few)
  int gpu_n[model::kMaxRows + 1] = {};
};
std::vector<DecodeEnd> spec_batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                       const OnBatch& on, SpecBatchStats* st = nullptr, const OnStep& step = {});

// Host timeline of the last decode loop (diagnostics): per step, when its sample arrived, when the
// next step's Engram lookups were submitted, and when the step after was launched. Kept only with g_log_detail.
extern std::vector<double> g_t_wait, g_t_late, g_t_launch;
// g_log_detail (common/log_detail.h): the detail lines and this timeline.

// Ranks 1-3: run rank 0's commands until kCmdStop.
void follow(model::Model& m, comm::Ring& ring, Watchdog& wd, int rank);
// This rank's side thread for the borrowers' limits (main makes it with --leases; null: none)
}  // namespace srv
namespace memlimit {
class Limiter;
struct Fe;
}
namespace srv {
extern memlimit::Limiter* g_limiter;
// kCmdLimits on this rank: the target given to the side thread (fe: rank 0's leases' F + E for rank 0's slice S, zeros elsewhere), and
// every rank's tenant-2 bytes its limit covers now (out[4]: ~0 where a rank has no helper)
void run_limits(comm::Ring& ring, const Cmd& c, const memlimit::Fe& fe, uint64_t out[4]);

}  // namespace srv
