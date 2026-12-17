// The disk tier under a crash (host only, no GPU): four StoreCores over four fake devices, each device keeping its file as the
// ordered events of a FakeFile (every write, every sync). A crash is "the first n events of each rank happened"; what a restart finds
// depends on what the drive had written out: nothing unsynced, everything (a killed process), every other write, or the last write torn.
// The restart follows main.cpp's: every rank checks its file's header, the four agree to reuse it, the ranks scan their files and agree on the
// newest marker of each conversation that is whole in all four (scan_recover.h), and each kept conversation is read back (every piece is
// checked against its head's sums). Nothing else is read: there is no index and no file of ids.
//
// What the rows hold: whatever comes back reads back exactly as it was written, at every crash point and every cut; a conversation comes
// back only when it is whole in every rank's file; a rank that lacks a piece makes all four ranks choose the older marker; a file that
// is missing on one rank starts all four clean; and row L covers the reserve's loss table.
//
//   store_crash_test            every row
//   STORE_CRASH_LOSS=1          also prints row L's table for a small and a large file
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/keepfile.h"
#include "model/chunks.h"
#include "model/scan_compare.h"
#include "model/scan_recover.h"
#include "model/start_rule.h"
#include "model/store_core.h"
#include "model/tests/scan_survey.h"
#include "model/tests/store_fake.h"
#include "model/tests/tmp_dirs.h"

using namespace model;
using namespace model::detail;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what.c_str());
  else std::printf("ok   %s\n", what.c_str());
}

// the four ranks' collective (four_rank_test's): each rank contributes four words and gets all sixteen back
struct Meet {
  std::mutex m;
  std::condition_variable cv;
  uint64_t data[16] = {}, result[16] = {};
  int arrived = 0;
  long gen = 0;
  void meet(int rank, const uint64_t mine[4], uint64_t out[16]) {
    std::unique_lock<std::mutex> lk(m);
    for (int k = 0; k < 4; ++k) data[rank * 4 + k] = mine[k];
    ++arrived;
    const long my = gen;
    if (arrived == 4) {
      std::copy(data, data + 16, result);
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else if (!cv.wait_for(lk, std::chrono::seconds(5), [&] { return gen != my; })) {
      throw std::runtime_error("rank " + std::to_string(rank) + " waits at a collective alone");
    }
    std::copy(result, result + 16, out);
  }
};

// the four ranks' byte collective (a host all-gather: at most 65,536 bytes per rank, the same on every rank)
struct ByteMeet {
  std::mutex m;
  std::condition_variable cv;
  std::vector<std::vector<uint8_t>> data = std::vector<std::vector<uint8_t>>(4), result;
  int arrived = 0;
  long gen = 0;
  size_t calls = 0, largest = 0;
  void meet(int rank, const uint8_t* mine, size_t n, std::vector<uint8_t>* out) {
    if (n > 65536) throw std::runtime_error("allgather_host: " + std::to_string(n) + " bytes is too large for the bootstrap sockets");
    std::unique_lock<std::mutex> lk(m);
    data[rank].assign(mine, mine + n);
    ++arrived;
    const long my = gen;
    if (arrived == 4) {
      ++calls, largest = std::max(largest, n);
      for (int r = 1; r < 4; ++r)
        if (data[r].size() != data[0].size()) throw std::runtime_error("the ranks' calls differ in size");
      result = data;
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else if (!cv.wait_for(lk, std::chrono::seconds(5), [&] { return gen != my; })) {
      throw std::runtime_error("rank " + std::to_string(rank) + " waits at a collective alone");
    }
    out->clear();
    for (int r = 0; r < 4; ++r) out->insert(out->end(), result[r].begin(), result[r].end());
  }
};

constexpr uint64_t kRun = 7;                          // the run id of both the run and its restart
constexpr int kPos = 40960, kEvery = 8192;            // positions per conversation, and the spacing of window bookmarks (one every kEvery positions)
constexpr size_t kBlock = sgeom::kQuarterDiskBytes;   // an image on the disk tier: one quarter image or one bookmark image

static std::string tmpdir() { return tmpdirs::make("/tmp/store_crash_test.XXXXXX"); }

// the sizes the served engine has: a window bookmark fits its image block
static sgeom::StoreGeom geom(int rank) {
  sgeom::StoreGeom g;
  g.rank = rank, g.nslots = g.nunits = 4, g.list_len = 140, g.max_ctx = 1 << 18;
  for (int s = 0; s < 4; ++s) g.unit_of[s] = s, g.slot_ctx[s] = g.max_ctx;
  g.image_bytes = 2916352, g.snap_bytes = 2906112, g.end_bytes = 6074368;
  g.has_ring = true, g.split = true, g.imager = true, g.mark = true, g.end_own = true;
  return g;
}

// one Spark: a device with its file's events, and a core on that device
struct Spark {
  FakeFile file;
  FakeDev dev;
  chunks::Alloc alloc{600};
  sgeom::StoreGeom g;
  std::unique_ptr<StoreCore> core;
  int rank;
  Spark(int r, Meet& meet, ByteMeet& bmeet) : rank(r) {
    g = geom(r);
    core = std::make_unique<StoreCore>(g, dev, &alloc);
    core->store_of();
    dev.rank = r;
    dev.file = &file;
    if (r == 0) dev.ids_of = [](int, int, int count, std::vector<uint8_t>* out) { out->assign((size_t)count * 4, 0x22); return true; };  // only rank 0's server has the ids
    dev.read_ok = [c = core.get()](size_t off) { return c->store_s->dpool.in_use(off); };  // every read targets a block in use
    dev.gather = [&meet, r](int v, uint32_t, int* all) {
      uint64_t mine[4] = {(uint64_t)(int64_t)v, 0, 0, 0}, out[16];
      meet.meet(r, mine, out);
      for (int k = 0; k < 4; ++k) all[k] = (int)(int64_t)out[k * 4];
    };
    dev.gather_words = [&meet, r](const uint64_t* mine, uint32_t, uint64_t* out) { meet.meet(r, mine, out); };
    dev.gather_bytes_fn = [&bmeet, r](const uint8_t* mine, size_t n, uint32_t, std::vector<uint8_t>* all) { bmeet.meet(r, mine, n, all); };
    if (r == 0)  // the server's part of a marker's record: only rank 0's server has it
      dev.server_of = [](int h, uint32_t kind, int pos, int saved, size_t cap, std::vector<uint8_t>* out) {
        (void)kind, (void)pos, (void)saved;
        out->assign(std::min<size_t>(cap, 24), (uint8_t)h);
        return true;
      };
  }
};

// the tags one conversation wrote, per list and piece, as the lines' kernels left them
using Expect = std::map<int, std::vector<std::vector<uint64_t>>>;

// What a restart found.
struct Back {
  bool reused = false;                   // every rank's index checked out with the same generation, so the files are reused
  std::string why;                       // a rank's reason when the files were not reused
  std::vector<int> convs;                // the conversations that came back
  std::map<int, int> positions;          // h -> positions that read back
  bool wrong = false;                    // true if a piece that came back differs from what was written
  std::string wrong_what;
};

// What a row does to the media before a start reads it: after the Sparks have adopted the media and before each one's file is checked (the file's header
// can be spoiled or a file made missing), and after the checks and before the file is opened (what the scan will find can be changed)
struct Hooks {
  std::function<void(int, Spark&)> before_check, before_disk;
  std::set<int> no_file;  // ranks whose file is missing at the start
  bool wipe = false;      // --cache-wipe
};

// A run: four Sparks with `blocks` file blocks each, doing the same operations in the same order, or the four Sparks of a start after a crash
// (Run::after), which go on from the file as the crash left it.
struct Run {
  std::string dir;
  Meet meet;
  ByteMeet bmeet;
  std::vector<std::unique_ptr<Spark>> sp;
  Expect exp;                      // h -> [list][piece] -> tag
  std::map<int, size_t> done_at;   // h -> rank 0's event count when its images were settled
  std::map<int, int> queued;       // h -> images queued for it
  std::vector<size_t> ckpt_at;     // rank 0's event count after each checkpoint
  std::map<int, size_t> freed_at;  // h -> rank 0's event count when the front end let it go (drop)
  int next_gen = 1;
  bool reused = false;             // after(): whether the files of the run before were reused
  std::string why;                 // after(): why a rank's file was refused
  std::vector<DiskScan> scans;     // after(): what each rank's scan of the file's heads found and kept
  explicit Run(const std::string& d) : dir(d) {
    for (int k = 0; k < 4; ++k) sp.push_back(std::make_unique<Spark>(k, meet, bmeet));
  }
  Run(const std::string& d, size_t blocks, int reserve_pct = 0, size_t sync_every = 0, int reserve_floor = 0) : Run(d) {
    for (auto& s : sp) s->g.reserve_pct = reserve_pct, s->core->g.reserve_pct = reserve_pct, s->core->g.reserve_floor = reserve_floor, s->file.sync_every = sync_every;
    phase([&](int k) { sp[k]->core->disk(dir + "/rank" + std::to_string(k), blocks * kBlock, 512 << 20, false, kRun); });
  }
  void phase(const std::function<void(int)>& f) {
    std::vector<std::thread> th;
    std::vector<std::string> err(4);
    for (int k = 0; k < 4; ++k)
      th.emplace_back([&, k] {
        try {
          f(k);
        } catch (const std::exception& e) {
          err[k] = e.what();
        }
      });
    for (auto& t : th) t.join();
    for (int k = 0; k < 4; ++k)
      if (!err[k].empty()) {
        std::printf("FAIL rank %d: %s\n", k, err[k].c_str());
        ++g_fail;
      }
  }
  size_t events() const { return sp[0]->file.ev.size(); }
  // conversation h is saved to kPos positions with a window bookmark every kEvery, its line is let go, and its images are queued and settled
  void turn(int h, bool image = true, int rewind = 0, int pos = kPos) {
    phase([&](int k) {
      StoreCore& c = *sp[k]->core;
      FakeDev& d = sp[k]->dev;
      c.slot_reserve(0, 40, 0), c.slot_attach(0, h);
      if (!c.store_of().sess.at(h).conv) c.set_conv(h, 0x1000 + (uint64_t)h);  // the front end's id of the conversation, by which a marker belongs to its conversation
      c.ensure(0, pos);
      const Store::Sess& x = c.store_of().sess.at(h);
      for (const Refs& l : x.lists)
        for (const Ref r : l) d.wrote(r.num());
      c.save(h, 0, pos, 0);
      for (int at = kEvery; at <= pos; at += kEvery)
        if (const Nums* b = c.snap_buf(h, at))
          for (const uint32_t n : *b) d.wrote(n);
      c.slot_unreserve(0);
      c.slot_release(0);
      if (k == 0) {
        Expect::mapped_type e(kKvSlots);
        for (int l = 0; l < kKvSlots; ++l)
          for (const Ref r : x.lists[l]) e[l].push_back(d.tag_of(r.num()));
        exp[h] = e;
      }
      if (!image) return;
      const int q = c.image(h, 1000, {});
      c.settle(c.image_seq(), {});
      if (k == 0) queued[h] = q;
      if (rewind > 0) c.drop(h, rewind);  // the conversation goes back to a position inside a piece, so its images hold more than it needs
    });
    if (image) done_at[h] = events();
  }
  // a planned stop, as the server's keep() does it: every conversation is written out (spilled: what has no image gets one, then it leaves memory), then every rank syncs its file
  void stop() {
    phase([&](int k) {
      std::vector<int> hs;
      for (const auto& [h, ss] : sp[k]->core->store_of().sess)
        if (h > 0) hs.push_back(h);
      for (const int h : hs) sp[k]->core->spill(h);
      sp[k]->core->sync_file();
    });
  }
  // the front end lets conversation h go, so its pieces and bookmarks leave the store (their images are dropped)
  void drop(int h) {
    freed_at[h] = events();
    phase([&](int k) { sp[k]->core->free_session(h); });
  }
  // sets the tier's size to `blocks` blocks (the dashboard's resize, between requests), on every rank alike
  void resize(size_t blocks) {
    phase([&](int k) { sp[k]->core->disk_resize(blocks * kBlock); });
  }
  // the conversations that read back whole from this run's own stores, as the kept ones do at a start: each is read back and its pieces are
  // checked against what was written
  Back recover() {
    Back b;
    b.reused = reused, b.why = why;
    if (!reused) return b;
    std::vector<int> hs;
    for (const auto& [h, ss] : sp[0]->core->store_of().sess)
      if (h > 0) hs.push_back(h);
    for (const int h : hs) {
      phase([&](int k) { sp[k]->core->unspill(h); });
      const StoreCore::Info i0 = sp[0]->core->info(h);
      for (int k = 1; k < 4; ++k)
        if (sp[k]->core->info(h).saved != i0.saved) b.wrong = true, b.wrong_what = "ranks disagree on the positions that came back";
      // every piece that came back is what was written (rank 0's tags are used because all four ranks wrote the same ones)
      const auto e = exp.find(h);
      const Store::Sess& s = sp[0]->core->store_of().sess.at(h);
      for (int l = 0; l < kKvSlots && e != exp.end(); ++l)
        for (size_t p = 0; p < s.lists[l].size(); ++p) {
          if (!s.lists[l][p].is_number()) continue;
          if (p >= e->second[l].size() || sp[0]->dev.tag_of(s.lists[l][p].num()) != e->second[l][p])
            b.wrong = true, b.wrong_what = "session " + std::to_string(h) + " list " + std::to_string(l) + " piece " + std::to_string(p) + " differs from what was written";
        }
      if (i0.saved > 0) b.convs.push_back(h), b.positions[h] = i0.saved;
    }
    return b;
  }
  // The crash and the start after it, as main.cpp makes it. `n[r]` is the events of rank r that happened; `cut` is what the drive had written of
  // the rest. The four cores that come back have the media for their file; each checks its file's header, the four agree to reuse it, and the
  // cores open it together (the scan, the choice of the conversations, the pool). Their own file, for a second crash, starts from that media.
  // Nothing is read back until recover().
  static std::unique_ptr<Run> after(const Run& prev, const std::vector<size_t>& n, FakeFile::Cut cut, const std::string& dir, const Hooks& hooks = {}) {
    auto run = std::make_unique<Run>(dir + "/restart");
    mkdir(run->dir.c_str(), 0700);
    run->exp = prev.exp;
    run->next_gen = prev.next_gen;
    std::vector<uint64_t> gen(4, 0), ident(4, 0);
    std::vector<size_t> kb(4, 0);
    std::vector<std::string> why(4);
    for (int k = 0; k < 4; ++k) {
      Spark& x = *run->sp[k];
      const FakeFile::Media m = prev.sp[k]->file.crash(n[k], cut);
      x.dev.adopt(prev.sp[k]->file, m);
      x.file = prev.sp[k]->file.after(m);
      const std::string base = run->dir + "/rank" + std::to_string(k);
      unlink((base + ".index").c_str()), unlink((base + ".spill").c_str());
      if (!hooks.no_file.count(k)) {  // the file as the crash left it: ours, private, of the size it had (a sparse file, because the blocks are the fake's)
        const int spill = open((base + ".spill").c_str(), O_CREAT | O_WRONLY, 0600);
        if (spill >= 0) (void)!ftruncate(spill, (off_t)prev.sp[k]->dev.file_size), close(spill);
      }
      if (hooks.before_check) hooks.before_check(k, x);
      gen[k] = x.core->kept_check(base, kRun, 30 * 86400, &kb[k], &why[k], &ident[k]);
    }
    // main.cpp's rule: every rank's file is fit for reuse (none with --cache-wipe), and the size and the file set are the same
    model::startrule::Check checks[4];
    for (int k = 0; k < 4; ++k) checks[k] = {1ull << 40, hooks.wipe ? 0 : gen[k], kb[k], ident[k]};
    const bool reuse = model::startrule::decide(checks).reuse;
    if (!reuse)  // with new files, nothing of the old ones is on them
      for (int k = 0; k < 4; ++k) run->sp[k] = std::make_unique<Spark>(k, run->meet, run->bmeet);
    run->reused = reuse;
    for (const std::string& w : why)
      if (!w.empty() && run->why.empty()) run->why = w;
    const size_t bytes = reuse ? kb[0] : prev.sp[0]->dev.file_size;
    if (hooks.before_disk)
      for (int k = 0; k < 4; ++k) hooks.before_disk(k, *run->sp[k]);
    // the four cores open the file together: the scan, the counters (one all-gather), the choice of the conversations (its calls)
    run->phase([&](int k) { run->sp[k]->core->disk(run->dir + "/rank" + std::to_string(k), bytes, 512 << 20, reuse, kRun, hooks.wipe ? 0xFEED : 0); });
    for (int k = 0; k < 4; ++k) run->scans.push_back(run->sp[k]->core->disk_scan());
    return run;
  }
};

// The crash and the start after it, with every conversation that was kept read back.
// what the starts that reused their files found: how many there were, and the first thing wrong with the counters
static size_t g_scan_restarts = 0, g_scan_valid = 0, g_kept_total = 0;
static std::string g_scan_bad;
static Back restart(const Run& prev, const std::vector<size_t>& n, FakeFile::Cut cut, const std::string& dir, const Hooks& hooks = {}) {
  const std::unique_ptr<Run> r = Run::after(prev, n, cut, dir, hooks);
  if (r->reused) {  // a file the start reuses: the counters start above every head on any rank
    uint64_t media_save = 0;
    uint32_t media_handle = 0;
    for (int k = 0; k < 4; ++k) media_save = std::max(media_save, r->sp[k]->dev.max_head_save()), media_handle = std::max(media_handle, r->sp[k]->dev.max_head_handle());
    ++g_scan_restarts;
    for (int k = 0; k < 4; ++k) {
      const DiskScan& sc = r->scans[k];
      const std::string where = " (rank " + std::to_string(k) + ", " + std::to_string(n[0]) + " events, the start after the crash)";
      g_scan_valid += sc.valid;
      if (g_scan_bad.empty() && (r->sp[k]->core->store_of().save_next <= media_save || r->sp[k]->core->next_handle() <= media_handle))
        g_scan_bad = "the counters do not start above every head on the media" + where;
    }
  }
  // What the server's load_kept reads at start-up: each conversation once, with rank 0's part and the front end's id, and nothing from the other ranks' parts.
  if (r->reused) {
    std::set<int> in_store;
    for (const auto& [h, ss] : r->sp[0]->core->store_of().sess)
      if (h > 0) in_store.insert(h);
    const std::vector<StoreCore::KeptConv> taken = r->sp[0]->core->take_kept();
    std::set<int> handed;
    bool parts = true;
    for (const StoreCore::KeptConv& c : taken) handed.insert(c.h), parts = parts && !c.part.empty() && c.conv == 0x1000 + (uint64_t)c.h && c.saved > 0;
    for (int k = 1; k < 4; ++k)
      for (const StoreCore::KeptConv& c : r->sp[k]->core->take_kept()) parts = parts && c.part.empty();
    if (g_scan_bad.empty() && (handed != in_store || !parts || !r->sp[0]->core->take_kept().empty()))
      g_scan_bad = "take_kept does not hand the server the " + std::to_string(in_store.size()) + " conversations of the start (" + std::to_string(handed.size()) + ", parts " + (parts ? "ok" : "wrong") + ") exactly once (" + std::to_string(n[0]) + " events)";
  }
  Back b = r->recover();
  g_kept_total += b.convs.size();
  return b;
}

// the conversations whose images had all been settled when the first n events of rank 0 had happened
static int complete(const Run& r, size_t n) {
  int c = 0;
  for (const auto& [h, at] : r.done_at) c += at <= n;
  return c;
}

static const FakeFile::Cut kCuts[] = {{FakeFile::Keep::kNone, 0, false}, {FakeFile::Keep::kAll, 0, false}, {FakeFile::Keep::kNone, 512, false}, {FakeFile::Keep::kAll, 4096, false}};
static const char* kCutName[] = {"power cut, unsynced writes lost", "process killed, every write reached the media", "power cut, last write torn at 512 B",
                                 "kill, last write torn at 4 KiB"};
// what the drive's cache may have written of the writes since the last sync: every other one (odd or even), and a tear that keeps the end of
// the block, its head, and loses the rest
static const FakeFile::Cut kMoreCuts[] = {{FakeFile::Keep::kOdd, 0, false},      {FakeFile::Keep::kEven, 0, false},
                                          {FakeFile::Keep::kNone, 4096, true},   {FakeFile::Keep::kAll, 512, true},
                                          {FakeFile::Keep::kOdd, 4096, false},   {FakeFile::Keep::kEven, 512, true}};
static const char* kMoreCutName[] = {"every other unsynced write kept (odd)", "every other unsynced write kept (even)", "last write's end kept, 4 KiB",
                                     "writes kept, last write's end kept, 512 B", "odd writes kept, last write's start, 4 KiB", "even writes kept, last write's end, 512 B"};

// ---- the disk tier's reserve: the conversations that a crash loses because one of their blocks was reused
// The handles a restart would give back from the media after the first n events of `r` and `cut`: every rank's scan finds the conversation's marker whole.
static std::set<int> scan_whole(const Run& r, size_t n, FakeFile::Cut cut, size_t blocks) {
  std::set<int> out;
  for (int k = 0; k < 4; ++k) {
    FakeDev d;
    d.rank = k, d.file_size = blocks * BlockPool::kBlock;
    d.adopt(r.sp[k]->file, r.sp[k]->file.crash(n, cut));
    blockhead::ScanResult found;
    d.scan_heads(&found);
    const scansurvey::Summary sm = scansurvey::survey(found, (uint32_t)k, k == 0,
                                                 [&](const std::vector<size_t>& b, std::vector<std::vector<uint8_t>>* o, std::vector<uint8_t>* ok) { d.zone_read(b, o, ok); });
    std::set<int> mine;
    for (const auto& [h, saved] : sm.best) mine.insert(h);
    if (k == 0) out = mine;
    else
      for (auto it = out.begin(); it != out.end();) it = mine.count(*it) ? std::next(it) : out.erase(it);
  }
  return out;
}

// the heads (by block) of rank k's media after n events under `cut`
static std::map<size_t, blockhead::BlockHead> heads_at(const Run& r, int k, size_t n, FakeFile::Cut cut, size_t blocks) {
  FakeDev d;
  d.rank = k, d.file_size = blocks * BlockPool::kBlock;
  d.adopt(r.sp[k]->file, r.sp[k]->file.crash(n, cut));
  return d.latest;
}

struct Churn {
  size_t points = 0, lost = 0, lost_max = 0, points_with_loss = 0, alive_durable = 0, writes = 0, syncs = 0, early_frees = 0, conversations = 0, into_reserve = 0, takes = 0;
};
// A file of `blocks` blocks under `ops` turns of conversations that grow, with a reserve of `pct` percent and a sync after every `sync_every` writes. A crash at every
// `stride`-th event, under each way the drive may have kept the unsynced writes: a conversation is LOST BY REUSE when it is in the store through the whole turn, was whole
// on the media at the last sync, and is not whole on the media the crash left (what was not yet synced is not counted: that is the crash's loss, not the reuse's).
static Churn churn(const std::string& dir, size_t blocks, int pct, size_t sync_every, int nconv, int ops, size_t stride) {
  mkdir(dir.c_str(), 0700);
  Run run(dir, blocks, pct, sync_every);
  struct Turn {
    size_t e0, e1;
    std::set<int> both;
  };
  std::vector<Turn> turns;
  std::map<int, int> len, handle_of;  // for a front end's conversation c: its length and its handle (a conversation that was let go or freed gets a new handle when it comes again)
  int next_handle = nconv;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  const auto alive_now = [&] {
    std::set<int> a;
    for (const auto& [h, ss] : run.sp[0]->core->store_of().sess)
      if (h > 0) a.insert(h);
    return a;
  };
  for (int i = 0; i < ops; ++i) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    const int c = 1 + (int)((rng >> 33) % (uint64_t)nconv);
    const std::set<int> a0 = alive_now();
    int& l = len[c];
    int& h = handle_of[c];
    if (h && l >= kPos) run.drop(h), h = 0;  // the front end lets it go
    if (h && !a0.count(h)) h = 0;            // the store freed it
    if (!h) h = ++next_handle, l = 0;
    l = l == 0 ? kEvery : std::min(kPos, l + kEvery);
    const size_t e0 = run.events();
    run.turn(h, true, 0, l);
    const std::set<int> a1 = alive_now();
    Turn t{e0, run.events(), {}};
    for (const int x : a0)
      if (a1.count(x) && x != h) t.both.insert(x);  // the conversation the turn is on is in flux
    turns.push_back(std::move(t));
  }
  Churn c;
  c.writes = run.events();
  for (const FakeFile::Ev& e : run.sp[0]->file.ev) c.syncs += e.kind == FakeFile::Ev::kSync;
  c.early_frees = run.sp[0]->core->reserve_counts.early_frees, c.into_reserve = run.sp[0]->core->reserve_counts.into_reserve, c.takes = run.sp[0]->core->reserve_counts.takes;
  c.conversations = alive_now().size();
  const FakeFile::Cut cuts[] = {{FakeFile::Keep::kOdd, 0, false}, {FakeFile::Keep::kEven, 0, false}, {FakeFile::Keep::kAll, 512, true}};
  int why_shown = 0;
  for (const Turn& t : turns)
    for (size_t n = t.e0 + 1; n <= t.e1; n += (n + stride > t.e1 && n != t.e1) ? t.e1 - n : stride) {
      std::set<int> durable;
      for (const int x : scan_whole(run, n, FakeFile::Cut{}, blocks))
        if (t.both.count(x)) durable.insert(x);
      for (const FakeFile::Cut& cut : cuts) {
        const std::set<int> back = scan_whole(run, n, cut, blocks);
        size_t lost = 0;
        for (const int x : durable) {
          if (back.count(x)) continue;
          ++lost;
          if (getenv("STORE_CRASH_LOSS_WHY") && why_shown++ < 6) {
            std::printf("    lost: conversation %d at event %zu (turn events %zu..%zu), cut %d:", x, n, t.e0, t.e1, (int)(&cut - cuts));
            for (int k = 0; k < 4; ++k) {
              const auto old = heads_at(run, k, n, FakeFile::Cut{}, blocks), now = heads_at(run, k, n, cut, blocks);
              int shown = 0;
              for (const auto& [off, h] : old)
                if (h.handle == (uint32_t)x && h.kind != blockhead::kContinuation) {
                  const auto it = now.find(off);
                  if (it == now.end() || it->second.handle != h.handle || it->second.save != h.save) {
                    if (shown++ < 2) std::printf(" [rank %d block %zu: save %llu -> %s]", k, off / BlockPool::kBlock, (unsigned long long)h.save, it == now.end() ? "none" : ("handle " + std::to_string(it->second.handle) + " save " + std::to_string(it->second.save)).c_str());
                  }
                }
            }
            std::printf("\n");
          }
        }
        ++c.points, c.lost += lost, c.lost_max = std::max(c.lost_max, lost), c.points_with_loss += lost > 0, c.alive_durable += durable.size();
      }
    }
  return c;
}

// Runs every crash point of `run` over every cut of both lists, restarting from n events on all four ranks, and checks that what came back reads as written and that every conversation that came back is whole
// in every rank's file (judged apart, by scan_compare.h's walk). Returns what failed.
static std::string every_point(Run& run, const std::string& dir, size_t* points) {
  std::string bad;
  const size_t N = run.events();
  const size_t blocks = run.sp[0]->dev.file_size / kBlock;
  std::vector<std::pair<FakeFile::Cut, const char*>> cuts;
  for (int c = 0; c < 4; ++c) cuts.push_back({kCuts[c], kCutName[c]});
  for (int c = 0; c < 6; ++c) cuts.push_back({kMoreCuts[c], kMoreCutName[c]});
  for (size_t n = 0; n <= N && bad.empty(); ++n)
    for (const auto& [cut, name] : cuts) {
      ++*points;
      const std::string at = " (after " + std::to_string(n) + " events, " + name + ")";
      const Back b = restart(run, {n, n, n, n}, cut, dir);
      if (b.wrong) {
        bad = b.wrong_what + at;
        break;
      }
      if (!b.reused) continue;
      const std::set<int> whole = scan_whole(run, n, cut, blocks);
      for (const int h : b.convs)
        if (!whole.count(h)) {
          bad = "conversation " + std::to_string(h) + " came back but is not whole in every rank's file" + at;
          break;
        }
      if (!bad.empty()) break;
    }
  return bad;
}

int main() {
  g_die_handler = [](const std::string& m) { throw std::runtime_error(m); };
  const std::string dir = tmpdir();

  // ---- A: steady load. 12 conversations, one after the other with no idle moment, and a sync every 6 writes (the file's sync thread). A crash after every event, four ways: what comes
  // back reads as written, every conversation that comes back is whole in every file, and a crash that lost nothing (every write on the media) loses no conversation.
  {
    const std::string d = dir + "/a";
    mkdir(d.c_str(), 0700);
    Run run(d, 400, 0, 6);
    for (int h = 1; h <= 12; ++h) run.turn(h);
    const size_t N = run.events();
    bool safe = true;
    size_t dishonest = 0;
    std::string wrong;
    const size_t blocks = run.sp[0]->dev.file_size / kBlock;
    for (size_t n = 0; n <= N; ++n)
      for (int c = 0; c < 4; ++c) {
        const Back b = restart(run, {n, n, n, n}, kCuts[c], d);
        if (b.wrong) safe = false, wrong = b.wrong_what + " (after " + std::to_string(n) + " events, " + kCutName[c] + ")";
        if (b.reused) {
          const std::set<int> whole = scan_whole(run, n, kCuts[c], blocks);
          for (const int h : b.convs) dishonest += !whole.count(h);
        }
      }
    std::printf("  A: %zu events on a rank, %zu crash points of four kinds each\n", N, N + 1);
    check(safe, "A: whatever came back after a crash at any event, in any of four ways, reads back as it was written" + (safe ? "" : ": " + wrong));
    check(dishonest == 0, "A: every conversation that came back was whole in every rank's file");
    int back_end[4];
    for (int c = 0; c < 4; ++c) {
      const Back b = restart(run, {N, N, N, N}, kCuts[c], d);
      back_end[c] = (int)b.convs.size();
      std::printf("  A: crash after conversation 12 (%s): %d of 12 conversations back\n", kCutName[c], back_end[c]);
    }
    check(back_end[1] == 12 && back_end[3] == 12, "A: with every write on the media (a killed process) all 12 conversations are back, no idle moment needed");
    check(back_end[0] >= 10 && back_end[0] <= 12, "A: a power cut that lost what was not synced keeps every conversation but those of the last few writes: " + std::to_string(back_end[0]) + " of 12");
    const Back e = restart(run, {N, N, N, N}, kCuts[1], d);
    bool all12 = e.reused && e.convs.size() == 12;
    for (int h = 1; h <= 12; ++h) all12 = all12 && e.positions.count(h) && e.positions.at(h) == kPos;
    check(all12 && !e.wrong, "A: all 12 come back whole (" + std::to_string(kPos) + " positions) and every piece reads back as written");
    {  // the read-back goes in batches of eight images (the device reads a batch with several reads in flight)
      mkdir((d + "/batches").c_str(), 0700);
      const std::unique_ptr<Run> r = Run::after(run, {N, N, N, N}, kCuts[1], d + "/batches");
      (void)r->recover();
      check(r->sp[0]->dev.batches >= 12 && r->sp[0]->dev.batch_max == 8, "A: the read-back of 12 conversations went in " + std::to_string(r->sp[0]->dev.batches) + " batches of at most " + std::to_string(r->sp[0]->dev.batch_max) + " images");
    }
  }

  // ---- C: a rank behind. Twelve conversations; the crash comes after the last event on three ranks and one write short on the fourth: that rank's end marker of conversation 12 is not whole.
  // The four ranks take the same marker: the older window marker, never the end marker one rank lacks.
  {
    const std::string d = dir + "/c";
    mkdir(d.c_str(), 0700);
    Run run(d, 400);
    for (int h = 1; h <= 12; ++h) run.turn(h);
    const size_t N = run.events();
    const Back all = restart(run, {N, N, N, N}, kCuts[1], d);
    const Back lag = restart(run, {N, N, N, N - 1}, kCuts[1], d);  // rank 3 lacks the last write
    std::printf("  C: every rank whole: %zu of 12 back (conversation 12: %d positions); rank 3 one write short: %zu back (conversation 12: %d positions)\n", all.convs.size(),
                all.positions.count(12) ? all.positions.at(12) : -1, lag.convs.size(), lag.positions.count(12) ? lag.positions.at(12) : -1);
    check(all.reused && all.convs.size() == 12 && all.positions.at(12) == kPos && !all.wrong, "C: the four ranks whole: all twelve back, conversation 12 whole");
    check(lag.reused && !lag.wrong && lag.convs.size() == 12 && lag.positions.at(12) < kPos && lag.positions.at(12) > 0 && lag.positions.at(11) == kPos,
          "C: one rank lacks a block of conversation 12's end marker: all four take its older marker (" + std::to_string(lag.positions.count(12) ? lag.positions.at(12) : -1) +
              " positions), the other eleven are whole");
  }

  // ---- T3: a rank's file is missing, so all four start clean (the others' files are not used without it)
  {
    const std::string d = dir + "/t3";
    mkdir(d.c_str(), 0700);
    Run run(d, 400);
    for (int h = 1; h <= 4; ++h) run.turn(h);
    const size_t N = run.events();
    Hooks h;
    h.no_file.insert(2);
    const std::unique_ptr<Run> r = Run::after(run, {N, N, N, N}, kCuts[1], d, h);
    bool clean = !r->reused;
    for (int k = 0; k < 4; ++k) clean = clean && r->sp[k]->core->store_of().sess.empty();
    check(clean, "T3: rank 2's file is missing: the four ranks start clean, no conversation is kept on any rank");
    mkdir((d + "/ok").c_str(), 0700);
    const Back with = restart(run, {N, N, N, N}, kCuts[1], d + "/ok");
    check(with.reused && with.convs.size() == 4, "T3: the control: with every file the four conversations are back");
  }

  // ---- S: a full small file keeps working. 41 blocks (room for two conversations of 19), the engine's reserve (5 percent, a floor of 2,048 blocks, which is a quarter of a small file), twelve conversations
  // one after the other: every one gets all its images, the oldest give way, and nothing waits; after a crash the newest come back and read as written.
  {
    const std::string d = dir + "/s";
    mkdir(d.c_str(), 0700);
    Run run(d, 41, 5, 6, 2048);
    for (int h = 1; h <= 12; ++h) run.turn(h);
    bool all_imaged = true;
    for (int h = 1; h <= 12; ++h) all_imaged = all_imaged && run.queued[h] == 19;
    const size_t N = run.events();
    const Back b = restart(run, {N, N, N, N}, kCuts[1], d);
    bool newest = b.reused && !b.wrong && b.convs.size() >= 1 && b.convs.back() == 12;
    for (const int h : b.convs) newest = newest && h > 8;  // the oldest were given up for room
    std::string got;
    for (const int c : b.convs) got += " " + std::to_string(c);
    check(all_imaged && run.sp[0]->core->store_of().reserve == 10, "S: every one of twelve conversations got its 19 images in a file of 41 blocks (the reserve is a quarter of it: " + std::to_string(run.sp[0]->core->store_of().reserve) + " blocks)");
    check(newest, "S: after a crash the newest conversations are back and read as written; the oldest gave way:" + got);
    size_t points = 0;
    const std::string bad = every_point(run, d, &points);
    check(bad.empty(), "S: at every event and cut what comes back reads as written and is whole in every file (" + std::to_string(points) + " restarts)" + (bad.empty() ? "" : ": " + bad));
  }

  // ---- P: a planned stop and the start after it keep everything. No sync thread (the file is synced only by the stop): without the stop a power cut loses every conversation; with
  // it, the six imaged conversations and a seventh that was saved but never imaged are all back, whole, and read as written.
  {
    const std::string d = dir + "/p";
    mkdir(d.c_str(), 0700);
    Run run(d, 400);
    for (int h = 1; h <= 6; ++h) run.turn(h);
    run.turn(7, false);  // saved, not imaged: its pieces and markers are written by the stop
    const size_t N0 = run.events();
    mkdir((d + "/without").c_str(), 0700);
    const Back without = restart(run, {N0, N0, N0, N0}, kCuts[0], d + "/without");
    run.stop();
    const size_t N = run.events();
    mkdir((d + "/with").c_str(), 0700);
    const Back with = restart(run, {N, N, N, N}, kCuts[0], d + "/with");  // a power cut after the stop: nothing unsynced to lose
    bool all = with.reused && with.convs.size() == 7 && !with.wrong;
    for (int h = 1; h <= 7; ++h) all = all && with.positions.count(h) && with.positions.at(h) == kPos;
    check(without.convs.empty(), "P: the control: with no sync a power cut loses every conversation");
    check(all, "P: after the stop a power cut loses nothing: all seven conversations are back with their " + std::to_string(kPos) + " positions, every piece as written (" + std::to_string(with.convs.size()) + " back)");
  }

  // ---- W: --cache-wipe. A start with it makes the files anew, and nothing is kept on any rank. The next start, without it, keeps what was saved in between.
  {
    const std::string d = dir + "/w";
    mkdir(d.c_str(), 0700);
    Run run(d, 400, 0, 6);
    for (int h = 1; h <= 4; ++h) run.turn(h);
    const size_t N = run.events();
    Hooks w;
    w.wipe = true;
    const std::unique_ptr<Run> wiped = Run::after(run, {N, N, N, N}, kCuts[1], d, w);
    bool empty = !wiped->reused;
    for (int k = 0; k < 4; ++k) empty = empty && wiped->sp[k]->core->store_of().sess.empty();
    check(empty, "W: a start with --cache-wipe: every rank's file is made anew, none of the four saved conversations is kept");
    wiped->turn(20), wiped->turn(21);  // saved in between
    const size_t M = wiped->events();
    mkdir((d + "/next").c_str(), 0700);
    const Back next = restart(*wiped, {M, M, M, M}, kCuts[1], d + "/next");
    std::string got;
    for (const int c : next.convs) got += " " + std::to_string(c);
    check(next.reused && next.convs == std::vector<int>({20, 21}) && !next.wrong, "W: the next start, without it, keeps what was saved in between (conversations 20 and 21), and nothing of before the wipe; back:" + got + (next.reused ? "" : " (not reused: " + next.why + ")"));
    mkdir((d + "/plain").c_str(), 0700);
    const Back plain = restart(run, {N, N, N, N}, kCuts[1], d + "/plain");
    check(plain.reused && plain.convs.size() == 4, "W: the control: without the option the four conversations are kept");
  }

  // ---- E: blocks are reused. A 50-block file, with conversations let go and new ones saved. For every event and ten kinds of cut, what comes back reads as written and is whole in every file.
  {
    const std::string d = dir + "/e";
    mkdir(d.c_str(), 0700);
    Run run(d, 50, 0, 6);
    run.turn(1), run.turn(2);
    run.drop(1);
    run.turn(3), run.turn(4);
    run.turn(5), run.turn(6);  // blocks that conversations 1 and 2 held are written over
    run.drop(2);
    run.turn(7);
    run.turn(8);
    size_t points = 0;
    const std::string bad = every_point(run, d, &points);
    std::printf("  E: 50-block file, %zu events on a rank, %zu restarts (ten kinds of cut)\n", run.events(), points);
    check(bad.empty(), "E: blocks reused: what comes back reads as written and is whole in every file" + (bad.empty() ? "" : ": " + bad));
    const std::vector<FakeFile::Ev>& ev = run.sp[0]->file.ev;
    std::set<size_t> written;
    size_t again = 0;
    for (const FakeFile::Ev& e : ev)
      if (e.kind == FakeFile::Ev::kWrite) again += !written.insert(e.off).second;
    check(again > 0, "E: the premise: " + std::to_string(again) + " writes of the run went to a block that had been written before");
  }

  // ---- R: rewinds inside a piece. Conversations are saved and imaged, then go back to a position inside a piece (the images keep more entries than the shortened conversation
  // needs). A crash at every event, with ten kinds of cut: what comes back reads as written. At the last state, every conversation is back with the positions of its last marker.
  {
    const std::string d = dir + "/r";
    mkdir(d.c_str(), 0700);
    Run run(d, 400, 0, 6);
    run.turn(1, true, 20000);
    run.turn(2, true, 12345);
    run.turn(3);
    run.turn(4, true, 33000);
    run.turn(5, true, 8200);
    run.turn(6, true, 40000);
    size_t points = 0;
    const std::string bad = every_point(run, d, &points);
    std::printf("  R: %zu events on a rank, %zu restarts (ten kinds of cut), five conversations rewound inside a piece\n", run.events(), points);
    check(bad.empty(), "R: a conversation rewound inside a piece comes back as written, at every event and cut" + (bad.empty() ? "" : ": " + bad));
    const size_t N = run.events();
    const Back last = restart(run, {N, N, N, N}, kCuts[1], d);
    bool six = last.reused && last.convs.size() == 6 && !last.wrong;
    for (int h = 1; h <= 6; ++h) six = six && last.positions.count(h) && last.positions.at(h) == kPos;
    check(six, "R: at the last state all six are back with the positions of the marker written before the rewind (a state the conversation was in; a request's epoch and ids decide what it reuses)");
  }

  // ---- F: a start that is crashed again. Conversations 1 to 3 fill a 60-block file; the start after a crash writes new conversations (the oldest go for room) and is crashed at
  // every event of its own: what comes back reads as written, and every conversation that comes back is whole.
  {
    const std::string d = dir + "/f";
    mkdir(d.c_str(), 0700);
    Run run(d, 60, 0, 6);
    run.turn(1), run.turn(2), run.turn(3);
    const size_t N = run.events();
    const std::unique_ptr<Run> second = Run::after(run, {N, N, N, N}, kCuts[1], d);
    check(second->reused && second->sp[0]->core->store_of().sess.size() == 3, "F: the start reuses the file: conversations 1 to 3 are kept");
    for (int k = 0; k < 4; ++k) second->sp[k]->file.sync_every = 6;
    for (int h = 10; h <= 15; ++h) second->turn(h);
    size_t points = 0;
    std::string bad;
    const size_t M = second->events();
    mkdir((d + "/again").c_str(), 0700);
    const size_t blocks = second->sp[0]->dev.file_size / kBlock;
    for (size_t n = second->sp[0]->file.from(); n <= M && bad.empty(); ++n)
      for (int c = 0; c < 4; ++c) {
        ++points;
        const Back b = restart(*second, {n, n, n, n}, kCuts[c], d + "/again");
        if (b.wrong) bad = b.wrong_what;
        else if (b.reused) {
          const std::set<int> whole = scan_whole(*second, n, kCuts[c], blocks);
          for (const int h : b.convs)
            if (!whole.count(h)) bad = "conversation " + std::to_string(h) + " is not whole in every file";
        }
        if (!bad.empty()) bad += " (after " + std::to_string(n) + " events, " + kCutName[c] + ")";
      }
    std::printf("  F: second crash at each of the start's %zu events, four kinds of cut, %zu restarts\n", M + 1 - second->sp[0]->file.from(), points);
    check(bad.empty(), "F: crashed again, a start finds what is whole and reads it as written" + (bad.empty() ? "" : ": " + bad));
  }

  // ---- G: a tear that keeps the end of a block (its head) and loses the rest. The harness makes it, and a read that checks its sums refuses it
  {
    const std::string d = dir + "/g";
    mkdir(d.c_str(), 0700);
    Run run(d, 60);
    run.turn(1);  // 19 images, none synced
    FakeFile& f = run.sp[0]->file;
    size_t last_write = 0;
    for (size_t i = 0; i < f.ev.size(); ++i)
      if (f.ev[i].kind == FakeFile::Ev::kWrite && f.payload[f.ev[i].wid].kind == 1) last_write = i;  // a quarter image
    const size_t off = f.ev[last_write].off;
    // before the tear, the block is as an earlier write left it (here a different image's, written and synced first), and then the new write is torn from its start
    FakeFile g2;
    FakeFile::Payload old = f.payload[f.ev[last_write].wid], fresh = old;
    for (uint64_t& t : old.tags) t ^= 0x5A5Aull;
    old.head.wsum ^= 0x5A5Aull;
    g2.write(off, kBlock, old);
    g2.sync();
    g2.write(off, kBlock, fresh);
    const FakeFile::Media m = g2.crash(g2.ev.size(), {FakeFile::Keep::kNone, 4096, true});
    FakeDev dev;
    dev.adopt(g2, m);
    model::blockhead::BlockHead t;
    const bool read = dev.quarter_read(off, 0, &t);
    check(read && t.wsum == fresh.head.wsum && dev.stage_in[0] != fresh.tags[0] && dev.stage_in[0] != old.tags[0],
          "G: the end of the new write over the old block reads as the new write's head over data that is neither write's");
    const model::blockhead::BlockHead ts[1] = {t};
    std::vector<uint8_t> bad;
    dev.tag[1] = dev.stage_in[0];
    dev.compare_sums({1}, {ts[0]}, &bad);
    check(bad.size() == 1 && bad[0] == 1, "G: the sum check over it refuses the piece");
    const FakeFile::Media whole = g2.crash(g2.ev.size(), {FakeFile::Keep::kAll, 0, false});
    FakeDev dev2;
    dev2.adopt(g2, whole);
    check(dev2.quarter_read(off, 0, &t) && dev2.stage_in[0] == fresh.tags[0], "G: the control: the whole write reads as written");
    FakeDev dev3;
    dev3.adopt(g2, g2.crash(g2.ev.size(), {FakeFile::Keep::kNone, 4096, false}));
    check(!dev3.quarter_read(off, 0, &t) || dev3.stage_in[0] != fresh.tags[0], "G: a tear that keeps the start does not read as written either");
  }

  // ---- J: the file's header and the start's counters. Conversations 1 and 2 are whole; conversation 3's pieces are written and its markers are not (the crash cut them off).
  {
    const std::string d = dir + "/j";
    mkdir(d.c_str(), 0700);
    Run run(d, 80);
    run.turn(1), run.turn(2);
    const size_t N0 = run.events();
    run.turn(3);
    // the crash falls inside conversation 3's images: its pieces are on the media, its markers are not
    size_t N = N0;
    for (size_t i = N0; i < run.events(); ++i)
      if (run.sp[0]->file.ev[i].kind == FakeFile::Ev::kWrite && run.sp[0]->file.payload[run.sp[0]->file.ev[i].wid].kind == 1) N = i + 1;  // the last piece (a quarter image)
    const FakeFile::Cut all_kept = kCuts[1];
    // J1: the file's header: a copy torn in A, in B or in neither is passed over, and a header torn in both copies, on every rank or on one rank, gives a clean start
    {
      const auto torn = [&](int which, int rank_only) {  // which is 0 for neither, 1 for A, 2 for B and 3 for both
        Hooks h;
        h.before_check = [which, rank_only](int k, Spark& x) {
          if (rank_only >= 0 && k != rank_only) return;
          if (which == 1 || which == 3) x.dev.header_page[0].assign(fileheader::kCopyBytes, 0xEE);
          if (which == 2 || which == 3) x.dev.header_page[1].assign(fileheader::kCopyBytes, 0xEE);
        };
        const std::string sub = d + "/hdr" + std::to_string(which) + std::to_string(rank_only + 1);
        mkdir(sub.c_str(), 0700);
        return restart(run, {N, N, N, N}, all_kept, sub, h);
      };
      const Back none = torn(0, -1), a = torn(1, -1), b = torn(2, -1), both = torn(3, -1), one = torn(3, 1);
      std::string got;
      for (const int c : none.convs) got += " " + std::to_string(c);
      check(none.reused && none.convs == std::vector<int>({1, 2}) && !none.wrong, "J: the file's header whole: conversations 1 and 2 are back, 3 (its markers not written) is not; back:" + got);
      check(a.reused && a.convs == none.convs && !a.wrong, "J: header copy A torn on every rank: the start reads copy B, the same conversations come back");
      check(b.reused && b.convs == none.convs && !b.wrong, "J: header copy B torn on every rank: the start reads copy A, the same conversations come back");
      check(!both.reused && both.convs.empty() && both.why.find("no good copy") != std::string::npos, "J: both copies torn on every rank: a clean start, nothing read wrong, and it says why: " + both.why);
      check(!one.reused && one.convs.empty(), "J: both copies torn on one rank only: the four start clean together (that rank's file is refused, the others do not use theirs alone)");
    }
    // J2: stale heads above the index. The scan finds conversation 3's blocks; the counters start above them; what is written after the start
    // is numbered above everything the file held
    {
      std::set<uint64_t> media_saves;
      for (const auto& [off, h] : heads_at(run, 0, N, all_kept, 80)) media_saves.insert(h.save);
      uint64_t media_max = 0;
      for (const uint64_t sv : media_saves) media_max = std::max(media_max, sv);
      uint64_t index_next = 0;
      {
        mkdir((d + "/stale0").c_str(), 0700);
        const std::unique_ptr<Run> probe = Run::after(run, {N, N, N, N}, all_kept, d + "/stale0");
        index_next = 0;
        check(probe->reused && probe->scans[0].valid > probe->scans[0].named,
              "J: after a crash the file holds heads of no kept conversation (" + std::to_string(probe->scans[0].valid) + " valid, " + std::to_string(probe->scans[0].named) +
                  " named) and saves above its next (" + std::to_string(index_next) + ", the heads reach " + std::to_string(media_max) + ")");
        check(probe->scans[0].next_save == media_max + 1 && probe->sp[0]->core->store_of().save_next == media_max + 1, "J: the save count starts above every head on the media: " + std::to_string(probe->sp[0]->core->store_of().save_next));
      }
      const auto duplicates = [&](StoreCore::TestRule rule, const char* sub) {
        Hooks h;
        h.before_disk = [rule](int, Spark& x) { x.core->test_rule = rule; };
        mkdir((d + "/" + sub).c_str(), 0700);
        const std::unique_ptr<Run> r = Run::after(run, {N, N, N, N}, all_kept, d + "/" + sub, h);
        r->turn(9);  // a conversation saved and imaged by the start after the crash
        const Store& s = r->sp[0]->core->store_of();
        size_t dup = 0, fresh = 0;
        for (const auto& [off, sv] : s.dsave) {
          if (!s.sess.count(9)) break;
          const Store::Sess& x9 = s.sess.at(9);
          bool nine = false;
          for (const auto& l : x9.dl)
            for (const size_t o : l) nine = nine || o == off;
          for (const auto& [p, o] : x9.dsnaps) nine = nine || o == off;
          nine = nine || x9.dend == off;
          if (!nine) continue;
          ++fresh;
          dup += media_saves.count(sv);
        }
        return std::make_pair(fresh, dup);
      };
      const auto good = duplicates(StoreCore::TestRule::kNone, "stale1");
      check(good.first > 0 && good.second == 0, "J: after the start every image of a new conversation has a save number no head of the file had (" + std::to_string(good.first) + " images, " + std::to_string(good.second) + " repeated)");
    }
    // ---- J2b: a block that the drive will not read at one start but reads at the next. At the first start the counters begin far above everything that could be read
    // (2^32 saves, 2^20 handles, on all four ranks); the head it holds (save S, above every other) is below them; at the second, which reads it, the counters
    // are above it and above what the first start wrote. No save number is given twice, to any block of any rank.
    {
      uint64_t media_max = 0;
      std::set<uint64_t> all_saves;
      for (const auto& [off, h] : heads_at(run, 0, N, all_kept, 80)) media_max = std::max(media_max, h.save), all_saves.insert(h.save);
      const uint64_t hidden_save = media_max + 50;
      const auto inject = [&](Spark& x, bool readable) {  // the newest head of the file on this rank: the block of its newest write carries a save above all others' and a handle of 99
        size_t best = 0;
        uint64_t top = 0;
        for (const auto& [off, h] : x.dev.latest)
          if (h.save > top) top = h.save, best = off;
        x.dev.latest[best].save = hidden_save, x.dev.latest[best].handle = 99;
        if (!readable) x.dev.scan_unreadable.insert(best);
      };
      Hooks h1;
      h1.before_disk = [&](int k, Spark& x) {
        if (k == 2) inject(x, false);
      };
      mkdir((d + "/unr1").c_str(), 0700);
      const std::unique_ptr<Run> r1 = Run::after(run, {N, N, N, N}, all_kept, d + "/unr1", h1);
      bool jumped = r1->reused && r1->scans[2].failed == 1 && r1->scans[0].failed == 0;
      for (int k = 0; k < 4; ++k)
        jumped = jumped && r1->sp[k]->core->store_of().save_next == media_max + (1ull << 32) && r1->sp[k]->core->next_handle() >= (1ull << 20);
      check(jumped, "J: a block rank 2 cannot read: the four ranks start their counters 2^32 saves above the largest they could read (" + std::to_string(r1->sp[0]->core->store_of().save_next) +
                        "), above the " + std::to_string(hidden_save) + " the block holds");
      r1->turn(9);
      std::set<uint64_t> saves9;
      {
        const Store& st = r1->sp[0]->core->store_of();
        const Store::Sess& x9 = st.sess.at(9);
        std::vector<size_t> offs;
        for (const auto& l : x9.dl)
          for (const size_t o : l)
            if (o != Pool::kNone) offs.push_back(o);
        for (const auto& [p, o] : x9.dsnaps) offs.push_back(o);
        if (x9.dend != Pool::kNone) offs.push_back(x9.dend);
        for (const size_t o : offs) saves9.insert(r1->sp[0]->core->save_of(o));
      }
      bool fresh1 = !saves9.empty() && !saves9.count(hidden_save);
      for (const uint64_t sv : saves9) fresh1 = fresh1 && !all_saves.count(sv) && sv > hidden_save;
      check(fresh1, "J: what the first start writes takes numbers no head of the file has, the hidden block's included (" + std::to_string(saves9.size()) + " images)");
      Hooks h2;
      h2.before_disk = [&](int k, Spark& x) {
        if (k == 2) inject(x, true);  // now the drive reads it
      };
      mkdir((d + "/unr2").c_str(), 0700);
      const size_t N1 = r1->events();
      const std::unique_ptr<Run> r2 = Run::after(*r1, {N1, N1, N1, N1}, all_kept, d + "/unr2", h2);
      uint64_t max_all = hidden_save;
      for (const uint64_t sv : saves9) max_all = std::max(max_all, sv);
      bool above = r2->reused && r2->scans[2].failed == 0;
      for (int k = 0; k < 4; ++k) above = above && r2->sp[k]->core->store_of().save_next == max_all + 1;
      check(above, "J: at the start that reads the block, the counters are above the hidden block's number and everything the first start wrote (" + std::to_string(r2->sp[0]->core->store_of().save_next) + ")");
      r2->turn(10);
      std::set<uint64_t> saves10;
      {
        const Store& st = r2->sp[0]->core->store_of();
        const Store::Sess& x10 = st.sess.at(10);
        std::vector<size_t> offs;
        for (const auto& l : x10.dl)
          for (const size_t o : l)
            if (o != Pool::kNone) offs.push_back(o);
        for (const size_t o : offs) saves10.insert(r2->sp[0]->core->save_of(o));
      }
      bool fresh2 = !saves10.empty();
      for (const uint64_t sv : saves10) fresh2 = fresh2 && !all_saves.count(sv) && !saves9.count(sv) && sv != hidden_save && sv > max_all;
      check(fresh2, "J: and what the second start writes repeats no number of the file, the first start's or the hidden block's");
    }
  }
  std::printf("  J: %zu starts reused their files (%zu valid heads scanned, %zu conversations kept in all)\n", g_scan_restarts, g_scan_valid, g_kept_total);
  check(g_scan_restarts > 1000 && g_scan_bad.empty(), "J: over every start that reused its files, " + std::to_string(g_scan_restarts) + " of them, the counters started above every head" + (g_scan_bad.empty() ? "" : ": " + g_scan_bad));

  // ---- I: the ids of a conversation are in its pieces. The history of conversation 1 is written into its list-3 pieces' zones as they are imaged; once the conversation is wholly out of the
  // store's memory, its ids are read back from the zones, each piece is checked against the sum its head carries, and they equal the history. A conversation rewound inside a piece and saved again
  // has the new tokens in its zones, not the old ones. A zone that is not what was written is refused.
  {
    const std::string d = dir + "/i";
    mkdir(d.c_str(), 0700);
    Run run(d, 400);
    std::map<int, std::vector<int32_t>> hist;
    const auto fill = [&](int h, int from, int to, int salt) {
      std::vector<int32_t>& v = hist[h];
      v.resize((size_t)to);
      for (int i = from; i < to; ++i) v[(size_t)i] = salt * 1000003 + i;
    };
    run.sp[0]->dev.ids_of = [&](int h, int pos, int count, std::vector<uint8_t>* out) {
      const auto it = hist.find(h);
      if (it == hist.end() || pos < 0 || (size_t)pos + (size_t)count > it->second.size()) return false;
      out->resize((size_t)count * 4);
      std::memcpy(out->data(), it->second.data() + pos, (size_t)count * 4);
      return true;
    };
    StoreCore& c0 = *run.sp[0]->core;
    const auto spill = [&](int h) { run.phase([&](int k) { run.sp[k]->core->spill(h); }); };
    const auto read = [&](int h, size_t n, std::string* why) {
      std::vector<int32_t> v;
      std::string w;
      const bool ok = c0.read_ids(h, n, &v, &w);
      if (why) *why = w;
      return ok ? v : std::vector<int32_t>();
    };
    // I1: a conversation saved once
    fill(4, 0, kPos, 1);
    run.turn(4, false);  // saved, not imaged: its pieces are in the store's memory only
    check(!c0.ids_on_disk(4, (size_t)kPos), "I: a conversation whose pieces are only in the store's memory keeps its ids in the server's (not droppable)");
    fill(1, 0, kPos, 1);
    run.turn(1);
    spill(1);
    check(c0.ids_on_disk(1, (size_t)kPos), "I: wholly out of the store's memory, with its pieces imaged: its ids are on the disk tier (droppable)");
    check(read(1, (size_t)kPos, nullptr) == hist[1], "I: its ids read back from the pieces are the history, all " + std::to_string(kPos) + " of them");
    check(read(1, 20000, nullptr) == std::vector<int32_t>(hist[1].begin(), hist[1].begin() + 20000), "I: and any prefix of it, one that ends inside a piece");
    // I2: the conversation is rewound inside a piece, its history goes on with other tokens, and it is saved again
    fill(2, 0, kPos, 1);
    run.turn(2, true, 20000);  // imaged, then rewound to 20,000 positions (inside the third piece)
    hist[2].resize(20000);
    spill(2);
    check(c0.ids_on_disk(2, 20000) && read(2, 20000, nullptr) == hist[2], "I: a conversation rewound inside a piece: its ids up to the rewind are the history");
    const std::vector<int32_t> before = hist[2];
    fill(2, 20000, kPos, 2);  // other tokens from the rewind on
    run.turn(2);
    spill(2);
    const std::vector<int32_t> got = read(2, (size_t)kPos, nullptr);
    check(got == hist[2] && got.size() == (size_t)kPos && std::equal(before.begin(), before.end(), got.begin()) && got[20000] == 2 * 1000003 + 20000,
          "I: saved again after the rewind, its ids from the pieces are the new history (the first 20,000 as before, the rest the new tokens), not the old ones in the zones");
    // the read waits for the writes of the conversation's own pieces and no others (conversation 1's, though conversations 2 and 3 were queued after it)
    {
      uint64_t own = 0;
      for (const size_t off : c0.store_of().sess.at(1).dl[3]) own = std::max(own, c0.store_of().ids_zone.at(off).seq);
      run.sp[0]->dev.last_settle = 0;
      (void)read(1, (size_t)kPos, nullptr);
      check(own > 0 && run.sp[0]->dev.last_settle == own && own < c0.store_of().wseq,
            "I: the read of conversation 1's ids waits for write " + std::to_string(run.sp[0]->dev.last_settle) + ", its own last piece's (" + std::to_string(own) + "), not for the last write of the store (" +
                std::to_string(c0.store_of().wseq) + ")");
    }
    // I3: a zone that is not what was written is refused, and so is a piece with no ids in it
    {
      FakeDev& d0 = run.sp[0]->dev;
      const size_t off = c0.store_of().sess.at(1).dl[3].at(1);
      std::vector<uint8_t>& z = d0.zones[off];
      z[100] ^= 1;
      std::string why;
      const std::vector<int32_t> bad = read(1, (size_t)kPos, &why);
      check(bad.empty() && why.find("not what was written") != std::string::npos, "I: a zone with a byte changed is refused: " + why);
      z[100] ^= 1;
      check(read(1, (size_t)kPos, nullptr) == hist[1], "I: the control: put back, it reads");
    }
    {  // pieces written while the ids were not available hold none, so the conversation's ids are not on the disk tier
      hist.erase(3);
      run.turn(3);
      spill(3);
      std::string why;
      check(!c0.ids_on_disk(3, (size_t)kPos) && read(3, (size_t)kPos, &why).empty() && why.find("no ids") != std::string::npos, "I: a conversation imaged without its ids: not droppable, and a read says so: " + why);
    }
    // after a crash and a start: the ids of a conversation that came back are read from its pieces
    {
      const size_t N = run.events();
      mkdir((d + "/again").c_str(), 0700);
      const std::unique_ptr<Run> back = Run::after(run, {N, N, N, N}, kCuts[1], d + "/again");
      StoreCore& b0 = *back->sp[0]->core;
      std::vector<int32_t> v;
      std::string why;
      const bool ok1 = b0.read_ids(1, (size_t)kPos, &v, &why);
      check(back->reused && ok1 && v == hist[1] && b0.ids_on_disk(1, (size_t)kPos), "I: after a crash and a start: the recovered conversation's ids, from its pieces, are the history: " + why);
      std::vector<int32_t> v2;
      const bool ok2 = b0.read_ids(2, (size_t)kPos, &v2, &why);
      check(ok2 && v2 == hist[2], "I: and the rewound one's, with the new tokens: " + why);
    }
  }

  // ---- L: the reserve. The conversations that a crash loses because one of their blocks was reused, for reserves of 0, 1, 2, 5 and 10 percent of a small and a large file
  // (STORE_CRASH_LOSS=1 prints the table; the checks below always run, on the small file)
  {
    const bool table = getenv("STORE_CRASH_LOSS") != nullptr;
    struct Size {
      const char* name;
      size_t blocks, sync_every;
      int nconv, ops;
      size_t stride;
    };
    const Size sizes[] = {{"small file (120 blocks, a sync every 6 writes)", 120, 6, 40, 150, 5}, {"large file (1,000 blocks, a sync every 20 writes)", 1000, 20, 400, 700, 41}};
    const int pcts[] = {0, 1, 2, 5, 10};
    Churn small[5];
    for (const Size& z : sizes) {
      if ((!table && z.blocks != 120) || (getenv("STORE_CRASH_LOSS_SMALL") && z.blocks != 120) || (getenv("STORE_CRASH_LOSS_LARGE") && z.blocks == 120)) continue;
      if (table) std::printf("reserve table: %s\n", z.name);
      for (int pi = 0; pi < 5; ++pi) {
        if (getenv("STORE_CRASH_LOSS_PCT") && std::atoi(getenv("STORE_CRASH_LOSS_PCT")) != pcts[pi]) continue;
        const Churn c = churn(dir + "/l" + std::to_string(z.blocks) + "_" + std::to_string(pcts[pi]), z.blocks, pcts[pi], z.sync_every, z.nconv, z.ops, z.stride);
        if (z.blocks == 120) small[pi] = c;
        if (table)
          std::printf("  reserve %2d %%: %zu crash points x 3 cuts, %zu conversations lost by reuse in all (at most %zu in one crash; %zu crashes lose any; of %zu whole on the media at the last sync); %zu writes, %zu syncs, %zu freed early, %zu of %zu takes into the reserve, %zu in the store at the end\n",
                      pcts[pi], c.points / 3, c.lost, c.lost_max, c.points_with_loss, c.alive_durable, c.writes, c.syncs, c.early_frees, c.into_reserve, c.takes, c.conversations);
      }
    }
    check(small[0].points > 100 && small[0].alive_durable > 100, "L: the churn is real: " + std::to_string(small[0].points) + " crash points, conversations whole on the media at the last sync at each");
    check(small[0].lost > 0, "L: with no reserve a crash loses conversations by reuse (" + std::to_string(small[0].lost) + ")");
    check(small[4].lost == 0 && small[4].early_frees > 0, "L: with a reserve of 10 percent none is lost, and the reserve was freed for (" + std::to_string(small[4].early_frees) + " conversations freed early)");
  }

  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "all passed", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
