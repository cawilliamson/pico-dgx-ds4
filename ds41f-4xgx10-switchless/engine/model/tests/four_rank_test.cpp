// Four StoreCores in step (host only): four cores over four fake devices whose collectives meet at a barrier (a rank that does not
// arrive within 2 s fails the row naming the ranks that did), each device with its own stream reading and staging room. The operations:
// save, release the line, ride until settled and marked, unspill.
//   A  all four ride: every rank arrived at every collective, the four digests are equal after each phase, revives = the pieces on every rank, nothing read.
//   B  the ride applied on rank 0 only: the digests differ at the first compare, and the return stops EVERY rank naming who is out
//      (ranks 1 to 3 must not return before the collective while rank 0 waits in it).
//   C  the named control `kUnspillReturnsAlone` (the return before the collective): B ends with rank 0 alone at the barrier.
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model/chunks.h"
#include "model/start_rule.h"
#include "model/store_core.h"
#include "model/tests/store_fake.h"
#include "model/tests/tmp_dirs.h"

using namespace model;
using namespace model::detail;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what.c_str());
  else std::printf("ok   %s\n", what.c_str());
}
static void die_throws(const std::string& m) { throw std::runtime_error(m); }

struct Timeout : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// the four ranks' collective: each rank brings four words and gets the sixteen back; a rank that does not come in 2 s ends the others naming who was there
struct Meet {
  std::mutex m;
  std::condition_variable cv;
  uint64_t data[16] = {}, result[16] = {};
  bool present[4] = {};
  int arrived = 0;
  long gen = 0;
  uint32_t sites[4] = {}, result_sites[4] = {};
  // the byte collective of the start's choice: n bytes (at most 65,536) from each rank, in rank order
  std::mutex bm;
  std::condition_variable bcv;
  std::vector<std::vector<uint8_t>> bdata = std::vector<std::vector<uint8_t>>(4), bresult;
  int barrived = 0;
  long bgen = 0;
  void meet_bytes(int rank, const uint8_t* mine, size_t n, std::vector<uint8_t>* out) {
    if (n > 65536) throw std::runtime_error("allgather_host: " + std::to_string(n) + " bytes is too large for the bootstrap sockets");
    std::unique_lock<std::mutex> lk(bm);
    bdata[rank].assign(mine, mine + n);
    ++barrived;
    const long my = bgen;
    if (barrived == 4) {
      bresult = bdata;
      barrived = 0;
      ++bgen;
      bcv.notify_all();
    } else if (!bcv.wait_for(lk, std::chrono::seconds(2), [&] { return bgen != my; })) {
      throw Timeout("rank " + std::to_string(rank) + " waits at a byte collective alone");
    }
    out->clear();
    for (int r = 0; r < 4; ++r) out->insert(out->end(), bresult[r].begin(), bresult[r].end());
  }
  void meet(int rank, uint32_t site, const uint64_t mine[4], uint64_t out[16]) {
    std::unique_lock<std::mutex> lk(m);
    sites[rank] = site;
    for (int k = 0; k < 4; ++k) data[rank * 4 + k] = mine[k];
    present[rank] = true;
    ++arrived;
    const long my = gen;
    if (arrived == 4) {
      std::copy(data, data + 16, result);
      std::copy(sites, sites + 4, result_sites);
      arrived = 0;
      for (bool& p : present) p = false;
      ++gen;
      cv.notify_all();
    } else if (!cv.wait_for(lk, std::chrono::seconds(2), [&] { return gen != my; })) {
      std::string who;
      for (int r = 0; r < 4; ++r)
        if (present[r]) who += (who.empty() ? "" : ",") + std::to_string(r);
      throw Timeout("rank " + std::to_string(rank) + " waits at a collective: only ranks " + who + " arrived");
    }
    // the host all-gather's framing (comm/host_gather.h): ranks in different sites stop naming both
    for (int r = 1; r < 4; ++r)
      if (result_sites[r] != result_sites[0])
        throw std::runtime_error("host all-gather: rank " + std::to_string(rank) + " is in site " + std::to_string(site) + ", rank " + std::to_string(r) + " in site " +
                                 std::to_string(result_sites[r]) + ": the ranks are out of step");
    std::copy(result, result + 16, out);
  }
};

struct Rank {
  FakeDev dev;
  chunks::Alloc alloc{400};
  sgeom::StoreGeom g;
  std::unique_ptr<StoreCore> core;
  int rank;
  Rank(int r, Meet& meet, const std::string& dir, StoreCore::TestRule rule, bool open = true) : rank(r) {
    g.rank = r, g.nslots = g.nunits = 4, g.list_len = 48, g.max_ctx = 262144;
    for (int s = 0; s < 4; ++s) g.unit_of[s] = s, g.slot_ctx[s] = g.max_ctx;
    g.image_bytes = 2916352, g.snap_bytes = 2906112, g.end_bytes = 6074368;
    g.has_ring = true, g.imager = true, g.mark = true;
    core = std::make_unique<StoreCore>(g, dev, &alloc);
    core->test_rule = rule;
    dev.rank = r;
    dev.gather = [&meet, r](int v, uint32_t site, int* all) {
      uint64_t mine[4] = {(uint64_t)(int64_t)v, 0, 0, 0}, out[16];
      meet.meet(r, site, mine, out);
      for (int k = 0; k < 4; ++k) all[k] = (int)(int64_t)out[k * 4];
    };
    dev.gather_words = [&meet, r](const uint64_t* mine, uint32_t site, uint64_t* out) { meet.meet(r, site, mine, out); };
    dev.gather_bytes_fn = [&meet, r](const uint8_t* mine, size_t n, uint32_t, std::vector<uint8_t>* all) { meet.meet_bytes(r, mine, n, all); };
    if (r == 0) {  // the token ids and the server's part of a marker's record: only rank 0's server has them
      dev.ids_of = [](int, int, int count, std::vector<uint8_t>* out) { out->assign((size_t)count * 4, 0x22); return true; };
      dev.server_of = [](int h, uint32_t, int, int, size_t cap, std::vector<uint8_t>* out) { out->assign(std::min<size_t>(cap, 24), (uint8_t)h); return true; };
    }
    if (open) core->disk(dir + "/rank" + std::to_string(r), 400 * Pool::round(g.image_bytes), 512 << 20, false, 7);
  }
  void conversation(bool markers = false) {  // 100,000 positions on slot 0, then the line is let go
    core->slot_reserve(0, 40, 0), core->slot_attach(0, 1);
    core->ensure(0, 100000);
    for (const Refs& l : core->store_of().sess.at(1).lists)
      for (const Ref c : l) dev.wrote(c.num());
    core->save(1, 0, 100000, 0);
    if (markers) {  // window markers: a conversation is what its markers name
      for (int at = 8192; at <= 98304; at += 8192)
        if (const Nums* b = core->snap_buf(1, at))
          for (const uint32_t n : *b) dev.wrote(n);
      if (const Nums* b = core->snap_buf(1, 100000))
        for (const uint32_t n : *b) dev.wrote(n);
    }
    core->slot_release(0);
  }
  void ride() {
    core->image(1, 1000, {});
    core->settle(core->image_seq(), {});
  }
};

struct Result {
  std::vector<std::string> error;      // "" or what stopped the rank
  std::vector<uint64_t> digest_after_ride, digest_after_return;
  std::vector<uint64_t> revives, read;
  std::vector<uint64_t> save_next;                       // each rank's next save number after the ride
  std::vector<std::map<size_t, uint64_t>> saves;         // and the save each image was written under, keyed by the image's first block
};

static Result scenario(bool ride_all, StoreCore::TestRule rule, const std::string& dir) {
  Meet meet;
  std::vector<std::unique_ptr<Rank>> r;
  for (int k = 0; k < 4; ++k) r.push_back(std::make_unique<Rank>(k, meet, dir, rule));
  Result res;
  res.error.assign(4, "");
  res.digest_after_ride.assign(4, 0), res.digest_after_return.assign(4, 0), res.revives.assign(4, 0), res.read.assign(4, 0);
  res.save_next.assign(4, 0), res.saves.assign(4, {});
  const auto phase = [&](const std::function<void(int)>& f) {
    std::vector<std::thread> th;
    for (int k = 0; k < 4; ++k)
      th.emplace_back([&, k] {
        try {
          f(k);
        } catch (const std::exception& e) {
          if (res.error[k].empty()) res.error[k] = e.what();
        }
      });
    for (auto& t : th) t.join();
  };
  phase([&](int k) {
    r[k]->conversation();
    if (ride_all || k == 0) r[k]->ride();  // the as-built wire: rank 0 alone imaged, settled and marked
    res.digest_after_ride[k] = r[k]->core->digest();
    res.save_next[k] = r[k]->core->store_of().save_next, res.saves[k] = r[k]->core->store_of().dsave;
  });
  phase([&](int k) {
    r[k]->core->unspill(1);
    res.digest_after_return[k] = r[k]->core->digest();
    res.revives[k] = r[k]->core->split_counts.revives, res.read[k] = r[k]->core->split_counts.returns_read;
  });
  return res;
}

// a fork from an idle conversation, as the server makes it: its own return to the fork point (explicit unspill), then the bookmarks (copy_snaps) and the load.
// Collectives and read-back lines a rank made; `marked` false: the conversation was never imaged or marked (whole in the pool).
struct ForkResult {
  std::vector<std::string> error;
  std::vector<int> collectives, lines;
  std::vector<uint64_t> digest;
};
static ForkResult fork_scenario(bool marked, StoreCore::TestRule rule, const std::string& dir) {
  Meet meet;
  std::vector<std::unique_ptr<Rank>> r;
  for (int k = 0; k < 4; ++k) r.push_back(std::make_unique<Rank>(k, meet, dir, rule));
  ForkResult res;
  res.error.assign(4, ""), res.collectives.assign(4, 0), res.lines.assign(4, 0), res.digest.assign(4, 0);
  std::vector<std::thread> th;
  for (int k = 0; k < 4; ++k)
    th.emplace_back([&, k] {
      try {
        Rank& x = *r[k];
        x.conversation();
        if (marked) x.ride();
        const int a0 = x.dev.agree_alls;
        const uint64_t l0 = x.core->split_counts.unspill_cmds;
        if (marked) x.core->unspill(1, 0, 40000, 64);  // the server's own return to the fork point
        x.core->copy_snaps(1, 2, 40000);
        x.core->slot_reserve(1, 40, 0), x.core->slot_attach(1, 2);
        x.core->load(1, 40000, 1, 1);                  // the fork
        res.collectives[k] = x.dev.agree_alls - a0, res.lines[k] = (int)(x.core->split_counts.unspill_cmds - l0);
        res.digest[k] = x.core->digest();
      } catch (const std::exception& e) {
        res.error[k] = e.what();
      }
    });
  for (auto& t : th) t.join();
  return res;
}

// A planned stop and the start after it, on four ranks: one conversation imaged and kept, then four new cores over the four devices as they were left,
// every rank's index is checked and its file opened together (the start's scan, one all-gather of the counters). With `lose`, rank 2's file has no head at the
// block of the conversation's fourth piece of list 0, so that rank finds an image of the index missing, and the four must cut the conversation alike.
struct KeptResult {
  std::vector<std::string> error;
  std::vector<int> saved;
  std::vector<uint64_t> digest, wide;
  std::vector<size_t> missing, read, failed, sessions;
  std::vector<uint64_t> next_save;
  std::vector<uint32_t> next_handle;
  bool reused = false;  // the result of main.cpp's rule over the four ranks' checks (the same generation, size and identity on all four)
  std::vector<uint64_t> first_digest;    // each rank's store digest at the first start's stop
  std::vector<size_t> heads_conv, heads_all;  // the heads each rank's file holds that name the conversation, and all the heads
  std::vector<uint64_t> newest, from_save;      // for each rank, the largest save number of the conversation the file gave back and the image-encoder number's first save
  std::vector<int> stale, raised;               // for each rank, the file's image-encoder number was not this build's, and headers were written anew (the raised one is in `raised_header`)
  model::fileheader::FileHeader raised_header;  // rank 0's raised header, if any
};
struct KeptOpts {
  StoreCore::TestRule rule = StoreCore::TestRule::kNone;
  bool lose = false;        // rank 2's file has no head at the conversation's fourth piece of list 0
  bool shorter = false;     // rank 1's file is shorter than the others'
  bool stale = false;       // a head only rank 2's file holds (save 999, handle 77) that no index names
  bool unreadable = false;  // rank 2 cannot read the block of a head with save 9000 and handle 41 (twice), so the scan counts it as failed
  bool huge = false;        // a head on rank 3 with handle 2^30
  uint64_t conv = 0;        // if > 0, the conversation's id, which is told to the store (server kStConv) before its images are made
  bool conv_rank0 = false;  // the id is told to rank 0 only (the defect the digest must show)
  uint64_t run2 = 7;        // the second start's run id (a trace's old argument: nothing decides by it)
  int rewind = 0;           // if > 0, the conversation is rewound to this position (inside a piece) after it was imaged and spilled and before the stop
  std::function<void(int, FakeDev&)> tweak;  // called before the index is checked; it can change, for instance, what a rank's file header says
};
static KeptResult kept_scenario(const KeptOpts& o, const std::string& dir) {
  KeptResult res;
  mkdir(dir.c_str(), 0700);
  res.error.assign(4, ""), res.saved.assign(4, -1), res.digest.assign(4, 0), res.wide.assign(4, 0), res.missing.assign(4, 99), res.read.assign(4, 0), res.failed.assign(4, 0),
      res.sessions.assign(4, 99), res.next_save.assign(4, 0), res.next_handle.assign(4, 0), res.stale.assign(4, 0), res.raised.assign(4, 0);
  const auto phase = [&](int n, const std::function<void(int)>& f) {
    std::vector<std::thread> th;
    for (int k = 0; k < n; ++k)
      th.emplace_back([&, k] {
        try {
          f(k);
        } catch (const std::exception& e) {
          if (res.error[k].empty()) res.error[k] = e.what();
        }
      });
    for (auto& t : th) t.join();
  };
  Meet meet1;
  std::vector<std::unique_ptr<Rank>> r1;
  for (int k = 0; k < 4; ++k) r1.push_back(std::make_unique<Rank>(k, meet1, dir, StoreCore::TestRule::kNone));
  phase(4, [&](int k) {
    r1[k]->conversation(true);
    if (!o.conv_rank0 || k == 0) r1[k]->core->set_conv(1, o.conv ? o.conv : 0x5151);  // a conversation with no id is not kept
    r1[k]->ride();
    r1[k]->core->spill(1);
    if (o.rewind > 0) r1[k]->core->drop(1, o.rewind);
    r1[k]->core->sync_file();
    const int fd = open((dir + "/rank" + std::to_string(k) + ".spill").c_str(), O_CREAT | O_WRONLY, 0600);
    if (fd >= 0) (void)!ftruncate(fd, (off_t)r1[k]->dev.file_size), close(fd);
  });
  res.first_digest.assign(4, 0), res.heads_conv.assign(4, 0), res.heads_all.assign(4, 0), res.newest.assign(4, 0), res.from_save.assign(4, 0);
  for (int k = 0; k < 4; ++k) {
    res.first_digest[k] = r1[k]->core->digest();  // the one the engine's store check prints
    for (const auto& [off, hd] : r1[k]->dev.latest) ++res.heads_all[k], res.heads_conv[k] += o.conv && hd.conv == o.conv;
  }
  Meet meet2;
  std::vector<std::unique_ptr<Rank>> r2;
  for (int k = 0; k < 4; ++k) {
    r2.push_back(std::make_unique<Rank>(k, meet2, dir, o.rule, false));
    FakeDev& d = r2[k]->dev;
    const FakeDev& old = r1[k]->dev;
    d.image = old.image, d.out_sum = old.out_sum, d.qimage = old.qimage, d.bkimage = old.bkimage, d.latest = old.latest, d.zones = old.zones;
    d.file_size = old.file_size;
  }
  std::vector<uint64_t> gen(4, 0), ident(4, 0);
  std::vector<size_t> kb(4, 0);
  phase(4, [&](int k) {  // every rank checks its index and its file's header, as main.cpp does before its all-gather
    std::string why;
    FakeDev& d = r2[k]->dev;
    if (o.tweak) o.tweak(k, d);
    gen[k] = r2[k]->core->kept_check(dir + "/rank" + std::to_string(k), o.run2, 3600, &kb[k], &why, &ident[k]);
  });
  {  // main.cpp's rule over what the four ranks found
    model::startrule::Check c[4];
    for (int k = 0; k < 4; ++k) c[k] = {1ull << 40, gen[k], kb[k], ident[k]};
    res.reused = model::startrule::decide(c).reuse;
  }
  phase(4, [&](int k) {
    const std::string base = dir + "/rank" + std::to_string(k);
    FakeDev& d = r2[k]->dev;
    if (res.reused) {
      if (o.lose && k == 2) d.scan_hide.insert(r1[k]->core->store_of().sess.at(1).dl[0].at(3));
      if (o.stale && k == 2) {  // a write only rank 2's file holds that no index names
        model::blockhead::BlockHead h;
        h.save = 999, h.handle = 77, h.kind = model::blockhead::kPiece, h.rank = 2, h.list = 1, h.piece = 5, h.block = 300;
        d.latest[300 * BlockPool::kBlock] = h;
      }
      if (o.unreadable && k == 2) {  // the newest block on rank 2: save 9000, handle 41, and the drive will not read it
        model::blockhead::BlockHead h;
        h.save = 9000, h.handle = 41, h.kind = model::blockhead::kPiece, h.rank = 2, h.list = 1, h.piece = 6, h.block = 301;
        d.latest[301 * BlockPool::kBlock] = h;
        d.scan_unreadable.insert(301 * BlockPool::kBlock);
      }
      if (o.huge && k == 3) {
        model::blockhead::BlockHead h;
        h.save = 5, h.handle = 1u << 30, h.kind = model::blockhead::kPiece, h.rank = 3, h.list = 1, h.piece = 7, h.block = 302;
        d.latest[302 * BlockPool::kBlock] = h;
      }
      if (o.shorter && k == 1) d.scan_limit = 20 * BlockPool::kBlock;  // rank 1's file is shorter than the others' (the first 19 images' blocks are in it)
    }
    r2[k]->core->disk(base, res.reused ? kb[k] : r1[k]->dev.file_size, 512 << 20, res.reused, o.run2);
    res.stale[k] = r2[k]->core->encoder_stale(), res.raised[k] = (int)d.raised.size();
    if (k == 0 && !d.raised.empty()) res.raised_header = d.raised.back();
    const auto it = r2[k]->core->store_of().sess.find(1);
    res.saved[k] = it == r2[k]->core->store_of().sess.end() ? -1 : it->second.saved;
    res.sessions[k] = r2[k]->core->store_of().sess.size();
    res.digest[k] = r2[k]->core->digest();
    res.wide[k] = r2[k]->core->wide_digest(res.digest[k]);
    res.missing[k] = r2[k]->core->disk_scan().missing, res.read[k] = r2[k]->core->disk_scan().read, res.failed[k] = r2[k]->core->disk_scan().failed;
    res.next_save[k] = r2[k]->core->store_of().save_next;
    res.next_handle[k] = (uint32_t)r2[k]->core->next_handle();
    res.from_save[k] = r2[k]->core->image_from_save();
    for (const StoreCore::KeptConv& c : r2[k]->core->take_kept()) res.newest[k] = std::max(res.newest[k], c.newest_save);
  });
  return res;
}

static bool all_equal(const std::vector<uint64_t>& v) {
  for (const uint64_t x : v)
    if (x != v[0]) return false;
  return true;
}


// H4: a full pool with a flight's image rows and a conversation of lines' kind (idle here) in the cut, a take with evictions and moves on four
// cores in the same commands: the digests and the wide digests are equal after it. `odd_stamps`: this rank's two ghosts carry the other stamp
// order (the row's own control: a rank that disagrees there must differ).
struct MoveResult {
  uint64_t digest = 0, wide = 0;
  uint64_t moved = 0, image_rows = 0, evicted = 0;
  bool ok = false;
};

static MoveResult h4_move(int rank, bool odd_stamps, const std::string& dir) {
  mkdir(dir.c_str(), 0700);
  Meet meet;
  Rank R(rank, meet, dir, StoreCore::TestRule::kNone);
  R.core->g.has_ring = false;  // no collective is made by a take: the four cores are driven one after the other
  R.core->g.mark = false;
  const uint32_t top = 380;
  const auto make = [&](int slot, int h, int upto) {
    R.core->slot_reserve(slot, 10, 0), R.core->slot_attach(slot, h);
    R.core->ensure(slot, upto);
    for (const Refs& l : R.core->store_of().sess.at(h).lists)
      for (const Ref c : l) R.dev.wrote(c.num());
    R.core->save(h, 0, upto, slot);
    R.core->slot_release(slot);
  };
  make(0, 2, 20000);  // S, the older stored conversation, below the cut: it gives the room
  R.core->image(2, 1000, {});
  R.core->settle(R.core->image_seq(), {});
  Nums f;
  R.core->take_nums(0, R.alloc.free_below(top), &f);  // the rest of the numbers below the cut
  make(1, 1, 20000);                                  // B, stored, in the cut
  R.core->img_take(7, 4 * model::imgrows::kPerNumber + 1, -1);  // a flight's five numbers, in the cut
  Nums back(f.begin() + 100, f.begin() + 108);
  R.core->give_nums(back);                            // eight plain free numbers below the cut
  for (int i = 0; i < 2; ++i) {                       // and two ghosts
    const uint32_t c = f[120 + i];
    R.core->refs[c] = 0;
    const uint64_t stamps[2] = {odd_stamps ? 9u : 5u, odd_stamps ? 5u : 9u};
    R.alloc.give_ghost(c, stamps[i]);
  }
  MoveResult r;
  const uint64_t ev0 = R.core->evict_steps_total;
  r.ok = R.alloc.first_taken_from(top) != 0 && R.core->holders_from(top).image_numbers == 5 && R.alloc.free() < R.alloc.numbers() - top;
  r.ok = r.ok && R.core->make_room(R.alloc.numbers() - top) && R.core->vacate(top) == 0 && !R.alloc.first_taken_from(top);
  r.moved = R.core->last_move.numbers, r.image_rows = R.core->last_move.image_rows, r.evicted = R.core->evict_steps_total - ev0;
  r.digest = R.core->digest();
  r.wide = R.core->wide_digest(r.digest);
  return r;
}

int main() {
  g_die_handler = die_throws;
  const std::string dir = tmpdirs::make("/tmp/four_rank_test.XXXXXX");
  {
    const Result a = scenario(true, StoreCore::TestRule::kNone, dir + "/");
    bool clean = true;
    std::string why;
    for (int k = 0; k < 4; ++k) clean = clean && a.error[k].empty(), why += a.error[k];
    check(clean, "A: every rank arrived at every collective, nothing stopped: " + why);
    check(all_equal(a.digest_after_ride) && all_equal(a.digest_after_return), "A: the four digests are equal after the ride and after the return");
    bool saves = a.save_next[0] > 1 && all_equal(a.save_next);
    for (int k = 1; k < 4; ++k) saves = saves && a.saves[k] == a.saves[0];
    check(saves && a.saves[0].size() == a.save_next[0] - 1,
          "A: the four ranks are at the same save number after the ride (" + std::to_string(a.save_next[0]) + ") and every image has the same save on each");
    bool counts = true;
    for (int k = 0; k < 4; ++k) counts = counts && a.revives[k] == 34 && a.read[k] == 0;
    check(counts, "A: revives = 34 pieces on every rank, nothing read");
  }
  {
    const Result b = scenario(false, StoreCore::TestRule::kNone, dir + "/");
    check(!all_equal(b.digest_after_ride) && !all_equal(b.save_next), "B: the ride on rank 0 alone makes the digests differ at the first compare, and the save numbers with them");
    bool named = true;
    std::string seen;
    for (int k = 0; k < 4; ++k) {
      named = named && b.error[k].find("out on ranks 0, not on ranks 1,2,3") != std::string::npos;
      seen += " [" + b.error[k] + "]";
    }
    check(named, "B: the return stops every rank naming who is out:" + seen);
  }
  {
    const ForkResult f = fork_scenario(true, StoreCore::TestRule::kNone, dir + "/");
    std::string why;
    bool ok = true, once = true, same = all_equal(f.digest);
    for (int k = 0; k < 4; ++k) ok = ok && f.error[k].empty(), why += f.error[k], once = once && f.collectives[k] == 1 && f.lines[k] == 1;
    check(ok, "fork (marked base): nothing stopped: " + why);
    std::string got;
    for (int k = 0; k < 4; ++k) got += " [" + std::to_string(f.collectives[k]) + " collectives, " + std::to_string(f.lines[k]) + " lines]";
    check(once, "fork (marked base): exactly ONE return a rank, one collective and one line:" + got);
    check(same, "fork (marked base): the four digests are equal");
  }
  {
    const ForkResult f = fork_scenario(false, StoreCore::TestRule::kNone, dir + "/");
    bool ok = true, zero = true;
    for (int k = 0; k < 4; ++k) ok = ok && f.error[k].empty(), zero = zero && f.collectives[k] == 0 && f.lines[k] == 0;
    check(ok && zero && all_equal(f.digest), "fork (whole base): zero returns, zero collectives, zero lines, digests equal");
  }
  {  // a rank that skips (or goes to another site) while the others call still dies naming both sites
    Meet meet;
    std::vector<std::string> err(4);
    std::vector<std::thread> th;
    for (int k = 0; k < 4; ++k)
      th.emplace_back([&, k] {
        try {
          uint64_t mine[4] = {0, 0, 0, 0}, out[16];
          meet.meet(k, k == 0 ? kSiteDiskRoom : kSiteUnspill, mine, out);
        } catch (const std::exception& e) {
          err[k] = e.what();
        }
      });
    for (auto& t : th) t.join();
    bool named = true;
    for (int k = 0; k < 4; ++k) named = named && err[k].find("is in site") != std::string::npos && err[k].find("out of step") != std::string::npos;
    check(named, "a rank in another site than its partners: every rank stops naming both sites: " + err[1]);
  }
#ifndef H21_OLD_TREE
  {
    const ForkResult f = fork_scenario(true, StoreCore::TestRule::kUnspillNoOpReturn, dir + "/");
    check(f.collectives[0] == 3 && f.lines[0] == 3, "control kUnspillNoOpReturn (the earlier behaviour): the fork makes three returns: " + std::to_string(f.collectives[0]) + " collectives, " + std::to_string(f.lines[0]) + " lines");
  }
#endif
#ifndef H21_OLD_TREE
  {
    const Result c = scenario(false, StoreCore::TestRule::kUnspillReturnsAlone, dir + "/");
    check(c.error[0].find("waits at a collective: only ranks 0 arrived") != std::string::npos, "C (control kUnspillReturnsAlone): rank 0 waits at the collective alone: " + c.error[0]);
    check(c.error[1].empty() && c.error[2].empty() && c.error[3].empty(), "C: ranks 1 to 3 returned before the collective, without a word");
  }
#endif
  {  // a start that reuses the files: the scan agrees on the counters; an image that one rank's file lacks costs the conversation on all four ranks alike
    const KeptResult a = kept_scenario(KeptOpts{}, dir + "/k0");
    bool clean = true;
    std::string why;
    for (int k = 0; k < 4; ++k) clean = clean && a.error[k].empty(), why += a.error[k];
    check(clean, "kept start: every rank checked its index and opened its file, together: " + why);
    check(all_equal(a.digest) && all_equal(a.wide) && a.saved[0] == 100000 && a.saved[1] == 100000 && a.saved[2] == 100000 && a.saved[3] == 100000,
          "kept start: the four ranks are alike and the conversation is whole on each");
    check(a.missing[0] == 0 && a.missing[1] == 0 && a.missing[2] == 0 && a.missing[3] == 0, "kept start: no image of any rank's index is missing");
    bool counters = a.next_save[0] > 1 && a.next_handle[0] == 2;
    for (int k = 1; k < 4; ++k) counters = counters && a.next_save[k] == a.next_save[0] && a.next_handle[k] == a.next_handle[0];
    check(counters, "kept start: the four ranks start their counters at the same save number (" + std::to_string(a.next_save[0]) + ") and handle (" + std::to_string(a.next_handle[0]) + ")");
    const KeptResult b = kept_scenario(KeptOpts{StoreCore::TestRule::kNone, true}, dir + "/k1");
    clean = true, why.clear();
    for (int k = 0; k < 4; ++k) clean = clean && b.error[k].empty(), why += b.error[k];
    check(clean, "lost image: nothing stopped: " + why);
    check(b.saved[0] == 49152 && b.saved[1] == 49152 && b.saved[2] == 49152 && b.saved[3] == 49152 && all_equal(b.digest) && all_equal(b.wide),
          "lost image: rank 2's file lacks a piece (the fourth of list 0) that the markers above 49,152 name: all four ranks take the window marker at 49,152, and are alike (saved " + std::to_string(b.saved[0]) + ", " +
              std::to_string(b.saved[2]) + ")");
    const KeptResult st = kept_scenario(KeptOpts{StoreCore::TestRule::kNone, false, false, true}, dir + "/k4");
    clean = true, why.clear();
    for (int k = 0; k < 4; ++k) clean = clean && st.error[k].empty(), why += st.error[k];
    check(clean && st.next_save[0] == 1000 && st.next_save[1] == 1000 && st.next_save[2] == 1000 && st.next_save[3] == 1000 && st.next_handle[0] == 78 && st.next_handle[3] == 78,
          "a head only rank 2's file holds (save 999, handle 77): all four ranks start their counters above it: " + std::to_string(st.next_save[0]) + ", " + std::to_string(st.next_save[3]) + ", handle " +
              std::to_string(st.next_handle[0]) + " " + why);
    const KeptResult sh = kept_scenario(KeptOpts{StoreCore::TestRule::kNone, false, true}, dir + "/k3");
    clean = true, why.clear();
    for (int k = 0; k < 4; ++k) clean = clean && sh.error[k].empty(), why += sh.error[k];
    check(clean && sh.read[1] == 19 && sh.read[0] > 19, "a file of another size on one rank: rank 1's scan reads 19 blocks, the others' more: " + why);
    check(sh.sessions[0] == 0 && sh.sessions[1] == 0 && sh.sessions[2] == 0 && sh.sessions[3] == 0 && all_equal(sh.digest) && all_equal(sh.wide),
          "a file of another size on one rank: the conversation is whole in three files and not in the fourth: it is kept on no rank, and the four are alike");
    // a block that cannot be read on one rank, the newest of the file (save 9000, handle 41): the counters start 2^32 saves and 2^20 handles above the
    // largest that could be read, on all four ranks, so a number that block may hold is not given; at a start that can read it, it is below them
    {
      KeptOpts uo;
      uo.unreadable = true;
      const KeptResult u = kept_scenario(uo, dir + "/k5");
      clean = true, why.clear();
      for (int k = 0; k < 4; ++k) clean = clean && u.error[k].empty(), why += u.error[k];
      const uint64_t seen = a.next_save[0] - 1;  // the largest save any readable head holds
      bool jump = clean;
      for (int k = 0; k < 4; ++k) jump = jump && u.next_save[k] == seen + (1ull << 32) && u.next_handle[k] == 1 + (1u << 20);
      check(jump && u.failed[2] == 1 && u.failed[0] == 0 && u.failed[1] == 0 && u.failed[3] == 0 && u.next_save[0] > 9000,
            "an unreadable block on rank 2: the four ranks start 2^32 saves and 2^20 handles above the largest they could read (" + std::to_string(u.next_save[0]) + ", handle " +
                std::to_string(u.next_handle[0]) + "), which is above what the block holds: " + why);
      check(u.saved[0] == 100000 && u.saved[1] == 100000 && all_equal(u.digest) && all_equal(u.wide), "the conversation is whole and the ranks are alike");
    }
    // the handle numbers are used up (a head with 2^30), so no conversation of the file is kept on any rank
    {
      KeptOpts ho;
      ho.huge = true;
      const KeptResult hg = kept_scenario(ho, dir + "/k6");
      clean = true, why.clear();
      for (int k = 0; k < 4; ++k) clean = clean && hg.error[k].empty(), why += hg.error[k];
      check(clean && hg.sessions[0] == 0 && hg.sessions[1] == 0 && hg.sessions[2] == 0 && hg.sessions[3] == 0 && hg.next_handle[0] > (1u << 30) && all_equal(hg.digest),
            "the handles of the file reach 2^30: no conversation is kept, on all four ranks alike: " + why);
    }
    // a conversation rewound to a position inside a piece (its images hold more than it needs): the four ranks start with all its positions, none cut
    for (const int to : {20000, 12345, 50001}) {
      KeptOpts ro;
      ro.rewind = to;
      const KeptResult r = kept_scenario(ro, dir + "/w" + std::to_string(to));
      clean = true, why.clear();
      for (int k = 0; k < 4; ++k) clean = clean && r.error[k].empty(), why += r.error[k];
      bool whole = clean && r.reused;
      for (int k = 0; k < 4; ++k) whole = whole && r.saved[k] == 100000 && r.missing[k] == 0;
      check(whole && all_equal(r.digest) && all_equal(r.wide),
            "a conversation rewound to " + std::to_string(to) + ", inside a piece, after its markers: starts on all four ranks with the positions of its last marker (saved " + std::to_string(r.saved[0]) + ", " + std::to_string(r.saved[1]) + ", " +
                std::to_string(r.saved[2]) + ", " + std::to_string(r.saved[3]) + "; missing " + std::to_string(r.missing[0]) + "): " + why);
    }
    // the conversation's id is told to the store on every rank: the heads of every block it images carry it, and the four stores' digests are equal; told to rank 0 alone,
    // the digests differ (the digest includes the id), which the store check shows as a split
    {
      KeptOpts co;
      co.conv = 0x1122334455667788ull;
      const KeptResult c0 = kept_scenario(co, dir + "/c0");
      bool heads = true;
      for (int k = 0; k < 4; ++k) heads = heads && c0.heads_all[k] > 0 && c0.heads_conv[k] == c0.heads_all[k];
      check(heads && all_equal(c0.first_digest), "the conversation's id on all four ranks: every head of every rank's file says it (" + std::to_string(c0.heads_conv[0]) + " of " + std::to_string(c0.heads_all[0]) +
                                                    " on rank 0), the four digests are equal");
      co.conv_rank0 = true;
      const KeptResult c1 = kept_scenario(co, dir + "/c1");
      check(!all_equal(c1.first_digest) && c1.heads_conv[0] > 0 && c1.heads_conv[1] == 0 && c1.heads_conv[3] == 0,
            "the id told to rank 0 alone: the heads of ranks 1 to 3 do not say it (" + std::to_string(c1.heads_conv[0]) + ", " + std::to_string(c1.heads_conv[1]) + ", " + std::to_string(c1.heads_conv[3]) +
                "), and the digests differ");
    }
    // what the four files must agree on, and what each refuses: one rank's file differing makes all four start clean
    {
      const auto header_of = [](const model::fileheader::FileHeader& h) {
        std::vector<uint8_t> pa(4096), pb(4096);
        model::fileheader::pack(h, pa.data()), model::fileheader::pack(h, pb.data());
        model::fileheader::FileRead r;
        r.pick = model::fileheader::pick(pa.data(), pb.data());
        r.ok = r.pick.ok && model::fileheader::layout_ok(r.pick.header);
        return r;
      };
      struct Case {
        const char* what;
        int rank;  // the rank whose file differs (-1 means every rank's)
        std::function<void(model::fileheader::FileHeader&)> change;
        bool kept;  // the four start from the file as it was
      };
      const Case cases[] = {
          {"all four files as they were", -1, [](model::fileheader::FileHeader&) {}, true},
          {"the cache format number on rank 1", 1, [](model::fileheader::FileHeader& h) { h.cache_format.number += 1; }, false},
          {"the model-results number on rank 3", 3, [](model::fileheader::FileHeader& h) { h.model_results.number += 1; }, false},
          {"the image-encoder number on rank 2 (stored, not acted on, but the four must agree)", 2, [](model::fileheader::FileHeader& h) { h.image_encoder.number += 1; }, false},
          {"the image-encoder number on all four ranks (the file is kept; its conversations with images go, the server's)", -1, [](model::fileheader::FileHeader& h) { h.image_encoder.number += 4; }, true},
          {"the file set on rank 0", 0, [](model::fileheader::FileHeader& h) { h.set += 1; }, false},
          {"the rank a file belongs to, on rank 1 (a file moved from rank 0)", 1, [](model::fileheader::FileHeader& h) { h.rank = 0; }, false},
          {"the size of the end marker on all four (a file made with the drafter, opened without it)", -1, [](model::fileheader::FileHeader& h) { h.end_bytes = 5668864; }, false},
          {"the size of the end marker on all four (the reverse)", -1, [](model::fileheader::FileHeader& h) { h.end_bytes = 7000000; }, false},
          {"the size of a piece's image on rank 2", 2, [](model::fileheader::FileHeader& h) { h.image_bytes += 4096; }, false},
      };
      int n = 0;
      for (const Case& c : cases) {
        KeptOpts ko;
        ko.tweak = [&](int k, FakeDev& d) {
          model::fileheader::FileHeader h = model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, (uint32_t)k);
          if (c.rank < 0 || c.rank == k) c.change(h);
          d.header_set = true, d.header_override = header_of(h);
        };
        const KeptResult r = kept_scenario(ko, dir + "/h" + std::to_string(n++));
        clean = true, why.clear();
        for (int k = 0; k < 4; ++k) clean = clean && r.error[k].empty(), why += r.error[k];
        check(clean && r.reused == c.kept && (r.sessions[0] == (c.kept ? 1u : 0u)) && r.sessions[1] == r.sessions[0] && r.sessions[2] == r.sessions[0] && r.sessions[3] == r.sessions[0],
              std::string(c.what) + ": " + (c.kept ? "the file is kept on all four" : "all four start clean (no conversation, no exit)") + " " + why);
      }
    }
  }
  {  // another build keeps everything: nothing about the program, the weights or the options (the run id, a trace's old argument) is part of the decision
    KeptOpts ko;
    ko.run2 = 8;
    const KeptResult r = kept_scenario(ko, dir + "/b8");
    bool clean = true;
    std::string why;
    for (int k = 0; k < 4; ++k) clean = clean && r.error[k].empty(), why += r.error[k];
    check(clean && r.reused && r.sessions[0] == 1 && r.sessions[1] == 1 && r.sessions[2] == 1 && r.sessions[3] == 1 && r.saved[0] == 100000 && all_equal(r.digest),
          "another build (the second start's run id 8, not 7): the cache is kept whole on all four, as it was written: " + why);
  }
  {  // a raised image-encoder number drops exactly its part: the file is kept and its header raised; the conversations with images are dropped (the server's rule) and the text ones stay
    const auto raise_by = [&](int by, const char* sub, const model::fileheader::FileHeader* from) {
      KeptOpts ko;
      ko.tweak = [&, by, from](int k, FakeDev& d) {
        model::fileheader::FileHeader h = from ? *from : model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, (uint32_t)k);
        h.rank = (uint32_t)k;
        if (!from) h.image_encoder.number += by;
        std::vector<uint8_t> pa(4096), pb(4096);
        model::fileheader::pack(h, pa.data()), model::fileheader::pack(h, pb.data());
        model::fileheader::FileRead fr;
        fr.pick = model::fileheader::pick(pa.data(), pb.data());
        fr.ok = fr.pick.ok && model::fileheader::layout_ok(fr.pick.header);
        d.header_set = true, d.header_override = fr;
      };
      return kept_scenario(ko, dir + "/" + sub);
    };
    const KeptResult r = raise_by(3, "e1", nullptr);
    bool all_stale = r.reused, all_raised = true;
    for (int k = 0; k < 4; ++k) all_stale = all_stale && r.stale[k] == 1 && r.sessions[k] == 1, all_raised = all_raised && r.raised[k] == 1;
    check(all_stale && all_raised && r.raised_header.image_encoder.number == model::cachever::kImageEncoder && r.raised_header.image_encoder.from_save == r.next_save[0] &&
              r.raised_header.generation == 2 && r.raised_header.cache_format.number == model::cachever::kCacheFormat && r.raised_header.model_results.number == model::cachever::kModelResults,
          "a raised image-encoder number: the file is kept on all four (the conversation is whole), every rank writes its header anew with this build's number counting from save " +
              std::to_string(r.raised_header.image_encoder.from_save) + " (generation " + std::to_string(r.raised_header.generation) + "), the cache format and the model-results numbers as they were");
    const KeptResult again = raise_by(0, "e2", &r.raised_header);
    bool quiet = again.reused;
    for (int k = 0; k < 4; ++k) quiet = quiet && again.stale[k] == 0 && again.raised[k] == 0 && again.sessions[k] == 1;
    check(quiet, "the start after it, from the raised header: the number is this build's, nothing is dropped, nothing is written");
    {  // the raise leaves the old encoder's blocks in the file, still valid, but the start after it must not give them back
      namespace cv = model::cachever;
      const uint64_t from = again.from_save[0], newest = again.newest[0];
      bool numbers = from == r.raised_header.image_encoder.from_save && newest > 0 && newest < from;
      for (int k = 0; k < 4; ++k) numbers = numbers && again.from_save[k] == from && again.newest[k] == newest && r.newest[k] == newest;
      check(numbers, "the conversation of both starts was written before the raise: its newest save " + std::to_string(newest) + " is below the number's first save " + std::to_string(from) + " on all four ranks");
      check(!cv::survives_encoder(true, true, newest, 1) && cv::survives_encoder(true, false, newest, 1),
            "the starting rule, the start that raises: a conversation with images goes, a text conversation stays");
      check(!cv::survives_encoder(false, true, newest, from) && cv::survives_encoder(false, false, newest, from),
            "the start after the raise (the number is this build's): a conversation with images written before it still goes, a text conversation stays");
      check(cv::survives_encoder(false, true, from, from) && cv::survives_encoder(false, true, from + 40, from) && cv::survives_encoder(false, false, from + 40, from),
            "a conversation continued after the raise (its newest block counts from the number's first save) stays, with images or without");
      check(cv::survives_encoder(false, true, 1, 1) && cv::survives_encoder(false, true, 7, 1), "a file this build made (the number counts from save 1): nothing is dropped");
    }
  }
  {  // H4: a take with evictions and moves, on four cores in the same commands
    MoveResult m[4];
    for (int k = 0; k < 4; ++k) m[k] = h4_move(k, false, dir + "/h4-" + std::to_string(k));
    bool ok = true, eq = true;
    for (int k = 0; k < 4; ++k) ok = ok && m[k].ok, eq = eq && m[k].digest == m[0].digest && m[k].wide == m[0].wide;
    check(ok && m[0].moved > 0 && m[0].image_rows == 5 && m[0].evicted > 0,
          "H4: premise: the flight's image rows and a stored conversation were in the cut, the room took evictions, " + std::to_string(m[0].moved) + " numbers moved (" + std::to_string(m[0].image_rows) + " image rows), " + std::to_string(m[0].evicted) + " eviction steps");
    check(eq, "H4: the four cores' digests and wide digests are equal after the take");
    const MoveResult odd = h4_move(3, true, dir + "/h4-odd");
    check(odd.ok && odd.wide != m[0].wide, "H4 control: a rank given the other ghost stamp order differs (the wide digest)");
  }
  std::printf(g_fail ? "four_rank_test FAILED %d\n" : "four_rank_test passed\n", g_fail);
  return g_fail != 0;
}
