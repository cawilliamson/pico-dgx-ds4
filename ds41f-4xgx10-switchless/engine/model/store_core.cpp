// The session store's bookkeeping (store_core.h). Host only: nothing here includes a CUDA header.
#include "model/store_core.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iterator>
#include <unordered_map>

#include "common/log_detail.h"
#include "model/pool_rules.h"
#include "model/record.h"
#include "model/scan_compare.h"
#include "model/scan_recover.h"

namespace attn = ::model::sgeom;  // the geometry's names, as the engine's sources spell them
// The most blocks one take frees beyond its own need to keep the reserve (at least this many), and the most conversations it frees; the reserve fills as the engine writes, not all at once
constexpr size_t kEarlyMin = 64, kEarlyVictims = 4;
static_assert(model::record::kPieceEntries == (size_t)model::sgeom::kChunkEntries, "a piece's entries: the record's count of pieces is the store's");

namespace model::detail {

namespace {

double wall_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool in(const std::vector<int>& v, int k) { return std::find(v.begin(), v.end(), k) != v.end(); }

// the entries the unit u's rows hold: what the trace records after an entry that puts a session in a line
int64_t trace_held(const StoreCore& m, int u) {
  const int h = m.line_h[u];
  if (h == StoreCore::kNoLine || !m.store_s) return 0;
  const auto it = m.store_s->sess.find(h);
  if (it == m.store_s->sess.end()) return 0;
  int64_t n = 0;
  for (const Refs& l : it->second.lists) n += (int64_t)l.size();
  return n;
}

// the entries of list k's piece i that hold saved positions: all of them for a full piece, the written count for the last
int written_entries(const Store::Sess& ss, int k, size_t i) { return sgeom::piece_entries(ss.saved, k, i); }

// the numbers of list k that hold saved positions: the pieces that have a written entry (none for no saved position)
int written_nums(int k, int saved) {
  const int ratio = k < 3 ? 2 : 1, total = (std::max(0, saved) + ratio - 1) / ratio;
  return (total + sgeom::kChunkEntries - 1) / sgeom::kChunkEntries;
}

// whether the session has a piece only on the disk tier (it is read back before use)
bool is_out(const Store::Sess& x) {
  for (const Refs& l : x.lists)
    for (const Ref c : l)
      if (c.on_ssd()) return true;
  for (const auto& sn : x.snaps)
    if (sn.second.empty() && !x.qsnaps.count(sn.first)) return true;
  return x.end.empty() && x.qend.empty() && x.dend != Pool::kNone;
}

// whether session x holds a chunk number at or above `from` (in a list, a window bookmark or the end bookmark)
bool holds_from(const Store::Sess& x, uint32_t from) {
  for (const Refs& l : x.lists)
    for (const Ref c : l)
      if (c && c.holder() >= from) return true;
  for (const auto& sn : x.snaps)
    for (const uint32_t c : sn.second)
      if (c >= from) return true;
  for (const uint32_t c : x.end)
    if (c >= from) return true;
  return false;
}
// the numbers at or above `from` that image flights hold (img_rows.h), and how many flights hold them
size_t image_numbers_from(const imgrows::Ledger& img, uint32_t from, int* flights = nullptr) {
  size_t n = 0;
  int f = 0;
  img.each([&](int, const imgrows::Ledger::Rows& r) {
    size_t k = 0;
    for (const uint32_t c : r.nums) k += c >= from;
    n += k, f += k > 0;
  });
  if (flights) *flights = f;
  return n;
}

}  // namespace

// What a restart needs (serve.cpp choose): the end snapshot at e when the caches hold [0, e) (saved >= e),
// a window snapshot at s when they hold its restart position q (s, or s - 1 for an odd s; saved >= q).
int snap_q(int s) { return s & 1 ? s - 1 : s; }
// the first position kv source k's entry i holds
int ent_pos(int k, int i) { return i * attn::kChunkEntries * (k < 3 ? 2 : 1); }
bool end_usable(int end_pos, int saved) { return end_pos >= 0 && end_pos <= saved; }
bool snap_usable(int s, int saved) { return snap_q(s) <= saved; }
size_t bk_nums(size_t bytes) { return (bytes + attn::kBk - 1) / attn::kBk; }
// numbers kv source k's list needs for positions [0, pos): its entries and the step's reach past them (model.cu)
int nums_for_pos(int k, int pos) {
  if (pos <= 0) return 0;
  const int ratio = k < 3 ? 2 : 1, entries = (pos - 1) / ratio + 1 + 64;
  return (entries + attn::kChunkEntries - 1) / attn::kChunkEntries;
}

bool Store::Sess::out() const { return is_out(*this); }

size_t Pool::take_off(size_t bytes) {
  const size_t n = round(bytes);
  auto best = free.end();
  for (auto it = free.begin(); it != free.end(); ++it)
    if (it->second >= n && (best == free.end() || it->second < best->second)) best = it;
  if (best == free.end()) return kNone;
  const size_t off = best->first, len = best->second;
  free.erase(best);
  if (len > n) free.emplace(off + n, len - n);
  return off;
}

uint8_t* Pool::take(size_t bytes) {
  const size_t off = take_off(bytes);
  return off == kNone ? nullptr : base + off;
}

void Pool::give(uint8_t* p, size_t bytes) { give_off((size_t)(p - base), bytes); }

size_t Pool::largest() const {
  size_t n = 0;
  for (const auto& f : free) n = std::max(n, f.second);
  return n;
}

void Pool::give_off(size_t off, size_t bytes) {
  size_t len = round(bytes);
  auto next = free.lower_bound(off);
  if (next != free.end() && next->first == off + len) {
    len += next->second;
    next = free.erase(next);
  }
  if (next != free.begin()) {
    const auto prev = std::prev(next);
    if (prev->first + prev->second == off) {
      off = prev->first;
      len += prev->second;
      free.erase(prev);
    }
  }
  free.emplace(off, len);
}

// The file's bytes held by images: every block that is not free (retired blocks too, until they are released)
static void account(Store& s) { s.dbytes = (s.dpool.image_blocks() - s.dpool.free_blocks()) * BlockPool::kBlock; }

// ---- the cache file kept between starts -------------------------------------------------------------
//
// The file is the cache and nothing else is kept. A start scans it (the disk scan) and takes back the conversations whose markers describe them whole.

// Whether this rank's file can be reused: its header is complete, was written with this build's sizes and for this rank, carries version numbers this build reads, and the file is ours.
// The scan (disk) finds what the file holds. The file size and the header's identity go to the ranks, which compare them.
uint64_t StoreCore::kept_check(const std::string& base, uint64_t run_id, double max_age_s, size_t* bytes, std::string* why, uint64_t* ident) {
  (void)run_id, (void)max_age_s;
  if (ident) *ident = 0;
  uint64_t fit = 0;  // the answer a trace holds
  store_trace::Scope sc(store_trace::Kind::kept_check, this);
  sc.arg_s("base", base).arg_u("run_id", run_id).arg_d("max_age", max_age_s);
  Store& s = store_of();
  sc.answer_at_exit("kept_gen", &fit);
  s.kept.clear();
  *bytes = 0;
  auto bad = [&](const std::string& w) {
    *why = base + ".spill: " + w;
    return (uint64_t)0;
  };
  struct stat st;
  if (lstat((base + ".spill").c_str(), &st) != 0) return why->clear(), (uint64_t)0;  // no file: a clean start, nothing to say
  if (!S_ISREG(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 0777) != 0600) return bad("not our private file");
  if (st.st_size <= 0 || (uint64_t)st.st_size % kPoolGrain) return bad("a size that is not whole blocks");
  const fileheader::FileRead fr = dev.file_header(base, fileheader::fresh(1, chunk_image(), snap_bytes(), end_bytes(), 0, (uint32_t)rank));
  if (!fr.ok) return bad(fr.why);
  if (const std::string r = fileheader::refusal_of(fr.pick.header, chunk_image(), snap_bytes(), end_bytes(), (uint32_t)rank); !r.empty()) return bad(r);
  s.file_header = fr.pick.header;
  s.encoder_stale = s.file_header.image_encoder.number != cachever::kImageEncoder;  // not a reason to refuse the file: its conversations with images are dropped (on the server's side), and the number is raised
  fit = 1;
  if (ident) *ident = fileheader::identity(s.file_header);
  *bytes = (size_t)st.st_size;
  why->clear();
  return fit;
}

// The collectives chosen for the start (scan_recover.h), run over the device's host all-gathers
namespace {
class DevNet : public scanrec::Transport {
 public:
  DevNet(StoreDev& d, int n) : dev(d), n_(n) {}
  int ranks() const override { return n_; }
  void words(const uint64_t mine[4], std::vector<uint64_t>* all) override {
    uint64_t a[16] = {};
    if (n_ == 1) std::memcpy(a, mine, 32);
    else dev.agree_words(mine, kSiteRecoverCount, a);
    all->assign(a, a + 4 * n_);
  }
  void bytes(const uint8_t* mine, size_t n, std::vector<uint8_t>* all, bool masks) override {
    if (n_ == 1) {
      all->assign(mine, mine + n);
      return;
    }
    dev.gather_bytes(mine, n, masks ? kSiteRecoverMasks : kSiteRecoverEntries, all);
  }
  StoreDev& dev;
  int n_;
};
}  // namespace

// The conversations this start keeps, determined from the scan alone: the four ranks agree on one marker for each conversation (scan_recover.h), and each rank builds its store sessions' records from its own
// file. Images are named by their save number; a block that names a different save number is not read.
void StoreCore::recover_kept(const blockhead::ScanResult& found) {
  Store& s = store_of();
  const double t0 = wall_s();
  DevNet net(dev, g.has_ring ? 4 : 1);
  scanrec::Stats st;
  const std::vector<scanrec::Chosen> chosen = scanrec::choose(
      found, (uint32_t)rank, [&](const std::vector<size_t>& blocks, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok) { dev.zone_read(blocks, out, ok); }, net, &st);
  const scancmp::Continuations cont = scancmp::continuations_of(found);
  s.kept.clear();
  std::map<uint32_t, uint64_t> block_save;  // no block belongs to two images
  size_t refused = 0, marks_missing = 0, with_part = 0;
  DiskScan& d = s.scan;
  for (const scanrec::Chosen& c : chosen) {
    scanrec::Recovered r;
    if (!scanrec::recovered_of(c, found, cont, (int)max_ctx, &r)) {
      ++refused;
      continue;
    }
    std::vector<std::pair<uint32_t, uint64_t>> mine;
    const auto note = [&](const scanrec::Image& im) {
      mine.emplace_back(im.block, im.save);
      for (const uint32_t b : im.tail) mine.emplace_back(b, im.save);
    };
    for (const auto& l : r.ents)
      for (const scanrec::Image& im : l) note(im);
    for (const auto& [pos, im] : r.snaps) note(im);
    if (r.has_end) note(r.end);
    bool clash = false;
    for (const auto& [b, sv] : mine) {
      const auto it = block_save.find(b);
      clash = clash || (it != block_save.end() && it->second != sv);
    }
    if (clash) {
      ++refused;
      continue;
    }
    for (const auto& [b, sv] : mine) block_save[b] = sv;
    uint64_t newest = 0;
    for (const auto& [b, sv] : mine) newest = std::max(newest, sv);
    const auto off_of = [](uint32_t b) { return (size_t)b * BlockPool::kBlock; };
    Store::Kept k;
    k.h = r.h, k.saved = r.saved, k.end_pos = r.end_pos, k.factor = r.factor, k.used = r.used, k.conv = r.conv, k.server = r.server, k.newest_save = newest;
    const auto image_of = [&](const scanrec::Image& im) {
      if (!im.tail.empty()) {
        std::vector<size_t>& t = k.tails[off_of(im.block)];
        for (const uint32_t b : im.tail) t.push_back(off_of(b));
      }
      k.saves[off_of(im.block)] = im.save;
      return off_of(im.block);
    };
    for (int kk = 0; kk < kKvSlots; ++kk)
      for (const scanrec::Image& im : r.ents[kk]) k.ents[kk].emplace_back(image_of(im), 0);
    for (const auto& [pos, im] : r.snaps) k.snaps[pos] = {image_of(im), 0};
    if (r.has_end) k.dend = image_of(r.end);
    marks_missing += r.marks_missing, with_part += !k.server.empty();
    if (rank == 0)  // the ids that each list-3 piece's zone holds, according to its head
      for (const auto& [off, sum] : k.ents[3])
        if (const blockhead::ScanHead* hd = found.find(off / BlockPool::kBlock)) s.ids_zone[off] = {hd->zone_len, hd->zone_sum};
    s.kept.push_back(std::move(k));
  }
  d.markers = 0;
  for (const blockhead::ScanHead& h : found.heads) d.markers += (h.kind == blockhead::kWindow || h.kind == blockhead::kEnd) && h.index == 0;
  d.marker_zones = st.zone_reads, d.rebuilt = s.kept.size(), d.whole = s.kept.size(), d.marks_missing = marks_missing, d.server_parts = with_part;
  d.rebuild_seconds = wall_s() - t0;
  std::printf("state: the conversations the file's blocks give back (rank %d): %zu from %zu markers (%zu zones read, %zu rounds, %zu candidates offered, %zu not whole in this file, %zu refused, "
              "%zu old window markers missing; rank 0's candidates: %zu unread, %zu with a bad record, %zu not whole, %zu without ids, %zu without the server's part); %.2f s\n",
              rank, s.kept.size(), d.markers, st.zone_reads, st.rounds, st.entries, st.own_not_whole, refused, marks_missing, st.why[scancmp::kUnread], st.why[scancmp::kBadRecord],
              st.why[scancmp::kNotWhole], st.why[scancmp::kNoIds], st.why[scancmp::kNoPart], d.rebuild_seconds);
}

void StoreCore::disk(const std::string& base, size_t bytes, size_t staging, bool reuse, uint64_t run_id, uint64_t set) {
  store_trace::Scope sc(store_trace::Kind::disk, this);
  sc.arg_s("base", base).arg_u("bytes", bytes).arg_u("staging", staging).arg("reuse", reuse).arg_u("run_id", run_id);
  Store& s = store_of();
  if (s.has_disk) die("state: the disk tier is opened once");
  if (reuse && s.file_header.generation == 0) die("state: reusing a file that was not checked");
#ifndef STORE_CORE_TEST_RULES
  if (bytes && !g.imager) die("state: the disk tier is written by the imager only (every serve with a disk tier has it)");
#endif
  bytes = bytes / kPoolGrain * kPoolGrain;
  s.base = base, s.run_id = run_id;
  if (!bytes) return;
  const double t0 = wall_s();
  const size_t file = dev.disk_open(base, bytes, staging, reuse, fileheader::fresh(1, chunk_image(), snap_bytes(), end_bytes(), set, (uint32_t)rank));
  s.has_disk = true;
  s.reused = reuse;
  dev.disk_keep();  // the file stays at exit; what it holds is the cache from which the next start takes its conversations
  store_trace::answer("disk_open", (int64_t)file);
  // A reused file: the head of every block is read now (page 1 of its zone, many reads at once). What the reads find determines the conversations the start keeps,
  // and the counters start above the largest save number and handle held by any valid head in any rank's file, whether or not the head belongs to a
  // kept conversation (a write cut off by a crash promises nothing; it only keeps a number from being used twice).
  blockhead::ScanResult found;
  if (reuse) {
    if (!dev.scan_heads(&found)) found = blockhead::ScanResult(), found.blocks = file / BlockPool::kBlock > 1 ? file / BlockPool::kBlock - 1 : 0, found.failed = found.blocks;
    // what the scan found, as a number recorded in the trace (a replay returns the recorded one): the largest save number and handle on the file, and the reads that failed
    found.max_save = (uint64_t)answered("scan_max_save", (int64_t)found.max_save);
    found.max_handle = (uint32_t)answered("scan_max_handle", (int64_t)found.max_handle);
    found.failed = (size_t)answered("scan_failed", (int64_t)found.failed);
    s.scan.read = found.blocks, s.scan.valid = found.heads.size(), s.scan.failed = found.failed, s.scan.seconds = found.seconds;
    recover_kept(found);  // the conversations that the four files return whole
  }
  // the kept sessions' blocks are in use; every other block of the file is free
  std::vector<size_t> used;
  if (reuse)
    for (const Store::Kept& k : s.kept) {
      const auto add = [&](size_t off) {
        used.push_back(off);
        if (const auto t = k.tails.find(off); t != k.tails.end()) used.insert(used.end(), t->second.begin(), t->second.end());
      };
      for (const auto& e : k.ents)
        for (const auto& [off, sum] : e) add(off);
      for (const auto& [pos, os] : k.snaps) add(os.first);
      if (k.dend != Pool::kNone) add(k.dend);
    }
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());  // a shared image is named by every session that holds it
  if (reuse) {  // the stored image results that all four files hold whole; their blocks are in use too (a block taken by a conversation does not belong to them)
    std::set<uint32_t> taken;
    for (const size_t o : used) taken.insert((uint32_t)(o / BlockPool::kBlock));
    recover_results(found, taken);
    for (const imgres::Entry& e : s.res_found)
      for (const uint32_t b : e.blocks) used.push_back((size_t)b * BlockPool::kBlock);
    std::sort(used.begin(), used.end());
  }
  if (!s.dpool.open(file, used, BlockPool::kHeaderBlocks)) die("state: a kept image is not a block of the file");
  refresh_reserve();
  unlink((base + ".index").c_str()), unlink((base + ".index.new").c_str());  // an index left by an earlier engine; nothing reads it
  if (reuse) {  // the kept sessions, every piece only on the disk: back on demand, each checked (state_unspill)
    dev.disk_keep();
    const Store::Kept* from = nullptr;
    auto take = [&](size_t off, uint64_t sum) {  // an image that is named again (a shared one) is taken only once
      if (s.drefs[off]++) return;
      if (const auto t = from->tails.find(off); t != from->tails.end()) s.tail[off] = t->second;
      s.dsave[off] = from->saves.at(off);
      s.recovered.insert(off);  // this run did not write it, so no "as sent" sum is known; the head's sums decide at a read-back
      (void)sum;
    };
    s.clock = 0;  // raised below, one conversation at a time, to the largest use number of the kept conversations; it is the same on every rank, whatever a rank's file holds beyond them
    // Every image that a kept conversation names must be in the file as the scan reports it: the block's head has the kind, rank, list, piece and save number that the
    // marker recorded, and each block after the first of a marker continues the same save in its place. An image that fails this check is refused, just as a
    // bad head is refused at a read-back: the conversation is cut where it began (a piece at its position, a window bookmark below its rows, the end bookmark at its
    // position minus one).
    std::map<size_t, bool> found_as_named;  // an image held by several conversations is checked only once
    std::set<size_t> named_blocks;
    const auto in_file = [&](const Store::Kept& k, size_t off, uint32_t kind, int list, int piece, int written) {
      const auto done = found_as_named.find(off);
      if (done != found_as_named.end()) return done->second;
      named_blocks.insert(off / BlockPool::kBlock);
      const auto t = k.tails.find(off);
      if (t != k.tails.end())
        for (const size_t o : t->second) named_blocks.insert(o / BlockPool::kBlock);
      bool ok = true;
      const uint64_t save = k.saves.at(off);
      if (save) {  // an image with no save number (a whole image in the layouts that precede the imager) has no head to check
        blockhead::Expect want;
        want.kind = kind, want.rank = (uint32_t)rank, want.list = list, want.piece = piece, want.save = save;
        want.written = (uint32_t)written, want.count = (uint32_t)(1 + (t == k.tails.end() ? 0 : t->second.size())), want.block = (uint32_t)(off / BlockPool::kBlock);
        if (kind == blockhead::kPiece) want.written_max = (uint32_t)sgeom::kChunkEntries;  // a piece that was rewound inside it holds more than the conversation now needs
        const blockhead::ScanHead* h = found.find(off / BlockPool::kBlock);
        ok = h && blockhead::refusal(blockhead::head_of(*h), want) == blockhead::Refusal::kNone;
        if (ok && t != k.tails.end())
          for (size_t i = 0; ok && i < t->second.size(); ++i) {
            const blockhead::ScanHead* c = found.find(t->second[i] / BlockPool::kBlock);
            ok = c && blockhead::continues(blockhead::head_of(*h), blockhead::head_of(*c), (uint32_t)(i + 1), (uint32_t)(t->second[i] / BlockPool::kBlock));
          }
      }
      ok = answered("scan_named", ok ? 1 : 0) != 0;  // whether the scan found the image as named; the answer is recorded in a trace
      if (!ok) ++s.scan.missing;
      return found_as_named[off] = ok;
    };
    std::vector<std::pair<int, int>> cuts;  // each conversation's cut as this rank's file requires (INT32_MAX means none), in the order the markers list them
    for (const Store::Kept& k : s.kept) {
      from = &k;
      Store::Sess& ss = s.sess[k.h];
      ss.kept = true;
      ss.saved = k.saved, ss.end_pos = k.end_pos, ss.used = k.used, ss.factor = k.factor, ss.conv = k.conv;
      int cut = INT32_MAX;
      for (int kk = 0; kk < kKvSlots; ++kk)
        for (const auto& [off, sum] : k.ents[kk]) {
          const int i = (int)ss.lists[kk].size();
          if (!in_file(k, off, blockhead::kPiece, kk, i, written_entries(ss, kk, (size_t)i))) cut = std::min(cut, ent_pos(kk, i));
          take(off, sum), ss.lists[kk].push_back(kOnSsd), ss.dl[kk].push_back(off);
          if (!s.tail.count(off)) s.qimg.insert(off);  // a single-block image is a quarter's image
        }
      for (const auto& [pos, os] : k.snaps) {
        if (!in_file(k, os.first, blockhead::kWindow, Store::kBkWindow, pos, (int)snap_bytes())) cut = std::min(cut, pos - sgeom::kSnapRows);
        take(os.first, os.second), ss.dsnaps.emplace(pos, os.first), ss.snaps[pos];
      }
      if (k.dend != Pool::kNone) {
        if (!in_file(k, k.dend, blockhead::kEnd, Store::kBkEnd, k.end_pos, (int)end_bytes())) cut = std::min(cut, k.end_pos - 1);
        take(k.dend, k.dend_sum), ss.dend = k.dend;
      }
      s.clock = std::max(s.clock, k.used);
      cuts.emplace_back(k.h, cut == INT32_MAX ? cut : std::max(cut, 0));
    }
    s.scan.named = named_blocks.size();
    for (imgres::Entry& e : s.res_found) {  // the stored image results are ready at once and are as old as their write
      s.clock = std::max(s.clock, e.used);
      if (s.res.add(e.key, e.blocks, e.save, e.used)) s.res.set_ready(e.key), ++res_counts.recovered;
    }
    s.res_found.clear();
    {
      // The four ranks agree on the counters (one all-gather) and on whether any rank found an image missing. The cut of a conversation is the
      // smallest of the four ranks' cuts (they all hold the same sessions, which the ranks chose together), so a file that lost an image
      // on one rank costs the conversation on all four ranks, and the ranks never differ on what is saved.
      const uint64_t mine[4] = {found.max_save, found.max_handle, s.scan.missing, found.failed};
      uint64_t all[16];
      dev.agree_words(mine, kSiteScan, all);
      uint64_t max_save = 0, max_handle = 0, any_missing = 0, any_failed = 0;
      for (int r = 0; r < 4; ++r)
        max_save = std::max(max_save, all[r * 4]), max_handle = std::max(max_handle, all[r * 4 + 1]), any_missing += all[r * 4 + 2], any_failed += all[r * 4 + 3];
      // A block that could not be read, on any rank, may hold a number larger than any seen (it can be readable at the next start). The counters then
      // start far above everything seen, so that no number is issued that an unreadable block may hold: 2^32 saves (a rank saves at most a few images per second,
      // so this lasts for years) and 2^20 handles, the same on all four ranks.
      s.scan.next_save = any_failed ? max_save + (1ull << 32) : max_save + 1;
      s.scan.next_handle = any_failed ? max_handle + (1ull << 20) : max_handle + 1;
      s.next_handle = s.scan.next_handle;
      s.save_next = std::max(s.save_next, s.scan.next_save);
      if (s.scan.next_handle > (1ull << 30)) {  // the handle numbers are used up (a handle is an int), so no conversation of the file is kept on any rank
        std::vector<int> hs;
        for (const Store::Kept& k : s.kept) hs.push_back(k.h);
        for (const int h : hs) free_session(h);
        cuts.clear();
        any_missing = 0;
        if (rank == 0) std::printf("state: the handles of the file reach %llu: no conversation of it is kept\n", (unsigned long long)s.scan.next_handle);
      }
      if (any_missing)
        for (const auto& [h, cut] : cuts) {
          const int agreed = rule(TestRule::kCutNotAgreed) ? cut : dev.agree_min(cut, kSiteScan);
          if (agreed != INT32_MAX) cut_at(h, agreed);
        }
    }
    if (s.encoder_stale) {  // the image encoder's number is raised in the file; everything written from now on is the new encoder's
      fileheader::FileHeader h = s.file_header;
      h.generation += 1, h.image_encoder = {cachever::kImageEncoder, s.save_next};
      dev.raise_header(h);
      if (rank == 0) std::printf("state: the image encoder's number in the cache is %u, this build's is %u: conversations with images are dropped, text conversations stay\n", s.file_header.image_encoder.number, cachever::kImageEncoder);
    }
    account(s);
    if (rank == 0)
      std::printf("state: %zu kept sessions in %s (%.2f of %.2f GiB), in the store in %.1f ms\n", s.kept.size(),
                  dev.disk_path().c_str(), s.dbytes / 1073741824.0, s.dpool.size() / 1073741824.0, 1e3 * (wall_s() - t0));
    std::printf("state: the file's heads (rank %d): %zu blocks read, %zu valid, %zu named by the kept conversations, %zu of their images missing, %zu reads failed; next save %llu, next handle %llu; %.2f s\n",
                  rank, s.scan.read, s.scan.valid, s.scan.named, s.scan.missing, s.scan.failed, (unsigned long long)s.save_next,
                  (unsigned long long)s.next_handle, s.scan.seconds);
  }
}

// The last step of a planned stop: the rank waits for every write it queued, and the file is synced. The conversations were imaged, and their pieces
// and markers queued, by the spills and images that precede it; nothing is trimmed and nothing is written beside the file.
void StoreCore::sync_file() {
  Store& s = store_of();
  if (!s.has_disk) return;
  const double t0 = wall_s();
  dev.sync();  // the checksums of what went out are in
  dev.disk_sync();
  if (rank == 0) std::printf("state: the cache file is synced (%.2f of %.2f GiB in images) in %.1f ms\n", s.dbytes / 1073741824.0, s.dpool.size() / 1073741824.0, 1e3 * (wall_s() - t0));
}

bool StoreCore::take_nums(int h, size_t n, Nums* out) {
  while (calloc->free() < n)
    if (!evict_step(h)) return false;
  const size_t i0 = out->size();
  calloc->take((uint32_t)n, out);
  if (refs.size() < calloc->numbers()) refs.resize(calloc->numbers(), 0);
  if (store_of().ndisk.size() < calloc->numbers()) store_of().ndisk.resize(calloc->numbers(), Pool::kNone);
  if (store_of().twin_s.size() < calloc->numbers()) store_of().twin_s.resize(calloc->numbers(), 0);
  for (size_t i = i0; i < out->size(); ++i) refs[(*out)[i]] = 1, rule(TestRule::kNoTwinCut) ? void() : cut_twin((*out)[i]);
  if (g.poison)  // a taken number holds 0xFF until written: a read of what was not written shows
    for (size_t i = i0; i < out->size(); ++i) dev.fill((*out)[i], 0xFF);
  held_peak = std::max(held_peak, (size_t)calloc->held());
  return true;
}

// Number c, named by a list entry that is about to change its content, no longer has its image as its own: a holder alone on
// the number cuts the link (a shared number is never written in place). True when a link was cut.
bool StoreCore::dirty(Ref c) {
  if (!c.is_number()) return false;  // only on the disk tier, or a quarter slot (never written in place)
  Store& s = store_of();
  const uint32_t n = c.num();
  if (refs[n] != 1 || s.ndisk[n] == Pool::kNone) return false;
  s.dnum.erase(s.ndisk[n]), s.ndisk[n] = Pool::kNone;
  return true;
}

// List entry (h, c, its image *dl) is about to hold new content: its number's link is cut and its own image dropped. The link is
// cut whether or not the entry still has an image of its own: an entry whose image the disk tier took away leaves the link on the
// number, and the next save would adopt an image that is not the number's content. With PICO_OLD_IMAGE_LINK (or the rule set
// PICO_OLD_RULES) the cut stays behind the entry's own image.
void StoreCore::entry_dirty(int h, Ref c, size_t* dl) {
  if (c.is_number() && refs[c.num()] == 1 && !rule(TestRule::kNoTwinCut)) cut_twin(c.num());  // written in place: no longer any slot's content, image or not
#if defined(PICO_OLD_RULES) || defined(PICO_OLD_IMAGE_LINK)
  if (*dl == Pool::kNone) return;
  dirty(c);
#else
  const bool cut = dirty(c);
  if (cut && *dl == Pool::kNone) {
    ++stale_cuts;
    if (rank == 0) std::printf("state: session %d: the stale image of number %u is cut\n", h, c.v);
  }
  if (*dl == Pool::kNone) return;
#endif
  img_drop(*dl);
  *dl = Pool::kNone;
}

// One reference to the entry's number goes (an entry only on the disk tier holds none).
void StoreCore::release(Ref c) {
  if (c == kOnSsd) return;
  if (c.is_slot()) {
    release_slot(c.slot_of());
    return;
  }
  Nums one{c.num()};
  give_nums(one);
}

// number c's content no longer equals the content of the slot it was linked to (it was handed out, written in place or cut)
void StoreCore::cut_twin(uint32_t c) {
  if (!store_s) return;
  Store& s = *store_s;
  if (g.imager) {  // a block handed out, written in place or given back: a queued image of it is void, its image link is cut (a ghost's
                   // bytes are about to change), and a bookmark's ghost group is dissolved (the other blocks of it are plain free)
    if (!s.job_of.empty() && !rule(TestRule::kSettleUnchecked)) s.job_of.erase(c);
    if (!rule(TestRule::kNoGhostCut)) {
      if (c < s.ndisk.size() && s.ndisk[c] != Pool::kNone) {
        const size_t off = s.ndisk[c];
        const auto n = s.dnum.find(off);
        if (n != s.dnum.end() && n->second == c) s.dnum.erase(n);
        s.ndisk[c] = Pool::kNone;
      }
      if (const auto b = s.ghost_bk.find(c); b != s.ghost_bk.end()) ghost_group_dissolve(b->second, c);
    }
  }
  if (c >= s.twin_s.size() || !s.twin_s[c]) {
    if (g.imager && calloc && !rule(TestRule::kNoUnghost) && !rule(TestRule::kNoGhostCut)) calloc->unghost(c);  // no link left: a plain free number
    return;
  }
  const auto it = s.twin_c.find(s.twin_s[c]);
  if (it != s.twin_c.end() && it->second == c) s.twin_c.erase(it);
  s.twin_s[c] = 0;
  if (calloc && !rule(TestRule::kNoUnghost)) calloc->unghost(c);  // nothing can revive it now: a plain free number
}

// A bookmark's ghost group (its numbers are ghosts that together hold its bytes) ends: every number of it but `except` becomes plain free.
void StoreCore::ghost_group_dissolve(size_t off, uint32_t except) {
  Store& s = store_of();
  const auto it = s.bk_ghost.find(off);
  if (it == s.bk_ghost.end()) return;
  const Nums group = std::move(it->second);
  s.bk_ghost.erase(it);
  for (const uint32_t b : group) {
    s.ghost_bk.erase(b);
    if (b != except && calloc->is_ghost(b)) calloc->unghost(b);
  }
}

// number c's content is image `off`: the number names it, the image names the number, and the image is still held by an entry
bool StoreCore::link_proven(uint32_t c, size_t off) const {
  if (!store_s || off == Pool::kNone) return false;
  const Store& s = *store_s;
  if (c >= s.ndisk.size() || s.ndisk[c] != off) return false;
  const auto n = s.dnum.find(off);
  return n != s.dnum.end() && n->second == c && s.drefs.count(off) != 0;
}

size_t StoreCore::bk_slots(size_t bytes) const { return (bytes / 4 + sgeom::kQuarterBytes - 1) / sgeom::kQuarterBytes; }

void StoreCore::qsnap_drop(Store::Sess& x, int pos) {
  const auto q = x.qsnaps.find(pos);
  if (q == x.qsnaps.end()) return;
  for (const Ref r : q->second) release_slot(r.slot_of());
  x.qsnaps.erase(q);
}

void StoreCore::qend_drop(Store::Sess& x) {
  for (const Ref r : x.qend) release_slot(r.slot_of());
  x.qend.clear();
}

// A number for quarter slots: the allocator's next below the lend zone, taken without evicting anyone (a split never makes room).
bool StoreCore::take_quarter_number(uint32_t* c) {
  Store& s = store_of();
  if (rule(TestRule::kSplitEvicts)) {  // the wrong rule: a quarter number is made room for like any other
    Nums one;
    if (!take_nums(0, 1, &one)) return false;
    *c = one[0];
    return true;
  }
  if (!calloc->take_below_zone(c)) return false;
  if (refs.size() < calloc->numbers()) refs.resize(calloc->numbers(), 0);
  if (s.ndisk.size() < calloc->numbers()) s.ndisk.resize(calloc->numbers(), Pool::kNone);
  if (s.twin_s.size() < calloc->numbers()) s.twin_s.resize(calloc->numbers(), 0);
  refs[*c] = 1;  // owned by the slot map while any slot of it is in use
  cut_twin(*c);
  if (g.poison) dev.fill(*c, 0xFF);
  held_peak = std::max(held_peak, (size_t)calloc->held());
  return true;
}

// One holder of the slot goes. The last one frees the slot (its links and its image link go) and, when it was the number's last
// used slot, the number goes back to the allocator.
void StoreCore::release_slot(uint32_t slot) {
  Store& s = store_of();
  uint32_t freed = 0;
  const uint32_t left = s.slots.unref(slot, &freed);
  if (!left) {
    if (const auto t = s.twin_c.find(slot); t != s.twin_c.end()) {
      const uint32_t n = t->second;
      s.twin_c.erase(t);
      if (n < s.twin_s.size() && s.twin_s[n] == slot) s.twin_s[n] = 0, calloc && !rule(TestRule::kNoUnghost) ? calloc->unghost(n) : void();
    }
    if (const auto d = s.slot_disk.find(slot); d != s.slot_disk.end()) {  // the slot's own reference to its image
      const size_t off = d->second;
      s.slot_disk.erase(d);
      img_drop(off);
    }
    s.slot_written.erase(slot);
  }
  if (freed) {
    if (!refs[freed]) die("state: quarter number %u given back with no owner", freed);
    refs[freed] = 0;
    cut_twin(freed);
    if (g.poison) dev.fill(freed, 0xFD);
    calloc->give(freed);
  }
}

void StoreCore::give_nums(Nums& v) {
  for (const uint32_t c : v) {
    if (c >= refs.size() || !refs[c]) die("state: number %u given back with no list naming it", c);
    if (--refs[c] && !rule(TestRule::kGiveIgnoresRefs)) continue;  // another list or bookmark still names it
    cut_twin(c);  // a plain free number is not a ghost: nothing may revive it from a slot
    if (store_s && c < store_s->ndisk.size() && store_s->ndisk[c] != Pool::kNone)  // its image outlives it, held by entries
      store_s->dnum.erase(store_s->ndisk[c]), store_s->ndisk[c] = Pool::kNone;
    if (g.poison) dev.fill(c, 0xFD);  // a number given back holds 0xFD until taken again: a read through a stale list shows
    calloc->give(c);
  }
  v.clear();
}

// The numbers for flight `key`'s rows: lowest free first, evicting idle conversations while too few are free (the
// command's pinned sessions stay). The slot's reservation for them is spent either way.
bool StoreCore::img_take(int key, size_t rows, int slot) {
  store_trace::Scope sc(store_trace::Kind::img_take, this);
  sc.arg("key", key).arg_u("rows", rows).arg("slot", slot);
  Store& s = store_of();
  const imgrows::Take t = s.img.take(key, rows, [&](size_t n, Nums* out) { return take_nums(0, n, out); });
  if (slot >= 0 && slot < nslots) resv_img[slot] = 0;
  return sc.ret(t == imgrows::Take::kTaken);
}

void StoreCore::share_nums(const Nums& from, size_t n, Nums* out) {
  if (n > from.size()) die("state: %zu numbers shared from a list of %zu", n, from.size());
  for (size_t i = 0; i < n; ++i) {
    const uint32_t c = from[i];
    if (c >= refs.size() || !refs[c]) die("state: number %u shared with no list naming it", c);
    ++refs[c];
    out->push_back(c);
  }
}

void StoreCore::share_nums(const Refs& from, size_t n, Refs* out) {
  if (n > from.size()) die("state: %zu numbers shared from a list of %zu", n, from.size());
  for (size_t i = 0; i < n; ++i) {
    const Ref r = from[i];
    const uint32_t c = r.v;  // an entry that is not a number is not shared: num() stops there below
    if (c >= refs.size() || !refs[c]) die("state: number %u shared with no list naming it", c);
    ++refs[r.num()];
    out->push_back(r);
  }
}

// One step of making room for session h: the session that the current command does not use and no line holds gives up
// its last piece in the pool (evict_piece; every rank does the same): to the disk tier, or dropped without one. The
// command's evict-last sessions (Store::last) go after every other, then the least recently used (rules::VictimPick).
// False when none is left.
bool StoreCore::evict_step(int h) {
  store_trace::Scope sc(store_trace::Kind::evict_step, this);
  sc.arg("h", h);
  Store& s = store_of();
  STORE_CORE_COUNT(steps);
  rules::VictimPick pick;
  const bool im = g.imager && !rule(TestRule::kEvictPlain);
  for (const auto& [k, ss] : s.sess)
    if (k != h && k > 0 && ss.line < 0 && ss.in_pool() && !in(s.pinned, k) && !in(s.live, k) && (!im || has_clean(ss))) pick.offer(k, ss.used, in(s.last, k));
  bool fallback = false;  // only plain pieces are left: the count that reserved clean ones was broken; the piece is imaged and waited for
  if (im && pick.victim < 0) {
    for (const auto& [k, ss] : s.sess)
      if (k != h && k > 0 && ss.line < 0 && ss.in_pool() && !in(s.pinned, k) && !in(s.live, k)) pick.offer(k, ss.used, in(s.last, k));
    fallback = pick.victim >= 0;
  }
  int victim = pick.victim;
#ifdef STORE_CORE_TEST_RULES
  if (rule(TestRule::kVictimMru)) {  // the wrong rule: the most recently used goes first
    uint64_t best = 0;
    victim = -1;
    for (const auto& [k, ss] : s.sess)
      if (k != h && k > 0 && ss.line < 0 && ss.in_pool() && !in(s.pinned, k) && !in(s.live, k) && ss.used >= best) victim = k, best = ss.used;
  }
#endif
  if (victim < 0) return STORE_CORE_COUNT(step_none), sc.ret(false);
  ++evict_steps_total;
  if (!s.has_disk) {  // nowhere to put a piece: the session goes whole
    STORE_CORE_COUNT(step_whole);
    free_unwritten(victim);
    return sc.ret(true);
  }
  STORE_CORE_COUNT(step_piece);
  return sc.ret(evict_piece(victim, h, fallback));
}

// The chunk numbers of sessions no line holds and `keep` does not name: what eviction can give back; the conversations of `lines`
// (sessions) are counted as if no line held them. A whole number goes back when every list naming it is counted; a quarter number
// when every used slot of it is named only by counted lists. The same on every rank (it reads only the store's records).
size_t StoreCore::giveable_count(const std::vector<int>& keep, const std::vector<int>& lines, bool clean_only) const {
  if (!store_s) return 0;
  std::unordered_map<uint32_t, uint32_t> seen;  // a shared number goes back only when every list naming it does
  std::unordered_map<uint32_t, uint32_t> seen_slot;
  const auto add = [&](const Nums& v) {
    for (const uint32_t c : v)
      if (c) ++seen[c];
  };
  const auto add_refs = [&](const Refs& v) {
    for (const Ref c : v) {
      if (c.is_number()) ++seen[c.num()];
      else if (c.is_slot() && !rule(TestRule::kGiveableNoSlots)) ++seen_slot[c.slot_of()];
    }
  };
  for (const auto& [k, ss] : store_s->sess)
    if (k > 0 && (ss.line < 0 || in(lines, k)) && !in(keep, k)) {
      if (g.imager && clean_only) {  // only a piece whose image went out can be given back without a write: a plain one is not counted, so a number
                       // two holders name is counted only when each of them is clean (the count falls short of its holders)
        for (int kk = 0; kk < kKvSlots; ++kk)
          for (size_t i = 0; i < ss.lists[kk].size(); ++i)
            if (ss.lists[kk][i].is_number() && i < ss.dl[kk].size() && ss.dl[kk][i] != Pool::kNone) ++seen[ss.lists[kk][i].num()];
        for (const auto& sn : ss.snaps)
          if (ss.dsnaps.count(sn.first)) add(sn.second);
        if (ss.dend != Pool::kNone) add(ss.end);
        continue;
      }
      for (const Refs& l : ss.lists) add_refs(l);
      for (const auto& sn : ss.snaps) add(sn.second);
      add(ss.end);
      if (!rule(TestRule::kGiveableNoSlots)) {
        for (const auto& q : ss.qsnaps) add_refs(q.second);
        add_refs(ss.qend);
      }
    }
  size_t n = 0;
  for (const auto& [c, m] : seen) n += m == refs[c];
  if (!rule(TestRule::kGiveableNoSlots))
  for (const uint32_t c : store_s->slots.open_from(0)) {  // a quarter number goes when none of its used slots is named elsewhere
    bool all = true;
    for (int q = 0; q < 4; ++q) {
      const uint32_t sl = chunks::SlotMap::slot(c, q), r = store_s->slots.refs(sl);
      if (!r) continue;
      const auto it = seen_slot.find(sl);
      all = all && it != seen_slot.end() && it->second == r;
    }
    n += all;
  }
  return n;
}

int StoreCore::held(int s) const {
  const int h = line_h[unit_of[s]];
  if (h == kNoLine || !store_s) return 0;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return 0;
  int n = 0;
  for (const Refs& l : it->second.lists)
    for (const Ref c : l) n += c.is_number();
  return n;
}

int StoreCore::held_slots(int s) const {
  const int h = line_h[unit_of[s]];
  if (h == kNoLine || !store_s) return 0;
  const auto it = store_s->sess.find(h);
  return it == store_s->sess.end() ? 0 : (int)(it->second.slot_entries() + it->second.bookmark_slots());
}

bool StoreCore::grow(int s, int upto) {
  const int u = unit_of[s];
  upto = std::max(0, std::min(upto, slot_ctx_[s] - 1));
  Store::Sess& x = line_sess(s);
  const int h = line_h[u];
  int want[kKvSlots];
  size_t total = 0;
  for (int k = 0; k < kKvSlots; ++k) {
    want[k] = std::max(0, std::min(list_len, nums_for_pos(k, upto + 1)) - (int)x.lists[k].size());
    total += want[k];
  }
  if (!total) return true;
  Nums got;
  store_of().pinned.push_back(h);
  const bool ok = take_nums(h, total, &got);
  store_of().pinned.pop_back();
  if (!ok) return false;
  size_t gi = 0;
  for (int k = 0; k < kKvSlots; ++k) {
    if (!want[k]) continue;
    const size_t i0 = x.lists[k].size(), g0 = gi;
    for (int i = 0; i < want[k]; ++i, ++gi) x.lists[k].push_back(Ref(got[gi]));
    dev.rows_append(u, k, i0, got.data() + g0, (size_t)want[k]);  // entries no queued copy reads yet (rewrites wait: write_rows)
  }
  return true;
}

void StoreCore::ensure_more(int s, int upto) {
  store_trace::Scope sc(store_trace::Kind::ensure, this);
  sc.arg("slot", s).arg("upto", upto);
  int got = std::min(upto + attn::kMapLookahead, slot_ctx_[s] - 1);
  if (!grow(s, got)) {  // no room for the lookahead: what the step needs (inside its reservation, there with eviction)
    got = upto;
    if (!grow(s, got))
      die("model: slot %d cannot hold positions up to %d: %u of %u chunk numbers free, %d held by its session", s, upto,
          calloc->free(), calloc->total(), held(s));
  }
  mapped_upto[s] = got;
  sc.result(got);
}

void StoreCore::slot_reserve(int s, int numbers, int img) {
  store_trace::Scope sc(store_trace::Kind::slot_reserve, this);
  if (s < 0 || s >= nslots) die("model: slot_reserve in slot %d of %d", s, nslots);
  resv[s] = numbers;                   // the server counted the pool first (serve.cpp mem_ok)
  resv_img[s] = std::max(0, img);      // and the rows' numbers the request takes next
  sc.arg("slot", s).arg("numbers", resv[s]).arg("img", resv_img[s]);
}

// Slot s's reservation to nothing: its request has finished, and a finished request reserves no numbers (the
// slot's session keeps the numbers it holds; the next request on the line reserves again).
void StoreCore::slot_unreserve(int s) {
  store_trace::Scope sc(store_trace::Kind::slot_unreserve, this);
  sc.arg("slot", s);
  if (s < 0 || s >= nslots) die("model: slot_unreserve in slot %d of %d", s, nslots);
  resv[s] = rules::resv_after_finish(resv[s]);
  resv_img[s] = 0;
}

// The slot's unit holds session h from now on (its rows are h's lists): the session it held leaves it (keeping its
// numbers; a unit's own session is freed). h comes back from the disk tier first, and what is split of it below `upto` (what the
// line will hold) comes back whole: the tail above stays split until the restart's drop.
void StoreCore::slot_attach(int s, int h, int upto) {
  store_trace::Scope sc(store_trace::Kind::slot_attach, this);
  sc.arg("slot", s).arg("h", h);
  sc.result_fn([this, s] { return trace_held(*this, unit_of[s]); });
  if (s < 0 || s >= nslots || h <= 0) die("model: session %d attaches to slot %d", h, s);
  const int u = unit_of[s];
  if (line_h[u] == h) return;
  const int r = resv[s], ri = resv_img[s];  // the request's reservation (kStReserve comes first) stays with the slot
  slot_release(s);
  resv[s] = r, resv_img[s] = ri;
  Store::Sess& x = use_blocks(h, upto);
  if (x.line >= 0) die("model: session %d attaches to slot %d while unit %d holds it", h, s, x.line);
  x.line = u;
  line_h[u] = h;
  write_rows(u, &x);
  mapped_upto[s] = -1;  // the next step grows from the lists as they are
}

// Slot s's unit leaves its session (which keeps its numbers: no copy, no drain); a unit's own session is freed.
void StoreCore::slot_release(int s) {
  store_trace::Scope sc(store_trace::Kind::slot_release, this);
  sc.arg("slot", s);
  if (s < 0 || s >= nslots) die("model: slot_release of slot %d of %d", s, nslots);
  const int u = unit_of[s];
  const int h = line_h[u];
  if (h != kNoLine) {
    Store& st_ = store_of();
    write_rows(u, nullptr);
    if (h < 0) {
      Store::Sess& x = st_.sess.at(h);
      for (Refs& l : x.lists) {
        for (const Ref c : l) release(c);
        l.clear();
      }
      st_.sess.erase(h);
    } else if (auto it = st_.sess.find(h); it != st_.sess.end()) {
      Store::Sess& x = it->second;
      x.line = -1;
      // The line mapped numbers ahead of what it wrote (the step's reach); nothing is in them, so they go back now. A line that takes
      // the conversation again grows from the lists as they are.
      size_t back = 0;
      for (int k = 0; k < kKvSlots && !rule(TestRule::kReleaseKeepsUnwritten); ++k) {
        x.dl[k].resize(x.lists[k].size(), Pool::kNone);
        while ((int)x.lists[k].size() > written_nums(k, x.saved)) {
          const Ref c = x.lists[k].back();
          back += c.is_number() && refs[c.num()] == 1;
          release(c);
          if (x.dl[k].back() != Pool::kNone) img_drop(x.dl[k].back());
          x.lists[k].pop_back(), x.dl[k].pop_back();
        }
      }
      if (back && rank == 0)
        std::printf("state: session %d lets go of its line: %zu numbers nothing was written to back in the pool\n", h, back);
      if (g.imager) st_.to_mark.insert(h);  // its clean pieces become ghosts at the next settle
    }
    line_h[u] = kNoLine;
  }
  mapped_upto[s] = -1;
  resv[s] = 0, resv_img[s] = 0;
}

bool StoreCore::own_tail(int h, int pos) {
  Store& s = store_of();
  Store::Sess& x = s.sess.at(h);
  for (int k = 0; k < kKvSlots; ++k) {  // the copies from the cut on go stale: the line writes those entries again
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    const int i0 = (std::max(0, pos) / (k < 3 ? 2 : 1)) >> attn::kChunkShift;
    for (size_t i = (size_t)i0; i < x.lists[k].size(); ++i) {
      entry_dirty(h, x.lists[k][i], &x.dl[k][i]);
    }
  }
#ifdef DSGB10_POOL_NOCOW
  return true;  // the negative control: shared numbers are written in place (fork_test must fail)
#else
  bool rows = false;
  for (int k = 0; k < kKvSlots; ++k) {
    const int e = std::max(0, pos) / (k < 3 ? 2 : 1), i0 = e >> attn::kChunkShift;
    Refs& l = x.lists[k];
    for (size_t i = (size_t)i0; i < l.size(); ++i) {
      if (!l[i].is_number() || refs[l[i].num()] < 2 || rule(TestRule::kNoCow)) continue;
      Nums fresh;
      store_of().pinned.push_back(h);
      const bool ok = take_nums(h, 1, &fresh);
      store_of().pinned.pop_back();
      if (!ok) return false;
      const int below = (int)i == i0 ? (e & (attn::kChunkEntries - 1)) : 0;  // the entries under pos stay valid
      if (below) dev.copy_entries(fresh[0], l[i].num(), below);
      release(l[i]);
      l[i] = Ref(fresh[0]);
      rows = true;
    }
  }
  if (rows && x.line >= 0) write_rows(x.line, &x);
  return true;
#endif
}

// A bookmark is a restart point, not something a step needs: it takes only numbers that leave every line's reservation
// covered (a reservation past what its lists hold may count on what evicting idle sessions gives back, serve.cpp mem_ok).
// With none to spare the bookmark is not taken: a later restart starts at an earlier one.
// `may_copy`: the cache at rest that has no SSD copy yet counts too, and the take copies what it evicts on the spot (evict_step's fallback,
// image_now). Only for a take in a command between runs: the end bookmark's (a conversation put away without it re-reads its last reply on
// its return; on a store full of uncopied cache the take was refused). A window bookmark taken inside a run never waits for a copy.
bool StoreCore::take_extra(int h, size_t n, Nums* out, bool may_copy) {
  Store& s = store_of();
  const int64_t reserved = rules::unheld_sum(nslots, [&](int t) { return resv[t]; }, [&](int t) { return held(t); }, [&](int t) { return resv_img[t]; });
  const auto giveable = [&]() {  // what store_evict_step can still give back counts too
    std::vector<int> keep = s.pinned;
    keep.insert(keep.end(), s.live.begin(), s.live.end());
    keep.push_back(h);
    return this->giveable_count(keep, {}, !(may_copy && !rule(TestRule::kEndNoCopy)));
  };
  bool fits = rule(TestRule::kTakeIgnoresResv) || rules::covers((int64_t)calloc->free(), reserved, (int64_t)n, giveable);
  // nothing else can give (a store of running requests and lines only): the conversation's own window bookmarks leave memory for their
  // images, oldest first, until the end bookmark has its numbers
  if (!fits && may_copy) {  // what must become free: the bookmark's numbers and whatever the reservations already lack
    const int64_t lack = rule(TestRule::kOwnOutCountsFree) ? (int64_t)n : (int64_t)n + reserved - (int64_t)calloc->free() - (int64_t)giveable();
    if (lack > 0 && own_bookmarks_out(h, (size_t)lack) > 0) fits = rules::covers((int64_t)calloc->free(), reserved, (int64_t)n, giveable);
  }
  if (!fits) return false;
  s.pinned.push_back(h);
  const bool ok = take_nums(h, n, out);
  s.pinned.pop_back();
  return ok;
}

// The conversation's own window bookmarks, oldest first, leave memory for their SSD images until `n` more numbers are free (or none is left
// to go): for the end bookmark of a conversation on a store that has nothing else to give. A window bookmark is no part of a line's rows, so
// this is safe while the conversation is on its line; the image stays (made on the spot when the bookmark had none), and a restart at that
// bookmark reads it back. The latest window bookmarks, the ones a restart is most likely to want, go last. Returns the numbers freed.
size_t StoreCore::own_bookmarks_out(int h, size_t n) {
  Store& s = store_of();
  if (!s.has_disk || !g.imager || !g.end_own || rule(TestRule::kEndKeepsOwn)) return 0;
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return 0;
  Store::Sess& x = it->second;
  const size_t free0 = calloc->free();
  for (auto& [pos, b] : x.snaps) {
    if (calloc->free() - free0 >= n) break;
    if (b.empty()) continue;
    if (!x.dsnaps.count(pos) && !image_now(h, Store::kBkWindow, pos, &b)) continue;  // no image yet: made now, or the bookmark stays where it is
    give_nums(b);
  }
  return calloc->free() - free0;
}

// Numbers for a piece session h reads back from the disk tier: taken only beyond what running requests are reserved, so
// a restore cuts at the first piece with no room instead of eating a reservation (the restore's cut_at).
bool StoreCore::join_take_ok(int h, size_t n) {
  Store& s = store_of();
  if (fault_join_take > 0 && ++join_take_n == fault_join_take) return false;  // refused once (a fault build)
  int64_t reserved = rules::unheld_sum(nslots, [&](int t) { return resv[t]; }, [&](int t) { return held(t); }, [&](int t) { return resv_img[t]; });
  if (!rule(TestRule::kJoinTakeUnpaid)) {
    const auto it = s.sess.find(h);
    if (it != s.sess.end() && it->second.line >= 0)
      for (int t = 0; t < nslots; ++t)
        if (unit_of[t] == it->second.line) {  // the line the conversation is on pays first: its reservation falls by what it takes
          reserved -= std::min<int64_t>((int64_t)n, std::max<int64_t>(0, (int64_t)resv[t] - held(t)));
          break;
        }
  }
  const auto giveable = [&]() {
    std::vector<int> keep = s.pinned;
    keep.insert(keep.end(), s.live.begin(), s.live.end());
    keep.push_back(h);
    return this->giveable(keep);
  };
  return rules::restore_may_take((int64_t)calloc->free(), reserved, (int64_t)n, giveable);
}

bool StoreCore::take_join(int h, size_t n, Nums* out) {
  if (!join_take_ok(h, n)) return false;
  Store& s = store_of();
  s.pinned.push_back(h);
  const bool ok = take_nums(h, n, out);
  s.pinned.pop_back();
  return ok;
}

bool StoreCore::take_restore(int h, size_t n, Nums* out) {
  Store& s = store_of();
  const int64_t reserved = rules::unheld_sum(nslots, [&](int t) { return resv[t]; }, [&](int t) { return held(t); }, [&](int t) { return resv_img[t]; });
  const auto giveable = [&]() {
    std::vector<int> keep = s.pinned;
    keep.insert(keep.end(), s.live.begin(), s.live.end());
    keep.push_back(h);
    return this->giveable(keep);
  };
  if (!rules::restore_may_take((int64_t)calloc->free(), reserved, (int64_t)n, giveable)) return false;
  s.pinned.push_back(h);
  const bool ok = take_nums(h, n, out);
  s.pinned.pop_back();
  return ok;
}

bool StoreCore::own_bk(int h, Nums& b) {
  bool shared = false;
  for (const uint32_t c : b) shared |= refs[c] > 1;
  if (!shared) return true;
  Nums fresh;  // the whole bookmark is written again: nothing to copy
  if (!take_extra(h, b.size(), &fresh)) return false;
  give_nums(b);
  b = std::move(fresh);
  return true;
}

// The number of free blocks disk_take keeps in reserve: reserve_pct of the file's blocks, at least reserve_floor, and never more than a quarter of the file
void StoreCore::refresh_reserve() {
  Store& s = store_of();
  const size_t n = s.dpool.image_blocks();
  const size_t pct = (size_t)std::clamp(g.reserve_pct, 0, 25);
  s.reserve = pct == 0 ? 0 : std::min(std::max<size_t>((size_t)std::max(0, g.reserve_floor), n * pct / 100), n / 4);
}

// File space for an image of session h: while there is none (or while taking it would leave fewer free blocks than the reserve), the least recently used session that the current command does
// not use, that no running request uses (a conversation on an idle or paused line is cache like a stored one), and that has an image,
// gives up its images (it is dropped as state_evicted if it needs them, meaning a piece exists only on the disk; otherwise it only loses its copies; a conversation
// on a line is never freed, because its pieces in the pool are the truth). Returns kNone when none is left.
size_t StoreCore::disk_take(int h, size_t bytes, bool victims) {
  Store& s = store_of();
  const auto t0 = std::chrono::steady_clock::now();
  const size_t need = BlockPool::blocks_for(bytes);
  size_t early = 0, early_victims = 0;  // the blocks the victims freed for the reserve beyond what the take needed in this call, and the number of such victims
  const auto done = [&](size_t off) {
    ++reserve_counts.takes;
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    reserve_counts.ns += ns, reserve_counts.ns_max = std::max(reserve_counts.ns_max, ns);
    return off;
  };
  for (;;) {
    const size_t have = s.dpool.free_blocks();
    const bool short_ = have < need, low = !short_ && have < need + s.reserve;  // either no room at all, or room but not enough left for the reserve afterwards
    if (!short_ && !low) return done(take_blocks(bytes));
    if (!victims || (low && (early >= std::max<size_t>(need, kEarlyMin) || early_victims >= kEarlyVictims))) {  // a decoding run frees no one; a take frees only a limited amount for the reserve
      if (!short_) ++reserve_counts.into_reserve;
      return done(take_blocks(bytes));
    }
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (const auto& [k, ss] : s.sess) {
      if (ss.used >= oldest || (!rule(TestRule::kDiskVictimAny) && !rules::disk_victim_ok({k, ss.line, ss.used}, h, s.pinned, s.live))) continue;
      bool gives = false;  // an image exists: dropping the session's images frees space
      const auto g = [&](size_t o) { gives = gives || o != Pool::kNone; };
      g(ss.dend);
      for (const auto& d : ss.dsnaps) g(d.second);
      for (const auto& d : ss.dl)
        for (const size_t o : d) g(o);
      if (gives) victim = k, oldest = ss.used;
    }
    // a stored image result is a victim by its use number, as a conversation is: the older of the two goes first (a held one, which is being loaded, is not offered)
    if (const imgres::Entry* re = s.res.oldest(); re && (victim < 0 || re->used < oldest)) {
      const size_t before = s.dpool.free_blocks();
      const imgres::Key rk = re->key;
      result_free(rk);
      ++res_counts.dropped_for_room;
      if (low) {  // freed to keep the reserve, not to find room
        ++reserve_counts.early_frees, ++early_victims;
        const size_t gained = s.dpool.free_blocks() - before;
        early += gained, reserve_counts.early_blocks += gained;
      }
      continue;
    }
    if (victim < 0) {  // no one can be freed, so the reserve itself is taken from, as the whole file is when there is no reserve
      if (!short_) ++reserve_counts.into_reserve;
      return done(take_blocks(bytes));
    }
    Store::Sess& v = s.sess.at(victim);
    const size_t before = s.dpool.free_blocks();
    if (rules::disk_victim_frees({victim, v.line, v.used}, v.out())) {  // a conversation on a line only loses its images
      if (rank == 0) std::printf("state: session %d dropped from the disk tier to make room\n", victim);
      ++tier_loss.freed_for_room;
      free_session(victim);
      s.evicted.push_back(victim);
    } else {
      ++tier_loss.copies_for_room;
      drop_images(victim);
    }
    if (low) {  // freed to keep the reserve, not to find room
      ++reserve_counts.early_frees, ++early_victims;
      const size_t gained = s.dpool.free_blocks() - before;
      early += gained, reserve_counts.early_blocks += gained;
    }
  }
}

// one reference less on image `off`; at none its file space goes back (and the number holding its content, if any,
// has no copy any more) and the blocks are free at once
void StoreCore::img_drop(size_t off) {
  Store& s = store_of();
  const auto it = s.drefs.find(off);
  if (it == s.drefs.end() || !it->second) die("state: image %zu dropped with no reference", off);
  ++s.ver;
  if (--it->second) return;
  s.drefs.erase(it);
  s.qimg.erase(off);
  if (const auto n = s.dnum.find(off); n != s.dnum.end()) {
    const uint32_t c = n->second;
    s.ndisk[c] = Pool::kNone, s.dnum.erase(n);
    if (g.imager && calloc && calloc->is_ghost(c)) calloc->unghost(c);  // its image is gone: nothing can revive it
  }
  if (g.imager) ghost_group_dissolve(off, UINT32_MAX);
  space_free(off);
}

// ---- stored image results (img_results.h) ----------------------------------------------------------------------------------------------
// An entry's blocks go back to the pool and the entry is removed from the table (this is not a conversation's image; nothing names it)
void StoreCore::result_free(const imgres::Key& key) {
  Store& s = store_of();
  std::vector<uint32_t> blocks;
  const imgres::Entry* e = s.res.find(key);
  const uint64_t save = e ? e->save : 0;
  if (!s.res.drop(key, &blocks)) return;
  if (on_result_free) on_result_free(save);  // before the blocks can be handed on, so a write of the entry that has not started never starts
  for (const uint32_t b : blocks) s.dpool.give((size_t)b * BlockPool::kBlock);
  account(s);
}

// File space for the entry of `key`: one block at a time, as a piece takes one, so the victim rule, the reserve and the order of free blocks are the
// conversations' own; the oldest use number goes first, whatever it belongs to. A take that finds no block gives back what it took.
StoreCore::ResultPlan StoreCore::result_begin(const imgres::Key& key) {
  ResultPlan p;
  Store& s = store_of();
  if (!s.has_disk || key.empty() || s.res.find(key)) return ++res_counts.refused, p;
  const size_t n = imgres::blocks_for(key.rows);
  if (n == 0 || n > imgres::kMaxBlocks) return ++res_counts.refused, p;
  std::vector<uint32_t> blocks;
  for (size_t i = 0; i < n; ++i) {
    const size_t off = disk_take(-1, BlockPool::kBlock, true);
    if (off == Pool::kNone) {
      for (const uint32_t b : blocks) s.dpool.give((size_t)b * BlockPool::kBlock);
      account(s);
      return ++res_counts.refused, p;
    }
    blocks.push_back((uint32_t)(off / BlockPool::kBlock));
  }
  p.save = s.save_next++, p.used = ++s.clock;
  s.res.add(key, blocks, p.save, p.used);
  p.blocks = std::move(blocks), p.ok = true;
  ++res_counts.begun;
  return p;
}

void StoreCore::result_ready(const imgres::Key& key) { store_of().res.set_ready(key); }

const imgres::Entry* StoreCore::result_find(const imgres::Key& key) {
  Store& s = store_of();
  ++res_counts.lookups;
  const imgres::Entry* e = s.res.find(key);
  return e && e->ready ? e : nullptr;
}

void StoreCore::result_use(const imgres::Key& key) {
  Store& s = store_of();
  if (!s.res.find(key)) return;
  s.res.touch(key, ++s.clock);  // in memory only: nothing is rewritten in the file, so after a crash an entry is as old as its write
  s.res.pin(key);
  ++res_counts.hits;
}

void StoreCore::result_release(const imgres::Key& key, bool ok) {
  Store& s = store_of();
  s.res.unpin(key);
  if (ok) return void(++res_counts.loaded);
  if (s.res.find(key)) result_free(key), ++res_counts.dropped_bad;
}

void StoreCore::result_drop(const imgres::Key& key) {
  Store& s = store_of();
  if (s.res.find(key)) result_free(key), ++res_counts.dropped_bad;
}

// At start: recover the entries that this rank's file holds whole (a kImage head, a zone that checks out, every later block from the same save) and that all four files hold:
// the ranks exchange (digest of the key, save), and an entry stays only if every rank has it. A block taken by a conversation (`taken`) does not belong to an entry.
void StoreCore::recover_results(const blockhead::ScanResult& found, const std::set<uint32_t>& taken) {
  Store& s = store_of();
  s.res_found.clear();
  if (s.encoder_stale) return;  // the stored rows come from the old encoder, so the entries are not kept and their blocks are free
  if (!g.results) return;       // stored results are off (identically on every rank), so none is recovered and the blocks are free
  // after the raise the old heads are still in the file and valid: anything written before the number's first save belongs to another encoder, at every later start too
  const uint64_t from_save = s.file_header.image_encoder.from_save;
  struct Cand {
    imgres::Key key;
    uint64_t save = 0, used = 0, dig = 0;
    std::vector<uint32_t> blocks;
  };
  std::map<uint64_t, uint32_t> cont;  // maps (save << 8 | index) to block: the result continuations of this rank
  for (const blockhead::ScanHead& h : found.heads)
    if (h.kind == blockhead::kContinuation && h.list == imgres::kList && h.rank == (uint32_t)rank && h.index > 0) cont[(h.save << 8) | h.index] = h.block;
  std::vector<Cand> cands;
  std::vector<const blockhead::ScanHead*> firsts;
  for (const blockhead::ScanHead& h : found.heads)
    if (h.kind == blockhead::kImage && h.list == imgres::kList && h.rank == (uint32_t)rank && h.index == 0 && h.count >= 1 && h.count <= imgres::kMaxBlocks &&
        h.zone_len == imgres::kZoneLen && !taken.count(h.block) && h.save >= from_save)
      firsts.push_back(&h);
  size_t not_whole = 0;
  for (size_t at = 0; at < firsts.size(); at += 256) {  // the zones are read in batches, since a file of small images has hundreds of thousands
    const size_t m = std::min<size_t>(256, firsts.size() - at);
    std::vector<size_t> blocks;
    for (size_t i = 0; i < m; ++i) blocks.push_back(firsts[at + i]->block);
    std::vector<std::vector<uint8_t>> zones;
    std::vector<uint8_t> ok;
    dev.zone_read(blocks, &zones, &ok);
    for (size_t i = 0; i < m; ++i) {
      const blockhead::ScanHead& sh = *firsts[at + i];
      const BlockHead hd = blockhead::head_of(sh);
      Cand c;
      uint32_t nb = 0;
      bool whole = ok[i] && zones[i].size() >= blockhead::kAfterStampBytes && blockhead::zone_ok(zones[i].data(), hd) &&
                   imgres::zone_unpack(zones[i].data(), hd.zone_len, &c.key, &nb) && nb == hd.count && c.key.rows == hd.written;
      c.blocks.push_back(sh.block);
      for (uint32_t k = 1; whole && k < sh.count; ++k) {
        const auto it = cont.find((sh.save << 8) | k);
        const blockhead::ScanHead* ch = it == cont.end() ? nullptr : found.find(it->second);
        whole = ch && !taken.count(ch->block) && imgres::continues(hd, blockhead::head_of(*ch), k, ch->block);
        if (whole) c.blocks.push_back(ch->block);
      }
      if (!whole) {
        ++not_whole;
        continue;
      }
      c.save = sh.save, c.used = sh.used, c.dig = imgres::digest(c.key);
      cands.push_back(std::move(c));
    }
  }
  // one entry per key: the newest write (if a key is written twice, the older write is a pile of blocks that nobody asks for)
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.dig != b.dig ? a.dig < b.dig : a.save > b.save; });
  std::vector<Cand> uniq;
  for (Cand& c : cands)
    if (uniq.empty() || !(uniq.back().key == c.key)) uniq.push_back(std::move(c));
  cands.clear();
  // the four ranks' lists of (digest, save), in rounds of at most 65,536 bytes per rank
  const int ranks = g.has_ring ? 4 : 1;
  std::vector<std::pair<uint64_t, uint64_t>> theirs[4];
  {
    int counts[4] = {(int)uniq.size(), (int)uniq.size(), (int)uniq.size(), (int)uniq.size()};
    if (ranks > 1) dev.agree_all((int)uniq.size(), kSiteRecoverResults, counts);
    constexpr size_t kPer = 4096;  // 16 bytes each
    int most = 0;
    for (int r = 0; r < ranks; ++r) most = std::max(most, counts[r]);
    for (size_t at = 0; (int)at < most; at += kPer) {
      std::vector<uint8_t> mine(kPer * 16, 0), all;
      for (size_t i = 0; i < kPer && at + i < uniq.size(); ++i) {
        const uint64_t w[2] = {uniq[at + i].dig, uniq[at + i].save};
        std::memcpy(mine.data() + 16 * i, w, 16);
      }
      if (ranks > 1) dev.gather_bytes(mine.data(), mine.size(), kSiteRecoverResults, &all);
      for (int r = 0; r < ranks; ++r)
        for (size_t i = 0; i < kPer && at + i < (size_t)counts[r]; ++i) {
          uint64_t w[2];
          if (ranks > 1 && all.size() >= (size_t)(r + 1) * mine.size()) std::memcpy(w, all.data() + (size_t)r * mine.size() + 16 * i, 16);
          else std::memcpy(w, mine.data() + 16 * i, 16);
          theirs[r].emplace_back(w[0], w[1]);
        }
    }
    for (int r = 0; r < ranks; ++r) std::sort(theirs[r].begin(), theirs[r].end());
  }
  size_t kept = 0;
  for (Cand& c : uniq) {
    bool all_have = true;
    for (int r = 0; r < ranks && all_have; ++r) all_have = std::binary_search(theirs[r].begin(), theirs[r].end(), std::make_pair(c.dig, c.save));
    if (!all_have) {
      ++not_whole;
      continue;
    }
    imgres::Entry e;
    e.key = c.key, e.blocks = std::move(c.blocks), e.save = c.save, e.used = c.used, e.ready = true;
    s.res_found.push_back(std::move(e));
    ++kept;
  }
  res_counts.not_whole += not_whole;
  if (rank == 0)
    std::printf("state: the stored image results the file's blocks give back: %zu entries (%zu candidates here, %zu not whole in all four files)\n", kept, firsts.size(), not_whole);
}

int64_t StoreCore::answered(const char* name, int64_t computed) {
  const int64_t v = dev.trace_answer(name, computed);
  store_trace::answer(name, v);
  if (answer_sink) answer_sink(name, v);
  return v;
}

// the blocks of the image at `off`, in order
void StoreCore::image_blocks(size_t off, std::vector<size_t>* out) const {
  out->assign(1, off);
  if (!store_s) return;
  if (const auto t = store_s->tail.find(off); t != store_s->tail.end()) out->insert(out->end(), t->second.begin(), t->second.end());
}

// The first `n` ids of session h's history, read from its list-3 pieces' zones (rank 0). Each zone is read whole and checked against the sum in its head; the ids of a piece are the first
// 4 x written bytes of it. A piece written while the ids were not at hand has none, so then the conversation's ids are not on the disk tier.
bool StoreCore::read_ids(int h, size_t n, std::vector<int32_t>* out, std::string* why) {
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return *why = "no such session in the store", false;
  const Store::Sess& x = it->second;
  const size_t per = (size_t)sgeom::kChunkEntries, pieces = (n + per - 1) / per;
  std::vector<size_t> blocks, offs;
  for (size_t i = 0; i < pieces; ++i) {
    const size_t off = i < x.dl[3].size() ? x.dl[3][i] : Pool::kNone;
    const auto zi = off == Pool::kNone ? s.ids_zone.end() : s.ids_zone.find(off);
    if (zi == s.ids_zone.end() || zi->second.len < 4 * std::min(per, n - i * per)) return *why = "piece " + std::to_string(i) + " of list 3 has no ids on the disk tier", false;
    blocks.push_back(off / BlockPool::kBlock), offs.push_back(off);
  }
  uint64_t last = 0;  // the pieces' own writes are done (as are those queued before them), so a zone queued a moment ago is read as it was written, and no later write is waited for
  for (const size_t off : offs) last = std::max(last, s.ids_zone.at(off).seq);
  if (last) dev.disk_settle(last);
  std::vector<std::vector<uint8_t>> pages;
  std::vector<uint8_t> ok;
  if (!blocks.empty()) dev.zone_read(blocks, &pages, &ok);
  out->assign(n, 0);
  for (size_t i = 0; i < pieces; ++i) {
    const Store::ZoneInfo& zi = s.ids_zone.at(offs[i]);
    BlockHead hd;
    hd.zone_len = zi.len, hd.zone_sum = zi.sum;
    if (i >= pages.size() || !ok[i] || pages[i].size() != blockhead::kAfterStampBytes || !blockhead::zone_ok(pages[i].data(), hd))
      return *why = "the zone of piece " + std::to_string(i) + " of list 3 is not what was written", false;
    const size_t count = std::min(per, n - i * per);
    std::memcpy(out->data() + i * per, pages[i].data(), 4 * count);
  }
  return true;
}

bool StoreCore::ids_on_disk(int h, size_t n) const {
  if (!store_s) return false;
  const Store& s = *store_s;
  const auto it = s.sess.find(h);
  if (it == s.sess.end() || it->second.line >= 0 || it->second.in_pool() != 0 || (size_t)std::max(0, it->second.saved) < n) return false;  // only a conversation wholly out of memory qualifies, one whose ids are all its history
  const Store::Sess& x = it->second;
  const size_t per = (size_t)sgeom::kChunkEntries, pieces = (n + per - 1) / per;
  for (size_t i = 0; i < pieces; ++i) {
    const size_t off = i < x.dl[3].size() ? x.dl[3][i] : Pool::kNone;
    const auto zi = off == Pool::kNone ? s.ids_zone.end() : s.ids_zone.find(off);
    if (zi == s.ids_zone.end() || zi->second.len < 4 * std::min(per, n - i * per)) return false;
  }
  return true;
}

std::vector<StoreCore::KeptConv> StoreCore::take_kept() {
  Store& s = store_of();
  std::vector<KeptConv> v;
  for (Store::Kept& k : s.kept) {
    KeptConv c;
    c.h = k.h, c.saved = k.saved, c.end_pos = k.end_pos, c.conv = k.conv, c.newest_save = k.newest_save, c.part = std::move(k.server);
    v.push_back(std::move(c));
  }
  s.kept.clear(), s.kept.shrink_to_fit();
  return v;
}

// the head fields of a block written now that the host knows: the next save number, the writer's handle, factor and use number (the
// rank and the sums come from the device)
BlockHead StoreCore::head_info(int h, uint32_t kind, int list, int piece, int pos, int written) {
  Store& s = store_of();
  BlockHead b;
  b.save = s.save_next++;
  b.kind = kind, b.rank = (uint32_t)rank, b.handle = (uint32_t)h, b.list = list, b.piece = piece, b.pos = pos, b.written = (uint32_t)written;
  const auto it = s.sess.find(h);
  if (it != s.sess.end()) b.factor = (uint32_t)it->second.factor, b.used = it->second.used, b.conv = it->second.conv;
  return b;
}

uint64_t StoreCore::save_of(size_t off) const {
  if (!store_s) return 0;
  const auto it = store_s->dsave.find(off);
  return it == store_s->dsave.end() ? 0 : it->second;
}

// Takes the blocks for an image of `bytes` from the queue, the one freed longest ago first; the first is the image's name. Returns kNone, and takes none,
// when fewer than that are free.
size_t StoreCore::take_blocks(size_t bytes) {
  Store& s = store_of();
  const size_t n = BlockPool::blocks_for(bytes);
  if (s.dpool.free_blocks() < n) return Pool::kNone;
  const auto take = [&] { return rule(TestRule::kFreedFirst) ? s.dpool.take_newest() : s.dpool.take(); };
  const size_t off = take();
  if (n > 1) {
    std::vector<size_t>& t = s.tail[off];
    for (size_t i = 1; i < n; ++i) t.push_back(take());
  }
  account(s);
  return off;
}

// gives an image's file space back: it is free now and goes to the end of the queue
void StoreCore::space_free(size_t off) {
  Store& s = store_of();
  std::vector<size_t> blocks;
  image_blocks(off, &blocks);
  s.tail.erase(off);
  s.dsave.erase(off);
  s.recovered.erase(off);
  s.ids_zone.erase(off);
  for (const size_t b : blocks) s.dpool.give(b);
  account(s);
}

// every image of session x dropped (its pieces in the pool stay; one only on the disk is lost: callers free x then)
void StoreCore::drop_images(int h) {
  Store::Sess& x = store_of().sess.at(h);
  for (auto& d : x.dl)
    for (size_t& o : d)
      if (o != Pool::kNone) img_drop(o), o = Pool::kNone;
  for (const auto& sn : x.dsnaps) img_drop(sn.second);
  x.dsnaps.clear();
  if (x.dend != Pool::kNone) img_drop(x.dend), x.dend = Pool::kNone;
}

// session x's cache entries out of the pool and the disk tier (its lists left empty)
void StoreCore::free_lists(int h) {
  Store::Sess& x = store_of().sess.at(h);
  for (int k = 0; k < kKvSlots; ++k) {
    for (const Ref c : x.lists[k]) release(c);
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (const size_t o : x.dl[k])
      if (o != Pool::kNone) img_drop(o);
    x.lists[k].clear(), x.dl[k].clear();
  }
}

size_t StoreCore::entry_image(const Store::Sess& x, int k, size_t i) const {
  if (i < x.dl[k].size() && x.dl[k][i] != Pool::kNone) return x.dl[k][i];
  if (i < x.lists[k].size() && x.lists[k][i].is_slot() && store_s) {
    const auto d = store_s->slot_disk.find(x.lists[k][i].slot_of());
    if (d != store_s->slot_disk.end()) return d->second;
  }
  return Pool::kNone;
}

// A slot's quarter image: the quarter and its head in 12 grains, written now if the slot has none and the file has room (the
// split's write-behind; an eviction or a flush writes it when it is missing). A slot is immutable, so its image is its content for as
// long as the slot lives: the slot holds one reference to it, and the image goes with the slot's last holder (release_slot).
void StoreCore::slot_image(int h, int k, size_t i, uint32_t slot) {
  Store& s = store_of();
  if (!g.split || !s.has_disk || s.slot_disk.count(slot)) return;
  const size_t off = disk_take(h, sgeom::kQuarterDiskBytes);
  if (off == Pool::kNone) return;
  const int written = s.slot_written.count(slot) ? s.slot_written.at(slot) : (int)sgeom::kChunkEntries;
  const BlockHead info = head_info(h, blockhead::kPiece, k, (int)i, ent_pos(k, (int)i), written);
  std::vector<uint8_t> zone;
  piece_zone(h, k, (int)i, written, &zone);
  s.wseq = dev.slot_out(slot, off, info, zone);
  s.dsave[off] = info.save;
  s.slot_disk[slot] = off, s.drefs[off] = 1, s.qimg.insert(off);
  ++s.ver, ++tier.spills, tier.spill_bytes += sgeom::kQuarterDiskBytes;
}

// number c's image (written now unless its content has one already, a shared number's); kNone without room
size_t StoreCore::img_write(int h, uint32_t c) {
  Store& s = store_of();
  if (!s.has_disk) return Pool::kNone;
  ++s.ver;
  if (s.ndisk[c] != Pool::kNone) {
#if !defined(PICO_OLD_RULES) && !defined(PICO_OLD_IMAGE_LINK)
    // A number adopts the image it links to only while the image is still held and names this number: the link of a number whose
    // image was dropped (or went to another holder's number) is cut, and the number gets an image of its own.
    const size_t off = s.ndisk[c];
    const auto n = s.dnum.find(off);
    if (!s.drefs.count(off) || n == s.dnum.end() || n->second != c) {
      if (n != s.dnum.end() && n->second == c) s.dnum.erase(n);
      s.ndisk[c] = Pool::kNone;
      ++stale_cuts;
      if (rank == 0) std::printf("state: session %d: the image link of number %u is not proven: cut\n", h, c);
    } else
#endif
    {
      ++s.drefs[s.ndisk[c]];
      return s.ndisk[c];
    }
  }
  const size_t bytes = chunk_image(), off = disk_take(h, bytes);
  if (off == Pool::kNone) return off;
  s.wseq = dev.image_out(c, off);
  s.ndisk[c] = off, s.dnum[off] = c, s.drefs[off] = 1;
  ++tier.spills, tier.spill_bytes += bytes;
  return off;
}

// a bookmark's image (its bytes through the gather buffer); kNone without room
size_t StoreCore::bk_write(int h, const Nums& b, size_t bytes) {
  Store& s = store_of();
  if (!s.has_disk) return Pool::kNone;
  const size_t off = disk_take(h, bytes);
  if (off == Pool::kNone) return off;
  s.wseq = dev.bk_out(b, bytes, off);
  s.drefs[off] = 1;
  ++s.ver;
  ++tier.spills, tier.spill_bytes += bytes;
  return off;
}

// Session h's full entries (every entry below the saved length) and its window bookmarks below it that have no image
// get one now (a turn's save: write-behind, so that eviction later gives their numbers back without writing).
void StoreCore::write_sealed(int h) {
  Store& s = store_of();
  if (!s.has_disk || g.split || g.imager) return;  // with --kv-split cache a save writes no image: the split's command is the write-behind; the imager's is the writer for every mode
  Store::Sess& x = s.sess.at(h);
  bool any = false;
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    const int full = std::min((int)x.lists[k].size(), (x.saved / (k < 3 ? 2 : 1)) >> attn::kChunkShift);
    for (int i = 0; i < full; ++i)
      if (x.lists[k][i].is_number() && x.dl[k][i] == Pool::kNone) {
        x.dl[k][i] = img_write(h, x.lists[k][i].num());
        any = any || x.dl[k][i] != Pool::kNone;
      }
  }
  for (const auto& [pos, b] : x.snaps)
    if (!b.empty() && snap_usable(pos, x.saved) && !x.dsnaps.count(pos)) {
      const size_t o = bk_write(h, b, snap_bytes());
      if (o != Pool::kNone) x.dsnaps[pos] = o, any = true;
    }
  if (any) dev.disk_flush();
}

// Session x is cut to positions [0, pos): every cache entry that starts at pos or later leaves the pool and the disk
// tier (so no entry a line's row reads is left out of the pool), and so do bookmarks no restart from it can use.
void StoreCore::cut_at(int h, int pos) {
  Store::Sess& x = store_of().sess.at(h);
  x.saved = std::min(x.saved, pos);
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    while (!x.lists[k].empty() && ent_pos(k, (int)x.lists[k].size() - 1) >= pos) {
      release(x.lists[k].back());
      if (x.dl[k].back() != Pool::kNone) img_drop(x.dl[k].back());
      x.lists[k].pop_back(), x.dl[k].pop_back();
    }
  }
  for (auto i = x.snaps.begin(); i != x.snaps.end();) {
    if (snap_usable(i->first, x.saved) || rule(TestRule::kCutKeepsBookmarks)) {
      ++i;
      continue;
    }
    give_nums(i->second);
    qsnap_drop(x, i->first);
    if (const auto d = x.dsnaps.find(i->first); d != x.dsnaps.end()) img_drop(d->second), x.dsnaps.erase(d);
    i = x.snaps.erase(i);
  }
  if (x.end_pos >= 0 && !end_usable(x.end_pos, x.saved)) {
    give_nums(x.end);
    qend_drop(x);
    if (x.dend != Pool::kNone) img_drop(x.dend), x.dend = Pool::kNone;
    x.end_pos = -1;
  }
}

// One piece of session v leaves the pool, its last first: the end bookmark, then window bookmarks from the latest, then cache
// entries from the latest position down. A piece with an image gives its number back at once; one without is written first; with
// no room on the disk the piece is dropped and v shrinks to below it. False when v has nothing in the pool. Under the imager
// eviction takes clean pieces only; `allow_plain` also images a plain piece on the image stream and waits for it.
bool StoreCore::evict_piece(int v, int h, bool allow_plain) {
  store_trace::Scope sc(store_trace::Kind::evict_piece, this);
  sc.arg("victim", v).arg("h", h);
  Store& s = store_of();
  Store::Sess& x = s.sess.at(v);
  const bool im = g.imager && !rule(TestRule::kEvictPlain);
  const auto plain_ok = [&](bool clean) { return !im || clean || allow_plain; };
  if (!x.end.empty() && plain_ok(x.dend != Pool::kNone)) {
    STORE_CORE_COUNT(piece_end);
    if (x.dend == Pool::kNone) {
      if (im) {
        images_for_marker(v, x.saved);  // the marker's record names its pieces, so they get images first, just as they would a moment later
        if (!image_now(v, Store::kBkEnd, x.end_pos, &x.end)) x.end_pos = -1;
      } else {
        x.dend = bk_write(h, x.end, end_bytes());
      }
    }
    if (x.dend == Pool::kNone) x.end_pos = -1, ++tier_loss.cut_bookmarks;  // no image: the bookmark is gone
    give_nums(x.end);
    if (s.has_disk && !im) dev.disk_flush();
    return sc.ret(true);
  }
  if (!x.qend.empty()) {  // its slots go back; the whole image the split wrote stays (none: no room on the disk then, and it is dropped)
    qend_drop(x);
    if (x.dend == Pool::kNone) x.end_pos = -1, ++tier_loss.cut_bookmarks;
    return sc.ret(true);
  }
  for (auto i = x.qsnaps.rbegin(); i != x.qsnaps.rend(); ++i) {
    const int pos = i->first;
    qsnap_drop(x, pos);
    if (!x.dsnaps.count(pos)) x.snaps.erase(pos), ++tier_loss.cut_bookmarks;
    return sc.ret(true);
  }
  for (auto i = x.snaps.rbegin(); i != x.snaps.rend(); ++i) {
    if (i->second.empty()) continue;
    auto d = x.dsnaps.find(i->first);
    if (!plain_ok(d != x.dsnaps.end())) continue;
    if (d == x.dsnaps.end()) {
      if (im) {
        images_for_marker(v, i->first);
        if (image_now(v, Store::kBkWindow, i->first, &i->second)) d = x.dsnaps.find(i->first);
      } else {
        const size_t o = bk_write(h, i->second, snap_bytes());
        if (o != Pool::kNone) d = x.dsnaps.emplace(i->first, o).first;
      }
    }
    if (d == x.dsnaps.end()) {  // no room: the bookmark is gone
      STORE_CORE_COUNT(piece_snap_dropped);
      ++tier_loss.cut_bookmarks;
      const int pos = i->first;
      give_nums(x.snaps.at(pos));
      x.snaps.erase(pos);
    } else {
      STORE_CORE_COUNT(piece_snap_written);
      give_nums(i->second);
    }
    if (s.has_disk && !im) dev.disk_flush();
    return sc.ret(true);
  }
  int bk = -1, bi = -1, bpos = -1;  // the cache entry in the pool that starts latest (under the imager: the latest clean one)
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (int i = (int)x.lists[k].size() - 1; i >= 0; --i)
      if (x.lists[k][i] && plain_ok(x.lists[k][i].is_slot() || x.dl[k][i] != Pool::kNone)) {
        if (ent_pos(k, i) > bpos) bk = k, bi = i, bpos = ent_pos(k, i);
        break;
      }
  }
  if (bk < 0) return STORE_CORE_COUNT(piece_none), sc.ret(false);
  x.dl[bk].resize(x.lists[bk].size(), Pool::kNone);
  if (x.lists[bk][bi].is_slot()) {  // a quarter goes to the disk tier as its own image (written when it has none); the entry then names it
    const uint32_t slot = x.lists[bk][bi].slot_of();
    slot_image(v, bk, (size_t)bi, slot);
    const auto d = s.slot_disk.find(slot);
    if (d == s.slot_disk.end()) {  // no room on the disk (or no tier): the piece is dropped and v shrinks to below it
      STORE_CORE_COUNT(piece_cut);
      ++tier_loss.cut_pieces;
      cut_at(v, bpos);
    } else {
      STORE_CORE_COUNT(piece_entry_written);
      x.dl[bk][bi] = d->second, ++s.drefs[d->second];  // the entry holds the image too (the slot's own reference goes with its last holder)
      release(x.lists[bk][bi]);
      x.lists[bk][bi] = kOnSsd;
    }
    if (s.has_disk) dev.disk_flush();
    return sc.ret(true);
  }
  if (x.dl[bk][bi] == Pool::kNone) {
    if (im) {
      const int w = written_entries(x, bk, (size_t)bi);
      if (w > 0 && image_now(v, bk, bi, nullptr)) {}  // the image is the entry's at the settle inside
    } else {
      x.dl[bk][bi] = img_write(h, x.lists[bk][bi].num());
    }
  }
  if (x.dl[bk][bi] == Pool::kNone) {
    STORE_CORE_COUNT(piece_cut);
    ++tier_loss.cut_pieces;
    cut_at(v, bpos);  // no room on the disk: v keeps what lies below this entry
  } else {
    STORE_CORE_COUNT(piece_entry_written);
    release(x.lists[bk][bi]);
    x.lists[bk][bi] = kOnSsd;
  }
  if (s.has_disk && !im) dev.disk_flush();
  return sc.ret(true);
}

// Session h's pieces in the pool that have no image get one: its cache entries holding saved positions (the tail one too),
// its bookmarks (an idle conversation, rank 0's server after --ssd-flush-s: an eviction or a planned stop later writes
// nothing). A copy of the tail goes stale where the conversation goes on (own_tail clears it).
void StoreCore::flush(int h) {
  store_trace::Scope sc(store_trace::Kind::flush, this);
  sc.arg("h", h);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (!s.has_disk || it == s.sess.end() || g.imager) return;  // the imager is the write-behind: an idle flush writes nothing
  Store::Sess& x = it->second;
  bool any = false;
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (int i = 0; i < (int)x.lists[k].size() && ent_pos(k, i) < x.saved; ++i) {
      if (x.lists[k][i].is_slot() && !s.slot_disk.count(x.lists[k][i].slot_of())) {
        slot_image(h, k, (size_t)i, x.lists[k][i].slot_of());
        any = any || s.slot_disk.count(x.lists[k][i].slot_of());
      }
      if (x.lists[k][i].is_number() && x.dl[k][i] == Pool::kNone) {
        x.dl[k][i] = img_write(h, x.lists[k][i].num());
        any = any || x.dl[k][i] != Pool::kNone;
      }
    }
  }
  for (const auto& [pos, b] : x.snaps)
    if (!b.empty() && !x.dsnaps.count(pos)) {
      const size_t o = bk_write(h, b, snap_bytes());
      if (o != Pool::kNone) x.dsnaps[pos] = o, any = true;
    }
  if (!x.end.empty() && x.dend == Pool::kNone) {
    x.dend = bk_write(h, x.end, end_bytes());
    any = any || x.dend != Pool::kNone;
  }
  if (any) dev.disk_flush();
}

// The disk tier's size while serving (every rank alike). Smaller: images at or past the new end are given up first (a session that
// needs one, a piece only on the disk, is dropped; otherwise only the copy), then the file is cut. Larger: the file is made that
// long first, as far as every rank's free space (less the start's margin) allows, the smallest offer taken. False if unchanged.
bool StoreCore::disk_resize(size_t bytes) {
  store_trace::Scope sc(store_trace::Kind::disk_resize, this);
  sc.arg_u("bytes", bytes);
  Store& s = store_of();
  if (!s.has_disk) return false;
  bytes = bytes / kPoolGrain * kPoolGrain;
  if (const size_t have = dev.disk_size(); bytes > have) {
    size_t room = dev.disk_room() / kPoolGrain;
    if (g.has_ring) {  // every rank reaches this in the same command: all grow by the same amount
      room = (size_t)dev.agree_min((int)std::min<size_t>(room, 0x7fffffff), kSiteDiskRoom);
      store_trace::answer("agree_min", (int64_t)room);
    }
    const size_t target = have + std::min(bytes - have, room * kPoolGrain);
    if (target > have && dev.disk_grow(target) && rank == 0)
      std::printf("serve: the disk tier grew from %.1f to %.1f GiB\n", have / 1073741824.0, dev.disk_size() / 1073741824.0);
    if (target < bytes && rank == 0)
      std::printf("serve: the disk tier could grow only to %.1f GiB: free space less 32 GiB\n", dev.disk_size() / 1073741824.0);
  }
  bytes = std::min(bytes, dev.disk_size());
  const size_t cur = s.dpool.size(), nb = bytes / BlockPool::kBlock * BlockPool::kBlock;  // the tier consists of whole blocks
  if (nb == cur || !nb) return false;
  if (nb < cur) {
    const auto past = [&](size_t o) {  // whether an image has a block at or past the new end
      if (o == Pool::kNone) return false;
      std::vector<size_t> blocks;
      image_blocks(o, &blocks);
      for (const size_t b : blocks)
        if (b >= nb) return true;
      return false;
    };
    for (auto d = s.slot_disk.begin(); d != s.slot_disk.end();) {  // a slot's image the smaller file does not hold: the slot has none (it is written again)
      if (!past(d->second)) {
        ++d;
        continue;
      }
      const size_t off = d->second;
      d = s.slot_disk.erase(d);
      img_drop(off);
    }
    for (Store::ImgJob& j : s.jobs)  // an image queued for a place that the smaller file does not hold is void (its blocks go back, then leave with the file)
      if (!j.dead && past(j.off)) {
        j.dead = true;
        space_free(j.off);
        for (const uint32_t b : j.blocks)
          if (const auto f = s.job_of.find(b); f != s.job_of.end() && f->second == j.id) s.job_of.erase(f);
      }
    std::vector<int> drop;
    for (auto& [h, x] : s.sess) {
      bool needs = false;
      for (int k = 0; k < kKvSlots; ++k) {
        x.dl[k].resize(x.lists[k].size(), Pool::kNone);
        for (size_t i = 0; i < x.dl[k].size(); ++i)
          if (past(x.dl[k][i])) {
            if (!x.lists[k][i]) needs = true;
            else img_drop(x.dl[k][i]), x.dl[k][i] = Pool::kNone;
          }
      }
      for (auto d = x.dsnaps.begin(); d != x.dsnaps.end();) {
        if (!past(d->second)) {
          ++d;
          continue;
        }
        if (x.snaps.count(d->first) && x.snaps.at(d->first).empty() && !x.qsnaps.count(d->first)) needs = true, ++d;
        else img_drop(d->second), d = x.dsnaps.erase(d);
      }
      if (past(x.dend)) {
        if (x.end.empty() && x.qend.empty()) needs = true;
        else img_drop(x.dend), x.dend = Pool::kNone;
      }
      if (needs) drop.push_back(h);
    }
    for (const int h : drop) {
      if (rank == 0) std::printf("state: session %d dropped: the disk tier shrinks past its pieces\n", h);
      ++tier_loss.freed_for_room;
      free_session(h);
      s.evicted.push_back(h);
    }
    for (const imgres::Key& k : s.res.beyond((uint32_t)(nb / BlockPool::kBlock))) {  // a stored image result with a block that the smaller file does not hold
      result_free(k);
      ++res_counts.dropped_cut;
    }
    // nothing is in use at or past the new end now, so its blocks leave the queue and the retire list
    if (!s.dpool.shrink(nb)) die("state: a block at or past the new end of the disk tier is in use");
  } else {
    s.dpool.grow(nb);
  }
  refresh_reserve();
  account(s);
  if (rank == 0)
    std::printf("state: the disk tier is now %.1f GiB (was %.1f; %.2f GiB in images)\n", bytes / 1073741824.0, cur / 1073741824.0,
                s.dbytes / 1073741824.0);
  if (bytes < cur) {  // the smaller tier's file is cut too: the disk's space is given back, not held until the next start
    const size_t was = dev.disk_size();
    if (was > bytes && dev.disk_shrink(bytes) && rank == 0)
      std::printf("state: the disk tier's file is now %.1f GiB (was %.1f)\n", dev.disk_size() / 1073741824.0, was / 1073741824.0);
  }
  return true;
}

// Session h out of the pool: every piece to the disk tier (a planned stop, the server's spill), or freed without one.
void StoreCore::spill(int h) {
  store_trace::Scope sc(store_trace::Kind::spill, this);
  sc.arg("h", h);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return;
  if (it->second.line >= 0) die("state: session %d spilled while unit %d holds it", h, it->second.line);
  // a split conversation's slots go to the disk tier as their quarter images (evict_piece); nothing is joined for it
  if (!s.has_disk) {
    free_unwritten(h);
    return;
  }
  const size_t n0 = it->second.in_pool();
  if (g.imager) image_all(h);  // a planned stop's or the server's spill: what has no image goes out first, and the wait is this command's own
  while (evict_piece(h, h, g.imager)) {
  }
  if (rank == 0)
    std::printf("state: session %d spilled to disk (%zu chunk numbers given back, restart point %d; %.2f of %.2f GiB of the "
                "file in use)\n", h, n0, restart_of(it->second.saved, it->second.end_pos, it->second.snaps),
                s.dbytes / 1073741824.0, s.dpool.size() / 1073741824.0);
}

// A request's conversation parked on the SSD (store_core.h park): the order is the one every rank runs alike, on replicated state only.
bool StoreCore::park(int h, int slot, int E, const std::function<void(const Nums&)>& fill, bool* at_end) {
  store_trace::Scope sc(store_trace::Kind::park, this);
  sc.arg("h", h).arg("slot", slot).arg("E", E);
  *at_end = false;
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end() || !s.has_disk || slot < 0 || slot >= nslots || line_h[unit_of[slot]] != h || it->second.line != unit_of[slot]) return false;
  if (g.imager) image_all(h);  // what has no image is written on the imager's path; the wait is this command's own, as a spill's is
  // the line's own reservation is a promise to its request, which is parked: counted, it would stand against every number its pieces give up
  const int resv0 = resv[slot], resv_img0 = resv_img[slot];
  slot_reserve(slot, 0, 0);
  int given = 0;
  const Nums* e = nullptr;
  for (;;) {
    e = end_take_in(s.use(h), h, E);  // the pieces it gave up stay on the disk: the read-back of end_take would bring them in again
    if (e || rule(TestRule::kParkNoRoom) || !evict_piece(h, h, true)) break;  // no number for it: one of its own latest pieces goes first
    ++given;
  }
  if (e) {
    fill(*e);
    *at_end = it->second.end_pos == E;
  } else if (given == 0) {
    slot_reserve(slot, resv0, resv_img0);
    return false;
  }
  slot_release(slot);
  spill(h);
  return true;
}

// Session h's pieces on the disk tier back into the pool (after the writes queued so far), each checked against its
// checksum: cache entries from the first position, then the end bookmark, then window bookmarks from the latest; the
// images stay. When the pool has no room for a piece, h shrinks to below it; so it does for a piece that comes back different (a
// session an earlier run kept makes the engine stop instead). A command with `upto` or `J` is one unit of a return: it brings the
// pieces below `upto`, at most J and at most its count, and leaves the rest on the disk (a used-up count stops it like J: nothing
// is cut; only a spent count, kSpent, cuts).
void StoreCore::unspill(int h, size_t cap, int upto, int J) {
  store_trace::Scope sc(store_trace::Kind::unspill, this);
  sc.arg("h", h).arg_u("cap", cap);
  if (upto != INT32_MAX) sc.arg("upto", upto);  // the record names upto only when it is given
  if (J > 0) sc.arg("J", J);
  if (rule(TestRule::kUnspillUnbounded)) upto = INT32_MAX, J = 0;
  sc.result_fn([this, h]() -> int64_t {  // the restart point the session has when it ends (-1: no such session)
    if (!store_s) return -1;
    const auto i = store_s->sess.find(h);
    return i == store_s->sess.end() ? -1 : restart_of(i->second.saved, i->second.end_pos, i->second.snaps);
  });
  Store& s = store_of();
  // a request's read-back never joins: the quarters on the disk tier come back through the exchange, the slots in the pool are the
  // server's kStJoin units (the guard in use_blocks is for an operation that reaches them anyway)
  const auto it = s.sess.find(h);
  // under a host ring no rank leaves a read-back before the collective its partners meet. A rank whose session is absent or not out sends kNotOut in the
  // same all-gather the others send their first bad position in; all four kNotOut: return early; mixed: every rank stops naming who is out.
  const bool ring_agree = g.has_ring && g.imager && !rule(TestRule::kUnspillReturnsAlone);
  constexpr int kNotOut = -2;
  const auto mixed = [&](const int all[4]) {
    std::string out, not_out;
    for (int r = 0; r < 4; ++r) {
      std::string& to = all[r] == kNotOut ? not_out : out;
      to += (to.empty() ? "" : ",") + std::to_string(r);
    }
    die("state: session %d: out on ranks %s, not on ranks %s: the ranks are not in the same state", h, out.c_str(), not_out.c_str());
  };
  if (it == s.sess.end() || !it->second.out()) {
    if (ring_agree) {
      int all[4];
      dev.agree_all(kNotOut, kSiteUnspill, all);
      for (int r = 0; r < 4; ++r)
        if (all[r] != kNotOut) mixed(all);
    }
    return;
  }
  // the inputs the loop decides from, read before anything is taken: the lists below `upto` only on the SSD, how many of them are live ghosts, the ghost count, the free numbers
  uint64_t inputs[4] = {};
  if (ring_agree) {
    for (int k = 0; k < kKvSlots; ++k)
      for (size_t i = 0; i < it->second.lists[k].size(); ++i) {
        if (it->second.lists[k][i] || ent_pos(k, (int)i) >= upto) continue;
        ++inputs[0];
        const size_t off = i < it->second.dl[k].size() ? it->second.dl[k][i] : Pool::kNone;
        const auto d = off == Pool::kNone ? s.dnum.end() : s.dnum.find(off);
        if (d != s.dnum.end() && link_proven(d->second, off) && calloc->is_ghost(d->second)) ++inputs[1];
      }
    inputs[2] = calloc->ghosts(), inputs[3] = calloc->free();
  }
  bool inputs_agreed = false;
  const auto agree_inputs = [&]() {  // before the first piece is read: no rank waits in a device exchange for partners that are not coming
    if (!ring_agree || inputs_agreed) return;
    inputs_agreed = true;
    uint64_t all[16];
    dev.agree_words(inputs, kSiteUnspill, all);
    for (int r = 1; r < 4; ++r)
      if (std::memcmp(all + 4 * r, all, 4 * sizeof(uint64_t)) != 0) {
        std::string v;
        for (int q = 0; q < 4; ++q)
          v += " rank " + std::to_string(q) + " [only on the SSD " + std::to_string(all[4 * q]) + ", live ghosts " + std::to_string(all[4 * q + 1]) + ", ghosts " +
               std::to_string(all[4 * q + 2]) + ", free " + std::to_string(all[4 * q + 3]) + "]";
        die("state: session %d: the ranks' read-back inputs differ:%s", h, v.c_str());
      }
  };
  if (rule(TestRule::kUnspillJoins) && it->second.split()) join_whole(h, INT32_MAX);  // the wrong rule: the guard joins first
  Store::Sess& x = it->second;
  x.used = ++s.clock;
  const double t0 = wall_s();
  ++split_counts.unspill_cmds;  // a read-back command that got past the early returns (the four-rank rows count these)
  bool writes_in = false;  // the imager: the writes are waited for before the first piece that is really read, not before a command that only revives
  const auto wait_writes = [&]() {
    agree_inputs();
    if (!writes_in && s.has_disk) dev.disk_settle(s.wseq);
    writes_in = true;
  };
  if (!g.imager) wait_writes();
  const double t1 = wall_s();
  struct Back {
    int k, i, snap;  // a cache entry (k, i), or a bookmark (k -1: snap = its position, -1 the end)
    size_t off;
  };
  std::vector<Back> back;
  size_t got = 0, taken = 0;
  const auto over_cap = [&](size_t n) { return cap && !rule(TestRule::kUnspillIgnoresCap) && (cap == kSpent || taken + n > cap); };
  size_t pieces = 0;      // the pieces this command handled (lists, then bookmarks): at most J
  bool j_full = false;    // it stopped at J or at its count: nothing is cut or dropped, the next command goes on
  // a command of a return (J > 0) ends at J pieces or when its count is used up (a spent count, kSpent, is the cut's own: it goes on to cut)
  const auto at_j = [&]() {
    return J > 0 && (pieces >= (size_t)J || (!rule(TestRule::kUnspillCountDrops) && cap && cap != kSpent && taken >= cap));
  };
  s.pinned.push_back(h);
  const int restart0 = restart_of(x.saved, x.end_pos, x.snaps);
  // cache entries in position order: the beginning is what every restart needs
  std::vector<std::pair<int, std::pair<int, int>>> ents;
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (int i = 0; i < (int)x.lists[k].size(); ++i)
      if (!x.lists[k][i] && ent_pos(k, i) < upto) ents.push_back({ent_pos(k, i), {k, i}});  // a fork's tail above its point stays where it is
  }
  std::sort(ents.begin(), ents.end());
  int cut = INT32_MAX;
  // A quarter image is read into the batch to exchange, eight pieces at a time: the other three ranks' quarters come over the
  // ring, the piece is put together in its number and checked against the sums its head holds. A whole image is read into its number directly.
  struct QPiece {
    int k, i, pos;
    uint32_t num;
    BlockHead t;
    bool ok;  // the head is one, and is this rank's, this list's, this piece's and the save's the store wrote it under
    size_t off;                // its image, read when the batch is flushed
    blockhead::Expect want;    // what its head must say
  };
  std::vector<QPiece> qb;
  int qbad_pos = INT32_MAX;
  size_t qbad = 0, qread = 0, qbad_head = 0, qbad_sums = 0;  // the quarter images read, bad by their head, bad by their sums after the exchange
  const auto flush_q = [&]() {
    if (qb.empty()) return;
    {  // the batch's images read together (a few reads in flight), then each head checked against what the store wrote
      std::vector<size_t> offs;
      for (const QPiece& p : qb) offs.push_back(p.off);
      std::vector<BlockHead> heads;
      std::vector<uint8_t> read_ok;
      dev.quarter_read_batch(offs, &heads, &read_ok);
      for (size_t j = 0; j < qb.size(); ++j) {
        qb[j].t = heads[j];
        qb[j].ok = read_ok[j] && (blockhead::refusal(heads[j], qb[j].want) == blockhead::Refusal::kNone || rule(TestRule::kQuarterHeadUnchecked));
      }
    }
    std::vector<uint32_t> nums;
    std::vector<BlockHead> ts;
    for (const QPiece& p : qb) nums.push_back(p.num), ts.push_back(p.t);
    dev.exchange_staged((int)qb.size());
    dev.unquarter(nums);
    std::vector<uint8_t> flags;
    dev.compare_sums(nums, ts, &flags);
    qread += qb.size();
    for (size_t j = 0; j < qb.size(); ++j) {
      qbad_head += !qb[j].ok, qbad_sums += flags[j] != 0;
      if (flags[j] || !qb[j].ok) ++qbad, qbad_pos = std::min(qbad_pos, qb[j].pos);
    }
    split_counts.exchanged += qb.size();
    split_counts.join_bytes += qb.size() * 3 * sgeom::kQuarterBytes;  // the other three ranks' quarters
    qb.clear();
  };
  for (const auto& [pos, ki] : ents) {
    const auto [k, i] = ki;
    if (at_j()) {
      j_full = true;
      break;
    }
    if (g.imager && x.dl[k][i] != Pool::kNone && !over_cap(1) && revive_piece(h, k, i, x.dl[k][i])) {
      taken += 1;  // a ghost taken back: no read, no exchange, no device call, and it costs no J (it costs nothing)
      continue;
    }
    Nums one;
    if (x.dl[k][i] == Pool::kNone || over_cap(1) || !take_restore(h, 1, &one)) {
      cut = pos;
      break;
    }
    taken += 1, ++pieces;
    const size_t off = x.dl[k][i];
    if (s.qimg.count(off)) {
      if (g.imager) wait_writes();
      ++split_counts.returns_read;
      blockhead::Expect want;
      want.kind = blockhead::kPiece, want.rank = (uint32_t)rank, want.list = k, want.piece = i, want.save = save_of(off);
      want.written = (uint32_t)written_entries(x, k, (size_t)i), want.count = 1, want.block = (uint32_t)(off / BlockPool::kBlock);
      want.written_max = (uint32_t)sgeom::kChunkEntries;  // a piece rewound inside holds more than the conversation needs now
      x.lists[k][i] = Ref(one[0]);
#ifdef PICO_OLD_IMAGE_LINK
      s.ndisk[one[0]] = off, s.dnum[off] = one[0];  // without the proven-link check: any image a number was read from is that number's whole image
#else
      if (g.imager && !s.dnum.count(off) && one[0] < s.ndisk.size() && s.ndisk[one[0]] == Pool::kNone)
        s.ndisk[one[0]] = off, s.dnum[off] = one[0];  // the block holds exactly the image's bytes (the sums below check it): marking it again is bookkeeping
#endif
      qb.push_back({k, i, pos, one[0], BlockHead(), false, off, want});
      back.push_back({k, i, 0, off});
      got += sgeom::kQuarterDiskBytes;
      if (qb.size() == (size_t)model::rules::kJoinBatch) flush_q();
      continue;
    }
    flush_q();
    dev.image_in(off, one[0]);
    x.lists[k][i] = Ref(one[0]);
    s.ndisk[one[0]] = off, s.dnum[off] = one[0];
    back.push_back({k, i, 0, off});
    got += chunk_image();
  }
  flush_q();
  if (cut != INT32_MAX && !rule(TestRule::kUnspillNoCut)) cut_at(h, cut);
  const auto read_bk = [&](Nums& b, size_t off, size_t bytes, int snap) {
    if (g.imager) {  // a bookmark's image is this rank's slice: its ghost group taken back whole, else the four slices read and exchanged
      const size_t n = bk_nums(bytes);
      if (const auto gi = s.bk_ghost.find(off); gi != s.bk_ghost.end() && !over_cap(n)) {
        bool all = true;
        for (const uint32_t c : gi->second) all = all && calloc->is_ghost(c);
        if (all && (rule(TestRule::kJoinTakeUnpaid) || join_take_ok(h, n))) {
          const Nums group = gi->second;
          for (const uint32_t c : group) calloc->revive(c), refs[c] = 1, s.ghost_bk.erase(c);
          s.bk_ghost.erase(off);
          b = group;
          taken += n, ++split_counts.revives;
          held_peak = std::max(held_peak, (size_t)calloc->held());
          return true;
        }
      }
      if (over_cap(n) || !take_restore(h, n, &b)) return false;
      taken += n, ++pieces;
      wait_writes();
      ++split_counts.returns_read;
      const int kind = snap < 0 ? Store::kBkEnd : Store::kBkWindow, units = (int)quarter::bk_blocks(bytes), at = snap < 0 ? x.end_pos : snap;
      BlockHead t;
      std::vector<size_t> offs;
      image_blocks(off, &offs);
      blockhead::Expect want;
      want.kind = snap < 0 ? blockhead::kEnd : blockhead::kWindow, want.rank = (uint32_t)rank, want.list = kind, want.piece = at, want.save = save_of(off);
      want.written = (uint32_t)bytes, want.count = (uint32_t)offs.size(), want.block = (uint32_t)(off / BlockPool::kBlock);
      bool ok = dev.bookmark_read(offs, bytes, 0, &t) && blockhead::refusal(t, want) == blockhead::Refusal::kNone;
      if (rule(TestRule::kBookmarkHeadUnchecked)) ok = true;
      dev.exchange_staged(units);
      const bool put = dev.bookmark_put(b, bytes, 0, t);
      split_counts.exchanged += 1, split_counts.join_bytes += 3 * ((bytes / 4 + 15) / 16 * 16);
      ok = ok && put;
      if (!ok) {
        ++qbad, qbad_head += 0, qbad_sums += 1;
        qbad_pos = std::min(qbad_pos, snap >= 0 ? snap - sgeom::kSnapRows : x.end_pos - 1);
      }
      ++qread;
      back.push_back({-1, 0, snap, off});
      got += bytes;
      return true;
    }
    if (over_cap(bk_nums(bytes)) || !take_restore(h, bk_nums(bytes), &b)) return false;
    taken += bk_nums(bytes), ++pieces;
    dev.bk_in(off, b, bytes);
    back.push_back({-1, 0, snap, off});
    got += bytes;
    return true;
  };
  // the bookmarks come after the lists: a command that stopped at J has nothing to say about them yet (what a cut leaves stays as it is)
  const bool bk_turn = !j_full;
  // a bookmark that is slots is in the pool, not on the disk, whatever images it has: the join brings it
  const bool rb_split = rule(TestRule::kUnspillReadsSplitBookmarks);
  if (bk_turn && x.end.empty() && (x.qend.empty() || rb_split) && x.dend != Pool::kNone && x.end_pos >= 0 && x.end_pos <= upto) {
    if (at_j()) j_full = true;
    else if (!read_bk(x.end, x.dend, end_bytes(), -1)) img_drop(x.dend), x.dend = Pool::kNone, x.end_pos = -1;
  }
  std::vector<int> outs;  // window bookmarks only on the disk, the latest first
  for (auto i = x.snaps.rbegin(); i != x.snaps.rend(); ++i)
    if (i->second.empty() && (!x.qsnaps.count(i->first) || rb_split) && i->first <= upto && bk_turn) outs.push_back(i->first);
  for (const int pos : outs) {
    if (at_j()) {
      j_full = true;
      break;
    }
    const auto d = x.dsnaps.find(pos);
    if (d != x.dsnaps.end() && read_bk(x.snaps.at(pos), d->second, snap_bytes(), pos)) continue;
    if (d != x.dsnaps.end()) img_drop(d->second), x.dsnaps.erase(d);
    x.snaps.erase(pos);  // no room for it: the bookmark is gone
  }
  s.pinned.pop_back();
  if (!g.imager || !back.empty()) dev.sync();  // a return that only revived ghosts made no device call: nothing to wait for
  const double t2 = wall_s();
  {
    const uint64_t w = (uint64_t)((t2 - t0) * 1e9);
    // the counters count what was read. Tokens = the positions the session holds x (list pieces this command read) / (the session's list pieces below
    // its saved length): over a return's commands they add to its positions when every piece was read and to 0 when none was (a revived ghost reads nothing). A return counts once,
    // at its first command that read a piece, not once a command.
    size_t lists_read = 0, lists_total = 0;
    for (const Back& b : back) lists_read += b.k >= 0;
    for (int k = 0; k < kKvSlots; ++k)
      for (int i = 0; i < (int)x.lists[k].size(); ++i) lists_total += ent_pos(k, i) < x.saved;
    if (lists_read && !s.restoring.count(h)) ++tier.restores;
    auto& rs = s.restoring[h];  // {pieces read so far in this return, tokens counted so far}: the sum over the commands is exact, not a sum of roundings
    rs.first += lists_read;
    if (lists_total) {
      const uint64_t cum = (uint64_t)std::max(x.saved, 0) * std::min(rs.first, lists_total) / lists_total;
      tier.restored_pos += cum - rs.second, rs.second = cum;
    }
    if (rs.first == 0) s.restoring.erase(h);
    tier.restore_bytes += got;
    if (unspill_left(h, upto) == 0) s.restoring.erase(h);
    tier.wait_ns += w, tier.wait_max_ns = std::max(tier.wait_max_ns, w);
  }
  int bad_pos = INT32_MAX;
  size_t bad = 0;
  uint64_t fp = 0;  // the checksums' xor, logged: a check that compared nothing would show as 0
  for (const Back& b : back) {
    fp ^= dev.sum(b.off, true);
    if (s.recovered.count(b.off) || dev.sum(b.off, false) == dev.sum(b.off, true) || rule(TestRule::kUnspillIgnoresSum)) continue;  // an image of an earlier run: its head's sums decide
    ++bad;
    bad_pos = std::min(bad_pos, b.k >= 0 ? ent_pos(b.k, b.i) : b.snap >= 0 ? b.snap - attn::kSnapRows : x.end_pos - 1);
  }
  bad += qbad, bad_pos = std::min(bad_pos, qbad_pos);
  if (bad)
    std::printf("state: session %d: ERROR: %zu of %zu pieces read back from the disk differ from what was written (rank %d)\n",
                h, bad, back.size(), rank);
  if (bad && qread)
    std::printf("state: session %d: quarter images: %zu read, %zu bad by their head, %zu bad by their sums after the exchange (rank %d)\n", h,
                qread, qbad_head, qbad_sums, rank);
  if (g.has_ring) {  // every rank cuts at the smallest first bad position (each reaches this in the same command): the
                    // session stays the same on every rank, and rank 0's server restarts below the cut
    if (ring_agree) {
      int all[4];
      dev.agree_all(bad_pos, kSiteUnspill, all);
      bad_pos = INT32_MAX;
      for (int r = 0; r < 4; ++r) {
        if (all[r] == kNotOut) mixed(all);
        bad_pos = std::min(bad_pos, all[r]);
      }
    } else {
      bad_pos = dev.agree_min(bad_pos, kSiteUnspill);
    }
    store_trace::answer("agree_min", bad_pos);
  }
#ifndef PICO_OLD_RULES
  if (bad_pos != INT32_MAX) ++sum_cuts;
#endif
  if (bad_pos != INT32_MAX) cut_at(h, std::max(0, bad_pos));
  split_counts.unspill_taken += taken;
  if (g.imager && has_clean(x)) s.to_mark.insert(h);  // pieces read back or revived keep their images: marked again when the conversation is idle off its line
  if (unspill_left(h, INT32_MAX) == 0) x.kept = false;  // a piece of a kept session still unread is checked as an earlier run's: fatal if it differs
  if (rank == 0)
    std::printf("state: session %d back from disk: %.1f MiB in %.1f ms (%.2f GB/s; %.1f ms waiting for writes; %zu pieces "
                "checked, %016llx); restart point %d of the %d it had\n", h, got / 1048576.0, 1e3 * (t2 - t0),
                got / std::max(1e-9, t2 - t1) / 1e9, 1e3 * (t1 - t0), back.size(), (unsigned long long)fp,
                restart_of(x.saved, x.end_pos, x.snaps), restart0);
}

int StoreCore::unspill_left(int h, int upto) const {
  if (!store_s) return 0;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return 0;
  const Store::Sess& x = it->second;
  int n = 0;
  for (int k = 0; k < kKvSlots; ++k)
    for (int i = 0; i < (int)x.lists[k].size(); ++i) n += !x.lists[k][i] && ent_pos(k, i) < upto;
  const bool rb_split = rule(TestRule::kUnspillReadsSplitBookmarks);
  n += x.end.empty() && (x.qend.empty() || rb_split) && x.dend != Pool::kNone && x.end_pos >= 0 && x.end_pos <= upto;
  for (const auto& sn : x.snaps) n += sn.second.empty() && (!x.qsnaps.count(sn.first) || rb_split) && sn.first <= upto;
  return n;
}

// ---- the imager -------------------------------------------------------------------------------------------
//
// A piece is plain (no image), clean (its entry names an image that went out and its block still holds those bytes) or a ghost (the entry
// says "on the SSD", its block is free in the allocator and linked to the image). image() only queues quarter images on the image
// stream; settle() makes the entries clean once the command's work has ended on every rank, then marks the conversations that are on no
// line and run no request (bookkeeping, no device call). A cut of a block voids its queued job and cuts a ghost's link.

bool StoreCore::has_clean(const Store::Sess& x) const {
  for (int k = 0; k < kKvSlots; ++k)
    for (size_t i = 0; i < x.lists[k].size(); ++i)
      if (x.lists[k][i].is_number() && i < x.dl[k].size() && x.dl[k][i] != Pool::kNone) return true;
  for (const auto& sn : x.snaps)
    if (!sn.second.empty() && x.dsnaps.count(sn.first)) return true;
  return !x.end.empty() && x.dend != Pool::kNone;
}

bool StoreCore::queue_piece(int h, int k, int i, int written, int mode) {
  Store& s = store_of();
  Store::Sess& x = s.sess.at(h);
  const uint32_t c = x.lists[k][i].num();
  const size_t bytes = sgeom::kQuarterDiskBytes;
  // The ride or idle command agreed its budget (in units) with the smallest staging room of the four ranks: no rank asks its own staging again, which would
  // make one rank refuse what three queue. A rank that finds none says so and lets the write wait: the same decision everywhere.
  if (mode != kQNow && !dev.image_room(bytes)) {
    std::printf("state: BUG: staging had no room for an agreed image (rank %d)\n", rank);
    if (rule(TestRule::kRoomAskedAgain)) return false;
  }
  const size_t off = disk_take(h, bytes, mode != kQRide);
  if (off == Pool::kNone) {
    ++split_counts.split_deferred;
    return false;
  }
  const BlockHead info = head_info(h, blockhead::kPiece, k, i, ent_pos(k, i), written);
  std::vector<uint8_t> zone;
  piece_zone(h, k, i, written, &zone);
  if (rank == 0 && k == 3) {  // the ids the zone holds, with the sum its head will carry: what a read-back of them is checked against
    Store::ZoneInfo& zi = s.ids_zone[off];
    zi = {};
    if (!zone.empty()) {
      zone_pad.assign(blockhead::kAfterStampBytes, 0);
      std::memcpy(zone_pad.data(), zone.data(), std::min(zone.size(), zone_pad.size()));
      zi.len = (uint32_t)zone.size(), zi.sum = blockhead::zone_sum_of(zone_pad.data(), zone_pad.size());
    }
  }
  table_cache.h = -1;  // a piece queued after the table was built is in the next table
  s.wseq = dev.image_quarter(c, off, info, zone);
  if (rank == 0 && k == 3) s.ids_zone[off].seq = s.wseq;
  s.dsave[off] = info.save;
  Store::ImgJob j;
  j.id = ++s.job_id, j.seq = s.img_seq + 1, j.h = h, j.k = k, j.piece = i, j.blocks = {c}, j.off = off, j.bytes = bytes, j.written = written;
  j.holders.push_back({h, k, i});
  s.job_of[c] = j.id;
  s.jobs.push_back(std::move(j));
  return true;
}

bool StoreCore::queue_bookmark(int h, int k, int pos, const Nums& b, int mode) {
  Store& s = store_of();
  const bool end = k == Store::kBkEnd;
  const size_t bytes = end ? end_ibytes() : snap_ibytes(), whole = end ? end_bytes() : snap_bytes();
  if (quarter::bk_blocks(whole) > blockhead::kMaxMarkerBlocks) {  // the slice needs more blocks than a marker has room for: no image (a bookmark of a layout this build does not size for)
    ++split_counts.split_deferred;
    return false;
  }
  if (mode != kQNow && !dev.image_room(bytes)) {  // as for a piece: the budget was agreed in blocks, so a rank's own room is not asked again
    std::printf("state: BUG: staging had no room for an agreed image (rank %d)\n", rank);
    if (rule(TestRule::kRoomAskedAgain)) return false;
  }
  const size_t off = disk_take(h, bytes, mode != kQRide);
  if (off == Pool::kNone) {
    ++split_counts.split_deferred;
    return false;
  }
  std::vector<size_t> offs;
  image_blocks(off, &offs);
  BlockHead info = head_info(h, end ? blockhead::kEnd : blockhead::kWindow, k, pos, pos, (int)whole);
  info.count = (uint32_t)offs.size();
  std::vector<uint8_t> zone;
  marker_zone(h, end ? blockhead::kEnd : blockhead::kWindow, pos, offs, &zone);
  s.wseq = dev.image_bookmark(b, whole, offs, info, zone);
  s.dsave[off] = info.save;
  if (table_pass && table_cache.h == h && !end) table_cache.marks.push_back({pos, (uint32_t)(off / BlockPool::kBlock), info.save});  // the next marker of the pass names this one
  Store::ImgJob j;
  j.id = ++s.job_id, j.seq = s.img_seq + 1, j.h = h, j.k = k, j.piece = pos, j.blocks = b, j.off = off, j.bytes = bytes, j.written = (int)whole;
  for (const uint32_t c : b) s.job_of[c] = j.id;
  s.jobs.push_back(std::move(j));
  return true;
}

// A list-3 piece's token ids, one 4-byte id an entry, copied at queue time (the history may change before the block is written); only rank 0's server has them
void StoreCore::piece_zone(int h, int k, int i, int written, std::vector<uint8_t>* zone) {
  zone->clear();
  if (k != 3) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (dev.zone_ids(h, ent_pos(k, i), written, zone)) {
    ++zone_counts.piece_ids, zone_counts.id_bytes += zone->size();
  } else if (rank == 0) {
    ++zone_counts.ids_missing;
  }
  const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  zone_counts.ids_ns += ns, zone_counts.ids_max_ns = std::max(zone_counts.ids_max_ns, ns);
}

// The image of piece (k, i): its own (`dl`), its quarter slot's, or the one queued in this pass and not yet settled (the settle sets `dl`)
size_t StoreCore::piece_image(const Store::Sess& x, int k, size_t i) const {
  const size_t off = entry_image(x, k, i);
  if (off != Pool::kNone || !store_s || i >= x.lists[k].size() || !x.lists[k][i].is_number()) return off;
  const Store& s = *store_s;
  const auto q = s.job_of.find(x.lists[k][i].num());
  if (q == s.job_of.end()) return Pool::kNone;
  const auto j = std::lower_bound(s.jobs.begin(), s.jobs.end(), q->second, [](const Store::ImgJob& a, uint64_t id) { return a.id < id; });  // the jobs are in the order of their ids
  return j != s.jobs.end() && j->id == q->second && !j->dead && j->blocks.size() == 1 ? j->off : Pool::kNone;
}

// The record of a marker queued now, as the pages 3 to 14 of its first block (record.h): the conversation's id, the positions it covers, and the table of pieces, each by list, piece,
// block and save number, as the four ranks hold them alike (their blocks are replicated state); the window markers' images older than this one; the server's part, rank 0's alone.
// A piece with no image at all makes no record: the marker is written without one and the start does not take it (counted by reason).
void StoreCore::marker_zone(int h, uint32_t kind, int pos, const std::vector<size_t>& offs, std::vector<uint8_t>* zone) {
  zone->clear();
  Store& s = store_of();
  const auto t0 = std::chrono::steady_clock::now();
  ++zone_counts.markers;
  const Store::Sess& x = s.sess.at(h);
  const bool end = kind == blockhead::kEnd;
  record::Table t;
  t.conv = x.conv, t.kind = kind, t.pos = pos, t.saved = end ? x.saved : pos, t.end_pos = end ? x.end_pos : -1, t.factor = x.factor;
  for (size_t i = 1; i < offs.size(); ++i) t.tail.push_back((uint32_t)(offs[i] / BlockPool::kBlock));
  TableCache local;
  TableCache& c = table_pass ? table_cache : local;
  if (c.h != h || c.saved != x.saved) {  // the conversation's whole table, once for the markers of a pass
    c.h = h, c.saved = x.saved;
    ++zone_counts.tables;
    for (int k = 0; k < kKvSlots; ++k) {
      c.pieces[k].clear();
      for (int i = 0; i < sgeom::pieces_holding(x.saved, k); ++i) {
        const size_t off = piece_image(x, k, (size_t)i);
        const auto sv = off == Pool::kNone ? s.dsave.end() : s.dsave.find(off);
        if (sv == s.dsave.end()) break;
        c.pieces[k].push_back({(uint32_t)k, (uint32_t)i, (uint32_t)(off / BlockPool::kBlock), sv->second});
      }
    }
    std::map<int, size_t> images = x.dsnaps;  // the window markers' images, by position: those settled, and those queued in this pass
    for (const Store::ImgJob& j : s.jobs)
      if (!j.dead && j.h == h && j.k == Store::kBkWindow) images[j.piece] = j.off;
    c.marks.clear();
    for (const auto& [mp, off] : images) {
      const auto sv = s.dsave.find(off);
      if (sv != s.dsave.end()) c.marks.push_back({mp, (uint32_t)(off / BlockPool::kBlock), sv->second});
    }
  }
  bool whole = true;
  for (int k = 0; k < kKvSlots && whole; ++k) {
    const size_t n = (size_t)sgeom::pieces_holding(t.saved, k);
    if (c.pieces[k].size() < n) whole = false;
    else t.pieces.insert(t.pieces.end(), c.pieces[k].begin(), c.pieces[k].begin() + (std::ptrdiff_t)n);
  }
  if (!whole) ++zone_counts.no_record_piece;
  if (whole && !record::pieces_fit(t.tail.size(), t.pieces.size())) whole = false, ++zone_counts.no_record_big;
  if (whole) {
    for (const record::MarkRef& m : c.marks)  // the window markers older than this marker, oldest first
      if (m.pos < pos || (end && m.pos <= x.saved)) t.marks.push_back(m);
    // the newest are kept, and no more than the pages have room for: a restart at a window marker that is left out re-reads more, nothing is read wrong
    const size_t keep = record::marks_room(t.tail.size(), t.pieces.size());
    if (t.marks.size() > keep) {
      zone_counts.marks_cut += t.marks.size() - keep;
      t.marks.erase(t.marks.begin(), t.marks.end() - (std::ptrdiff_t)keep);
    }
    const size_t room = record::room_for_server(t.tail.size(), t.pieces.size(), t.marks.size());
    if (dev.zone_server(h, kind, pos, t.saved, room, &t.server) && t.server.size() > room) t.server.clear();
    zone_counts.table_pieces += t.pieces.size();
    if (record::encode(t, zone)) {
      ++zone_counts.records, zone_counts.record_bytes += zone->size(), zone_counts.server_bytes += t.server.size();
      zone_counts.rec_no_server += t.server.empty();
    } else {
      zone->clear(), whole = false, ++zone_counts.no_record_other;
    }
  }
  const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  zone_counts.rec_ns += ns, zone_counts.rec_max_ns = std::max(zone_counts.rec_max_ns, ns);
}

// An eviction that must image a marker first gives every piece it names an image, as it would later: a marker is written with its record whenever the file has room for them.
// The pieces stay in memory; false: some piece has none (no room, or nothing to image).
bool StoreCore::images_for_marker(int h, int covered) {
  Store& s = store_of();
  Store::Sess& x = s.sess.at(h);
  bool all = true;
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (int i = 0; i < sgeom::pieces_holding(covered, k) && (size_t)i < x.lists[k].size(); ++i) {
      if (piece_image(x, k, (size_t)i) != Pool::kNone) continue;
      if (!x.lists[k][(size_t)i].is_number() || !image_now(h, k, i, nullptr)) all = false;
    }
  }
  return all;
}

int StoreCore::image_impl(int h, int budget, const std::vector<int>& live_, int mode) {
  Store& s = store_of();
  table_cache.h = -1;  // the markers of this pass build the table once, after its pieces are queued
  struct PassGuard {
    StoreCore& c;
    explicit PassGuard(StoreCore& x) : c(x) { c.table_pass = true; }
    ~PassGuard() { c.table_pass = false, c.table_cache.h = -1; }
  } pass_guard(*this);
  const auto it = s.sess.find(h);
  if (!g.imager || it == s.sess.end() || h <= 0 || budget <= 0 || !s.has_disk || in(live_, h)) return 0;
  Store::Sess& x = it->second;
  const uint64_t seq = s.img_seq + 1;
  int queued = 0, used = 0;  // jobs queued, and units spent: a unit is a block; a piece is one, a bookmark as many as its image has (agreed by the four ranks)
  bool stop = false;
  for (int k = 0; k < kKvSlots && !stop; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (size_t i = 0; i < x.lists[k].size() && used < budget; ++i) {
      const Ref r = x.lists[k][i];
      if (!r.is_number() || x.dl[k][i] != Pool::kNone) continue;
      const int w = written_entries(x, k, i);
      if (w <= 0) continue;  // a number past the saved positions holds nothing
      const uint32_t c = r.num();
      if (c < s.ndisk.size() && link_proven(c, s.ndisk[c])) {  // another holder's image of the same bytes: this entry names it too
        const size_t off = s.ndisk[c];
        ++s.drefs[off];
        x.dl[k][i] = off;
        s.to_mark.insert(h);
        continue;
      }
      if (s.job_of.count(c)) continue;  // an image of it is queued already
      if (!queue_piece(h, k, (int)i, w, mode)) {
        stop = true;
        break;
      }
      ++queued, ++used;
    }
  }
  for (auto& [pos, b] : x.snaps) {
    if (stop || used >= budget) break;
    if (b.empty() || x.dsnaps.count(pos) || !snap_usable(pos, x.saved) || s.job_of.count(b[0])) continue;
    if (!queue_bookmark(h, Store::kBkWindow, pos, b, mode)) {
      stop = true;
      break;
    }
    ++queued, used += (int)snap_units();
  }
  if (!stop && used + (int)end_units() <= budget && !x.end.empty() && x.dend == Pool::kNone && x.end_pos >= 0 && end_usable(x.end_pos, x.saved) &&
      !s.job_of.count(x.end[0])) {
    if (queue_bookmark(h, Store::kBkEnd, x.end_pos, x.end, mode)) ++queued, used += (int)end_units();
  }
  if (queued) {
    s.img_seq = seq;
    dev.image_end(seq);
    ++split_counts.image_cmds;
  }
  return queued;
}

int StoreCore::image(int h, int budget, const std::vector<int>& live_) {
  store_trace::Scope sc(store_trace::Kind::image, this);
  sc.arg("h", h).arg("budget", budget).arg_v("live", live_);
  return sc.ret(image_impl(h, budget, live_, live_.empty() ? kQIdle : kQRide));
}

// every job of a command at or below `upto` is made true or void
void StoreCore::settle_jobs(uint64_t upto, const std::vector<int>& live_) {
  Store& s = store_of();
  while (!s.jobs.empty() && s.jobs.front().seq <= upto) {
    Store::ImgJob j = std::move(s.jobs.front());
    s.jobs.pop_front();
    bool valid = !j.dead;
    for (const uint32_t b : j.blocks) {
      const auto f = s.job_of.find(b);
      if (f == s.job_of.end() || f->second != j.id) {
        if (!rule(TestRule::kSettleUnchecked)) valid = false;
      } else {
        s.job_of.erase(f);
      }
    }
    // a partial tail piece of a conversation a request is now running on may have been appended to while the image was made: void
    if (valid && j.k >= 0 && j.written < sgeom::kChunkEntries && in(live_, j.h)) valid = false;
    const auto void_job = [&]() {
      ++split_counts.image_voids, ++split_counts.split_deferred;
      if (!j.dead) space_free(j.off);  // the write may still go out: the writer writes in flush order, a later write of the space ends with the later bytes
    };
    if (!valid) {
      void_job();
      continue;
    }
    if (j.k >= 0) {  // a cache entry's piece: every holder that still names the block takes the image
      const uint32_t c = j.blocks[0];
      bool any = false;
      for (const auto& hd : j.holders) {
        const auto it = s.sess.find(hd[0]);
        if (it == s.sess.end()) continue;
        Store::Sess& x = it->second;
        x.dl[hd[1]].resize(x.lists[hd[1]].size(), Pool::kNone);
        if ((size_t)hd[2] >= x.lists[hd[1]].size() || x.lists[hd[1]][hd[2]] != Ref(c) || x.dl[hd[1]][hd[2]] != Pool::kNone) continue;
        x.dl[hd[1]][hd[2]] = j.off;
        ++s.drefs[j.off];
        s.to_mark.insert(hd[0]);
        any = true;
      }
      if (!any) {
        void_job();
        continue;
      }
      s.qimg.insert(j.off);
      if (c >= s.ndisk.size()) s.ndisk.resize(calloc->numbers(), Pool::kNone);
      s.ndisk[c] = j.off, s.dnum[j.off] = c;
    } else {  // a bookmark: its entry names the image when the bookmark is still the same numbers
      const auto it = s.sess.find(j.h);
      bool ok = it != s.sess.end();
      if (ok && j.k == Store::kBkWindow) {
        Store::Sess& x = it->second;
        const auto b = x.snaps.find(j.piece);
        ok = b != x.snaps.end() && b->second == j.blocks && !x.dsnaps.count(j.piece);
        if (ok) x.dsnaps[j.piece] = j.off;
      } else if (ok) {
        Store::Sess& x = it->second;
        ok = x.end == j.blocks && x.end_pos == j.piece && x.dend == Pool::kNone;
        if (ok) x.dend = j.off;
      }
      if (!ok) {
        void_job();
        continue;
      }
      s.drefs[j.off] = 1;
      s.to_mark.insert(j.h);
    }
    ++s.ver;
    ++tier.spills, tier.spill_bytes += j.bytes;
    ++split_counts.imaged;
  }
}

// conversation h's clean pieces become ghosts: the entry says "on the SSD", the block is free and stamped and stays linked to its image.
// A conversation on a line, or one a request runs on, is left as it is (it is marked when its line is let go).
int StoreCore::mark_conv(int h, const std::vector<int>& live_) {
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end() || h <= 0) {
    s.to_mark.erase(h);
    return 0;
  }
  Store::Sess& x = it->second;
  if ((x.line >= 0 && !rule(TestRule::kMarkIgnoresLine)) || in(live_, h) || in(s.pinned, h)) return 0;
  const auto idle = [&](int hh) {
    const auto f = s.sess.find(hh);
    return f != s.sess.end() && f->second.line < 0 && !in(live_, hh) && !in(s.pinned, hh);
  };
  int n = 0;
  const auto give = [&](uint32_t c) {  // the block back to the allocator with its bytes: a ghost (poison fills what is given back: a plain number)
    refs[c] = 0;
    if (g.poison) {
      dev.fill(c, 0xFD);
      if (c < s.ndisk.size() && s.ndisk[c] != Pool::kNone) {
        const auto d = s.dnum.find(s.ndisk[c]);
        if (d != s.dnum.end() && d->second == c) s.dnum.erase(d);
        s.ndisk[c] = Pool::kNone;
      }
      calloc->give(c);
    } else {
      calloc->give_ghost(c, ++s.ghost_seq);
    }
  };
  for (int k = 0; k < kKvSlots; ++k) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    for (size_t i = 0; i < x.lists[k].size(); ++i) {
      const Ref r = x.lists[k][i];
      const size_t off = x.dl[k][i];
      if (!r.is_number() || off == Pool::kNone || !s.drefs.count(off)) continue;
      const uint32_t c = r.num();
      if (!link_proven(c, off)) {
        if (s.dnum.count(off) || c >= s.ndisk.size() || s.ndisk[c] != Pool::kNone) continue;  // the image is another number's: not this block's content
        s.ndisk[c] = off, s.dnum[off] = c;  // a piece read back from its image: the block holds exactly those bytes
      }
      if (refs[c] > 1 && !live_.empty()) continue;  // a ride inside a run marks no piece several entries name: it stays clean, as ready as a ghost, and an idle
                                                     // command marks it (the walk over every stored entry would cost a ride milliseconds)
      bool all = true;
      if (refs[c] > 1) {  // every entry naming the block is marked together, or none
        for (auto& [hh, ss] : s.sess)
          for (int kk = 0; kk < kKvSlots; ++kk)
            for (size_t ii = 0; ii < ss.lists[kk].size(); ++ii)
              if (ss.lists[kk][ii] == r) {
                ss.dl[kk].resize(ss.lists[kk].size(), Pool::kNone);
                if (ss.dl[kk][ii] == Pool::kNone) ++s.drefs[off], ss.dl[kk][ii] = off;  // the same bytes: it names the image too
                all = all && idle(hh) && ss.dl[kk][ii] == off;
              }
      }
      if (!all) continue;
      if (refs[c] > 1) {
        for (auto& [hh, ss] : s.sess)
          for (int kk = 0; kk < kKvSlots; ++kk)
            for (size_t ii = 0; ii < ss.lists[kk].size(); ++ii)
              if (ss.lists[kk][ii] == r) ss.lists[kk][ii] = kOnSsd;
      } else {
        x.lists[k][i] = kOnSsd;
      }
      give(c);
      ++n, ++split_counts.split_pieces;
    }
  }
  const auto group = [&](Nums& b, size_t off) {
    if (b.empty() || off == Pool::kNone || !s.drefs.count(off)) return;
    for (const uint32_t c : b)
      if (refs[c] != 1) return;  // a shared bookmark stays whole
    const Nums blocks = b;
    if (!g.poison) {
      s.bk_ghost[off] = blocks;
      for (const uint32_t c : blocks) s.ghost_bk[c] = off;
    }
    for (const uint32_t c : blocks) give(c);
    b.clear();
    ++n, ++split_counts.split_pieces, ++split_counts.marked_bk;
  };
  for (auto& [pos, b] : x.snaps)
    if (const auto d = x.dsnaps.find(pos); d != x.dsnaps.end()) group(b, d->second);
  group(x.end, x.dend);
  if (!has_clean(x)) s.to_mark.erase(h);
  return n;
}

int StoreCore::settle(uint64_t upto, const std::vector<int>& live_) {
  store_trace::Scope sc(store_trace::Kind::settle, this);
  sc.arg_u("upto", upto).arg_v("live", live_);
  if (!g.imager) return sc.ret(0);
  Store& s = store_of();
  settle_jobs(upto, live_);
  int marked = 0;
  const std::vector<int> hs(s.to_mark.begin(), s.to_mark.end());
  if (g.mark)
    for (const int h : hs) marked += mark_conv(h, live_);
  else s.to_mark.clear();  // off: nothing is marked, a conversation holds its blocks until a take evicts them clean
  return sc.ret(marked);
}

// a piece or a bookmark of h images now and the image stream is waited for: the count that reserved clean pieces was broken (a take found only
// plain ones), or a spill or a planned stop wants every piece out. Every rank reaches this at the same point in the same command, so each
// waits for its own stream and the settle after it needs no agreement. False: no room for it (the caller's no-room path follows).
bool StoreCore::image_now(int h, int k, int piece, const Nums* b) {
  Store& s = store_of();
  if (!g.imager || !s.has_disk) return false;
  const uint64_t seq = s.img_seq + 1;
  Store::Sess& x = s.sess.at(h);
  bool ok;
  if (k >= 0) {
    x.dl[k].resize(x.lists[k].size(), Pool::kNone);
    const int w = written_entries(x, k, (size_t)piece);
    ok = w > 0 && queue_piece(h, k, piece, w, kQNow);
  } else {
    ok = b && !b->empty() && queue_bookmark(h, k, piece, *b, kQNow);
  }
  if (!ok) return false;
  s.img_seq = seq;
  dev.image_end(seq);
  ++split_counts.image_cmds;
  const double t0 = wall_s();
  dev.image_wait();
  const double ms = 1e3 * (wall_s() - t0);
  ++split_counts.image_waits;
  split_counts.image_wait_ns += (uint64_t)(ms * 1e6);
  if (rank == 0) std::printf("state: a take waited for an image (1 pieces, %.2f ms)\n", ms);
  settle_jobs(seq, {});
  const auto d = k >= 0 ? x.dl[k][(size_t)piece] != Pool::kNone : k == Store::kBkEnd ? x.dend != Pool::kNone : x.dsnaps.count(piece) != 0;
  return d;
}

// every piece of h imaged and settled, waiting for the image stream once at the end
void StoreCore::image_all(int h) {
  Store& s = store_of();
  if (!g.imager || !s.has_disk) return;
  const uint64_t before = s.img_seq;
  image_impl(h, INT32_MAX, {}, kQNow);  // one command: a piece whose job is queued is not queued again
  if (s.img_seq == before) return;
  dev.image_wait();
  settle_jobs(s.img_seq, {});
}

// at most `budget` units of h imaged and settled, waiting for the image stream once: image_all with a budget, in a command that runs while
// other requests are in flight (paused between two runs). The command names them (Store::live, set by its pin): h is not imaged when it is one of
// them, and the settle voids, as a ride's did, the image of a tail piece of a conversation a request runs on (its steps may have appended to the
// piece since the image was queued; the store's records learn of it only at the run's save). The wait also ends whatever an earlier idle command
// queued on the stream, so every job up to this command's is settled, on every rank alike.
int StoreCore::image_some(int h, int budget) {
  store_trace::Scope sc(store_trace::Kind::image_some, this);
  sc.arg("h", h).arg("budget", budget);
  Store& s = store_of();
  if (!g.imager || !s.has_disk || budget <= 0) return sc.ret(0);
  const std::vector<int> live = s.live;
  const uint64_t before = s.img_seq;
  const int queued = image_impl(h, budget, live, kQNow);
  if (s.img_seq == before) return sc.ret(0);
  dev.image_wait();
  // the jobs made true, and the conversations at rest marked as an idle settle marks them (never one on a line, live or pinned); the requests in
  // flight are named, so an earlier job for the partial tail piece of a conversation a request now runs on is void (it may have been appended to)
  settle(s.img_seq, rule(TestRule::kRestSettleNoLive) ? std::vector<int>{} : live);
  return sc.ret(queued);
}

// The cache at rest that has no copy yet, copied now for a consumer that is short by `numbers`: the least recently used conversations no line
// holds, no request runs on and the command does not name (the consumer's own) have their plain pieces and bookmarks imaged, the image stream
// is waited for once, and the jobs are settled: the pieces are clean, and marked where the mode marks. What counts is the numbers the consumer
// can then take by bookkeeping (the free ones and those eviction gives without a write), not the units imaged: a number two conversations
// share is given only when both are copied, and a bookmark is one unit of several numbers. So a pass is followed by another while the gain
// is short of `numbers` and the last pass imaged something. Every rank at the same place in the same command, no exchange (the counts read
// the store's records only). Returns the jobs.
int StoreCore::clean_some(int numbers) {
  store_trace::Scope sc(store_trace::Kind::clean_some, this);
  sc.arg("numbers", numbers);
  Store& s = store_of();
  if (!g.imager || !s.has_disk || numbers <= 0) return sc.ret(0);
  const std::vector<int> live = s.live;
  std::vector<int> keep = s.pinned;
  keep.insert(keep.end(), live.begin(), live.end());
  const auto takeable = [&] { return (int64_t)calloc->free() + (int64_t)giveable_count(keep, {}, true); };
  const int64_t have0 = takeable();
  int queued = 0;
  while (true) {
    const int64_t lack = rule(TestRule::kCleanCountsUnits) ? (int64_t)numbers - queued : (int64_t)numbers - (takeable() - have0);
    if (lack <= 0) break;
    const uint64_t before = s.img_seq;
    int pass = 0;
    std::vector<int> done;
    while (pass < lack) {
      int victim = -1;
      uint64_t used = 0;
      for (const auto& [k, ss] : s.sess) {
        if (k <= 0 || ss.line >= 0 || (in(s.pinned, k) && !rule(TestRule::kCleanIgnoresPin)) || in(live, k) || in(done, k) || image_todo(k) <= 0) continue;
        if (victim < 0 || ss.used < used) victim = k, used = ss.used;
      }
      if (victim < 0) break;
      done.push_back(victim);
      pass += image_impl(victim, (int)(lack - pass), live, kQNow);
    }
    if (s.img_seq == before) break;  // nothing left to copy (or no room in the tier)
    dev.image_wait();
    settle(s.img_seq, live);
    queued += pass;
  }
  return sc.ret(queued);
}

// the ghost c (or another holder's block already revived) is entry (h, k, i)'s block again: no read, no exchange, no device call
bool StoreCore::revive_piece(int h, int k, int i, size_t off) {
  Store& s = store_of();
  if (!g.imager) return false;
  const auto d = s.dnum.find(off);
  if (d == s.dnum.end() || !link_proven(d->second, off)) return false;
  const uint32_t c = d->second;
  Store::Sess& x = s.sess.at(h);
  if (calloc->is_ghost(c)) {
    if (!rule(TestRule::kJoinTakeUnpaid) && !join_take_ok(h, 1)) return false;  // taking it back leaves a reservation uncovered: the read-back's own take decides
    calloc->revive(c);
    refs[c] = 1;
    ++split_counts.revives;
    x.lists[k][i] = Ref(c);
    held_peak = std::max(held_peak, (size_t)calloc->held());
    return true;
  }
  if (calloc->taken(c) && refs[c] >= 1) {  // another holder (a fork's) revived it: shared
    ++refs[c];
    ++split_counts.shares;
    x.lists[k][i] = Ref(c);
    return true;
  }
  return false;
}

int StoreCore::image_todo(int h) const {
  if (!g.imager || !store_s || !store_s->has_disk) return 0;
  const Store& s = *store_s;
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return 0;
  const Store::Sess& x = it->second;
  int n = 0;
  for (int k = 0; k < kKvSlots; ++k)
    for (size_t i = 0; i < x.lists[k].size(); ++i) {
      const Ref r = x.lists[k][i];
      if (!r.is_number() || (i < x.dl[k].size() && x.dl[k][i] != Pool::kNone) || written_entries(x, k, i) <= 0) continue;
      const uint32_t c = r.num();
      if (s.job_of.count(c) || (c < s.ndisk.size() && s.ndisk[c] != Pool::kNone)) continue;
      ++n;
    }
  for (const auto& [pos, b] : x.snaps)
    n += !b.empty() && !x.dsnaps.count(pos) && snap_usable(pos, x.saved) && !s.job_of.count(b[0]);
  n += !x.end.empty() && x.dend == Pool::kNone && x.end_pos >= 0 && end_usable(x.end_pos, x.saved) && !s.job_of.count(x.end[0]);
  return n;
}

StoreCore::ImageView StoreCore::image_view() const {
  ImageView v;
  if (!store_s) return v;
  const Store& s = *store_s;
  for (const auto& [k, x] : s.sess) {
    if (k <= 0) continue;
    for (int kk = 0; kk < kKvSlots; ++kk)
      for (size_t i = 0; i < x.lists[kk].size(); ++i) v.clean_numbers += x.lists[kk][i].is_number() && i < x.dl[kk].size() && x.dl[kk][i] != Pool::kNone;
    for (const auto& sn : x.snaps)
      if (!sn.second.empty() && x.dsnaps.count(sn.first)) v.clean_numbers += sn.second.size();
    if (!x.end.empty() && x.dend != Pool::kNone) v.clean_numbers += x.end.size();
  }
  v.image_pending = s.jobs.size();
  v.ghost_numbers = calloc ? calloc->ghosts() : 0;
  return v;
}

// ---- the split ---------------------------------------------------------------------------------------------------------------

// Session h's whole pieces become quarter slots: a piece whose every holder is cache and whole (no holder pinned or running; the
// piece a full one in each), at most `budget` of them. The piece's number goes back as a ghost with the same bytes; every holder
// names the slot. A piece whose number is still some slot's content (it came back whole and was not written) reuses that slot:
// one more reference, no copy. Never evicts: with no quarter number to be had the piece stays whole.
int StoreCore::split(int h, int budget) {
  store_trace::Scope sc(store_trace::Kind::split, this);
  sc.arg("h", h).arg("budget", budget);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end() || h <= 0 || budget <= 0) return sc.ret(0);
  if (g.imager) return sc.ret(0);  // no slot exists; a conversation is imaged and marked (image, settle)
  const auto busy = [&](int hh) { return (in(s.pinned, hh) || in(s.live, hh)) && !rule(TestRule::kSplitIgnoresPin); };
  if (busy(h)) return sc.ret(0);
  struct At {
    int h, k;
    size_t i;
  };
  std::unordered_map<uint32_t, std::vector<At>> holders;  // every list entry that is a number, by number
  for (const auto& [hh, ss] : s.sess)
    for (int k = 0; k < kKvSlots; ++k)
      for (size_t i = 0; i < ss.lists[k].size(); ++i)
        if (ss.lists[k][i].is_number()) holders[ss.lists[k][i].num()].push_back({hh, k, i});
  std::set<int> lines;
  int done = 0;
  for (int k = 0; k < kKvSlots && done < budget; ++k)
    for (size_t i = 0; i < it->second.lists[k].size() && done < budget; ++i) {
      const Ref r = it->second.lists[k][i];
      if (!r.is_number()) continue;
      // the entries of the piece that hold saved positions: all of them for a full piece, the written count for the last
      const auto written_of = [&](const Store::Sess& ss, int kk, size_t ii) {
        const int ratio = kk < 3 ? 2 : 1, total = (ss.saved + ratio - 1) / ratio;
        return std::min(sgeom::kChunkEntries, total - (int)ii * sgeom::kChunkEntries);
      };
      const int written = written_of(it->second, k, i);
      if (written <= 0) continue;  // a number past the saved positions holds nothing
      if (written < sgeom::kChunkEntries && rule(TestRule::kSplitFullOnly)) continue;
      const uint32_t c = r.num();
      const std::vector<At>& hv = holders[c];
      if (hv.size() != refs[c]) continue;  // named by something that is not a list entry
      bool ok = true;
      for (const At& a : hv) {
        const Store::Sess& ss = s.sess.at(a.h);
        ok = ok && a.h > 0 && !busy(a.h) && written_of(ss, a.k, a.i) == written;
      }
      if (written < sgeom::kChunkEntries && hv.size() != 1) ok = false;  // a partial piece is never shared: it stays whole
      if (!ok) continue;
      uint32_t slot = c < s.twin_s.size() ? s.twin_s[c] : 0;
      const bool reuse = written == sgeom::kChunkEntries && slot && s.twin_c.count(slot) && s.twin_c.at(slot) == c &&
                         s.slots.refs(slot) > 0 && s.slot_written.count(slot) && s.slot_written.at(slot) == written;
      if (reuse) {
        for (size_t j = 0; j < hv.size(); ++j) s.slots.ref(slot);
      } else {
        if (!s.slots.has_room()) {
          uint32_t q = 0;
          if (!take_quarter_number(&q)) {
            ++split_counts.split_deferred;
            continue;
          }
          s.slots.open(q);
        }
        cut_twin(c);  // a link to another slot (a partial piece's, or one written since) is not this slot's
        slot = s.slots.take_slot();
        for (size_t j = 1; j < hv.size(); ++j) s.slots.ref(slot);
        s.slot_written[slot] = written;
        dev.quarter(c, slot, written);
        slot_image(hv[0].h, hv[0].k, hv[0].i, slot);
      }
      for (const At& a : hv) {
        Store::Sess& ss = s.sess.at(a.h);
        ss.dl[a.k].resize(ss.lists[a.k].size(), Pool::kNone);
        if (ss.dl[a.k][a.i] != Pool::kNone) img_drop(ss.dl[a.k][a.i]), ss.dl[a.k][a.i] = Pool::kNone;  // a whole image of a piece that is a quarter now
        ss.lists[a.k][a.i] = Ref::slot(slot);
        if (ss.line >= 0) lines.insert(a.h);
      }
      // the number back to the allocator: a ghost with its bytes, unless poison fills what is given back
      refs[c] = 0;
      if (s.ndisk[c] != Pool::kNone) s.dnum.erase(s.ndisk[c]), s.ndisk[c] = Pool::kNone;
      if (g.poison) {
        dev.fill(c, 0xFD);
        cut_twin(c);
        calloc->give(c);
      } else {
        calloc->give_ghost(c, ++s.ghost_seq);
        s.twin_s[c] = slot, s.twin_c[slot] = c;
      }
      ++done, ++split_counts.split_pieces;
    }
  // the window bookmarks by position, then the end bookmark: a quarter of each, in slots (a window bookmark's one slot, an end
  // bookmark's three); one that is shared (a fork's) stays whole
  Store::Sess& x = it->second;
  const auto take_slots = [&](size_t n, Refs* out) {
    for (size_t j = 0; j < n; ++j) {
      if (!s.slots.has_room()) {
        uint32_t q = 0;
        if (!take_quarter_number(&q)) {
          for (const Ref r : *out) release_slot(r.slot_of());
          out->clear();
          return false;
        }
        s.slots.open(q);
      }
      const uint32_t sl = s.slots.take_slot();
      s.slot_written[sl] = sgeom::kChunkEntries;
      out->push_back(Ref::slot(sl));
    }
    return true;
  };
  const auto sole = [&](const Nums& b) {
    for (const uint32_t c : b)
      if (refs[c] != 1) return false;
    return !b.empty();
  };
  if (!rule(TestRule::kBookmarksWhole)) {
    std::vector<int> at;
    for (const auto& [pos, b] : x.snaps)
      if (sole(b)) at.push_back(pos);
    for (const int pos : at) {
      if (done >= budget) break;
      Refs q;
      if (!take_slots(bk_slots(snap_bytes()), &q)) {
        ++split_counts.split_deferred;
        break;
      }
      Nums& b = x.snaps.at(pos);
      // the split is the bookmark's write-behind: its whole image first (a save writes none in cache mode), so that eviction gives the
      // slots back and the image stays; with no room on the disk it is quartered without one and eviction drops it, as with a piece
      if (s.has_disk && !x.dsnaps.count(pos) && !rule(TestRule::kSplitBookmarkNoImage)) {
        const size_t o = bk_write(h, b, snap_bytes());
        if (o != Pool::kNone) x.dsnaps[pos] = o;
      }
      dev.quarter_bk(b, [&] {
        std::vector<uint32_t> v;
        for (const Ref r : q) v.push_back(r.slot_of());
        return v;
      }());
      give_nums(b);
      x.qsnaps[pos] = std::move(q);
      ++done, ++split_counts.split_pieces;
    }
    if (done < budget && sole(x.end)) {
      Refs q;
      if (!take_slots(bk_slots(end_bytes()), &q)) {
        ++split_counts.split_deferred;
      } else {
        std::vector<uint32_t> v;
        for (const Ref r : q) v.push_back(r.slot_of());
        if (s.has_disk && x.dend == Pool::kNone && !rule(TestRule::kSplitBookmarkNoImage)) x.dend = bk_write(h, x.end, end_bytes());
        dev.quarter_bk(x.end, v);
        give_nums(x.end);
        x.qend = std::move(q);
        ++done, ++split_counts.split_pieces;
      }
    }
  }
  if (g.split && s.has_disk && done) dev.disk_flush();
  for (const int hh : lines) write_rows(s.sess.at(hh).line, &s.sess.at(hh));
  return sc.ret(done);
}

// The return (see store_core.h). Every rank decides alike: the slot map, the twins and the ghosts are replicated, the sums are
// compared on the device and the first bad position agreed.
int StoreCore::join(int h, int upto, size_t cap, int J) {
  store_trace::Scope sc(store_trace::Kind::join, this);
  sc.arg("h", h).arg("upto", upto).arg_u("cap", cap).arg("J", J);
  Store& s = store_of();
  if (g.imager) die("state: join(session %d) reached under the imager: no slot exists there, a return is unspill", h);  // a join that returns early on one rank leaves its partners in the collective
  const auto it = s.sess.find(h);
  const double t_join = wall_s();
  const auto left = [&]() {
    int n = 0;
    for (const Refs& l : it->second.lists)
      for (size_t i = 0; i < l.size(); ++i) n += l[i].is_slot() && ent_pos((int)(&l - it->second.lists), (int)i) < upto;
    for (const auto& q : it->second.qsnaps) n += q.first <= upto;
    n += !it->second.qend.empty() && it->second.end_pos <= upto;
    return n;
  };
  if (it == s.sess.end()) return sc.ret(0);
  Store::Sess& x = it->second;
  std::vector<std::pair<int, std::pair<int, int>>> ents;  // the slot pieces below `upto`, in position order
  for (int k = 0; k < kKvSlots; ++k)
    for (int i = 0; i < (int)x.lists[k].size(); ++i)
      if (x.lists[k][i].is_slot() && ent_pos(k, i) < upto) ents.push_back({ent_pos(k, i), {k, i}});
  if (ents.empty() && x.qsnaps.empty() && x.qend.empty()) return sc.ret(0);
  if (!rule(TestRule::kJoinNoStamp)) x.used = ++s.clock;  // the pieces just joined are not the next victim (as a read-back stamps its conversation)
  std::sort(ents.begin(), ents.end());
  ++split_counts.joins;
  struct Piece {
    int k, i;
    uint32_t slot, number;
    const char* how;  // how it came back, for the line that names a piece that differs
  };
  const auto name_piece = [&](const Piece& p) {
    if (rank != 0) return;
    const int w = s.slot_written.count(p.slot) ? s.slot_written.at(p.slot) : (int)sgeom::kChunkEntries;
    std::printf("state: session %d: list %d piece %d at %d (%s, %d entries) differs from its sums\n", h, p.k, p.i, ent_pos(p.k, p.i), p.how, w);
  };
  std::vector<Piece> sums, xs;  // revived and shared (compared one by one), exchanged (compared as a batch)
  std::vector<uint32_t> release_after;
  int bad_pos = INT32_MAX, handled = 0, stopped = -1;
  size_t taken = 0, bad = 0, total = ents.size();
  const auto flush = [&]() {
    if (xs.empty()) return;
    std::vector<uint32_t> slots, nums;
    for (const Piece& p : xs) slots.push_back(p.slot), nums.push_back(p.number);
    dev.exchange(slots);
    dev.unquarter(nums);
    std::vector<uint8_t> flags;
    dev.compare(slots, nums, &flags);
    for (size_t j = 0; j < xs.size(); ++j)
      if (flags[j]) ++bad, bad_pos = std::min(bad_pos, ent_pos(xs[j].k, xs[j].i)), name_piece(xs[j]);
    split_counts.exchanged += xs.size();
    split_counts.join_bytes += xs.size() * 3 * sgeom::kQuarterBytes;  // the three other ranks' quarters of each piece
    xs.clear();
  };
  s.pinned.push_back(h);
  for (const auto& [pos, ki] : ents) {
    if (handled >= J) break;
    const auto [k, i] = ki;
    const uint32_t sl = x.lists[k][i].slot_of();
    const auto tw = s.twin_c.find(sl);
    const uint32_t c = tw == s.twin_c.end() ? 0 : tw->second;
    const bool linked = c && c < s.twin_s.size() && s.twin_s[c] == sl;
    if (linked && calloc->is_ghost(c)) {  // a ghost is a free number whose bytes are the slot's
      if (cap && taken + 1 > cap) break;
      if (!rule(TestRule::kJoinTakeUnpaid) && !join_take_ok(h, 1)) {  // taking it back leaves a reservation uncovered: the join stops here
        stopped = pos;
        break;
      }
      calloc->revive(c);
      refs[c] = 1;
      ++taken, ++split_counts.revives;
      x.lists[k][i] = Ref(c);
      sums.push_back({k, i, sl, c, "taken back"});
    } else if (linked && calloc->taken(c) && refs[c] >= 1) {  // another holder made it whole again and has not written it
      ++refs[c];
      ++split_counts.shares;
      x.lists[k][i] = Ref(c);
      sums.push_back({k, i, sl, c, "shared"});
    } else {
      if (cap && taken + 1 > cap) break;
      Nums one;
      if (!(rule(TestRule::kJoinTakeUnpaid) ? take_restore(h, 1, &one) : take_join(h, 1, &one))) {
        stopped = pos;
        break;
      }
      ++taken;
      const uint32_t n = one[0];
      s.twin_s[n] = sl, s.twin_c[sl] = n;  // the number will hold exactly the slot's piece: other holders may share it
      x.lists[k][i] = Ref(n);
      xs.push_back({k, i, sl, n, "exchanged"});
    }
    release_after.push_back(sl);
    ++handled;
    if (xs.size() == 8) flush();
  }
  flush();
  // the bookmarks at or below `upto`, the end bookmark first, then the window bookmarks from the latest, while the count lasts
  // (one that does not fit stays split); each is checked on its own and a different one cuts the conversation below it
  if (stopped < 0 && handled < J) {
    const auto bring = [&](Refs& q, size_t bytes, int cut_below, Nums* whole, const char* kind, int at) {
      const size_t n = bk_nums(bytes);
      if (cap && taken + n > cap) return false;
      Nums b;
      if (!(rule(TestRule::kJoinTakeUnpaid) ? take_restore(h, n, &b) : take_join(h, n, &b))) return false;
      std::vector<uint32_t> sl;
      for (const Ref r : q) sl.push_back(r.slot_of());
      taken += n;
      if (!dev.join_bk(b, sl)) {
        ++bad, bad_pos = std::min(bad_pos, cut_below);
        if (rank == 0)
          std::printf("state: session %d: the %s bookmark at %d (exchanged, %zu slots) differs from its sum\n", h, kind, at, sl.size());
        give_nums(b);
        for (const uint32_t t : sl) release_slot(t);
        q.clear();
        return true;
      }
      for (const uint32_t t : sl) release_slot(t);
      q.clear();
      *whole = std::move(b);
      ++handled, ++split_counts.exchanged;
      return true;
    };
    if (!x.qend.empty() && x.end_pos <= upto && handled < J) bring(x.qend, end_bytes(), std::max(0, x.end_pos - 1), &x.end, "end", x.end_pos);
    std::vector<int> ps;
    for (auto i = x.qsnaps.rbegin(); i != x.qsnaps.rend(); ++i)
      if (i->first <= upto) ps.push_back(i->first);
    for (const int pos : ps) {
      if (handled >= J) break;
      bring(x.qsnaps.at(pos), snap_bytes(), std::max(0, pos - sgeom::kSnapRows), &x.snaps[pos], "window", pos);
    }
    for (auto i = x.qsnaps.begin(); i != x.qsnaps.end();)
      i = i->second.empty() ? x.qsnaps.erase(i) : std::next(i);
  }
  s.pinned.pop_back();
  for (const Piece& p : sums)
    if (!dev.sum_exact(p.number, p.slot, s.slot_written.count(p.slot) ? s.slot_written.at(p.slot) : (int)sgeom::kChunkEntries))
      ++bad, bad_pos = std::min(bad_pos, ent_pos(p.k, p.i)), name_piece(p);
  for (const uint32_t sl : release_after) release_slot(sl);
  if (g.has_ring) {  // every rank cuts at the smallest first bad position (each reaches this in the same command)
    bad_pos = dev.agree_min(bad_pos, kSiteJoin);
    store_trace::answer("agree_min", bad_pos);
  }
  if (bad)
    std::printf("state: session %d: ERROR: %zu of %d pieces joined from quarters differ from their sums (rank %d)\n", h, bad, handled, rank);
  if (bad_pos != INT32_MAX) {
    ++split_counts.join_bad;
    cut_at(h, std::max(0, bad_pos));
  }
  if (stopped >= 0) {
    ++split_counts.join_short;
    if (rank == 0) std::printf("state: session %d: join stopped at %d: no number (%d of %zu pieces)\n", h, stopped, handled, total);
  }
  if (x.line >= 0 && handled) write_rows(x.line, &x);
  const uint64_t ns = (uint64_t)((wall_s() - t_join) * 1e9);
  split_counts.join_taken += taken;
  split_counts.join_ns += ns, split_counts.join_max_ns = std::max(split_counts.join_max_ns, ns);
  return sc.ret(left());
}

// Every split piece of session h back to a whole number (no limit); a piece no number was found for, and everything after it, is cut.
void StoreCore::join_whole(int h, int upto) {
  Store::Sess& x = store_of().sess.at(h);
  int before = 0, in = 0, disk = 0;
  list_numbers(h, upto, &in, &disk, &before);
  const size_t bk_before = x.bookmark_slots();
  int bookmarks = !x.qend.empty() && x.end_pos <= upto;  // those join brings back below `upto`, as its own left() counts
  for (const auto& q : x.qsnaps) bookmarks += q.first <= upto;
  if (before == 0 && bookmarks == 0) return;
  join(h, upto, 0, INT32_MAX);
  int after = 0;
  list_numbers(h, upto, &in, &disk, &after);
  // the guard says so whenever it joins anything (the server joins by kStJoin before an operation reaches it), bookmarks included,
  // then where it cut
  const int joined = (before - after) + (int)(bk_before - std::min(bk_before, x.bookmark_slots()));
  if (rank == 0 && joined > 0) std::printf("state: session %d: joined inside an operation: %d pieces\n", h, joined);
  int pos = INT32_MAX;
  for (int k = 0; k < kKvSlots; ++k)
    for (int i = 0; i < (int)x.lists[k].size(); ++i)
      if (x.lists[k][i].is_slot() && ent_pos(k, i) < upto) pos = std::min(pos, ent_pos(k, i));
  if (pos != INT32_MAX) {
    if (rank == 0) std::printf("state: session %d: joined inside an operation: cut at %d\n", h, pos);
    cut_at(h, pos);
  }
  while (!x.qsnaps.empty() && x.qsnaps.begin()->first <= upto) {  // a bookmark no number was found for is gone, as a read-back's is
    const int bp = x.qsnaps.begin()->first;
    qsnap_drop(x, bp);
    if (!x.dsnaps.count(bp)) x.snaps.erase(bp);
  }
  if (!x.qend.empty() && x.end_pos <= upto) {  // only what is below `upto` is an operation's: the rest of the conversation stays as it is
    qend_drop(x);
    if (x.dend == Pool::kNone) x.end_pos = -1;
  }
}

// Compressed caches of positions [from, to) into session h: the line holding h writes into h's own numbers, so what it
// holds up to `to` is h's already.
void StoreCore::save(int h, int from, int to, int unit) {
  store_trace::Scope sc(store_trace::Kind::save, this);
  sc.arg("h", h).arg("from", from).arg("to", to).arg("unit", unit);
  Store::Sess& ss = use_blocks(h);
  if (from > ss.saved) die("state: session %d saves [%d, %d) with %d saved", h, from, to, ss.saved);
  if (to > from && ss.line != unit) die("state: session %d saves [%d, %d) from unit %d, which does not hold it", h, from, to, unit);
  for (int k = 0; k < kKvSlots; ++k)  // the chunk of the last entry saved is the session's
    if (to > from && (int)ss.lists[k].size() <= ((to - 1) / (k < 3 ? 2 : 1) >> attn::kChunkShift))
      die("state: session %d saves up to %d past its kv source %d's numbers", h, to, k);
  if (to > from)  // the entries written in [from, to) hold new content: a copy of one (an idle flush's of a partial tail,
                  // a turn on its line went on after) is stale
    for (int k = 0; k < kKvSlots; ++k) {
      const int r = k < 3 ? 2 : 1, i1 = std::min((int)ss.lists[k].size() - 1, ((to - 1) / r) >> attn::kChunkShift);
      ss.dl[k].resize(ss.lists[k].size(), Pool::kNone);
      for (int i = (from / r) >> attn::kChunkShift; i <= i1; ++i) {
        entry_dirty(h, ss.lists[k][i], &ss.dl[k][i]);
      }
    }
  ss.saved = std::max(ss.saved, to);
  write_sealed(h);  // write-behind: the entries this save filled, and the bookmarks below it, get their images
}

// Session h's compressed caches of positions [0, to) for the current slot's session. h itself is cut to `to` (the numbers
// from the one holding `to` on made its own: own_tail). A fork's base: the slot's session gives its lists back and takes
// the base's numbers wholly below `to`, shared by count, and a copy of the entries below `to` of the one holding it.
void StoreCore::load(int h, int to, int unit, int slot) {
  store_trace::Scope sc(store_trace::Kind::load, this);
  sc.arg("h", h).arg("to", to).arg("unit", unit).arg("slot", slot);
  sc.result_fn([this, unit] { return trace_held(*this, unit); });
  if (!store_of().sess.count(h)) die("state: session %d loads with nothing stored", h);
  Store::Sess& src = use_blocks(h, to, true);  // a fork leaves its base's tail alone: only the pieces below its fork point are joined and read back
  if (to > src.saved) die("state: session %d loads %d positions of %d", h, to, src.saved);
  const int hd = line_h[unit];
  if (hd == h) {
    src.saved = std::min(src.saved, to);
    if (!own_tail(h, to)) die("state: no room to copy session %d's shared numbers from %d on", h, to);
    return;
  }
  if (hd == kNoLine || hd < 0) die("state: a fork of %d into slot %d, which holds no session", h, slot);
  Store::Sess& dst = store_of().sess.at(hd);
  free_lists(hd);
  dst.saved = 0;
  store_of().pinned.push_back(h);  // the partial copies' numbers never evict the base
  size_t shared = 0, copied = 0;
  for (int k = 0; k < kKvSlots; ++k) {
    const int e = to / (k < 3 ? 2 : 1), full = e >> attn::kChunkShift, part = e & (attn::kChunkEntries - 1);
    share_nums(src.lists[k], (size_t)full, &dst.lists[k]);
    shared += full;
    if (part) {
      Nums one;
      if (!take_nums(hd, 1, &one)) die("state: no room for a fork of %d at %d (one number of kv source %d)", h, to, k);
      dev.copy_entries(one[0], src.lists[k][full].num(), part);
      dst.lists[k].push_back(Ref(one[0]));
      copied += part;
    }
  }
  store_of().pinned.pop_back();
  write_rows(unit, &dst);
  mapped_upto[slot] = -1;  // the next step grows the lists past `to`
  if (rank == 0)
    std::printf("state: session %d forks %d at %d: %zu numbers shared, %zu entries copied\n", hd, h, to, shared, copied);
}

// A window bookmark's numbers (the caller fills them, bk_copy), or nullptr when the pool has no room for it.
const Nums* StoreCore::snap_buf(int h, int pos) {
  store_trace::Scope sc(store_trace::Kind::snap_buf, this);
  sc.arg("h", h).arg("pos", pos);
  Store& s = store_of();
  Store::Sess& ss = use_blocks(h);
  const auto it = ss.snaps.find(pos);
  if (it != ss.snaps.end()) {  // written again: its image goes stale, and a shared one takes fresh numbers first
    for (const uint32_t c : it->second) s.job_of.erase(c);  // a queued image of the old bytes is void
    if (const auto d = ss.dsnaps.find(pos); d != ss.dsnaps.end()) img_drop(d->second), ss.dsnaps.erase(d);
    return sc.ret_list(own_bk(h, it->second) ? &it->second : nullptr);
  }
  Nums b;
  if (!take_extra(h, bk_nums(snap_bytes()), &b)) {
    if (rank == 0) std::printf("state: no room for a bookmark of session %d at %d\n", h, pos);
    return sc.ret_list<Nums>(nullptr);
  }
  return sc.ret_list(&ss.snaps.emplace(pos, std::move(b)).first->second);
}

// The bookmark at pos, for the draft module's windows, which the prefill took (null: not taken, or only on the disk tier).
const Nums* StoreCore::snap_peek(int h, int pos) {
  store_trace::Scope sc(store_trace::Kind::snap_peek, this);
  sc.arg("h", h).arg("pos", pos);
  const Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return nullptr;
  const auto b = it->second.snaps.find(pos);
  return b != it->second.snaps.end() && !b->second.empty() ? &b->second : nullptr;
}

const Nums& StoreCore::snap_get(int h, int pos) {
  store_trace::Scope sc(store_trace::Kind::snap_get, this);
  sc.arg("h", h).arg("pos", pos);
  if (!store_of().sess.count(h)) die("state: session %d restores with nothing stored", h);
  Store::Sess& ss = use_blocks(h, pos);  // the bookmark it reads and what is below it, nothing above
  if (!ss.snaps.count(pos)) die("state: session %d has no snapshot at %d", h, pos);
  return ss.snaps.at(pos);
}

// The end bookmark's numbers, for the caller to fill; null when none was taken (no room, or shared and none of its own).
const Nums* StoreCore::end_take(int h, int pos) {
  store_trace::Scope sc(store_trace::Kind::end_take, this);
  sc.arg("h", h).arg("pos", pos);
  return end_take_in(use_blocks(h, 0), h, pos);  // it reads nothing of the conversation: nothing is joined for it
}

// The end bookmark's numbers in session `ss`, which the caller has made usable (end_take: use_blocks; a park: the session as it stands,
// its pieces on the disk tier stay there).
const Nums* StoreCore::end_take_in(Store::Sess& ss, int h, int pos) {
  for (const uint32_t c : ss.end) store_of().job_of.erase(c);  // written again: a queued image of the old bytes is void
  if (!ss.qend.empty()) qend_drop(ss);  // the split end bookmark it replaces
  if (ss.dend != Pool::kNone) img_drop(ss.dend), ss.dend = Pool::kNone;  // written again
  if (ss.end.empty()) {
    if (!take_extra(h, bk_nums(end_bytes()), &ss.end, true)) {
      ss.end_pos = -1;
      return nullptr;
    }
  } else if (!own_bk(h, ss.end)) {  // shared and no room for its own: no end bookmark
    give_nums(ss.end);
    ss.end_pos = -1;
    return nullptr;
  }
  ss.end_pos = pos;
  return &ss.end;
}

const Nums& StoreCore::end_get(int h) {
  store_trace::Scope sc(store_trace::Kind::end_get, this);
  sc.arg("h", h);
  if (!store_of().sess.count(h)) die("state: session %d restores its end with nothing stored", h);
  Store::Sess& ss = use_blocks(h);
  if (ss.end.empty()) die("state: session %d has no end snapshot", h);
  return ss.end;
}

// What session h holds from position `from` on no longer belongs to its history: bookmarks above it, the end bookmark
// if it is above, and saved positions from it on (the numbers past them go back unless a line holds the session: the
// line writes over them as it goes on).
void StoreCore::drop(int h, int from) {
  store_trace::Scope sc(store_trace::Kind::drop, this);
  sc.arg("h", h).arg("from", from);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return;
  Store::Sess& ss = it->second;
  ss.used = ++s.clock;
  for (auto i = ss.snaps.upper_bound(from); i != ss.snaps.end();) {
    give_nums(i->second);
    qsnap_drop(ss, i->first);
    if (const auto d = ss.dsnaps.find(i->first); d != ss.dsnaps.end()) img_drop(d->second), ss.dsnaps.erase(d);
    i = ss.snaps.erase(i);
  }
  if (ss.end_pos > from) {
    give_nums(ss.end);
    qend_drop(ss);
    if (ss.dend != Pool::kNone) img_drop(ss.dend), ss.dend = Pool::kNone;
    ss.end_pos = -1;
  }
  ss.saved = std::min(ss.saved, from);
  if (ss.line >= 0 && !own_tail(h, from)) die("state: no room to copy session %d's shared numbers from %d on", h, from);
  if (ss.line < 0)
    for (int k = 0; k < kKvSlots; ++k) {
      ss.dl[k].resize(ss.lists[k].size(), Pool::kNone);
      while ((int)ss.lists[k].size() > nums_for_pos(k, ss.saved)) {
        release(ss.lists[k].back());
        if (ss.dl[k].back() != Pool::kNone) img_drop(ss.dl[k].back());
        ss.lists[k].pop_back(), ss.dl[k].pop_back();
      }
    }
}

// Session h freed whole because there is no disk tier:
// counted (tier_loss), the server told as for any eviction.
void StoreCore::free_unwritten(int h) {
  ++tier_loss.freed_no_tier;
  free_session(h);
  store_of().evicted.push_back(h);
}

void StoreCore::free_session(int h) {
  store_trace::Scope sc(store_trace::Kind::free, this);
  sc.arg("h", h);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return;
  Store::Sess& ss = it->second;
  if (ss.line >= 0) {  // a line still holds it (a release frees it first): the line leaves it
    const int u = ss.line;
    write_rows(u, nullptr);
    line_h[u] = kNoLine;
    for (int t = 0; t < nslots; ++t)
      if (unit_of[t] == u) mapped_upto[t] = -1, resv[t] = 0, resv_img[t] = 0;
  }
  free_lists(h);
  for (auto& sn : ss.snaps) give_nums(sn.second);
  give_nums(ss.end);
  while (!ss.qsnaps.empty()) qsnap_drop(ss, ss.qsnaps.begin()->first);
  qend_drop(ss);
  drop_images(h);  // its writes may still be queued: harmless, the file space is taken again only after them
  s.sess.erase(it);
}

// src's bookmarks up to upto are dst's too: the same numbers, shared by count (a fork's; immutable until one is written again).
void StoreCore::copy_snaps(int src, int dst, int upto) {
  store_trace::Scope sc(store_trace::Kind::copy_snaps, this);
  sc.arg("src", src).arg("dst", dst).arg("upto", upto);
  Store& s = store_of();
  const auto it = s.sess.find(src);
  if (it == s.sess.end() || src == dst) return;
  // out() is "anything of the session is out" (its tail too); under the imager a read-back that has nothing at or below `upto` to take is not made: no
  // collective, no line, no re-queue. Every rank holds the same state, so every rank skips together.
  if (it->second.out() && (!g.imager || rule(TestRule::kUnspillNoOpReturn) || unspill_left(src, upto) > 0)) {  // the bookmarks it shares, at or below `upto`: nothing of the base's tail comes back for it
    s.pinned.push_back(dst);
    unspill(src, 0, upto);
    s.pinned.pop_back();
  }
  // a fork shares the bookmarks that are whole and joins nothing: a split bookmark stays the base's own
  it->second.used = ++s.clock;
  s.pinned.push_back(src);
  Store::Sess& d = use_blocks(dst);
  s.pinned.pop_back();
  const size_t sb = snap_ibytes();
  for (auto i = it->second.snaps.begin(); i != it->second.snaps.upper_bound(upto); ++i) {  // shared by count
    const auto j = d.snaps.find(i->first);
    if (j != d.snaps.end()) give_nums(j->second), d.snaps.erase(j);
    if (const auto dd = d.dsnaps.find(i->first); dd != d.dsnaps.end()) img_drop(dd->second), d.dsnaps.erase(dd);
    if (i->second.empty()) continue;  // not back from the disk (no room): not shared
    Nums b;
    share_nums(i->second, i->second.size(), &b);
    d.snaps.emplace(i->first, std::move(b));
    if (const auto ds = it->second.dsnaps.find(i->first); ds != it->second.dsnaps.end())  // and its image
      ++s.drefs[ds->second], d.dsnaps[i->first] = ds->second;
  }
}

void StoreCore::drop_snap(int h, int pos) {
  store_trace::Scope sc(store_trace::Kind::drop_snap, this);
  sc.arg("h", h).arg("pos", pos);
  Store& s = store_of();
  const auto it = s.sess.find(h);
  if (it == s.sess.end()) return;
  Store::Sess& ss = it->second;
  ss.used = ++s.clock;
  if (const auto d = ss.dsnaps.find(pos); d != ss.dsnaps.end()) img_drop(d->second), ss.dsnaps.erase(d);
  const auto i = ss.snaps.find(pos);
  if (i == ss.snaps.end()) return;
  give_nums(i->second);
  qsnap_drop(ss, pos);
  ss.snaps.erase(i);
}
// ---- the store -------------------------------------------------------------------------------------------------------

StoreCore::StoreCore(const sgeom::StoreGeom& geom, StoreDev& device, chunks::Alloc* alloc)
    : g(geom), dev(device), calloc(alloc), rank(geom.rank), nslots(geom.nslots), nunits(geom.nunits), list_len(geom.list_len),
      max_ctx(geom.max_ctx) {
  std::copy(geom.unit_of, geom.unit_of + kMaxSlots, unit_of);
  std::copy(geom.slot_ctx, geom.slot_ctx + kMaxSlots, slot_ctx_);
  for (int s = 0; s < nslots; ++s) mapped_upto[s] = -1;
  for (int u = 0; u < kMaxUnits; ++u) line_h[u] = kNoLine;
}

Store& StoreCore::store_of() {
  if (!store_s) store_s = std::make_unique<Store>();
  return *store_s;
}

// session h (made if new) for an operation that needs its blocks: back from the disk tier first
Store::Sess& StoreCore::use_blocks(int h, int upto, bool bound_readback) {
  Store& s = store_of();
  if (const auto it = s.sess.find(h); it != s.sess.end()) {
    if (it->second.split()) join_whole(h, upto);
    const int bound = bound_readback && !rule(TestRule::kForkReadsTail) ? upto : INT32_MAX;
    if (it->second.out() && (!g.imager || rule(TestRule::kUnspillNoOpReturn) || unspill_left(h, bound) > 0)) unspill(h, 0, bound);  // nothing to take at or below `bound`: no return
  }
  return s.use(h);
}

// ---- lines: a slot's unit holds a session (its rows are the session's lists) ------------------------------------

// slot s's session: steps with no session named (tools, tests) get one of the unit's own, freed at release
Store::Sess& StoreCore::line_sess(int s) {
  Store& st_ = store_of();
  const int u = unit_of[s];
  if (line_h[u] == kNoLine) {
    line_h[u] = -1 - u;
    st_.sess[line_h[u]].line = u;
  }
  return st_.sess.at(line_h[u]);
}

// unit u's rows from session x's lists (the guard past their ends); the device waits first, so no queued copy of the
// mirror reads an entry being rewritten
void StoreCore::write_rows(int u, const Store::Sess* x) {
  if (x)
    for (int k = 0; k < kKvSlots; ++k)
      if (x->lists[k].size() > (size_t)list_len)
        die("model: kv source %d's list of %zu numbers is longer than a row (%d)", k, x->lists[k].size(), list_len);
  Nums rows[kKvSlots];  // the device's rows hold numbers; an entry only on the disk tier is the guard
  if (x)
    for (int k = 0; k < kKvSlots; ++k)
      for (const Ref c : x->lists[k]) rows[k].push_back(c.is_number() ? c.num() : 0);  // a slot is the guard too
  dev.rows_set(u, x ? rows : nullptr);
}

void StoreCore::pin(const std::vector<int>& h, const std::vector<int>& live_, const std::vector<int>& last_) {
  store_trace::Scope sc(store_trace::Kind::pin, this);
  sc.arg_v("pin", h).arg_v("live", live_).arg_v("last", last_);
  Store& s = store_of();
  s.pinned = h;
  s.live = live_;
  s.last = last_;
}

void StoreCore::set_factor(int h, int factor_) {
  store_trace::Scope sc(store_trace::Kind::set_factor, this);
  sc.arg("h", h).arg("factor", factor_);
  if (factor_ != 16 && factor_ != 32 && factor_ != 64) die("state: session %d tagged with factor %d", h, factor_);
  if (!store_s) return;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return;
  if (it->second.factor != factor_ && (it->second.saved > 0 || it->second.end_pos >= 0 || !it->second.snaps.empty()))
    die("state: session %d holds state of factor %d and is tagged %d (a session keeps its factor for life)", h,
        it->second.factor, factor_);
  it->second.factor = factor_;
}

void StoreCore::set_conv(int h, uint64_t conv) {
  if (!store_s) return;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return;
  if (it->second.conv && it->second.conv != conv)
    die("state: session %d belongs to conversation %llu and is told %llu (a session keeps its conversation for life)", h, (unsigned long long)it->second.conv, (unsigned long long)conv);
  it->second.conv = conv;
}

std::vector<int> StoreCore::take_evicted() {
  std::vector<int> v;
  if (store_s) v.swap(store_s->evicted);
  store_trace::evicted(v);
  return v;
}

// key's numbers back to the pool (key 0: every flight's). Reads of them are queued on the model's stream ahead of any
// later write, so the numbers can be taken again at once.
void StoreCore::img_free(int key) {
  store_trace::Scope sc(store_trace::Kind::img_free, this);
  sc.arg("key", key);
  if (!store_s || rule(TestRule::kImgFreeLeaks)) return;
  Store& s = *store_s;
  const auto give = [&](Nums& v) { give_nums(v); };
  if (key == 0) s.img.release_all(give);
  else s.img.release(key, give);
}

// The flight's leading numbers whose rows are all below row `below` back to the pool (a pulling read past them, img_rows.h trim). As at
// img_free, reads of them are queued on the model's stream ahead of any later write.
void StoreCore::img_trim(int key, size_t below) {
  store_trace::Scope sc(store_trace::Kind::img_trim, this);
  sc.arg("key", key).arg_u("below", below);
  if (!store_s) return;
  store_s->img.trim(key, below, [&](Nums& v) { give_nums(v); });
}

const imgrows::Ledger::Rows* StoreCore::img_find(int key) const { return store_s ? store_s->img.find(key) : nullptr; }
size_t StoreCore::img_numbers() const { return store_s ? store_s->img.numbers() : 0; }

// ---- the pool's cut and growth, and the numbers a window needs vacated ---------------------------------------------

// The numbers at or above `from` that hold a quarter slot, in a list or a split bookmark
static bool holds_slot_from(const Store::Sess& x, uint32_t from) {
  for (const Refs& l : x.lists)
    for (const Ref c : l)
      if (c.is_slot() && c.holder() >= from) return true;
  for (const auto& q : x.qsnaps)
    for (const Ref r : q.second)
      if (r.holder() >= from) return true;
  for (const Ref r : x.qend)
    if (r.holder() >= from) return true;
  return false;
}

// Makes the numbers at or above `from` free. What sits in the cut moves to free numbers below it: the bytes are copied on the device and
// every name of the number changes in the store's records (cache lists, bookmarks, the count, the image link, the flights' rows), the
// lines' rows are rewritten. Room below the cut is made first by the pool's ordinary eviction (least recently used stored conversations),
// so no conversation is evicted for where its pieces happen to sit. A move changes no content and no promise: a free number below the
// cut is taken for each number given back above it. 0: done; 1: nothing moved: a quarter number is in the cut (an idle holder's
// pieces go first), or no room could be made below it. Pieces already evicted stay evicted.
int StoreCore::vacate(uint32_t from) {
  store_trace::Scope sc(store_trace::Kind::vacate, this);
  sc.arg_u("from", from);
  Store& s = store_of();
  last_move = MoveInfo();
  last_vacate = VacateWhy();
  last_vacate.seq = ++vacates;
  // A busy answer says why: `kind` and what names it, kept for the server's line.
  const auto fail = [&](int kind, uint32_t number = 0, int handle = 0, int line = -1, uint32_t nrefs = 0, uint32_t nnames = 0) {
    last_vacate = VacateWhy();
    last_vacate.seq = vacates;
    last_vacate.kind = kind, last_vacate.from = from, last_vacate.number = number, last_vacate.handle = handle, last_vacate.line = line;
    last_vacate.refs = nrefs, last_vacate.names = nnames;
    return sc.ret(1);
  };
  if (fault_vacate_busy) return fail(VacateWhy::kNoName);  // a fault build's seam: a cut that cannot be made, as the window's test needs
  if (rule(TestRule::kNoMove)) {  // the wrong rule: a holder on a line, a pinned or a running one, or a flight's rows block the cut
    if (image_numbers_from(s.img, from)) return fail(VacateWhy::kBusyHolder);
    for (;;) {
      if (!calloc->first_taken_from(from)) return sc.ret(0);
      rules::VictimPick pick;
      bool busy = false;
      int busy_h = 0, busy_line = -1;
      for (const auto& [k, x] : s.sess) {
        if (!holds_from(x, from)) continue;
        if (rules::holder_busy({k, x.line, x.used}, s.pinned, s.live, s.last)) busy = true, busy_h = k, busy_line = x.line;
        else pick.offer(k, x.used, in(s.last, k));
      }
      const int victim = pick.victim;
      if (busy) return fail(VacateWhy::kBusyHolder, 0, busy_h, busy_line);
      if (victim < 0) return fail(VacateWhy::kVictimNone);
      if (!s.has_disk) {
        free_unwritten(victim);
      } else if (!evict_piece(victim, 0)) {
        return fail(VacateWhy::kVictimStuck, 0, victim);
      }
    }
  }
  // 2. quarter numbers in the cut (the served engine makes none): an idle holder gives its pieces up, a busy one answers 1
  for (;;) {
    rules::VictimPick pick;
    bool busy = false;
    int busy_h = 0, busy_line = -1;
    for (const auto& [k, x] : s.sess) {
      if (!holds_slot_from(x, from)) continue;
      if (rules::holder_busy({k, x.line, x.used}, s.pinned, s.live, s.last)) busy = true, busy_h = k, busy_line = x.line;
      else pick.offer(k, x.used, in(s.last, k));
    }
    if (pick.victim < 0 && !busy) break;
    if (busy || pick.victim < 0) return fail(VacateWhy::kQuarterBusy, 0, busy_h, busy_line);
    if (!s.has_disk) {
      free_unwritten(pick.victim);
    } else if (!evict_piece(pick.victim, 0)) {
      return fail(VacateWhy::kQuarterStuck, 0, pick.victim);
    }
  }
  // 3. the taken numbers in the cut, ascending
  Nums M;
  VacateWhy bad;  // why list_cut answered false
  const auto list_cut = [&]() -> bool {
    M.clear();
    for (uint32_t c = from; c < calloc->numbers(); ++c)
      if (calloc->taken(c)) M.push_back(c);
    for (const uint32_t c : M) {
      if (c >= refs.size() || !refs[c]) {
        bad = VacateWhy(), bad.kind = VacateWhy::kNoName, bad.number = c;
        return false;
      }
      if (s.slots.is_open(c)) {
        bad = VacateWhy(), bad.kind = VacateWhy::kQuarterNumber, bad.number = c, bad.refs = refs[c];
        return false;
      }
    }
    if (M.empty() || rule(TestRule::kMoveTrustsRefs)) return true;
    // Every name of every number in the cut is counted: the move renames lists, bookmarks and image rows only, so a number with a
    // name outside them (or fewer names than refs) would be freed while something still holds it.
    struct Named {
      uint32_t n = 0;
      int handle = 0, line = -1;
    };
    std::unordered_map<uint32_t, Named> names;
    names.reserve(M.size() * 2);
    for (const uint32_t c : M) names.emplace(c, Named());
    const auto name = [&](uint32_t c, int h, int line) {
      const auto it = names.find(c);
      if (it == names.end()) return;
      if (!it->second.n++) it->second.handle = h, it->second.line = line;
    };
    for (const auto& [h, x] : s.sess) {
      for (const Refs& l : x.lists)
        for (const Ref r : l)
          if (r.is_number()) name(r.num(), h, x.line);
      for (const auto& sn : x.snaps)
        for (const uint32_t c : sn.second) name(c, h, x.line);
      for (const uint32_t c : x.end) name(c, h, x.line);
    }
    s.img.each([&](int key, const imgrows::Ledger::Rows& r) {
      for (const uint32_t c : r.nums) name(c, key, -1);
    });
    for (const uint32_t c : M) {
      const Named& k = names.at(c);
      if (k.n != refs[c]) {
        bad = VacateWhy(), bad.kind = VacateWhy::kNames, bad.number = c, bad.handle = k.handle, bad.line = k.line;
        bad.refs = refs[c], bad.names = k.n;
        return false;
      }
    }
    return true;
  };
  if (!list_cut()) return fail(bad.kind, bad.number, bad.handle, bad.line, bad.refs, bad.names);
  if (M.empty()) return sc.ret(0);
  // 4. room below the cut: the pool's own eviction; nothing has moved when it cannot
  const double t_room = wall_s();
  while (calloc->free_below(from) < M.size()) {
    if (!evict_step(0)) {
      fail(VacateWhy::kNoRoom);
      last_vacate.taken = M.size(), last_vacate.free_below = calloc->free_below(from);
      return sc.ret(1);
    }
    ++last_move.evicted_steps;
    if (!list_cut()) return fail(bad.kind, bad.number, bad.handle, bad.line, bad.refs, bad.names);
    if (M.empty()) return sc.ret(0);
  }
  last_move.room_ms = 1e3 * (wall_s() - t_room);
  // 5. every stream of the device is idle before a number is read or written under another name
  const double t_wait = wall_s();
  dev.quiesce();
  last_move.wait_ms = 1e3 * (wall_s() - t_wait);
  // 6. the copies
  const double t_copy = wall_s();
  imgrows::Ledger::Map map;
  Nums targets;
  for (const uint32_t c : M) {
    uint32_t c2 = 0;
    bool was_ghost = false;
    if (!calloc->take_below(from, &c2, &was_ghost)) die("model: no free number below %u for a move of %zu numbers", from, M.size());
    last_move.ghost_targets += was_ghost;
    if (refs.size() < calloc->numbers()) refs.resize(calloc->numbers(), 0);
    if (s.ndisk.size() < calloc->numbers()) s.ndisk.resize(calloc->numbers(), Pool::kNone);
    if (s.twin_s.size() < calloc->numbers()) s.twin_s.resize(calloc->numbers(), 0);
    refs[c2] = 1;
    cut_twin(c2);
    bool skip_copy = false;
    if (move_skip == 1 || (move_skip == 2 && (moved_total > 0 || s.img.holds(c)))) skip_copy = true;  // the fault seam: a copy never queued
    if (!skip_copy) dev.copy_entries(c2, c, sgeom::kChunkEntries);
    refs[c2] = refs[c];
    const size_t off = c < s.ndisk.size() ? s.ndisk[c] : Pool::kNone;
    if (off != Pool::kNone && !rule(TestRule::kMoveDropsLink)) {  // before any cut of c: the image stays this content's
      s.ndisk[c2] = off;
      s.dnum[off] = c2;
      s.ndisk[c] = Pool::kNone;
    }
    map[c] = c2;
    targets.push_back(c2);
  }
  // 7. every name of a moved number
  std::set<int> renamed_lines;
  std::set<uint32_t> counted, counted_run;  // counted_run: numbers of a line whose slot holds a reservation (a request in flight, in a run or between two)
  std::vector<char> flying(nunits > 0 ? nunits : 1, 0);  // by line: some slot of it holds a reservation
  for (int sl = 0; sl < nslots; ++sl)
    if (resv[sl] > 0 && unit_of[sl] >= 0 && unit_of[sl] < (int)flying.size()) flying[unit_of[sl]] = 1;
  std::set<uint32_t> once;  // kMoveOneHolder: a shared number is renamed in the first list that names it only
  const auto count = [&](uint32_t c, uint64_t MoveInfo::*kind) {
    if (counted.insert(c).second) ++(last_move.*kind);
  };
  for (auto& [h, x] : s.sess) {
    for (Refs& l : x.lists)
      for (Ref& r : l) {
        if (!r.is_number()) continue;
        const auto it = map.find(r.num());
        if (it == map.end()) continue;
        if (rule(TestRule::kMoveOneHolder) && !once.insert(it->first).second) continue;
        count(it->first, x.line >= 0 ? &MoveInfo::on_lines : &MoveInfo::stored);
        if (x.line >= 0 && (rule(TestRule::kMoveRunningFromLive) ? in(s.live, h) : (x.line < (int)flying.size() && flying[x.line])) && counted_run.insert(it->first).second) ++last_move.running;
        r = Ref(it->second);
        if (x.line >= 0) renamed_lines.insert(h);
      }
    for (auto& sn : x.snaps)
      for (uint32_t& c : sn.second)
        if (const auto it = map.find(c); it != map.end()) count(c, &MoveInfo::bookmarks), c = it->second;
    for (uint32_t& c : x.end)
      if (const auto it = map.find(c); it != map.end()) count(c, &MoveInfo::bookmarks), c = it->second;
  }
  if (!rule(TestRule::kMoveSkipsLedger)) last_move.image_rows = s.img.repoint(map);
  // 8. the copies are done before a row or a freed number changes
  dev.sync();
  last_move.copy_ms = 1e3 * (wall_s() - t_copy);
  // 9. the check
  if (move_check) {
    const double t_check = wall_s();
    last_move.differ = dev.moved_differ(M, targets);
    last_move.check_ms = 1e3 * (wall_s() - t_check);
    std::printf("rank %d: move check: %zu numbers, %zu differ\n", rank, M.size(), last_move.differ);
    std::fflush(stdout);
    if (last_move.differ && !move_fault) die("model: a moved number differs from its copy on rank %d (%zu of %zu)", rank, last_move.differ, M.size());
  }
  // 10. the old numbers go back by hand (give_nums would erase dnum[off], now the new number's)
  const double t_rows = wall_s();
  for (const uint32_t c : M) {
    cut_twin(c);
    refs[c] = 0;
    if (g.poison) dev.fill(c, 0xFD);
    calloc->give(c);
  }
  if (!rule(TestRule::kMoveKeepsRows))
    for (const int h : renamed_lines) write_rows(s.sess.at(h).line, &s.sess.at(h));
  last_move.rows_ms = 1e3 * (wall_s() - t_rows);
  // 11.
  last_move.numbers = M.size();
  moved_total += M.size();
  return sc.ret(0);
}

int64_t StoreCore::unheld() const {
  return rules::unheld_sum(nslots, [&](int s) { return resv[s]; }, [&](int s) { return held(s); }, [&](int s) { return resv_img[s]; });
}

bool StoreCore::quarter_from(uint32_t top) const { return store_s && !store_s->slots.open_from(top).empty(); }

bool StoreCore::take_free(size_t removed, uint32_t top) const {
  if (rule(TestRule::kNoMove)) return !calloc->first_taken_from(top) && (!store_s || image_numbers_from(store_s->img, top) == 0);  // the reading that waited for the top to be clear
  return !quarter_from(top) && rules::window_room((int64_t)calloc->free(), (int64_t)removed, unheld());
}

bool StoreCore::make_room(size_t removed) {
  store_trace::Scope sc(store_trace::Kind::make_room, this);
  sc.arg_u("removed", removed);
  const int64_t unheld_n = unheld();
  // The take may count cache at rest that has no SSD copy yet (the row set's policy does). What it lacks of free numbers and of cache that
  // eviction gives without a write is copied first, in one pass with one wait of the image stream (clean_some), so the steps below evict by
  // bookkeeping. Without it each plain piece is imaged and waited for by itself (evict_step's fallback): thousands of waits for a set of 23 groups.
  if (g.imager && store_s && store_s->has_disk && !rule(TestRule::kTakeCopiesByPiece)) {
    std::vector<int> keep = store_s->pinned;
    keep.insert(keep.end(), store_s->live.begin(), store_s->live.end());
    const int64_t lack = (int64_t)removed + unheld_n - (int64_t)calloc->free() - (int64_t)giveable_count(keep, {}, true);
    if (lack > 0) clean_some((int)std::min<int64_t>(lack, 1 << 20));
  }
  while (!rules::window_room((int64_t)calloc->free(), (int64_t)removed, unheld_n))
    if (!evict_step(0)) return sc.ret(false);
  return sc.ret(true);
}

void StoreCore::alloc_shrink(size_t top) {
  store_trace::Scope sc(store_trace::Kind::alloc_shrink, this);
  sc.arg_u("top", top);
  if (!calloc->first_taken_from((uint32_t)top))
    for (const uint32_t gh : calloc->ghosts_from((uint32_t)top)) cut_twin(gh);  // a ghost above the cut leaves with its number
  if (!calloc->shrink((uint32_t)top)) die("model: the pool's numbers %zu.. are not all free after vacating them", top);
}

void StoreCore::alloc_grow(size_t nums) {
  store_trace::Scope sc(store_trace::Kind::alloc_grow, this);
  sc.arg_u("numbers", nums);
  calloc->grow((uint32_t)nums);
}

StoreCore::Holders StoreCore::holders_from(uint32_t from) const {
  Holders h;
  if (!store_s) return h;
  for (const auto& [k, x] : store_s->sess)
    if (holds_from(x, from)) h.holders.push_back({k, x.line, k <= 0});
  h.image_numbers = (int64_t)image_numbers_from(store_s->img, from, &h.image_flights);
  return h;
}

// ---- reads -----------------------------------------------------------------------------------------------------------

std::vector<std::pair<int, int>> StoreCore::snap_numbers(int h) const {
  std::vector<std::pair<int, int>> v;
  if (!store_s) return v;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return v;
  for (const auto& sn : it->second.snaps) v.emplace_back(sn.first, (int)sn.second.size());
  return v;
}

void StoreCore::list_numbers(int h, int upto, int* in_pool, int* on_disk) const {
  int split = 0;
  list_numbers(h, upto, in_pool, on_disk, &split);
}

void StoreCore::list_numbers(int h, int upto, int* in_pool, int* on_disk, int* split) const {
  *in_pool = *on_disk = *split = 0;
  if (!store_s) return;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return;
  for (int k = 0; k < kKvSlots; ++k) {
    const Refs& l = it->second.lists[k];
    for (size_t i = 0; i < l.size() && ent_pos(k, (int)i) < upto; ++i) ++(l[i].is_slot() ? *split : l[i] ? *in_pool : *on_disk);
  }
}

size_t StoreCore::restore_chunks(int h) const {  // the numbers reading h's pieces on the disk tier back takes
  if (!store_s) return 0;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return 0;
  const Store::Sess& ss = it->second;
  size_t n = 0;
  for (const Refs& l : ss.lists)
    for (const Ref c : l) n += c.on_ssd();
  for (const auto& sn : ss.snaps) n += sn.second.empty() ? bk_nums(snap_bytes()) : 0;
  return n + ((ss.end.empty() && (ss.dend != Pool::kNone || !ss.qend.empty())) ? bk_nums(end_bytes()) : 0);
}

StoreCore::Chunks StoreCore::chunks() const {  // the chunk pool: numbers in all, held by the sessions no line holds
  Chunks c;
  if (!calloc || !store_s) return c;
  c.total = calloc->total();
  for (const auto& kv : store_s->sess)
    if (kv.first > 0 && kv.second.line < 0) c.mapped += kv.second.numbers();
  c.live_bytes = c.mapped * chunk_image();
  return c;
}

int StoreCore::bookmark_numbers(int snaps) const {
  if (snaps <= 0) return 0;
  return (int)((size_t)snaps * bk_nums(snap_bytes()));
}

// Numbers a copy on write at position `pos` takes: with h_own == h_src, own_tail's count (every list's numbers from the
// cut's chunk on that another list or bookmark also names, one fresh number each); with h_own another session (a fork of
// h_src at pos), one number per list for the partial chunk at pos. Reads the store's records only (the same on every rank).
int StoreCore::cow_numbers(int h_src, int h_own, int pos) const {
  if (!store_s) return 0;
  const auto it = store_s->sess.find(h_src);
  if (it == store_s->sess.end()) return 0;
  const Store::Sess& x = it->second;
  int n = 0;
  for (int k = 0; k < kKvSlots; ++k) {
    const int e = std::max(0, pos) / (k < 3 ? 2 : 1);
    if (h_own != h_src) {
      n += (e & (attn::kChunkEntries - 1)) != 0;
      continue;
    }
    for (size_t i = (size_t)(e >> attn::kChunkShift); i < x.lists[k].size(); ++i) {
      const Ref c = x.lists[k][i];
      n += c && c.v < refs.size() && refs[c.num()] >= 2;
    }
  }
  return n;
}

std::vector<int> StoreCore::sessions() const {
  std::vector<int> v;
  if (store_s)
    for (const auto& kv : store_s->sess)
      if (kv.first > 0) v.push_back(kv.first);  // not a unit's own (tools' steps)
  return v;
}

int StoreCore::factor(int h) const {
  if (!store_s) return 16;
  const auto it = store_s->sess.find(h);
  return it == store_s->sess.end() ? 16 : it->second.factor;
}

StoreCore::Info StoreCore::info(int h) const {
  Info r;
  if (!store_s) return r;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return r;
  const Store::Sess& ss = it->second;
  r.saved = ss.saved;
  r.split = ss.split();
  r.slots = (int)(ss.slot_entries() + ss.bookmark_slots());
  r.on_disk = ss.out();
  r.restart = restart_of(ss.saved, ss.end_pos, ss.snaps);  // its pieces in the pool or on the disk
  r.end_pos = ss.end_pos;
  for (const auto& sn : ss.snaps) r.snaps.push_back(sn.first);
  r.bytes = ss.numbers() * chunk_image() + ss.slot_entries() * sgeom::kQuarterBytes;
  const auto blocks_bytes = [&](size_t o) {  // an image's blocks, in bytes
    std::vector<size_t> b;
    image_blocks(o, &b);
    return b.size() * BlockPool::kBlock;
  };
  for (const auto& d : ss.dl)
    for (const size_t o : d) r.disk_bytes += o != Pool::kNone ? blocks_bytes(o) : 0;
  for (const auto& d : ss.dsnaps) r.disk_bytes += blocks_bytes(d.second);
  r.disk_bytes += ss.dend != Pool::kNone ? blocks_bytes(ss.dend) : 0;
  return r;
}

DiskScan StoreCore::disk_scan() const { return store_s ? store_s->scan : DiskScan(); }
uint64_t StoreCore::next_handle() const { return store_s ? store_s->next_handle : 1; }
size_t StoreCore::disk_capacity() const { return store_s && store_s->has_disk ? store_s->dpool.size() : 0; }
size_t StoreCore::disk_bytes() const { return store_s ? store_s->dbytes : 0; }
std::string StoreCore::disk_path() { return store_s && store_s->has_disk ? dev.disk_path() : ""; }
void StoreCore::join_plan(int h, int upto, int* back, int* exch) const {
  *back = *exch = 0;
  if (!store_s) return;
  const auto it = store_s->sess.find(h);
  if (it == store_s->sess.end()) return;
  const Store& s = *store_s;
  for (int k = 0; k < kKvSlots; ++k)
    for (size_t i = 0; i < it->second.lists[k].size() && ent_pos(k, (int)i) < upto; ++i) {
      const Ref r = it->second.lists[k][i];
      if (!r.is_slot()) continue;
      const auto tw = s.twin_c.find(r.slot_of());
      const bool linked = tw != s.twin_c.end() && tw->second < s.twin_s.size() && s.twin_s[tw->second] == r.slot_of();
      ++(linked && (calloc->is_ghost(tw->second) || (calloc->taken(tw->second) && refs[tw->second] >= 1)) ? *back : *exch);
    }
  for (const auto& q : it->second.qsnaps) *exch += q.first <= upto;
  *exch += !it->second.qend.empty() && it->second.end_pos <= upto;
  if (g.imager)  // an entry only on the SSD whose block is still a ghost of its image comes back at the taken-back rate (no read, no exchange)
    for (int k = 0; k < kKvSlots; ++k)
      for (size_t i = 0; i < it->second.lists[k].size() && ent_pos(k, (int)i) < upto; ++i) {
        if (it->second.lists[k][i] || i >= it->second.dl[k].size() || it->second.dl[k][i] == Pool::kNone) continue;
        const auto d = s.dnum.find(it->second.dl[k][i]);
        if (d != s.dnum.end() && link_proven(d->second, it->second.dl[k][i]) && calloc->is_ghost(d->second)) ++*back;
      }
}

StoreCore::SplitView StoreCore::split_view() const {
  SplitView v;
  if (!store_s) return v;
  for (const auto& [k, ss] : store_s->sess)
    if (k > 0 && ss.split()) ++v.conv_split;
  v.quarter_slots = store_s->slots.used(), v.quarter_numbers = store_s->slots.open_numbers();
  v.ghost_numbers = calloc ? calloc->ghosts() : 0;
  return v;
}
bool StoreCore::split_can_open() const {
  if (!store_s || !calloc) return false;
  return store_s->slots.has_room() || calloc->free_below_zone() > 0;
}
uint64_t StoreCore::version() const { return store_s ? store_s->ver : 0; }

StoreCore::TierStats StoreCore::tier_stats() const {
  TierStats t;
  t.spills = tier.spills, t.spill_bytes = tier.spill_bytes, t.restores = tier.restores, t.restore_bytes = tier.restore_bytes;
  t.restored_pos = tier.restored_pos, t.wait_ns = tier.wait_ns, t.wait_max_ns = tier.wait_max_ns;
  if (const Store* s = store_s.get()) {
    t.store_cap = calloc ? calloc->total() * chunk_image() : 0, t.store_used = chunks().live_bytes;  // one pool: the lines and the sessions kept
    for (const auto& kv : s->sess)
      if (kv.first > 0) ++(kv.second.out() ? t.on_disk : t.resident);
    if (s->has_disk) t.disk_cap = s->dpool.size(), t.disk_used = s->dbytes + (s->dpool.blocks() - s->dpool.image_blocks()) * BlockPool::kBlock;  // the file's bytes not free: its header's block too
  }
  return t;
}

StoreCore::PoolStats StoreCore::pool_stats() const {
  PoolStats p;
  if (!calloc) return p;
  p.numbers = calloc->total(), p.free = calloc->free(), p.held = calloc->held(), p.number_bytes = chunk_image();
  for (const uint32_t r : refs) p.shared += r > 1;
  for (int s = 0; s < nslots; ++s) p.reserved += (uint64_t)std::max(0, resv[s] - held(s)) + (uint64_t)resv_img[s];
  p.image_numbers = img_numbers();
  if (const Store* st = store_s.get())
    for (const auto& [k, ss] : st->sess) {
      if (k <= 0) continue;  // a line's own session (tools, tests)
      // a stored conversation with pieces only on the SSD and numbers still held is a class of its own: its numbers are in the pool
      const bool partly = ss.line < 0 && ss.out() && ss.in_pool() > 0 && !rule(TestRule::kPartlyAsDisk);
      ++(ss.line >= 0 ? p.on_lines : partly ? p.partly : ss.out() ? p.on_disk : p.in_memory);
      bool sh = false;
      for (const Refs& l : ss.lists)
        for (const Ref c : l) sh = sh || (c.is_number() && refs[c.num()] > 1);
      p.sharing += sh;
      if (!st->has_disk) continue;
      // its copies: what image_todo would still queue or has queued and not settled has none yet
      bool with = false, without = false;
      for (int kk = 0; kk < kKvSlots; ++kk)
        for (size_t i = 0; i < ss.lists[kk].size(); ++i) {
          const Ref r = ss.lists[kk][i];
          if (r.on_ssd() || entry_image(ss, kk, i) != Pool::kNone || (r.is_number() && r.num() < st->ndisk.size() && st->ndisk[r.num()] != Pool::kNone)) with = true;
          else if (written_entries(ss, kk, i) > 0) without = true;
        }
      for (const auto& [pos, b] : ss.snaps) {
        if (ss.dsnaps.count(pos)) with = true;
        else if ((!b.empty() || ss.qsnaps.count(pos)) && snap_usable(pos, ss.saved)) without = true;
      }
      if (ss.dend != Pool::kNone) with = true;
      else if ((!ss.end.empty() || !ss.qend.empty()) && end_usable(ss.end_pos, ss.saved)) without = true;
      p.written += with && !without, p.partly_written += with && without;
    }
  return p;
}

// The held numbers by kind (store_core.h HeldKind): one walk over the sessions, the bookmarks and the flights' rows, then one over the
// taken numbers. A line is running when some slot of its unit holds a reservation (a request in flight, in a run or between two).
StoreCore::HeldKinds StoreCore::held_kinds() const {
  HeldKinds hk;
  const Store* st = store_s.get();
  if (!calloc || !st) return hk;
  const uint32_t n = calloc->numbers();
  std::vector<uint8_t> first(n, kHkOther);  // the kind of the first name of each number
  std::vector<uint32_t> names(n, 0);
  const auto name = [&](uint32_t c, HeldKind k) {
    if (c >= n) return;
    if (!names[c]++) first[c] = (uint8_t)k;
  };
  std::vector<char> flying(nunits > 0 ? nunits : 1, 0);
  for (int sl = 0; sl < nslots; ++sl)
    if (resv[sl] > 0 && unit_of[sl] >= 0 && unit_of[sl] < (int)flying.size()) flying[unit_of[sl]] = 1;
  for (const auto& [h, x] : st->sess) {
    const bool running = x.line >= 0 && (rule(TestRule::kHeldByLive) ? in(st->live, h) : x.line < (int)flying.size() && flying[x.line]);
    for (int k = 0; k < kKvSlots; ++k)
      for (size_t i = 0; i < x.lists[k].size(); ++i) {
        const Ref r = x.lists[k][i];
        if (!r.is_number()) continue;
        HeldKind kind;
        if (running) kind = kHkRunning;  // a request in flight writes past its saved mark as it goes: its line's numbers are its own
        else if (written_entries(x, k, i) <= 0 && !rule(TestRule::kHeldUnwrittenOnLine)) kind = kHkUnwritten;
        else if (x.line >= 0) kind = kHkIdle;
        else kind = i < x.dl[k].size() && x.dl[k][i] != Pool::kNone ? kHkWithImage : kHkWithoutImage;
        name(r.num(), kind);
      }
    for (const auto& sn : x.snaps)
      for (const uint32_t c : sn.second) name(c, kHkBookmarks);
    for (const uint32_t c : x.end) name(c, kHkBookmarks);
  }
  st->img.each([&](int, const imgrows::Ledger::Rows& r) {
    for (const uint32_t c : r.nums) name(c, kHkImageRows);
  });
  const uint32_t zone = calloc->zone();
  hk.zone_from = zone == chunks::Alloc::kNoZone ? 0 : zone;
  for (uint32_t c = 1; c < n; ++c) {
    if (!calloc->taken(c)) continue;
    const HeldKind kind = names[c] == 0 ? kHkOther : names[c] > 1 && !rule(TestRule::kHeldSharedByFirst) ? kHkShared : (HeldKind)first[c];
    ++hk.all[kind];
    if (zone != chunks::Alloc::kNoZone && (c >= zone || rule(TestRule::kHeldZoneIgnored))) ++hk.zone[kind];
  }
  return hk;
}

// A hash of the state every rank must hold alike (sessions with their lists, bookmarks and images, the numbers' counts and
// images and the save number, the reservations, the evict-last list, the pool's lending): compared across the ranks' logs under DSGB10_STORE_CHECK=1.
uint64_t StoreCore::digest(const Outside& o) const {
  uint64_t h = 1469598103934665603ull;
  const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  if (store_s) {
    const Store& s = *store_s;
    for (const auto& [k, x] : s.sess) {
      mix((uint64_t)(uint32_t)k), mix((uint64_t)(uint32_t)x.line), mix((uint64_t)(uint32_t)x.saved), mix((uint64_t)(uint32_t)x.end_pos);
      if (x.conv) mix(x.conv);  // the front end's id, where given (the store check shows a rank that was not told)
      for (int a = 0; a < kKvSlots; ++a) {
        mix(x.lists[a].size());
        for (const Ref c : x.lists[a]) mix(c.v);
        for (const size_t o2 : x.dl[a]) mix(o2);
      }
      for (const auto& [pos, b] : x.snaps) {
        mix((uint64_t)(uint32_t)pos), mix(b.size());
        for (const uint32_t c : b) mix(c);
      }
      for (const auto& [pos, o2] : x.dsnaps) mix((uint64_t)(uint32_t)pos), mix(o2);
      for (const uint32_t c : x.end) mix(c);
      for (const auto& q : x.qsnaps) {
        mix((uint64_t)(uint32_t)q.first | 1ull << 40);
        for (const Ref r : q.second) mix(r.v);
      }
      for (const Ref r : x.qend) mix(r.v | 1ull << 41);
      mix(x.dend);
    }
    for (const size_t o2 : s.ndisk) mix(o2);
    if (s.save_next > 1) mix(s.save_next);  // the save number every rank is at: none until an image is written
    if (!s.jobs.empty() || !s.bk_ghost.empty()) {  // the imager's queue and the bookmarks' ghost groups: nothing is mixed while none exists
      mix(s.img_seq);
      for (const Store::ImgJob& j : s.jobs) mix(j.id), mix(j.seq), mix(j.off), mix((uint64_t)(uint32_t)j.h);
      for (const auto& [off, grp] : s.bk_ghost) {
        mix(off);
        for (const uint32_t c : grp) mix(c);
      }
    }
    for (const int k : s.last) mix((uint64_t)(uint32_t)k);
  }
  for (const uint32_t r : refs) mix(r);
  // the pool's lending: the groups out of it (the windows' and the Engram cache's), those owed, the pool's size before any
  // left, the cache's own groups and the phase of its change
  mix(o.groups), mix(o.owed), mix(o.n0);
  mix(o.cur_groups), mix(o.phase);
  for (int i = 2; i < 16; ++i)
    if (o.tenant_groups[i] || o.tenant_pending[i]) mix((uint64_t)i), mix(o.tenant_groups[i]), mix(o.tenant_pending[i]);
  if (calloc) mix((uint64_t)calloc->numbers());
  if (calloc && calloc->split_digest()) mix(calloc->split_digest());  // ghosts and the lend zone: nothing is mixed while none exists
  if (store_s && store_s->slots.digest()) mix(store_s->slots.digest());
  for (int t = 0; t < nslots; ++t) mix((uint64_t)(uint32_t)resv[t]), mix((uint64_t)(uint32_t)resv_img[t]);
  if (store_s)
    store_s->img.each([&](int key, const imgrows::Ledger::Rows& r) {
      mix((uint64_t)(uint32_t)key), mix(r.rows);
      for (const uint32_t c : r.nums) mix(c);
    });
  return h;
}

// The wide digest: the digest, then what it leaves out and a replay must reproduce: the allocator's state, the clock and version,
// the disk tier's bytes, free ranges, image references and holders, the named and retired images, the kept and loaded generations,
// every session's use, factor and kept flag, the pinned and live lists, and every unit's session and slot's mapped position. Not the
// evicted list (only rank 0's server empties it), nor a write sequence, a time or a counter.
uint64_t StoreCore::wide_digest(uint64_t today) const {
  store_trace::Mixer x;
  x.mix(today);
  if (calloc) x.mix(calloc->digest()), x.mix(calloc->numbers()), x.mix(calloc->free());
  else x.mix(0), x.mix(0), x.mix(0);
  for (int t = 0; t < nslots; ++t) x.mix_i(mapped_upto[t]);
  for (int u = 0; u < nunits; ++u) x.mix_i(line_h[u]);
  if (!store_s) return x.h;
  const Store& s = *store_s;
  x.mix(s.clock), x.mix(s.ver), x.mix(s.dbytes);
  for (const auto& [k, e] : s.sess) x.mix_i(k), x.mix(e.used), x.mix_i(e.factor), x.mix(e.kept);
  x.mix(s.drefs.size());
  for (const auto& [off, n] : s.drefs) x.mix(off), x.mix(n);
  x.mix(s.dnum.size());
  for (const auto& [off, c] : s.dnum) x.mix(off), x.mix(c);
  x.mix(s.dpool.size()), x.mix(s.dpool.free_blocks()), x.mix(0), x.mix(s.dpool.fingerprint());  // the 0 was the retired blocks (none any more): it stays so that recorded traces replay
  x.mix(s.save_next), x.mix(s.dsave.size());
  for (const auto& [off, sv] : s.dsave) x.mix(off), x.mix(sv);
  for (const auto& [h, e] : s.sess)
    if (e.conv) x.mix_i(h), x.mix(e.conv);  // the front end's ids, where given
  x.mix(s.tail.size());
  for (const auto& [off, t] : s.tail) {
    x.mix(off);
    for (const size_t b : t) x.mix(b);
  }
  x.mix(s.pinned.size());
  for (const int k : s.pinned) x.mix_i(k);
  x.mix(s.live.size());
  for (const int k : s.live) x.mix_i(k);
  if (s.slots.digest() || !s.twin_c.empty() || !s.slot_disk.empty() || s.ghost_seq) {  // the split's links, only once there is one
    x.mix(s.ghost_seq), x.mix(s.twin_c.size());
    for (const auto& [sl, c] : s.twin_c) x.mix(sl), x.mix(c);
    x.mix(s.slot_disk.size());
    for (const auto& [sl, off] : s.slot_disk) x.mix(sl), x.mix(off);
    x.mix(s.slot_written.size());
    for (const auto& [sl, w] : s.slot_written) x.mix(sl), x.mix_i(w);
  }
  return x.h;
}

namespace {

void trace_snapshot(const void* ctx, store_trace::Snapshot* o) {
  const StoreCore& c = *static_cast<const StoreCore*>(ctx);
  const StoreCore::Outside out = c.outside();
  o->digest = c.digest(out);
  o->wide = c.wide_digest(o->digest);
  o->out[0] = out.groups, o->out[1] = out.owed, o->out[2] = out.n0, o->out[3] = out.cur_groups, o->out[4] = out.phase;
  o->out[5] = c.calloc ? (uint64_t)c.calloc->numbers() : 0;
  o->free_numbers = c.calloc ? c.calloc->free() : 0;
  o->numbers = o->out[5];
  if (c.calloc && c.calloc->zone() != chunks::Alloc::kNoZone) o->has_zone = true, o->zone = c.calloc->zone();
  for (int i = 2; i < 16; ++i) o->tenant_groups[i] = out.tenant_groups[i], o->tenant_pending[i] = out.tenant_pending[i];
}

[[maybe_unused]] const bool g_trace_registered = (store_trace::set_snapshot(&trace_snapshot), true);

std::string ints(const int* v, int n) {
  std::string o;
  for (int i = 0; i < n; ++i) o += (i ? "," : "") + std::to_string(v[i]);
  return o;
}

}  // namespace

void StoreCore::trace_open() {
  store_trace::Writer* w = store_trace::g_w;
  if (!w || w->is_open()) return;
  char g1[400];
  std::snprintf(g1, sizeof g1,
                "rank=%d nslots=%d nunits=%d list_len=%d max_ctx=%lld image=%zu snap=%zu end=%zu spec=%d poison=%d host_ring=%d split=%d imager=%d mark=%d end_own=%d reserve=%d reserve_floor=%d", rank,
                nslots, nunits, list_len, (long long)max_ctx, chunk_image(), snap_bytes(), end_bytes(), g.spec ? 1 : 0, g.poison ? 1 : 0,
                g.has_ring ? 1 : 0, g.split ? 1 : 0, g.imager ? 1 : 0, g.mark ? 1 : 0, g.end_own ? 1 : 0, g.reserve_pct, g.reserve_floor);
  const std::string g2 = "unit_of=" + ints(unit_of, nslots) + " slot_ctx=" + ints(slot_ctx_, nslots);
  w->open(rank, g1, g2, calloc ? calloc->numbers() : 0, store_s && store_s->has_disk ? dev.disk_size() : 0);
}

}  // namespace model::detail
