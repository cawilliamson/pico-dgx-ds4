// Stored image results in the store (store_core.h result_*; host only, over the fake device): file space from the tier's blocks, the one clock with the
// conversations (the oldest goes first, a held entry never), a smaller file, a start's scan, and a kill and start through a real file.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "model/disk_file.h"
#include "model/result_io.h"
#include "model/store_core.h"
#include "model/tests/store_fake.h"
#include "model/tests/tmp_dirs.h"

using namespace model;
using namespace model::detail;
namespace ir = model::imgres;
namespace bh = model::blockhead;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) ++g_fail, std::printf("FAIL %s\n", what.c_str());
  else std::printf("ok   %s\n", what.c_str());
}

static ir::Key key_of(int seed, uint16_t nh = 39, uint16_t nw = 39, uint8_t low = 0) {
  ir::Key k;
  for (int i = 0; i < 32; ++i) k.sha[(size_t)i] = (uint8_t)(seed * 7 + i);
  k.nh = nh, k.nw = nw, k.low = low;
  const uint64_t lh = (nh + 2u) / 3, lw = (nw + 2u) / 3;
  k.rows = (uint32_t)(lh * (lw + 1) + 2);
  return k;
}

struct Rig {
  FakeDev dev;
  chunks::Alloc alloc{64};
  sgeom::StoreGeom g;
  std::unique_ptr<StoreCore> core;
  std::string dir = tmpdirs::make("/tmp/imgresstore-XXXXXX");
  explicit Rig(size_t blocks, bool ring = false, int reserve_floor = 0) {
    g.nslots = g.nunits = 1;
    g.list_len = 48, g.max_ctx = 262144;
    g.unit_of[0] = 0, g.slot_ctx[0] = g.max_ctx;
    g.image_bytes = 2916352, g.snap_bytes = 2906112, g.end_bytes = 6074368;
    g.has_ring = ring;
    g.reserve_floor = reserve_floor, g.reserve_pct = reserve_floor ? 10 : 0;
    core = std::make_unique<StoreCore>(g, dev, &alloc);
    core->store_of();
    dev.read_ok = [c = core.get()](size_t) { return true; };
    core->disk(dir + "/rank0", (blocks + 1) * BlockPool::kBlock, 512 << 20, false, 7);  // plus the header's block
  }
  size_t free_blocks() { return core->store_of().dpool.free_blocks(); }
  // an entry begun, made ready (its write queued)
  bool put(const ir::Key& k) {
    const StoreCore::ResultPlan p = core->result_begin(k);
    if (p.ok) core->result_ready(k);
    return p.ok;
  }
};

static void test_take_and_find() {
  Rig r(12);
  check(r.free_blocks() == 12, "a file of 12 blocks after the header's has 12 free");
  const ir::Key a = key_of(1), b = key_of(2);
  const StoreCore::ResultPlan pa = r.core->result_begin(a);
  check(pa.ok && pa.blocks.size() == 1 && pa.save >= 1 && r.free_blocks() == 11, "an entry takes its block");
  check(r.core->result_find(a) == nullptr && r.core->result_peek(a) != nullptr, "and nothing finds it until its write is queued");
  r.core->result_ready(a);
  check(r.core->result_find(a) != nullptr && r.core->result_find(b) == nullptr, "then a look-up finds it and no other");
  check(!r.core->result_begin(a).ok && r.free_blocks() == 11, "an entry already there is not begun again");
  const StoreCore::ResultPlan pb = r.core->result_begin(b);
  check(pb.ok && pb.save > pa.save && pb.used > pa.used && pb.blocks[0] != pa.blocks[0], "saves and use numbers only go up; blocks are not shared");
  const ir::Key big = key_of(3, 74, 74);
  const size_t nb = ir::blocks_for(big.rows);
  check(nb >= 2, "the 74 x 74 image takes more than one block");
  const StoreCore::ResultPlan pc = r.core->result_begin(big);
  check(pc.ok && pc.blocks.size() == nb && r.free_blocks() == 12 - 2 - nb, "a larger entry takes as many blocks as its rows need");
  r.core->result_drop(big);
  check(r.core->result_peek(big) == nullptr && r.free_blocks() == 12 - 2, "a drop gives them all back");
}

static void test_victims() {
  Rig r(6);
  std::vector<ir::Key> k;
  for (int i = 0; i < 6; ++i) k.push_back(key_of(10 + i));
  for (const ir::Key& x : k) check(r.put(x), "entry " + std::to_string(&x - &k[0]) + " fits");
  check(r.free_blocks() == 0, "the file is full");
  // a hit on entry 0: it is the youngest now
  r.core->result_use(k[0]);
  r.core->result_release(k[0], true);
  check(r.put(key_of(20)), "a new entry fits in a full file: the oldest goes");
  check(r.core->result_peek(k[1]) == nullptr && r.core->result_peek(k[0]) != nullptr, "the oldest by use number (entry 1) went, the one just read (entry 0) stayed");
  check(r.core->res_counts.dropped_for_room == 1, "one dropped for room");
  // a held entry is never a victim
  r.core->result_use(k[2]);
  check(r.put(key_of(21)) && r.core->result_peek(k[2]) != nullptr && r.core->result_peek(k[3]) == nullptr, "an entry being loaded is passed over; the next oldest goes");
  // with everything held, a take finds no room and holds nothing
  for (const ir::Key& x : {k[0], k[4], k[5], key_of(20), key_of(21)}) r.core->result_use(x);
  const size_t free_before = r.free_blocks();
  check(!r.put(key_of(22)) && r.free_blocks() == free_before && r.core->result_peek(key_of(22)) == nullptr, "when every entry is held, the take is refused and nothing is left held");
  check(r.core->res_counts.refused >= 1, "and counted");
  // a load that disagreed: the entry goes
  r.core->result_release(k[2], false);
  check(r.core->result_peek(k[2]) == nullptr && r.core->res_counts.dropped_bad == 1, "a load whose vote said no drops its entry");
  // a multi-block entry needs several victims
  r.core->result_release(k[0], true), r.core->result_release(k[4], true), r.core->result_release(k[5], true);
  const ir::Key big = key_of(30, 74, 74);
  const size_t before = r.core->result_count();
  check(r.put(big) && r.core->result_peek(big)->blocks.size() == ir::blocks_for(big.rows), "a larger entry frees as many victims as it needs");
  check(r.core->result_count() < before + 1, "(by dropping others)");
}

static void test_reserve() {
  Rig r(10, false, 3);  // a free reserve of 3 blocks
  std::vector<ir::Key> k;
  for (int i = 0; i < 12; ++i) k.push_back(key_of(40 + i));
  for (const ir::Key& x : k) r.put(x);
  check(r.free_blocks() >= 2, "the reserve is kept free by dropping the oldest entries as new ones come (free " + std::to_string(r.free_blocks()) + ")");
  check(r.core->result_peek(k[0]) == nullptr && r.core->result_peek(k[11]) != nullptr, "the newest is there, the oldest is not");
}

static void test_shrink() {
  Rig r(8);
  for (int i = 0; i < 8; ++i) r.put(key_of(50 + i));
  check(r.free_blocks() == 0 && r.core->result_count() == 8, "eight entries fill eight blocks");
  r.core->disk_resize(5 * BlockPool::kBlock);  // the header and 4 blocks
  check(r.core->result_count() == 4 && r.core->res_counts.dropped_cut == 4, "a smaller file drops the entries with a block past its end");
  bool any_past = false;
  r.core->store_of().res.each([&](const ir::Entry& e) {
    for (const uint32_t b : e.blocks) any_past = any_past || b >= 5;
  });
  check(!any_past, "and none is left past it");
}

// ---- a start's scan ----------------------------------------------------------------------------------------------------------------
static void put_entry(Rig& r, bh::ScanResult* found, const ir::Key& k, uint64_t save, uint64_t used, std::vector<uint32_t> blocks, bool skip_second = false, bool bad_zone = false) {
  std::vector<uint8_t> zone(bh::kAfterStampBytes, 0);
  ir::zone_pack(k, (uint32_t)blocks.size(), zone.data());
  if (bad_zone) zone[40] ^= 1;
  for (uint32_t i = 0; i < blocks.size(); ++i) {
    if (skip_second && i == 1) continue;
    bh::BlockHead h = ir::head_for(k, save, used, 0, blocks[i], i, (uint32_t)blocks.size(), ir::data_in(k.rows, i), 1, 1);
    h.zone_len = i == 0 ? (uint32_t)ir::kZoneLen : 0;
    h.zone_sum = i == 0 ? bh::zone_sum_of(zone.data(), bh::kAfterStampBytes) : bh::empty_zone_sum();
    if (bad_zone) h.zone_sum = bh::zone_sum_of(std::vector<uint8_t>(bh::kAfterStampBytes, 0).data(), bh::kAfterStampBytes) ^ 1;  // the head's sum is of other bytes
    if (i == 0) r.dev.zones[(size_t)blocks[i] * BlockPool::kBlock] = zone;
    found->note(bh::scan_head_of(h, blocks[i]));
  }
}

static void sorted(bh::ScanResult* f) {  // the scan hands the heads over by block, lowest first
  std::sort(f->heads.begin(), f->heads.end(), [](const bh::ScanHead& a, const bh::ScanHead& b) { return a.block < b.block; });
}

static void test_recovery() {
  Rig r(40);
  StoreCore& c = *r.core;
  bh::ScanResult found;
  found.blocks = 40;
  const ir::Key a = key_of(1), b = key_of(2, 74, 74), bad = key_of(3), cut = key_of(4, 74, 74), twice = key_of(5);
  put_entry(r, &found, a, 11, 100, {5});
  put_entry(r, &found, b, 12, 101, {9, 3, 20});
  put_entry(r, &found, bad, 13, 102, {7}, false, true);                 // a zone that does not check out
  put_entry(r, &found, cut, 14, 103, {30, 31, 32}, true);                // a later block is missing
  put_entry(r, &found, twice, 15, 104, {8});
  put_entry(r, &found, twice, 16, 105, {10});                            // the same key written twice: the newer write stays
  put_entry(r, &found, key_of(6), 17, 106, {11});                        // a block a conversation took
  std::set<uint32_t> taken = {11};
  sorted(&found);
  c.recover_results(found, taken);
  const auto& got = c.store_of().res_found;
  const auto has = [&](const ir::Key& k) {
    for (const ir::Entry& e : got)
      if (e.key == k) return &e;
    return (const ir::Entry*)nullptr;
  };
  check(has(a) && has(a)->save == 11 && has(a)->used == 100 && has(a)->blocks == std::vector<uint32_t>({5}), "an entry the scan finds whole comes back with its save, use number and blocks");
  check(has(b) && has(b)->blocks == std::vector<uint32_t>({9, 3, 20}), "a larger entry comes back with its blocks in order");
  check(!has(bad), "a zone that does not check out is no entry");
  check(!has(cut), "an entry with a later block missing is no entry");
  check(has(twice) && has(twice)->save == 16, "a key written twice comes back once, as the newer write");
  check(!has(key_of(6)), "a block a conversation took is not an entry's");
  check(got.size() == 3, "nothing else comes back (" + std::to_string(got.size()) + ")");
}

static void test_recovery_ranks() {
  Rig r(40, true);
  StoreCore& c = *r.core;
  bh::ScanResult found;
  const ir::Key a = key_of(1), b = key_of(2), d = key_of(3);
  put_entry(r, &found, a, 11, 100, {5});
  put_entry(r, &found, b, 12, 101, {6});
  put_entry(r, &found, d, 13, 102, {7});
  r.dev.gather = [](int v, uint32_t, int* all) {
    for (int i = 0; i < 4; ++i) all[i] = v;
  };
  // rank 1 holds b under another save (a write the others never made) and does not hold d: only a is whole in all four files
  r.dev.gather_bytes_fn = [&](const uint8_t* mine, size_t n, uint32_t, std::vector<uint8_t>* all) {
    all->clear();
    for (int rk = 0; rk < 4; ++rk) {
      std::vector<uint8_t> v(mine, mine + n);
      if (rk == 1) {
        for (size_t i = 0; i + 16 <= n; i += 16) {
          uint64_t w[2];
          std::memcpy(w, v.data() + i, 16);
          if (w[1] == 12) w[1] = 99;
          if (w[1] == 13) w[0] = w[1] = 0;
          std::memcpy(v.data() + i, w, 16);
        }
      }
      all->insert(all->end(), v.begin(), v.end());
    }
  };
  sorted(&found);
  c.recover_results(found, {});
  const auto& got = c.store_of().res_found;
  check(got.size() == 1 && got[0].key == a, "of three entries only the one every rank's file holds with the same save comes back");
  check(c.res_counts.not_whole >= 2, "the others are counted as not whole");
}

static void test_recovery_encoder() {
  Rig r(10);
  bh::ScanResult found;
  put_entry(r, &found, key_of(1), 11, 100, {5});
  r.core->store_of().encoder_stale = true;
  r.core->recover_results(found, {});
  check(r.core->store_of().res_found.empty(), "a file written by another image encoder gives back no stored result");
  {  // results off (rank 0's switch applies to every rank): the file's entries are not recovered and their blocks stay free
    Rig q(20);
    bh::ScanResult found2;
    found2.blocks = 20;
    put_entry(q, &found2, key_of(1), 11, 100, {5});
    sorted(&found2);
    q.core->g.results = false;
    q.core->recover_results(found2, {});
    check(q.core->store_of().res_found.empty(), "with stored results off a start recovers none");
  }
  // the start after the raise: this build's number, but the old encoder's heads are still in the file and valid
  for (const uint64_t from : {(uint64_t)1, (uint64_t)50}) {
    Rig q(20);
    bh::ScanResult found2;
    found2.blocks = 20;
    put_entry(q, &found2, key_of(1), 11, 100, {5});  // written before the number's first save
    put_entry(q, &found2, key_of(2), 60, 101, {7});  // written after it
    sorted(&found2);
    q.core->store_of().file_header.image_encoder.from_save = from;
    q.core->recover_results(found2, {});
    const auto& got = q.core->store_of().res_found;
    check(from == 1 ? got.size() == 2 : got.size() == 1 && got[0].key == key_of(2),
          from == 1 ? "a file this build made (counting from save 1): both results come back"
                    : "after the raise (counting from save 50): the result written at save 11 stays out, the one written at save 60 comes back, at every later start");
  }
}

// ---- one clock for conversations and entries -------------------------------------------------------------------------------------------
// A conversation spilled to the tier (its pieces and bookmarks in blocks) and entries share the file: the oldest use number goes first, whichever it is.
static void spill_conversation(Rig& r, int h, int upto) {
  StoreCore& c = *r.core;
  c.slot_reserve(0, 40, 0);
  c.slot_attach(0, h);
  c.ensure(0, upto);
  for (const Refs& l : c.store_of().sess.at(h).lists)
    for (const Ref x : l) r.dev.wrote(x.num());
  c.save(h, 0, upto, 0);
  c.slot_release(0);
  c.flush(h);
  c.spill(h);
}
static bool has_session(Rig& r, int h) { return r.core->store_of().sess.count(h) != 0; }

static void test_conversations_and_entries() {
  // an older conversation goes before a younger entry; a younger conversation stays when an older entry goes
  for (const bool conversation_older : {true, false}) {
    Rig r(60);
    StoreCore& c = *r.core;
    if (conversation_older) spill_conversation(r, 1, 20000);
    std::vector<ir::Key> k;
    const size_t after_conv = r.free_blocks();
    (void)after_conv;
    for (int i = 0; i < 4; ++i) k.push_back(key_of(60 + i));
    for (const ir::Key& x : k) r.put(x);
    if (!conversation_older) {
      spill_conversation(r, 1, 20000);  // after the entries: it is the younger
    }
    const size_t before = r.free_blocks();
    // fill the file with entries until a take must free something
    int n = 0;
    while (r.free_blocks() > 0 && n < 200) r.put(key_of(100 + n++));
    check(r.free_blocks() == 0, std::string(conversation_older ? "(older conversation)" : "(younger conversation)") + " the file is full (" + std::to_string(before) + " free before the fill)");
    const uint64_t gone_before = c.res_counts.dropped_for_room;
    const bool had = has_session(r, 1);
    check(had, "the conversation is in the store before the take");
    check(r.put(key_of(900)), "one more entry fits");
    if (conversation_older) {
      check(!has_session(r, 1) || c.tier_loss.freed_for_room + c.tier_loss.copies_for_room > 0, "the older conversation went (its blocks freed) before any entry");
      check(c.res_counts.dropped_for_room == gone_before, "and no entry was dropped: the conversation's blocks were enough");
    } else {
      check(has_session(r, 1) && c.res_counts.dropped_for_room > gone_before, "the oldest entry went and the younger conversation stayed");
      check(c.result_peek(k[0]) == nullptr, "and it was the oldest entry");
    }
  }
}

// ---- kill and start: through a real file ------------------------------------------------------------------------------------------
// Entries written by ResultIO into a real file are found by the start's own scan: they read back equal, a torn one is not found, and a file with none gives none.
struct FileDev : FakeDev {
  std::string path;
  bool scan_heads(bh::ScanResult* out) override {
    std::string why;
    return model::diskfile::scan(path, file_size, 4, out, &why);
  }
  void zone_read(const std::vector<size_t>& blocks, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok) override {
    std::string why;
    model::diskfile::read_zones(path, blocks, 4, out, ok, &why);
  }
};

static std::vector<uint8_t> rows_of(const ir::Key& k, int seed) {
  std::vector<uint8_t> v(ir::bytes_of(k.rows));
  uint64_t x = 0x9E3779B97F4A7C15ull * (uint64_t)(seed + 1);
  for (size_t i = 0; i < v.size(); ++i) x = x * 6364136223846793005ull + 1442695040888963407ull, v[i] = (uint8_t)(x >> 56);
  return v;
}

static void test_restart_through_the_file() {
  const std::string dir = tmpdirs::make("/tmp/imgresfile-XXXXXX");
  const std::string path = dir + "/cache.spill";
  const size_t nblocks = 40;
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::vector<uint8_t> z(bh::kBlockBytes, 0);
    for (size_t i = 0; i < nblocks; ++i) std::fwrite(z.data(), 1, z.size(), f);
    std::fclose(f);
  }
  const ir::Key a = key_of(1, 39, 39), b = key_of(2, 74, 74), c = key_of(3, 93, 93), torn = key_of(4, 74, 74), low = key_of(1, 39, 39, 1);
  std::map<ir::Key, std::vector<uint8_t>> rows;
  std::map<ir::Key, ir::Entry> written;
  {  // the first run: the store gives blocks, the file side writes them, then it is killed (no orderly end: the objects are just dropped)
    Rig r(nblocks - 1);
    model::resio::ResultIO io(path, 0);
    check(io.ok(), "the cache file opens for results");
    int seed = 1;
    for (const ir::Key& k : {a, b, c, torn, low}) {
      const StoreCore::ResultPlan p = r.core->result_begin(k);
      check(p.ok, "a block range for entry " + std::to_string(seed));
      r.core->result_ready(k);
      rows[k] = rows_of(k, seed++);
      check(io.write(k, p.save, p.used, p.blocks, rows[k].data(), 1), "and its blocks written");
      ir::Entry e;
      e.key = k, e.blocks = p.blocks, e.save = p.save, e.used = p.used;
      written[k] = e;
    }
  }
  {  // the write the kill cut: the torn entry's second block is zeros (it never reached the drive)
    FILE* f = std::fopen(path.c_str(), "r+b");
    std::vector<uint8_t> z(bh::kBlockBytes, 0);
    std::fseek(f, (long)((size_t)written[torn].blocks[1] * bh::kBlockBytes), SEEK_SET);
    std::fwrite(z.data(), 1, z.size(), f);
    std::fclose(f);
  }
  // the start after it
  FileDev dev;
  dev.path = path, dev.file_size = nblocks * bh::kBlockBytes;
  chunks::Alloc alloc(64);
  sgeom::StoreGeom g;
  g.nslots = g.nunits = 1, g.list_len = 48, g.max_ctx = 262144, g.unit_of[0] = 0, g.slot_ctx[0] = g.max_ctx;
  g.image_bytes = 2916352, g.snap_bytes = 2906112, g.end_bytes = 6074368;
  StoreCore core(g, dev, &alloc);
  core.store_of();
  bh::ScanResult found;
  std::string why;
  check(model::diskfile::scan(path, dev.file_size, 4, &found, &why), "the start's scan reads the file's heads");
  core.recover_results(found, {});
  const auto& got = core.store_of().res_found;
  const auto has = [&](const ir::Key& k) -> const ir::Entry* {
    for (const ir::Entry& e : got)
      if (e.key == k) return &e;
    return nullptr;
  };
  check(has(a) && has(b) && has(c) && has(low), "every entry written whole comes back after the kill, the low-detail one apart from the original of the same image");
  check(!has(torn), "an entry with a block the kill cut is not found");
  check(got.size() == 4, "and nothing else (" + std::to_string(got.size()) + ")");
  model::resio::ResultIO io(path, 0);
  for (const ir::Key& k : {a, b, c, low}) {
    const ir::Entry* e = has(k);
    if (!e) continue;
    check(e->blocks == written[k].blocks && e->save == written[k].save && e->used == written[k].used, "the blocks, save and use number are the ones it was written under");
    std::vector<uint8_t> back(rows[k].size());
    check(io.read(*e, back.data()) == model::resio::Verdict::kOk && back == rows[k], "and its rows read back equal to what was encoded, byte for byte");
  }
  // a file with no stored result: the same start finds none (an older file stays valid)
  {
    const std::string path2 = dir + "/old.spill";
    FILE* f = std::fopen(path2.c_str(), "wb");
    std::vector<uint8_t> z(bh::kBlockBytes, 0);
    for (int i = 0; i < 8; ++i) std::fwrite(z.data(), 1, z.size(), f);
    std::fclose(f);
    bh::ScanResult none;
    check(model::diskfile::scan(path2, 8 * bh::kBlockBytes, 4, &none, &why), "a file with no entry scans");
    FileDev d2;
    d2.path = path2, d2.file_size = 8 * bh::kBlockBytes;
    StoreCore c2(g, d2, &alloc);
    c2.store_of();
    c2.recover_results(none, {});
    check(c2.store_of().res_found.empty() && c2.result_count() == 0, "an older file without images gives no entry and nothing else changes");
  }
}

int main() {
  test_take_and_find();
  test_victims();
  test_reserve();
  test_shrink();
  test_recovery();
  test_recovery_ranks();
  test_recovery_encoder();
  test_conversations_and_entries();
  test_restart_through_the_file();
  std::printf("img_results_store_test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
