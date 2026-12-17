// The disk tier's file writer (model/spill.cpp) on a machine with no GPU (tests/cuda_stub/cuda_runtime.h: a stream that runs when the test
// says so). What it proves, with real files and the real writer thread:
//  - a block's zone is made by the writer thread after the stream's event and not before: the file holds nothing of the block while the
//    stream is held back, and everything once it has run;
//  - all 14 pages of the zone are the block's own: the head from the fields given and the five sums the stream put in the slot's page 1, the
//    stamp and the pages after the ids zero, the ids (when given) in their pages; whatever the staging slot held before is gone (the slot is
//    used again by a block with no ids);
//  - blocks written side by side in one flush (one merged write) each get their own zone;
//  - the staging path (the kernels write the slot) and the copy path (a device buffer copied to the slot: DSGB10_IMAGE_SCRATCH) give the same bytes;
//  - a write with no zone is put in the file as it lies.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <ctime>
#include <string>
#include <vector>

#include "model/block_head.h"
#include "model/disk_file.h"
#include "model/spill.h"
#include "model/write_gate.h"
#include "model/tests/tmp_dirs.h"

using namespace model::detail;
namespace bh = model::blockhead;

namespace {
int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
  }
}

std::vector<uint8_t> read_block(const std::string& path, size_t off) {
  std::vector<uint8_t> v(bh::kBlockBytes);
  const int fd = open(path.c_str(), O_RDONLY);
  const ssize_t r = pread(fd, v.data(), v.size(), (off_t)off);
  close(fd);
  if (r != (ssize_t)v.size()) v.clear();
  return v;
}

uint64_t rnd_state = 0x1234567;
uint64_t rnd() {
  rnd_state = rnd_state * 6364136223846793005ull + 1442695040888963407ull;
  return rnd_state >> 11;
}

std::shared_ptr<bh::ZoneFill> fill_of(uint64_t save, int piece, bool sums, const std::vector<uint8_t>& ids = {}) {
  auto f = std::make_shared<bh::ZoneFill>();
  f->head.save = save, f->head.kind = bh::kPiece, f->head.rank = 1, f->head.list = 3, f->head.piece = piece, f->head.conv = 0xC0DE0000 + save;
  f->take_sums = sums, f->payload = ids;
  return f;
}

// the stream's work for one block, done in its staging slot: the data kernels (here a memcpy of `data`) and the 40 bytes of sums into the zone's page 1
void queue_slot_work(uint8_t* slot, const std::vector<uint8_t>& data, const uint64_t sums[5], std::vector<std::vector<uint64_t>>* keep) {
  keep->push_back(std::vector<uint64_t>(sums, sums + 5));
  const uint64_t* sp = keep->back().data();
  cuda_stub::enqueue([=, &data] {
    std::memcpy(slot, data.data(), bh::kDataBytes);
    std::memcpy(slot + bh::kHeadOff + bh::kSumsInPage, sp, bh::kSumsBytes);
  });
}

bool zone_pages_zero(const std::vector<uint8_t>& blk, size_t from_page) {  // 1-based pages of the zone
  for (size_t i = bh::kHeadOff + (from_page - 1) * bh::kPageBytes; i < bh::kBlockBytes; ++i)
    if (blk[i]) return false;
  return true;
}
}  // namespace

int main() {
  const std::string dir = tmpdirs::make("/tmp/spill_test.XXXXXX");
  const std::string base = dir + "/f";
  const size_t kBlk = bh::kBlockBytes;
  SpillFile f(base, 12 * kBlk, 0, false, model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, 3));
  {  // a new file starts with its header: block 0, two copies, both good, generation 1 (the writer makes no block of images there)
    const auto hr = model::diskfile::read_header(base + ".spill");
    check(hr.ok && hr.pick.a_good && hr.pick.b_good && hr.pick.header.generation == 1 && hr.why.empty(), "a new file has its header in block 0, both copies good");
    check(hr.pick.header.image_bytes == 2916352 && hr.pick.header.snap_bytes == 2906112 && hr.pick.header.end_bytes == 6074368 && hr.pick.header.set == 0x5E7 &&
              hr.pick.header.rank == 3,
          "the header the new file starts with is the one it was given: the engine's sizes, the file set, the rank");
  }
  cudaStream_t st = nullptr;
  std::vector<std::vector<uint64_t>> keep;  // the sums the stream copies, alive until the stream has run

  auto data_of = [&](uint8_t v) {
    std::vector<uint8_t> d(bh::kDataBytes);
    for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t)(v + i * 7);
    return d;
  };
  auto sums_of = [&](uint64_t* s) {
    for (int i = 0; i < 5; ++i) s[i] = rnd();
  };
  std::vector<uint8_t> ids(32768);
  for (auto& b : ids) b = (uint8_t)rnd();

  // ---- the staging path: nothing in the file before the stream has run; the zone made after
  const std::vector<uint8_t> dA = data_of(1);
  uint64_t sA[5];
  sums_of(sA);
  {
    uint64_t seq = 0;
    uint8_t* slot = (uint8_t*)f.stage(kBlk, 1 * kBlk, st, &seq, fill_of(11, 5, true, ids));
    std::memset(slot, 0xEE, kBlk);  // a slot that held something else
    queue_slot_work(slot, dA, sA, &keep);
    f.flush(st);
    usleep(150 * 1000);  // the writer is waiting for the event: the stream has not run
    check(cuda_stub::queued() > 0, "the stream is held back: its work and its event are queued");
    auto before = read_block(base + ".spill", 1 * kBlk);
    bool untouched = !before.empty();
    for (uint8_t b : before) untouched &= b == 0;
    check(untouched, "nothing of the block is in the file before the stream's event");
    cuda_stub::run_stream();
    f.wait(seq);
    const auto blk = read_block(base + ".spill", 1 * kBlk);
    check(!blk.empty() && std::memcmp(blk.data(), dA.data(), bh::kDataBytes) == 0, "the data area is what the stream made");
    bh::BlockHead h;
    check(bh::head_unpack(blk.data() + bh::kHeadOff, &h) == bh::Reading::kOk && h.save == 11 && h.piece == 5 && h.list == 3 && h.conv == 0xC0DE000B,
          "the head carries the fields given at queue time");
    check(h.wsum == sA[4] && h.qsum[0] == sA[0] && h.qsum[1] == sA[1] && h.qsum[2] == sA[2] && h.qsum[3] == sA[3], "and the five sums the stream put in the slot");
    check(h.block == 1 && h.wall + 30 >= (uint64_t)std::time(nullptr) && h.wall <= (uint64_t)std::time(nullptr) + 30,
          "the writer put the block's own number (1) and the time of the write into it");
    bool stamp0 = true;
    for (size_t i = bh::kStampOff; i < bh::kAfterStampOff; ++i) stamp0 &= blk[i] == 0;
    check(stamp0 && h.zone_len == ids.size() && std::memcmp(blk.data() + bh::kAfterStampOff, ids.data(), ids.size()) == 0 &&
              bh::zone_ok(blk.data() + bh::kAfterStampOff, h),
          "the stamp page is zero, the ids lie from page 3 and the zone's sum holds");
  }

  // ---- the same slot used again by a block with no ids: nothing of the ids is left in the file
  const std::vector<uint8_t> dB = data_of(2);
  uint64_t sB[5];
  sums_of(sB);
  {
    uint64_t seq = 0;
    uint8_t* slot = (uint8_t*)f.stage(kBlk, 2 * kBlk, st, &seq, fill_of(12, 6, true));
    queue_slot_work(slot, dB, sB, &keep);
    f.flush(st);
    cuda_stub::run_stream();
    f.wait(seq);
    const auto blk = read_block(base + ".spill", 2 * kBlk);
    bh::BlockHead h;
    check(bh::head_unpack(blk.data() + bh::kHeadOff, &h) == bh::Reading::kOk && h.save == 12 && h.zone_len == 0, "the next block is read: no ids");
    check(zone_pages_zero(blk, 2), "its pages 2 to 14 are zero: the ids of the block that used the slot before are gone");
    check(bh::zone_ok(blk.data() + bh::kAfterStampOff, h), "and its zone's sum holds");
  }

  // ---- three blocks side by side in one flush (one write): each zone is its own
  {
    std::vector<std::vector<uint8_t>> d;
    uint64_t s3[3][5];
    uint64_t seq = 0;
    for (int i = 0; i < 3; ++i) {
      d.push_back(data_of((uint8_t)(10 + i)));
      sums_of(s3[i]);
    }
    for (int i = 0; i < 3; ++i) {
      uint8_t* slot = (uint8_t*)f.stage(kBlk, (size_t)(4 + i) * kBlk, st, &seq, fill_of(20 + i, 30 + i, i != 1));  // the middle one takes no sums
      std::memset(slot, 0xAB, kBlk);
      queue_slot_work(slot, d[i], s3[i], &keep);
    }
    f.flush(st);
    cuda_stub::run_stream();
    f.wait(seq);
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
      const auto blk = read_block(base + ".spill", (size_t)(4 + i) * kBlk);
      bh::BlockHead h;
      ok = ok && bh::head_unpack(blk.data() + bh::kHeadOff, &h) == bh::Reading::kOk && h.save == (uint64_t)(20 + i) && h.piece == 30 + i &&
           std::memcmp(blk.data(), d[i].data(), bh::kDataBytes) == 0 && zone_pages_zero(blk, 2) &&
           (i == 1 ? (h.wsum == 0 && h.qsum[0] == 0) : (h.wsum == s3[i][4] && h.qsum[0] == s3[i][0]));
    }
    check(ok, "three blocks written side by side each have their own head, sums (none for the one that takes none) and zero pages");
  }

  // ---- the copy path (a device buffer copied to the slot) gives the bytes of the staging path
  {
    std::vector<uint8_t> dev(kBlk, 0x77);  // the "device" block: garbage in its zone, the sums where the stream puts them
    std::memcpy(dev.data(), dA.data(), bh::kDataBytes);
    std::memcpy(dev.data() + bh::kHeadOff + bh::kSumsInPage, sA, bh::kSumsBytes);
    const uint64_t seq = f.write(dev.data(), kBlk, 8 * kBlk, st, fill_of(11, 5, true, ids));
    f.flush(st);
    cuda_stub::run_stream();
    f.wait(seq);
    const auto a = read_block(base + ".spill", 1 * kBlk), b = read_block(base + ".spill", 8 * kBlk);
    // the same except for the block's own number (and the time of the write, which may differ by a second): the head is compared first, then every other byte
    bh::BlockHead ha, hb;
    bool same = !a.empty() && !b.empty() && bh::head_unpack(a.data() + bh::kHeadOff, &ha) == bh::Reading::kOk && bh::head_unpack(b.data() + bh::kHeadOff, &hb) == bh::Reading::kOk;
    same = same && ha.block == 1 && hb.block == 8;
    ha.block = hb.block = 0, ha.wall = hb.wall = 0;
    uint8_t pa[bh::kPageBytes], pb[bh::kPageBytes];
    if (same) bh::head_pack(ha, pa), bh::head_pack(hb, pb);
    same = same && std::memcmp(pa, pb, sizeof pa) == 0 && std::memcmp(a.data(), b.data(), bh::kHeadOff) == 0 &&
           std::memcmp(a.data() + bh::kHeadOff + bh::kPageBytes, b.data() + bh::kHeadOff + bh::kPageBytes, bh::kZoneBytes - bh::kPageBytes) == 0;
    check(same, "a block copied from device memory is, byte for byte, the block the kernels made in the slot (but for its own number and the time)");
  }

  // ---- a write with no zone is put in the file as it lies
  {
    std::vector<uint8_t> dev(kBlk);
    for (size_t i = 0; i < dev.size(); ++i) dev[i] = (uint8_t)(i * 31);
    const uint64_t seq = f.write(dev.data(), kBlk, 10 * kBlk, st);
    f.flush(st);
    cuda_stub::run_stream();
    f.wait(seq);
    check(read_block(base + ".spill", 10 * kBlk) == dev, "a write with no zone to make is written as it is");
  }

  // ---- the sync thread: what the writer wrote is made durable on its own thread, outside every lock
  {
    const auto write_block = [&](size_t block, uint8_t v) {  // one block queued, the stream run, written
      std::vector<uint8_t> dev(kBlk);
      for (size_t i = 0; i < dev.size(); ++i) dev[i] = (uint8_t)(v + i);
      const uint64_t seq = f.write(dev.data(), kBlk, block * kBlk, st);
      f.flush(st);
      cuda_stub::run_stream();
      f.wait(seq);
      return seq;
    };
    const auto wait_until = [&](const std::function<bool()>& ok, int ms) {
      for (int t = 0; t < ms / 5 && !ok(); ++t) usleep(5000);
      return ok();
    };
    // an interval: a sync when something was written, none when nothing was
    f.start_sync(60, 0);
    f.start_sync(60, 0);  // a second start changes nothing
    const uint64_t s1 = write_block(2, 1);
    check(wait_until([&] { return f.sync_stats().synced_seq >= s1; }, 2000), "an interval sync makes a write durable: synced_seq reaches the write");
    SpillFile::SyncStats a = f.sync_stats();
    usleep(250 * 1000);
    const SpillFile::SyncStats b = f.sync_stats();
    check(a.syncs >= 1 && b.syncs == a.syncs && b.synced_seq == a.synced_seq, "no write since: no sync (the thread wakes and finds nothing)");
    check(a.bytes_sum >= kBlk && a.bytes_max >= kBlk && a.ns_max >= 1 && b.oldest_unsynced_s == 0, "the account: bytes written before a sync, its time, nothing waiting");
    // a write that lands while a sync is blocked does not hold the engine's thread, and the sync is the next one
    std::atomic<bool> in_hook{false}, release{false};
    std::atomic<int> hook_calls{0};
    std::atomic<uint64_t> seen_at_next{0};  // the durable write when the sync after the blocked one begins
    f.sync_hook = [&] {
      if (hook_calls++ == 0) {
        in_hook = true;
        while (!release) usleep(1000);
      } else if (!seen_at_next) {
        seen_at_next = f.sync_stats().synced_seq;
      }
    };
    const uint64_t s2 = write_block(3, 2);
    check(wait_until([&] { return in_hook.load(); }, 2000), "the next write makes the sync thread start a sync (it stops in the test's hook, before the fdatasync)");
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const uint64_t s3 = write_block(4, 3);  // queued, flushed, written and waited for while the sync is blocked
    const std::vector<uint8_t> rb = read_block(base + ".spill", 4 * kBlk);
    const uint64_t extra = f.sync_stats().synced_seq;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
    check(dt < 1.0 && !rb.empty() && rb[0] == 3 && s3 > s2 && f.sync_stats().syncs == b.syncs, "a sync that is blocked holds nobody: the engine's thread queues, flushes, waits and reads meanwhile (" + std::to_string((int)(dt * 1000)) + " ms)");
    check(extra < s2, "the durable write does not move while the sync is blocked (synced_seq " + std::to_string(extra) + " < " + std::to_string(s2) + ")");
    check(f.sync_stats().oldest_unsynced_s > 0, "the write that waits for a sync has an age");
    release = true;
    check(wait_until([&] { return f.sync_stats().synced_seq >= s2; }, 2000), "released, the sync ends: the write it covered (read before it began) is durable");
    check(wait_until([&] { return f.sync_stats().synced_seq >= s3; }, 2000), "and the write that landed during it by the next sync");
    check(seen_at_next >= s2 && seen_at_next < s3, "the first sync covered what was written before it began and not what landed during it (" + std::to_string(seen_at_next) + ": at least " + std::to_string(s2) + ", under " + std::to_string(s3) + ")");
    f.sync_hook = nullptr;
    // a byte bound: with a long interval and three blocks written, the sync does not wait for the interval
  }
  {
    const std::string d2 = tmpdirs::make("/tmp/spill_test.XXXXXX");
    auto gp = std::make_unique<SpillFile>(d2 + "/g", 12 * kBlk, 0, false, model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, 0));
    SpillFile& g = *gp;
    g.start_sync(600000, 3 * kBlk);
    cudaStream_t st2 = nullptr;
    const auto put = [&](size_t block) {
      std::vector<uint8_t> dev(kBlk, (uint8_t)block);
      const uint64_t seq = g.write(dev.data(), kBlk, block * kBlk, st2);
      g.flush(st2);
      cuda_stub::run_stream();
      g.wait(seq);
      return seq;
    };
    put(1), put(2);
    usleep(150 * 1000);
    check(g.sync_stats().syncs == 0, "two blocks of three: no sync yet (the interval is ten minutes)");
    const uint64_t s3 = put(3);
    bool ok = false;
    for (int t = 0; t < 400 && !ok; ++t) usleep(5000), ok = g.sync_stats().synced_seq >= s3;
    check(ok && g.sync_stats().syncs == 1 && g.sync_stats().bytes_max >= 3 * kBlk, "the third makes the unsynced bytes reach the bound: a sync at once, with the bytes it covers");
    // destroyed while a sync is blocked: the destructor waits for it and the file is closed after
    std::atomic<bool> in_hook{false}, release{false}, dtor_done{false};
    put(4);
    g.sync_hook = [&] {
      in_hook = true;
      while (!release) usleep(1000);
    };
    put(5), put(6);
    for (int t = 0; t < 400 && !in_hook; ++t) usleep(5000);
    g.keep();
    std::thread killer([&] {
      gp.reset();
      dtor_done = true;
    });
    usleep(150 * 1000);
    check(in_hook && !dtor_done, "the file is not closed while a sync is running: the destructor waits for it");
    release = true;
    killer.join();
    check(dtor_done && !gp, "released, the destructor finishes");
  }
  // ---- the stored image results' thread: its writes are counted by the sync thread, and a conversation's write waits for a result write on its block
  {
    const std::string d4 = tmpdirs::make("/tmp/spill_test.XXXXXX");
    const auto wait_until = [&](const std::function<bool()>& ok, int ms) {
      for (int t = 0; t < ms / 5 && !ok(); ++t) usleep(5000);
      return ok();
    };
    SpillFile n(d4 + "/n", 12 * kBlk, 0, false, model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, 0));
    n.start_sync(600000, 3 * kBlk);
    n.note_written(kBlk), n.note_written(kBlk);
    usleep(150 * 1000);
    check(n.sync_stats().syncs == 0, "two blocks written by the results' thread: no sync yet (the bound is three blocks, the interval ten minutes)");
    n.note_written(kBlk);
    check(wait_until([&] { return n.sync_stats().syncs >= 1; }, 2000) && n.sync_stats().bytes_max >= 3 * kBlk, "the third reaches the bound: a sync at once, with the bytes it covers");
    SpillFile o(d4 + "/o", 12 * kBlk, 0, false, model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, 0));
    o.start_sync(60, 0);
    o.note_written(kBlk);
    check(wait_until([&] { return o.sync_stats().syncs >= 1; }, 2000), "results written and nothing else: the interval sync makes them durable");
    auto gate = std::make_shared<model::WriteGate>();
    o.set_gate(gate);
    cudaStream_t sto = nullptr;
    const auto put = [&](size_t block) {
      std::vector<uint8_t> dev(kBlk, (uint8_t)block);
      const uint64_t seq = o.write(dev.data(), kBlk, block * kBlk, sto);
      o.flush(sto);
      cuda_stub::run_stream();
      o.wait(seq);
    };
    gate->running(7);
    check(gate->begin(5 * kBlk), "a result write begins on block 5");
    put(7);  // another block: not held
    std::atomic<bool> wrote{false};
    std::thread t([&] {
      put(5);
      wrote = true;
    });
    usleep(150 * 1000);
    check(!wrote, "a conversation's write on block 5 waits while a result write is on it");
    gate->end();
    t.join();
    check(wrote, "and goes on when that write has ended");
    gate->finished();
  }
  // ---- read_many: eight blocks, four reads in flight; each block's bytes are the file's, in order
  {
    const std::string d3 = tmpdirs::make("/tmp/spill_test.XXXXXX");
    SpillFile r(d3 + "/r", 12 * kBlk, 0, false, model::fileheader::fresh(1, 2916352, 2906112, 6074368, 0x5E7, 0));
    cudaStream_t st3 = nullptr;
    std::vector<std::vector<uint8_t>> put(9);
    uint64_t seq = 0;
    for (size_t b = 1; b <= 8; ++b) {
      put[b].resize(kBlk);
      for (size_t i = 0; i < kBlk; ++i) put[b][i] = (uint8_t)(b * 31 + i * 7);
      seq = r.write(put[b].data(), kBlk, b * kBlk, st3);
    }
    r.flush(st3);
    cuda_stub::run_stream();
    r.wait(seq);
    std::atomic<int> now{0}, peak{0};
    r.read_hook = [&] {
      const int v = ++now;
      int p = peak.load();
      while (v > p && !peak.compare_exchange_weak(p, v)) {
      }
      usleep(40 * 1000);
      --now;
    };
    std::vector<size_t> offs;
    for (size_t b = 1; b <= 8; ++b) offs.push_back(b * kBlk);
    std::vector<std::vector<uint8_t>> got(8);
    std::vector<size_t> order;
    const auto t0 = std::chrono::steady_clock::now();
    r.read_many(offs.data(), offs.size(), kBlk, st3, [&](size_t i, const uint8_t* p) {
      got[i].assign(p, p + kBlk);
      order.push_back(i);
    });
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cuda_stub::run_stream();
    bool same = order.size() == 8;
    for (size_t i = 0; i < 8; ++i) same = same && order[i] == i && got[i] == put[i + 1];
    check(same, "read_many: eight blocks come back as the file holds them, `each` called for each in order");
    check(peak == (int)SpillFile::kReadsInFlight && ms < 8 * 40 * 0.6, "read_many: " + std::to_string(peak.load()) + " reads in flight at most, eight reads of 40 ms in " + std::to_string((int)ms) + " ms (serial: 320)");
  }

  std::printf(g_fail ? "FAILED %d of %d\n" : "spill_test: all %d checks passed\n", g_fail ? g_fail : g_checks, g_checks);
  unlink((base + ".spill").c_str());
  rmdir(dir.c_str());
  return g_fail != 0;
}
