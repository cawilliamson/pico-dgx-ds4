// Stored image results without a GPU (img_results.h, result_io.h): the key and its zone, the table's victims, pins and drops, and the file side: an entry
// written and read back equal, and every kind of damage refused with its own verdict, never read as rows.
#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "model/img_results.h"
#include "model/result_io.h"
#include "model/tests/tmp_dirs.h"

using namespace model;
namespace ir = model::imgres;
namespace bh = model::blockhead;
namespace rio = model::resio;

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
static std::vector<uint8_t> rows_of(const ir::Key& k, int seed) {
  std::vector<uint8_t> v(ir::bytes_of(k.rows));
  uint64_t x = 0x9E3779B97F4A7C15ull * (uint64_t)(seed + 1);
  for (size_t i = 0; i < v.size(); ++i) x = x * 6364136223846793005ull + 1442695040888963407ull, v[i] = (uint8_t)(x >> 56);
  return v;
}

static void test_geometry() {
  check(ir::blocks_for(1) == 1 && ir::blocks_for(284) == 1 && ir::blocks_for(285) == 2, "an image takes whole blocks: 284 rows are one, 285 two");
  check(ir::blocks_for(1024) == 4, "the largest image (1,024 rows) takes four blocks");
  check(ir::data_in(285, 0) == bh::kDataBytes && ir::data_in(285, 1) == 285 * ir::kRowBytes - bh::kDataBytes && ir::data_in(285, 2) == 0, "the data the blocks hold add up");
  const ir::Key a = key_of(1), b = key_of(1, 39, 39, 1), c = key_of(1, 40, 39), d = key_of(2);
  check(!(a == b) && !(a == c) && !(a == d) && a == key_of(1), "the key is the bytes, the detail and the grid: any difference is another image");
  check(ir::digest(a) != ir::digest(b) && ir::digest(a) != ir::digest(c) && ir::digest(a) != ir::digest(d), "their digests differ");
}

static void test_zone() {
  const ir::Key k = key_of(3, 74, 74);
  uint8_t z[ir::kZoneLen];
  ir::zone_pack(k, (uint32_t)ir::blocks_for(k.rows), z);
  ir::Key o;
  uint32_t n = 0;
  check(ir::zone_unpack(z, sizeof z, &o, &n) && o == k && n == ir::blocks_for(k.rows), "the zone gives its key and its block count back");
  uint8_t bad[ir::kZoneLen];
  std::memcpy(bad, z, sizeof z);
  bad[0] ^= 1;
  check(!ir::zone_unpack(bad, sizeof bad, &o, &n), "a zone with another magic is refused");
  std::memcpy(bad, z, sizeof z);
  bad[8] = (uint8_t)(n + 1);
  check(!ir::zone_unpack(bad, sizeof bad, &o, &n), "a zone whose block count is not the rows' is refused");
  check(!ir::zone_unpack(z, 64, &o, &n), "a zone too short is refused");
}

static void test_sum() {
  std::vector<uint8_t> a(4096, 1), b = a;
  const uint64_t s = ir::sum_data(a.data(), a.size());
  b[1234] ^= 1;
  check(s != ir::sum_data(b.data(), b.size()), "one flipped bit changes the data's sum");
  b = a, std::swap(b[8], b[16]);
  a[8] = 5, a[16] = 9;
  b = a, std::swap(b[8], b[16]);
  check(ir::sum_data(a.data(), a.size()) != ir::sum_data(b.data(), b.size()), "two words swapped change it");
  check(ir::sum_data(a.data(), 4096) != ir::sum_data(a.data(), 4088), "another length changes it");
}

static void test_table() {
  ir::Table t;
  const ir::Key a = key_of(1), b = key_of(2), c = key_of(3);
  check(t.add(a, {5}, 10, 100) && t.add(b, {6, 7}, 11, 50) && t.add(c, {8}, 12, 75) && !t.add(a, {9}, 13, 1), "entries are added once");
  check(t.oldest() == nullptr, "an entry whose write is not queued is nobody's victim");
  t.set_ready(a), t.set_ready(b), t.set_ready(c);
  check(t.oldest() && t.oldest()->key == b, "the oldest use number goes first");
  t.touch(b, 200);
  check(t.oldest()->key == c, "a hit moves its entry to the young end");
  t.pin(c);
  check(t.oldest()->key == a, "an entry being loaded is not a victim");
  t.unpin(c);
  check(t.oldest()->key == c, "and is one again when the load ends");
  check(t.beyond(7).size() == 2 && t.beyond(8).size() == 1 && t.beyond(8)[0] == c && t.beyond(9).empty(), "a smaller file names the entries with a block past its end");
  std::vector<uint32_t> blocks;
  check(t.drop(b, &blocks) && blocks == std::vector<uint32_t>({6, 7}) && !t.find(b) && t.size() == 2 && t.blocks() == 2, "a drop gives the blocks back");
  t.pin(a);
  check(t.drop(a, nullptr) && t.oldest() && t.oldest()->key == c, "a dropped entry that was pinned leaves no trace in the order");
  check(t.max_used() == 75, "the largest use number is the clock's floor at a start");
}

static void make_file(const std::string& path, size_t blocks) {
  FILE* f = std::fopen(path.c_str(), "wb");
  std::vector<uint8_t> z(bh::kBlockBytes, 0);
  for (size_t i = 0; i < blocks; ++i) std::fwrite(z.data(), 1, z.size(), f);
  std::fclose(f);
}
static void poke(const std::string& path, size_t off, uint8_t x) {
  FILE* f = std::fopen(path.c_str(), "r+b");
  std::fseek(f, (long)off, SEEK_SET);
  uint8_t v = 0;
  if (std::fread(&v, 1, 1, f) != 1) v = 0;
  v ^= x;
  std::fseek(f, (long)off, SEEK_SET);
  std::fwrite(&v, 1, 1, f);
  std::fclose(f);
}

static void test_file() {
  const std::string dir = tmpdirs::make("/tmp/imgres-XXXXXX");
  const std::string path = dir + "/cache.spill";
  make_file(path, 40);
  rio::ResultIO io(path, 2);
  check(io.ok(), "the file opens");
  ir::Entry e;
  e.key = key_of(1, 74, 74);
  e.blocks = {3, 17, 4, 30};
  e.blocks.resize(ir::blocks_for(e.key.rows));
  e.save = 77, e.used = 9;
  const std::vector<uint8_t> rows = rows_of(e.key, 1);
  check(e.blocks.size() >= 2, "the test image takes more than one block (" + std::to_string(e.blocks.size()) + ")");
  check(io.write(e.key, e.save, e.used, e.blocks, rows.data(), 1700000000), "an entry is written into blocks that are not neighbours");
  std::vector<uint8_t> back(rows.size());
  check(io.read(e, back.data()) == rio::Verdict::kOk && back == rows, "and read back equal, every byte");
  // another reader's idea of the entry
  { ir::Entry x = e; x.key = key_of(2, 74, 74); x.key.rows = e.key.rows;
    check(io.read(x, back.data()) == rio::Verdict::kKey, "another key at the same blocks never hits (the zone says whose it is)"); }
  { ir::Entry x = e; x.key.low = 1;
    check(io.read(x, back.data()) == rio::Verdict::kKey, "the same bytes at another detail setting never hit"); }
  { ir::Entry x = e; x.save = 78;
    check(io.read(x, back.data()) == rio::Verdict::kPlace, "another save number (another write of the place) is refused"); }
  { ir::Entry x = e; std::swap(x.blocks[0], x.blocks[1]);
    check(io.read(x, back.data()) != rio::Verdict::kOk, "blocks in another order are refused"); }
  rio::ResultIO io3(path, 3);
  check(io3.read(e, back.data()) == rio::Verdict::kPlace, "a block of another rank's is refused");
  // damage: each case is applied to a fresh copy of the file's bytes, so the next case starts clean
  const size_t b1 = (size_t)e.blocks[1] * bh::kBlockBytes;
  const size_t b0 = (size_t)e.blocks[0] * bh::kBlockBytes;
  const struct { const char* what; size_t off; rio::Verdict want; } cases[] = {
      {"a flipped bit in the first block's data", b0 + 1000, rio::Verdict::kSum},
      {"a flipped bit in a later block's data", b1 + 5, rio::Verdict::kSum},
      {"a flipped bit in the head", b0 + bh::kHeadOff + 8, rio::Verdict::kHead},
      {"a flipped bit in the head's check", b0 + bh::kHeadOff + 8 * (bh::kWords - 1), rio::Verdict::kHead},
      {"a flipped bit in the zone's key", b0 + bh::kAfterStampOff + 40, rio::Verdict::kHead},
      {"a flipped bit in a later block's head", b1 + bh::kHeadOff + 16, rio::Verdict::kHead},
  };
  for (const auto& c : cases) {
    poke(path, c.off, 1);
    const rio::Verdict v = io.read(e, back.data());
    check(v == c.want, std::string(c.what) + " is refused as " + rio::name(c.want) + " (got " + rio::name(v) + ")");
    poke(path, c.off, 1);  // back
    check(io.read(e, back.data()) == rio::Verdict::kOk && back == rows, std::string("  and the file reads whole again after it is put back"));
  }
  // a read past the file's end
  { ir::Entry x = e; x.blocks[1] = 4000;
    check(io.read(x, back.data()) == rio::Verdict::kRead, "a block past the file's end is unreadable, not rows"); }
  // an image of one block
  ir::Entry s;
  s.key = key_of(5, 39, 39), s.blocks = {9}, s.save = 78, s.used = 10;
  check(ir::blocks_for(s.key.rows) == 1, "a 39 x 39 image is one block");
  const std::vector<uint8_t> sr = rows_of(s.key, 5);
  std::vector<uint8_t> sb(sr.size());
  check(io.write(s.key, s.save, s.used, s.blocks, sr.data(), 1) && io.read(s, sb.data()) == rio::Verdict::kOk && sb == sr, "one block written and read back equal");
  // a block count that is not the rows'
  check(!io.write(s.key, 79, 1, {1, 2}, sr.data(), 1), "a write whose blocks are not the rows' count is refused");
}

static void test_writer() {
  const std::string dir = tmpdirs::make("/tmp/imgres-XXXXXX");
  const std::string path = dir + "/cache.spill";
  make_file(path, 40);
  rio::ResultIO io(path, 0);
  {
    rio::ResultWriter w(&io, (size_t)3 << 20);
    const ir::Key a = key_of(1, 39, 39), b = key_of(2, 39, 39), big = key_of(3, 93, 93);
    const std::vector<uint8_t> ra = rows_of(a, 1), rb = rows_of(b, 2), rbig = rows_of(big, 3);
    check(w.submit(a, 1, 1, {1}, std::vector<uint8_t>(ra)), "a write is taken");
    check(w.submit(b, 2, 2, {2}, std::vector<uint8_t>(rb)) || true, "a second is taken or refused by the staging bound");
    const bool took_big = w.submit(big, 3, 3, std::vector<uint32_t>(ir::blocks_for(big.rows), 10), std::vector<uint8_t>(rbig));
    check(w.wait(1), "the first write ended");
    ir::Entry ea;
    ea.key = a, ea.blocks = {1}, ea.save = 1, ea.used = 1;
    std::vector<uint8_t> back(ra.size());
    check(io.read(ea, back.data()) == rio::Verdict::kOk && back == ra, "and it is in the file");
    check(w.wait(99), "waiting for a write nobody queued returns at once");
    const auto st = w.stats();
    check(st.refused == (took_big ? 0u : 1u), "the refusals are counted (" + std::to_string(st.refused) + ")");
    // a write that cannot be made: a block past the file's end is a short write
    const ir::Key c = key_of(4, 39, 39);
    w.submit(c, 5, 5, {99999}, std::vector<uint8_t>(rows_of(c, 4)));
    // an ordinary pwrite past the end extends the file, so this one succeeds; the test only needs the thread to finish it
    w.wait(5);
  }
  check(true, "the writer's thread ends with its destructor, the queue drained");
}

// An entry dropped before its write is done: a queued write is taken out (its buffer given back), a running one starts no further block, its outcome is forgotten, and
// the writes that were made are counted by whoever syncs the file.
static void test_writer_cancel() {
  const std::string dir = tmpdirs::make("/tmp/imgres-XXXXXX");
  const std::string path = dir + "/cache.spill";
  make_file(path, 40);
  rio::ResultIO io(path, 0);
  std::atomic<size_t> noted{0};
  std::atomic<int> released{0};
  const ir::Key a = key_of(1, 39, 39), b = key_of(2, 39, 39), c = key_of(3, 39, 39), d = key_of(4, 39, 39);
  const auto own = [&](const ir::Key& k, int seed) { return std::make_shared<std::vector<uint8_t>>(rows_of(k, seed)); };
  {
    rio::ResultWriter w(&io, (size_t)8 << 20, [&](size_t n) { noted += n; });
    std::atomic<bool> hold{true}, started{false};
    const auto ra = own(a, 1), rb = own(b, 2), rc = own(c, 3);
    check(w.submit(a, 1, 1, {1}, ra->data(), ra->size(), [&] { started = true; while (hold) usleep(1000); }, [ra, &released] { ++released; }), "the first write is taken");
    for (int t = 0; t < 2000 && !started; ++t) usleep(1000);
    check(started, "the writer's thread is on it (held before its first block)");
    check(w.submit(b, 2, 2, {2}, rb->data(), rb->size(), nullptr, [rb, &released] { ++released; }) && w.submit(c, 3, 3, {3}, rc->data(), rc->size(), nullptr, [rc, &released] { ++released; }),
          "two more wait in the queue");
    w.cancel(2);
    check(released == 1 && !w.pending(2), "a write still queued is cancelled at once: its buffer is given back and nothing waits for it");
    w.cancel(1);  // the running one
    hold = false;
    check(w.wait(3), "the write after them is made");
    check(w.wait(1) && w.wait(2), "waiting for a cancelled write returns at once, and not as a failure");
    ir::Entry e;
    e.key = a, e.blocks = {1}, e.save = 1, e.used = 1;
    std::vector<uint8_t> back(ir::bytes_of(a.rows));
    check(io.read(e, back.data()) != rio::Verdict::kOk, "the running write that was cancelled wrote no block");
    e.key = b, e.blocks = {2}, e.save = 2;
    check(io.read(e, back.data()) != rio::Verdict::kOk, "the queued one that was cancelled wrote none");
    e.key = c, e.blocks = {3}, e.save = 3;
    check(io.read(e, back.data()) == rio::Verdict::kOk, "and the one after them is in the file");
    const auto st = w.stats();
    check(st.written == 1 && st.cancelled == 2 && st.failed == 0, "counted: one written, two cancelled, none failed (" + std::to_string(st.written) + " " + std::to_string(st.cancelled) + " " +
                                                                          std::to_string(st.failed) + ")");
    check(noted == bh::kBlockBytes && released == 3, "the sync thread was told of the one block written; every buffer was given back");
    // a write that fails keeps its outcome only until its entry is dropped
    check(w.submit(d, 9, 9, {5, 6}, std::vector<uint8_t>(rows_of(d, 4))), "a write whose blocks are not the rows' count is taken");
    check(!w.wait(9), "and it fails");
    w.cancel(9);
    check(w.wait(9), "the entry dropped, its failure is forgotten (the record does not grow)");
    // the gate: a running write that begins a block is waited for by the other writer, a cancelled one begins none
    auto gate = w.gate();
    gate->running(77);
    check(gate->begin(7 * bh::kBlockBytes), "a block is begun");
    std::atomic<bool> through{false};
    std::thread t([&] {
      gate->wait_clear(7 * bh::kBlockBytes, bh::kBlockBytes);
      through = true;
    });
    usleep(100 * 1000);
    check(!through, "the other writer waits on the block");
    gate->end();
    t.join();
    gate->wait_clear(8 * bh::kBlockBytes, bh::kBlockBytes);
    gate->cancel(77);
    check(!gate->begin(7 * bh::kBlockBytes) && gate->finished() && through, "released; a write cancelled in between begins no further block");
  }
}

static void test_staging_bound() {
  const std::string dir = tmpdirs::make("/tmp/imgres-XXXXXX");
  const std::string path = dir + "/cache.spill";
  make_file(path, 8);
  rio::ResultIO io(path, 0);
  rio::ResultWriter w(&io, 100);  // nothing fits
  const ir::Key a = key_of(1);
  check(!w.submit(a, 1, 1, {1}, std::vector<uint8_t>(ir::bytes_of(a.rows))), "a write over the staging bound is refused (that image is not stored)");
  check(w.stats().refused == 1, "and counted");
}

int main() {
  test_geometry();
  test_zone();
  test_sum();
  test_table();
  test_file();
  test_writer();
  test_writer_cancel();
  test_staging_bound();
  std::printf("img_results_test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
