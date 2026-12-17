// The disk tier's file header and the start's scan of every block's head (model/file_header.h, head_scan.h, disk_file.cpp), on the host, with real
// files: the header's words against an oracle written from the layout alone; every byte; the copies torn in A, in B, in both, and an update torn
// between them; another block size in the header; the scan over a file of any size, with never-written parts, torn heads and holes, with one
// read in flight and with thirty-two.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "model/disk_file.h"
#include "model/tests/tmp_dirs.h"

namespace fh = model::fileheader;
namespace bh = model::blockhead;
namespace df = model::diskfile;

namespace {
int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
  }
}
uint64_t rs = 0xF11E5EED;
uint64_t rnd() {
  rs = rs * 6364136223846793005ull + 1442695040888963407ull;
  return rs >> 11;
}

void put64(uint8_t* p, int word, uint64_t v) {
  for (int i = 0; i < 8; ++i) p[word * 8 + i] = (uint8_t)(v >> (8 * i));
}
uint64_t get64(const uint8_t* p, int word) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (uint64_t)p[word * 8 + i] << (8 * i);
  return v;
}
// the oracle: the page written byte by byte from the layout's description
void oracle_page(const fh::FileHeader& f, uint8_t* page) {
  std::memset(page, 0, 4096);
  put64(page, 0, 0x3130484647514344ull);  // "DCGQFH01"
  put64(page, 1, f.generation);
  put64(page, 2, (uint64_t)f.block_bytes | (uint64_t)f.data_bytes << 32);
  put64(page, 3, (uint64_t)f.zone_bytes | (uint64_t)f.head_words << 32);
  put64(page, 4, (uint64_t)f.cache_format.number | (uint64_t)f.model_results.number << 32);
  put64(page, 5, f.image_encoder.number);
  put64(page, 6, f.cache_format.from_save);
  put64(page, 7, f.model_results.from_save);
  put64(page, 8, f.image_encoder.from_save);
  put64(page, 9, f.image_bytes);
  put64(page, 10, f.snap_bytes);
  put64(page, 11, f.end_bytes);
  put64(page, 12, f.set);
  put64(page, 13, f.rank);
  uint64_t h = 0x3130484647514344ull;
  for (int i = 0; i < 15; ++i) {
    h ^= get64(page, i);
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
  }
  put64(page, 15, h);
}
fh::FileHeader random_header() {
  fh::FileHeader f = fh::fresh(1 + rnd() % 1000);
  f.cache_format = {(uint32_t)(rnd() % 100), rnd() % 100000};
  f.model_results = {(uint32_t)(rnd() % 100), rnd() % 100000};
  f.image_encoder = {(uint32_t)(rnd() % 100), rnd() % 100000};
  f.image_bytes = rnd(), f.snap_bytes = rnd(), f.end_bytes = rnd(), f.set = rnd(), f.rank = (uint32_t)(rnd() % 4);
  return f;
}
bool same(const fh::FileHeader& a, const fh::FileHeader& b) {
  return a.generation == b.generation && a.block_bytes == b.block_bytes && a.data_bytes == b.data_bytes && a.zone_bytes == b.zone_bytes &&
         a.head_words == b.head_words && a.cache_format.number == b.cache_format.number && a.cache_format.from_save == b.cache_format.from_save &&
         a.model_results.number == b.model_results.number && a.model_results.from_save == b.model_results.from_save &&
         a.image_encoder.number == b.image_encoder.number && a.image_encoder.from_save == b.image_encoder.from_save && a.image_bytes == b.image_bytes &&
         a.snap_bytes == b.snap_bytes && a.end_bytes == b.end_bytes && a.set == b.set && a.rank == b.rank;
}

std::string tmpdir() { return tmpdirs::make("/tmp/file_header_test.XXXXXX"); }
// a file of `blocks` blocks (sparse), with the header's two copies written
void make_file(const std::string& path, size_t blocks, const fh::FileHeader& h) {
  const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  (void)!ftruncate(fd, (off_t)(blocks * bh::kBlockBytes));
  std::string why;
  if (!df::write_header(fd, h, &why)) std::printf("write_header: %s\n", why.c_str());
  close(fd);
}
void poke(const std::string& path, size_t off, const std::vector<uint8_t>& bytes) {
  const int fd = open(path.c_str(), O_RDWR);
  (void)!pwrite(fd, bytes.data(), bytes.size(), (off_t)off);
  close(fd);
}
bool got_count_ok(const bh::ScanResult& s, const std::set<size_t>& wrote) {
  std::set<size_t> got;
  for (const auto& h : s.heads) got.insert(h.block);
  return got == wrote;
}
}  // namespace

int main() {
  // the layout and the words
  check(fh::kCopyAOff == 0 && fh::kCopyBOff == 393216 && fh::kCopyBytes == 4096 && fh::kWords == 16, "the places of the two copies");
  {
    const fh::FileHeader f = fh::fresh(7);
    check(f.generation == 7 && f.block_bytes == 786432 && f.data_bytes == 729088 && f.zone_bytes == 57344 && f.head_words == (uint32_t)bh::kWords &&
              f.cache_format.number == model::cachever::kCacheFormat && f.cache_format.from_save == 1 && f.model_results.from_save == 1 &&
              f.image_encoder.number == model::cachever::kImageEncoder && f.image_encoder.from_save == 1 && fh::layout_ok(f),
          "a fresh header: this build's sizes and numbers, each counting from save number 1");
    int eq = 0, back = 0;
    for (int t = 0; t < 3000; ++t) {
      const fh::FileHeader r = random_header();
      uint8_t want[4096], got[4096];
      oracle_page(r, want);
      std::memset(got, 0xEE, sizeof got);
      fh::pack(r, got);
      eq += std::memcmp(want, got, 4096) == 0;
      fh::FileHeader b;
      back += fh::unpack(want, &b) == fh::Reading::kOk && same(r, b);
    }
    check(eq == 3000 && back == 3000, "the page is the oracle's and every field comes back (" + std::to_string(eq) + ", " + std::to_string(back) + " of 3000)");
  }
  // the engine's sizes, the file set and the rank; what this build refuses a file for; what the four ranks' files must agree on
  {
    const fh::FileHeader f = fh::fresh(3, 2916352, 2906112, 6074368, 0xABCDEF0123ull, 2);
    check(f.image_bytes == 2916352 && f.snap_bytes == 2906112 && f.end_bytes == 6074368 && f.set == 0xABCDEF0123ull && f.rank == 2 && f.generation == 3,
          "a fresh header carries the engine's three sizes, the file set and the rank");
    check(fh::refusal_of(f, 2916352, 2906112, 6074368, 2).empty(), "the file of this engine and rank is reused");
    check(!fh::refusal_of(f, 2916353, 2906112, 6074368, 2).empty() && !fh::refusal_of(f, 2916352, 2906113, 6074368, 2).empty() &&
              !fh::refusal_of(f, 2916352, 2906112, 5668864, 2).empty(),
          "another size of a piece's image, of a window marker or of the end marker (the drafter's windows) is refused");
    check(fh::refusal_of(f, 2916352, 2906112, 5668864, 2).find("another size") != std::string::npos, "and it says so");
    check(!fh::refusal_of(f, 2916352, 2906112, 6074368, 1).empty(), "a file of another rank is refused");
    fh::FileHeader g = f;
    g.cache_format.number += 1;
    check(!fh::refusal_of(g, 2916352, 2906112, 6074368, 2).empty() && fh::refusal_of(g, 2916352, 2906112, 6074368, 2).find("cache format") != std::string::npos,
          "another cache format number is refused");
    g = f, g.model_results.number += 1;
    check(!fh::refusal_of(g, 2916352, 2906112, 6074368, 2).empty() && fh::refusal_of(g, 2916352, 2906112, 6074368, 2).find("model results") != std::string::npos,
          "another model-results number is refused");
    g = f, g.image_encoder.number += 1;
    check(fh::refusal_of(g, 2916352, 2906112, 6074368, 2).empty(), "another image-encoder number is stored and not acted on");
    // identity consists of the file set and each of the three numbers, nothing else
    const uint64_t id = fh::identity(f);
    g = f, g.set += 1;
    check(fh::identity(g) != id, "another file set is another identity");
    g = f, g.cache_format.number += 1;
    check(fh::identity(g) != id, "another cache format number is another identity");
    g = f, g.model_results.number += 1;
    check(fh::identity(g) != id, "another model-results number is another identity");
    g = f, g.image_encoder.number += 1;
    check(fh::identity(g) != id, "another image-encoder number is another identity");
    g = f, g.generation += 5, g.rank = 0, g.image_bytes += 1, g.cache_format.from_save += 3;
    check(fh::identity(g) == id, "the generation, the rank, the sizes and the saves a number counts from are not part of it");
  }
  // every byte of the used words and of the rest of the first 512 bytes; the page past 512 is not read
  {
    const fh::FileHeader f = random_header();
    uint8_t page[4096];
    fh::pack(f, page);
    fh::FileHeader b;
    int accepted = 0, rest = 0, tail = 0, tail_n = 0;
    for (size_t i = 0; i < bh::kAtomicBytes; ++i) {
      uint8_t s[4096];
      std::memcpy(s, page, sizeof s);
      s[i] ^= 0x21;
      const bool ok = fh::unpack(s, &b) == fh::Reading::kOk;
      (i < fh::kWords * 8 ? accepted : rest) += ok;
    }
    for (size_t i = bh::kAtomicBytes; i < 4096; i += 97) {
      uint8_t s[4096];
      std::memcpy(s, page, sizeof s);
      s[i] ^= 0x21;
      ++tail_n, tail += fh::unpack(s, &b) == fh::Reading::kOk;
    }
    uint8_t zero[4096] = {};
    check(accepted == 0 && rest == 0, "no changed byte of the first 512 bytes is accepted");
    check(tail == tail_n, "the page past its first 512 bytes is not read");
    check(fh::unpack(zero, &b) == fh::Reading::kMagic, "a page of zeros has no header");
  }
  // the choice of copy: torn in A, in B, in both, and an update torn between them
  {
    fh::FileHeader g1 = fh::fresh(1), g2 = fh::fresh(2);
    g2.model_results = {5, 40};
    uint8_t a1[4096], b1[4096], a2[4096], b2[4096], bad[4096];
    fh::pack(g1, a1), fh::pack(g1, b1), fh::pack(g2, a2), fh::pack(g2, b2);
    fh::pack(g1, bad);
    bad[40] ^= 0x01;  // torn
    auto p = fh::pick(a1, b1);
    check(p.ok && p.from == 'A' && p.header.generation == 1, "two good copies of the same generation: A is taken");
    p = fh::pick(a2, b1);
    check(p.ok && p.from == 'A' && p.header.generation == 2 && p.header.model_results.number == 5, "A written, B not yet: the newer, A");
    p = fh::pick(a1, b2);
    check(p.ok && p.from == 'B' && p.header.generation == 2, "B the newer: B");
    p = fh::pick(a2, b2);
    check(p.ok && p.from == 'A' && p.header.generation == 2, "both updated: A");
    p = fh::pick(bad, b1);
    check(p.ok && p.from == 'B' && !p.a_good && p.b_good, "copy A torn: B is taken");
    p = fh::pick(bad, b2);
    check(p.ok && p.from == 'B' && p.header.generation == 2, "copy A torn in an update to generation 2 (B has it, A was the first written: only possible if A completed): B");
    p = fh::pick(a1, bad);
    check(p.ok && p.from == 'A', "copy B torn: A is taken");
    p = fh::pick(a2, bad);
    check(p.ok && p.from == 'A' && p.header.generation == 2, "copy B torn in the update: A, the new one");
    p = fh::pick(bad, bad);
    check(!p.ok && !p.a_good && !p.b_good, "both torn: no header");
    uint8_t zero[4096] = {};
    p = fh::pick(zero, zero);
    check(!p.ok, "a file with no header at all: none");
    p = fh::pick(bad, zero);
    check(!p.ok, "one torn and one empty: none");
    // a torn copy at every position of the used bytes, A then B
    int fine = 0;
    for (size_t i = 0; i < fh::kWords * 8; ++i) {
      uint8_t s[4096];
      std::memcpy(s, a2, sizeof s);
      s[i] ^= 0x80;
      const auto q = fh::pick(s, b1);  // A (generation 2) torn at byte i, B the old one; the choice is B
      const auto r = fh::pick(a1, s);  // B torn, A old; the choice is A
      fine += q.ok && q.from == 'B' && r.ok && r.from == 'A';
    }
    check(fine == fh::kWords * 8, "a copy torn at any byte is passed over for the other");
  }
  // real files: written and read, with the copies spoiled in the file itself
  {
    const std::string dir = tmpdir(), path = dir + "/f.spill";
    const fh::FileHeader h = fh::fresh(1);
    make_file(path, 4, h);
    auto r = df::read_header(path);
    check(r.ok && r.pick.from == 'A' && same(r.pick.header, h) && r.why.empty(), "a file made with its header: read, generation 1");
    {  // the file is exactly what pack makes at the two places
      std::vector<uint8_t> want(4096), got(4096);
      fh::pack(h, want.data());
      const int fd = open(path.c_str(), O_RDONLY);
      bool eq = true;
      for (const size_t off : {fh::kCopyAOff, fh::kCopyBOff}) eq &= pread(fd, got.data(), 4096, (off_t)off) == 4096 && got == want;
      close(fd);
      check(eq, "both copies are on the disk, at 0 and at 384 KiB, as pack makes them");
    }
    poke(path, fh::kCopyAOff + 8, {0xFF, 0xFF});  // A torn
    r = df::read_header(path);
    check(r.ok && r.pick.from == 'B' && !r.pick.a_good && r.pick.b_good, "A torn in the file: read from B");
    make_file(path, 4, h);
    poke(path, fh::kCopyBOff + 100, {0x12});  // B torn
    r = df::read_header(path);
    check(r.ok && r.pick.from == 'A' && r.pick.a_good && !r.pick.b_good, "B torn in the file: read from A");
    poke(path, fh::kCopyAOff + 0, {0x00, 0x00});  // and A too
    r = df::read_header(path);
    check(!r.ok && !r.why.empty() && r.why.find("no good copy") != std::string::npos, "both torn: no header, and it says why: " + r.why);
    // an update: A written with generation 2 and B not gives A; a crash in the middle of writing A gives B
    make_file(path, 4, h);
    fh::FileHeader g2 = h;
    g2.generation = 2, g2.model_results = {9, 77};
    {
      std::vector<uint8_t> page(4096);
      fh::pack(g2, page.data());
      poke(path, fh::kCopyAOff, page);
      r = df::read_header(path);
      check(r.ok && r.pick.from == 'A' && r.pick.header.generation == 2 && r.pick.header.model_results.number == 9 && r.pick.header.model_results.from_save == 77,
            "A has the update, B not yet: generation 2 from A, the version and the save it counts from");
      poke(path, fh::kCopyAOff + 512, std::vector<uint8_t>(10, 0xAA));  // bytes past the first 512 are not the header's, so A still reads
      r = df::read_header(path);
      check(r.ok && r.pick.from == 'A', "bytes of the page past the first 512 do not matter");
      std::vector<uint8_t> half(page.begin(), page.begin() + 20);  // A torn mid-write, with its first 20 bytes new and the rest the old generation's
      fh::pack(h, page.data());
      std::memcpy(page.data(), half.data(), 20);
      poke(path, fh::kCopyAOff, page);
      r = df::read_header(path);
      check(r.ok && r.pick.from == 'B' && r.pick.header.generation == 1, "A torn between two generations: B, generation 1");
    }
    // another block size in the header: not a file of this layout, although both copies are good
    for (int which = 0; which < 4; ++which) {
      fh::FileHeader o = h;
      (which == 0 ? o.block_bytes : which == 1 ? o.data_bytes : which == 2 ? o.zone_bytes : o.head_words) += 4096;
      make_file(path, 4, o);
      r = df::read_header(path);
      check(!r.ok && r.pick.ok && !fh::layout_ok(o) && r.why.find("other sizes") != std::string::npos, "a header with another " + std::string(which == 0 ? "block" : which == 1 ? "data area" : which == 2 ? "zone" : "head") + " size is refused: " + r.why);
    }
    // no file, a file shorter than the header, an empty file
    r = df::read_header(dir + "/none.spill");
    check(!r.ok && !r.why.empty(), "no file: no header");
    {
      const int fd = open((dir + "/short.spill").c_str(), O_RDWR | O_CREAT, 0600);
      (void)!ftruncate(fd, 100);
      close(fd);
      r = df::read_header(dir + "/short.spill");
      check(!r.ok && r.why.find("no good copy") != std::string::npos, "a file of 100 bytes: no header");
    }
    unlink(path.c_str());
  }
  // the scan
  {
    const std::string dir = tmpdir(), path = dir + "/s.spill";
    const size_t nb = 90;
    make_file(path, nb, fh::fresh(1));
    std::set<size_t> wrote;
    bh::BlockHead max_h;
    uint64_t max_save = 0;
    uint32_t max_handle = 0;
    const int fd = open(path.c_str(), O_RDWR);
    for (size_t b = 1; b < nb; b += 1 + rnd() % 5) {  // blocks with heads, others never written (holes)
      bh::BlockHead h;
      h.save = 1 + rnd() % 100000, h.kind = bh::kPiece, h.rank = 1, h.handle = (uint32_t)(1 + rnd() % 500), h.list = (int)(rnd() % 4), h.piece = (int)(rnd() % 300);
      h.used = rnd() % 1000, h.block = (uint32_t)b;
      std::vector<uint8_t> page(4096);
      bh::head_pack(h, page.data());
      (void)!pwrite(fd, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
      wrote.insert(b);
      max_save = std::max(max_save, h.save), max_handle = std::max(max_handle, h.handle);
    }
    // a torn head (a byte flipped), a page of garbage, and a head at block 0's place (the file header's block: never read)
    std::vector<size_t> torn, garbage;
    for (size_t b = 1; b < nb && torn.size() < 3; ++b)
      if (wrote.count(b)) {
        std::vector<uint8_t> page(4096);
        (void)!pread(fd, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
        page[16] ^= 0x44;
        (void)!pwrite(fd, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
        torn.push_back(b);
        wrote.erase(b);
      }
    for (size_t b = nb - 1; b > 0 && garbage.size() < 2; --b)
      if (!wrote.count(b)) {
        std::vector<uint8_t> page(4096);
        for (auto& x : page) x = (uint8_t)rnd();
        (void)!pwrite(fd, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
        garbage.push_back(b);
      }
    {
      bh::BlockHead h;
      h.save = 999999999, h.kind = bh::kPiece, h.handle = 77777, h.block = 0;
      std::vector<uint8_t> page(4096);
      bh::head_pack(h, page.data());
      (void)!pwrite(fd, page.data(), 4096, (off_t)(bh::kHeadOff));  // block 0
    }
    close(fd);
    // the expectation's maxima are over the valid heads only (torn heads, garbage and block 0's head are not valid heads)
    max_save = 0, max_handle = 0;
    {
      const int fd2 = open(path.c_str(), O_RDONLY);
      for (const size_t b : wrote) {
        std::vector<uint8_t> page(4096);
        (void)!pread(fd2, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
        bh::BlockHead h;
        bh::head_unpack(page.data(), &h);
        max_save = std::max(max_save, h.save), max_handle = std::max(max_handle, h.handle);
      }
      close(fd2);
    }
    for (const int in_flight : {1, 4, 32, 100}) {
      bh::ScanResult s;
      std::string why;
      const bool ok = df::scan(path, nb * bh::kBlockBytes, in_flight, &s, &why);
      std::set<size_t> got;
      bool sorted = true;
      for (size_t i = 0; i < s.heads.size(); ++i) {
        got.insert(s.heads[i].block);
        sorted &= i == 0 || s.heads[i - 1].block < s.heads[i].block;
      }
      check(ok && s.blocks == nb - 1 && s.failed == 0 && got == wrote && sorted, "the scan with " + std::to_string(in_flight) + " in flight finds exactly the " + std::to_string(wrote.size()) + " valid heads, by block, and not block 0's, the torn or the garbage");
      check(s.max_save == max_save && s.max_handle == max_handle, "and the largest save and handle among them (" + std::to_string(s.max_save) + ", " + std::to_string(s.max_handle) + ")");
      check(s.find(*wrote.begin()) && !s.find(0) && !s.find(torn[0]) && !s.find(garbage[0]), "find: a head's block, not the others");
    }
    // a read that fails is tried once more: a transient fault costs nothing, while a persistent one is counted and its block is taken to hold no head
    {
      const size_t b0 = *wrote.begin(), b1 = *std::next(wrote.begin());
      bh::ScanResult s1;
      std::string w1;
      int calls = 0;
      std::set<size_t> asked;
      const bool ok1 = df::scan(path, nb * bh::kBlockBytes, 4, &s1, &w1, [&](size_t b, int attempt) {
        if (attempt == 1) ++calls, asked.insert(b);
        return !(b == b0 && attempt == 0);  // the first read of block b0 fails, the second does not
      });
      std::set<size_t> got1;
      for (const auto& h : s1.heads) got1.insert(h.block);
      check(ok1 && s1.failed == 0 && got1 == wrote && calls == 1 && asked == std::set<size_t>({b0}), "a read that fails once is read again and found: nothing failed, the head is there (one retry)");
      bh::ScanResult s2;
      df::scan(path, nb * bh::kBlockBytes, 4, &s2, &w1, [&](size_t b, int) { return b != b1; });  // both reads of block b1 fail
      std::set<size_t> got2;
      for (const auto& h : s2.heads) got2.insert(h.block);
      std::set<size_t> want2 = wrote;
      want2.erase(b1);
      check(s2.failed == 1 && got2 == want2, "a read that fails twice is counted, its block holds no head, the others are found");
      uint64_t max2 = 0;
      for (const auto& h : s2.heads) max2 = std::max(max2, h.save);
      check(s2.max_save == max2, "and the largest save is the largest of the heads found (the failed block's number is not known)");
    }
    // a head that says it is another block's (a block copied elsewhere) is no head
    {
      const size_t b = *wrote.begin();
      std::vector<uint8_t> page(4096);
      const int fd3 = open(path.c_str(), O_RDWR);
      (void)!pread(fd3, page.data(), 4096, (off_t)(b * bh::kBlockBytes + bh::kHeadOff));
      bh::BlockHead h;
      bh::head_unpack(page.data(), &h);
      const size_t other = b + 1;
      std::vector<uint8_t> moved(4096);
      h.block = (uint32_t)b;  // as written at b, copied to the next block that has no head
      bh::head_pack(h, moved.data());
      size_t dst = 0;
      for (size_t c = other; c < nb; ++c)
        if (!wrote.count(c) && std::find(garbage.begin(), garbage.end(), c) == garbage.end()) {
          dst = c;
          break;
        }
      (void)!pwrite(fd3, moved.data(), 4096, (off_t)(dst * bh::kBlockBytes + bh::kHeadOff));
      close(fd3);
      bh::ScanResult s3;
      std::string w3;
      df::scan(path, nb * bh::kBlockBytes, 4, &s3, &w3);
      check(dst != 0 && !s3.find(dst) && s3.find(b), "a head copied to another block says it is its first block's: it is no head there");
      const int fd4 = open(path.c_str(), O_RDWR);
      std::vector<uint8_t> zero(4096, 0);
      (void)!pwrite(fd4, zero.data(), 4096, (off_t)(dst * bh::kBlockBytes + bh::kHeadOff));
      close(fd4);
    }
    // a file of another size: one block (only the header's), none, a size that is not whole blocks, a file shorter than it says
    bh::ScanResult s;
    std::string why;
    check(df::scan(path, bh::kBlockBytes, 8, &s, &why) && s.blocks == 0 && s.heads.empty() && s.max_save == 0, "a file of the header's one block has nothing to scan");
    check(df::scan(path, 0, 8, &s, &why) && s.blocks == 0 && s.heads.empty(), "a file of no bytes");
    check(df::scan(path, 10 * bh::kBlockBytes + 65536, 8, &s, &why) && s.blocks == 9 && s.heads.size() == [&] {
            size_t n = 0;
            for (const size_t b : wrote) n += b < 10;
            return n;
          }(),
          "the scan of the first ten blocks and a grain over reads the nine blocks after the header");
    check(df::scan(path, (nb + 5) * bh::kBlockBytes, 8, &s, &why) && s.blocks == nb + 4 && s.failed == 5 && got_count_ok(s, wrote), "a file shorter than it says: the reads past its end are failed ones, the heads before them are found");
    check(!df::scan(dir + "/none", 10 * bh::kBlockBytes, 8, &s, &why) && !why.empty(), "no file: false, with why");
    unlink(path.c_str());
  }
  // the zone of a block: pages 3 to 14, read whole
  {
    const std::string dir = tmpdir(), path = dir + "/z.spill";
    const size_t nb = 6;
    make_file(path, nb, fh::fresh(1));
    std::vector<uint8_t> pat(bh::kAfterStampBytes);
    for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t)(i * 31 + 7);
    const int fd = open(path.c_str(), O_RDWR);
    const bool wrote = fd >= 0 && pwrite(fd, pat.data(), pat.size(), (off_t)(3 * bh::kBlockBytes + bh::kAfterStampOff)) == (ssize_t)pat.size();
    if (fd >= 0) close(fd);
    std::vector<std::vector<uint8_t>> got;
    std::vector<uint8_t> ok;
    std::string why;
    check(wrote && df::read_zones(path, {3, 2, 40, 3}, 4, &got, &ok, &why) && got.size() == 4 && ok == std::vector<uint8_t>({1, 1, 0, 1}) && got[0] == pat && got[3] == pat &&
              got[1] == std::vector<uint8_t>(bh::kAfterStampBytes, 0) && got[2].empty(),
          "the zones of several blocks are their pages 3 to 14, whole, read together: a block never written reads as zeros, one past the file's end is unreadable (ok 0), a block twice is read twice");
    std::vector<size_t> many;
    for (size_t i = 0; i < 200; ++i) many.push_back(i % 5);
    check(df::read_zones(path, many, 32, &got, &ok, &why) && got.size() == 200 && std::count(ok.begin(), ok.end(), 1) == 200 && got[3] == pat && got[103] == pat, "two hundred zones with 32 reads at a time, all there");
    check(df::read_zones(path, {}, 4, &got, &ok, &why) && got.empty(), "no blocks: nothing read");
    check(!df::read_zones(dir + "/none", {1}, 4, &got, &ok, &why) && !why.empty(), "no file: false, with why");
    unlink(path.c_str());
  }
  std::printf(g_fail ? "FAILED %d of %d\n" : "file_header_test: all %d checks passed\n", g_fail ? g_fail : g_checks, g_checks);
  return g_fail != 0;
}
