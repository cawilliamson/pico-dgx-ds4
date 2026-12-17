// A fake device for the store's bookkeeping (model/store_core.h; host only): every number carries a 64-bit tag, the content
// the line's kernels last wrote there; copies, images and read-backs move tags. An image's sum going out is a hash of the tags
// that went out, and coming back of the tags that came back, so a read-back checks equal unless a test spoils the image. That
// lets a test say "the bytes this conversation reads back are the bytes it wrote" with no GPU. The disk tier is a size;
// writes are immediate. Every call is recorded (name, arguments, in order). In a replay the answers the engine's device, the
// ring and the clock gave are the trace's.
#pragma once
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/store_core.h"

namespace model::detail {

// The disk tier's file as the drive keeps it, for a crash test. Every write the device is asked for, every sync and every index the
// core replaced (an atomic, durable replace of a small file: keepfile::write_atomic) is an event, in the order they happened. A crash is
// "the first n events happened": what a restart finds on the media then depends on what the drive had written out. Bytes are modelled
// per 512-byte sector: a sector holds (which write, which sector of that write), so a read-back sees exactly the writes that reached it,
// whole or torn, and an image is intact only when every one of its sectors is its own write's, in order.
class FakeFile {
 public:
  static constexpr size_t kSector = 512;
  static constexpr size_t kBlockLen = model::sgeom::kQuarterDiskBytes;  // a later block of an image is written whole
  // What one write carried: the fake device's own record of an image (tags, and a head for a quarter or a bookmark)
  struct Payload {
    int kind = 0;  // kinds: 0 is a whole image (tags), 1 a quarter image (tags[0] and the head), 2 a bookmark image (tags and the head), 3 a later block of one, and 4 a copy of the file header
    std::vector<uint64_t> tags;
    model::blockhead::BlockHead head;
    std::vector<size_t> later;  // kind 2: the offsets of the image's blocks after the first, each written whole by a write of kind 3
    std::vector<model::blockhead::BlockHead> later_heads;  // kind 2: the heads of those blocks, in the same order
    std::vector<uint8_t> raw;  // kind 4: a copy of the file header, as written
    std::vector<uint8_t> zone;  // kinds 1 and 2: the first block's pages 3 to 14 as written (the whole 12 pages; empty means none)
  };
  struct Ev {
    enum Kind { kWrite, kSync, kIndex } kind = kWrite;
    size_t off = 0, len = 0;  // kWrite
    uint64_t wid = 0;         // kWrite: the write's number (an index into payload)
    std::vector<uint8_t> index;  // kIndex: the file's whole content
  };
  std::vector<Ev> ev;
  std::vector<Payload> payload;

  void write(size_t off, size_t len, Payload p) {
    Ev e;
    e.kind = Ev::kWrite, e.off = off, e.len = len, e.wid = payload.size();
    ev_of_.push_back(ev.size());
    payload.push_back(std::move(p));
    ev.push_back(std::move(e));
    if (sync_every && ++since_sync_ >= sync_every) sync();  // the file's sync thread syncs after this many writes
  }
  size_t sync_every = 0;  // 0 means no sync except the core's own
  void sync() {
    ev.emplace_back();
    ev.back().kind = Ev::kSync;
    since_sync_ = 0;
  }
  void index(std::vector<uint8_t> bytes) {
    if (last_index_ == bytes) return;
    Ev e;
    e.kind = Ev::kIndex, e.index = bytes;
    last_index_ = std::move(bytes);
    ev.push_back(std::move(e));
  }

  // A run of sectors on the media: `nsec` sectors from the key, holding sectors src.. of write `wid`
  struct Run {
    uint64_t nsec = 0, wid = 0, src = 0;
  };
  struct Media {
    std::map<uint64_t, Run> runs;  // keyed by first sector; runs never overlap
    std::vector<uint8_t> index;    // the index file ("" before the first one is written)
    // sectors [at, at + nsec) now hold sectors src.. of write wid; whatever was there is overwritten
    void put(uint64_t at, uint64_t nsec, uint64_t wid, uint64_t src) {
      if (!nsec) return;
      const uint64_t end = at + nsec;
      auto it = runs.lower_bound(at);
      if (it != runs.begin()) {
        auto p = std::prev(it);
        if (p->first + p->second.nsec > at) it = p;  // the run before it reaches into the range
      }
      std::vector<std::pair<uint64_t, Run>> keep;
      while (it != runs.end() && it->first < end) {
        const uint64_t s = it->first, e = s + it->second.nsec;
        const Run r = it->second;
        it = runs.erase(it);
        if (s < at) keep.push_back({s, Run{at - s, r.wid, r.src}});
        if (e > end) keep.push_back({end, Run{e - end, r.wid, r.src + (end - s)}});
      }
      for (auto& k : keep) runs.insert(k);
      runs[at] = Run{nsec, wid, src};
    }
  };

  // How a crash leaves the writes not yet synced: `keep` says which of them reached the media whole (the drive's cache wrote them out in
  // some order, or not at all), and `tear` says that the last one of them is cut to its first half, in sectors of 512 B or 4 KiB (a power cut in
  // the middle of a write the drive had begun)
  enum class Keep { kNone, kAll, kOdd, kEven };
  struct Cut {
    Keep keep = Keep::kNone;
    size_t tear = 0;       // 0 means no tear; otherwise the unit (512 or 4096) at which the last unsynced write is cut, to its first half
    bool suffix = false;   // the tear keeps the second half instead, so the end of the block (its head) is new and the rest is what was there
  };
  // The media after the first n events and the cut. Writes before the last sync are all present, in order; an index is present from the
  // event on (it is durable when written). A file made by `after` starts from the media a crash left, and its events are the ones since.
  Media crash(size_t n, Cut cut) const {
    Media m = base_;
    std::vector<size_t> pending;  // events of writes since the last sync
    auto apply = [&](size_t i, size_t unit, bool suffix) {  // unit 0 means the whole write; otherwise its first half (or second), in whole units
      const Ev& e = ev[i];
      const uint64_t total = e.len / kSector;
      uint64_t nsec = total;
      if (unit) {
        const uint64_t per = unit / kSector, units = total / per;
        nsec = units >= 2 ? (units / 2) * per : 0;
      }
      const uint64_t skip = suffix && unit ? total - nsec : 0;
      m.put(e.off / kSector + skip, nsec, e.wid, skip);
    };
    for (size_t i = from_; i < n && i < ev.size(); ++i) {
      const Ev& e = ev[i];
      if (e.kind == Ev::kSync) {
        for (const size_t p : pending) apply(p, 0, false);
        pending.clear();
      } else if (e.kind == Ev::kWrite) {
        pending.push_back(i);
      } else {
        m.index = e.index;
      }
    }
    for (size_t j = 0; j < pending.size(); ++j) {
      const bool last = j + 1 == pending.size();
      const bool whole = cut.keep == Keep::kAll || (cut.keep == Keep::kOdd && j % 2 == 1) || (cut.keep == Keep::kEven && j % 2 == 0);
      if (last && cut.tear) apply(pending[j], cut.tear, cut.suffix);
      else if (whole) apply(pending[j], 0, false);
    }
    return m;
  }
  // A file that continues after a crash: the media the crash left is its starting point, and its events (and the writes numbered so far) are this file's
  // as they were, so that what the media holds can still be looked up; what is logged from here on is new.
  FakeFile after(const Media& m) const {
    FakeFile f = *this;
    f.base_ = m, f.from_ = ev.size(), f.last_index_ = m.index;
    return f;
  }
  const Ev& write_of(uint64_t wid) const { return ev[ev_of_[wid]]; }
  const Media& base() const { return base_; }  // the media a file made by after() starts from (empty for one that starts at the beginning)
  size_t from() const { return from_; }        // the first event that is this file's own
  // What the media holds at sectors [off, off + len), in order: the write each stretch comes from and where in it (kHole means nothing was written)
  static constexpr uint64_t kHole = UINT64_MAX;
  std::vector<Run> cover(const Media& m, size_t off, size_t len) const {
    std::vector<Run> out;
    uint64_t at = off / kSector;
    const uint64_t end = at + len / kSector;
    auto it = m.runs.upper_bound(at);
    if (it != m.runs.begin()) --it;
    while (at < end) {
      while (it != m.runs.end() && it->first + it->second.nsec <= at) ++it;
      if (it == m.runs.end() || it->first >= end) {
        out.push_back(Run{end - at, kHole, 0});
        break;
      }
      if (it->first > at) {
        out.push_back(Run{it->first - at, kHole, 0});
        at = it->first;
      }
      const uint64_t from = at - it->first, take = std::min(end, it->first + it->second.nsec) - at;
      out.push_back(Run{take, it->second.wid, it->second.src + from});
      at += take;
    }
    return out;
  }
  // The write from which sectors [off, off + len) are whole and in order on the media, or -1 (nothing, a tear, or another write over part)
  int64_t intact(const Media& m, size_t off, size_t len) const {
    const auto it = m.runs.find(off / kSector);
    if (it == m.runs.end() || it->second.src != 0) return -1;
    const Ev& w = ev[ev_of_[it->second.wid]];
    if (w.off != off || w.len != len || it->second.nsec != len / kSector) return -1;
    return (int64_t)it->second.wid;
  }

 private:
  std::vector<uint8_t> last_index_;
  std::vector<size_t> ev_of_;
  size_t since_sync_ = 0;  // writes since the last sync
  Media base_;                 // the media the file starts from (after)
  size_t from_ = 0;            // the first event that is this file's own
};

class FakeDev : public StoreDev {
 public:
  // --- content
  std::map<uint32_t, uint64_t> tag;             // number -> content tag (absent: never written)
  std::map<size_t, std::vector<uint64_t>> image;  // file offset -> the tags that went out there (one for a cache entry)
  std::map<size_t, uint64_t> out_sum, back_sum;
  std::map<int, std::vector<Nums>> rows;         // unit -> the device's rows (kKvSlots lists)
  uint64_t next_tag = 1000;
  size_t file_size = 0;
  std::string file_path;
  std::time_t clock_now = 1700000000;
  bool opened = false;
  uint64_t seq = 0;
  // --- the file as bytes (a crash test): every write, sync and index replace of this device is an event of `file`; a device made after a
  // crash adopts the media (`adopt`) and, with `media_mode`, finds an image that is not intact on it unreadable instead of the kept file's
  FakeFile* file = nullptr;
  bool media_mode = false;
  size_t whole_bytes = 2916352;  // a whole image's bytes (what image_out writes)
  std::set<size_t> torn;         // adopted media: offsets whose write is not whole on it
  // every offset the store reads an image from must be a block in use (the test's core says which); a read of a block that was given back, or
  // is not one, ends the process, as the store's own checks do
  std::function<bool(size_t)> read_ok;
  void reading(size_t off, const char* what) {
    if (read_ok && !read_ok(off)) die("state: %s of the block at %zu, which is not in use", what, off);
  }
  // --- answers a replay feeds (name -> values in the order asked); a test leaves them empty and gets the defaults
  std::map<std::string, std::deque<int64_t>> answers;
  // --- the call log
  std::vector<std::string> calls;
  int flushes = 0, syncs = 0;

  uint64_t wrote(uint32_t c) { return tag[c] = ++next_tag; }  // what a line's kernels do to a number they write
  uint64_t tag_of(uint32_t c) const {
    const auto it = tag.find(c);
    return it == tag.end() ? 0 : it->second;
  }
  static uint64_t hash(const std::vector<uint64_t>& t) {
    uint64_t h = 1469598103934665603ull;
    for (const uint64_t x : t) h = (h ^ x) * 1099511628211ull;
    return h;
  }
  int64_t answer(const char* name, int64_t dflt) {
    auto it = answers.find(name);
    if (it == answers.end() || it->second.empty()) return dflt;
    const int64_t v = it->second.front();
    it->second.pop_front();
    return v;
  }
  void log(const std::string& s) { calls.push_back(s); }

  void fill(uint32_t c, int byte) override {
    log("fill " + std::to_string(c) + " " + std::to_string(byte));
    tag[c] = byte == 0xFF ? 0xFFFFull : 0xFDFDull;
  }
  void copy_entries(uint32_t to, uint32_t from, int n) override {
    log("copy_entries " + std::to_string(to) + " " + std::to_string(from) + " " + std::to_string(n));
    tag[to] = tag_of(from);
  }
  void rows_set(int u, const Nums* lists) override {
    log("rows_set " + std::to_string(u));
    std::vector<Nums>& r = rows[u];
    r.assign(kKvSlots, Nums());
    if (lists)
      for (int k = 0; k < kKvSlots; ++k) r[k] = lists[k];
  }
  void rows_append(int u, int k, size_t i0, const uint32_t* numbers, size_t n) override {
    log("rows_append " + std::to_string(u) + " " + std::to_string(k));
    std::vector<Nums>& r = rows[u];
    if (r.empty()) r.assign(kKvSlots, Nums());
    if (r[k].size() < i0 + n) r[k].resize(i0 + n, 0);
    for (size_t i = 0; i < n; ++i) r[k][i0 + i] = numbers[i];
  }
  uint64_t image_out(uint32_t c, size_t off) override {
    log("image_out " + std::to_string(c) + " " + std::to_string(off));
    image[off] = {tag_of(c)};
    out_sum[off] = hash(image[off]);
    put(off, Pool::round(whole_bytes), 0, image[off], model::blockhead::BlockHead());
    return ++seq;
  }
  uint64_t bk_out(const Nums& numbers, size_t bytes, size_t off) override {
    log("bk_out " + std::to_string(numbers.size()) + " " + std::to_string(bytes) + " " + std::to_string(off));
    std::vector<uint64_t> t;
    for (const uint32_t c : numbers) t.push_back(tag_of(c));
    image[off] = t;
    out_sum[off] = hash(t);
    put(off, Pool::round(bytes), 0, t, model::blockhead::BlockHead());
    return ++seq;
  }
  void image_in(size_t off, uint32_t c) override {
    log("image_in " + std::to_string(off) + " " + std::to_string(c));
    reading(off, "an image read");
    const auto it = image.find(off);
    if (it == image.end() && media_mode) {  // nothing whole is on the media there
      tag[c] = 0;
      back_sum[off] = out_sum[off] ^ 0xBADull;
      return;
    }
    if (it == image.end()) {  // an image this run never wrote (a kept file's): its sum is the one given to sum_set
      tag[c] = 0x4B455054ull;
      back_sum[off] = out_sum[off];
      return;
    }
    tag[c] = it->second.empty() ? 0 : it->second[0];
    back_sum[off] = hash(it->second);
  }
  void bk_in(size_t off, const Nums& numbers, size_t bytes) override {
    log("bk_in " + std::to_string(off) + " " + std::to_string(numbers.size()) + " " + std::to_string(bytes));
    reading(off, "a bookmark image read");
    const auto it = image.find(off);
    if (it == image.end() && media_mode) {
      for (const uint32_t c : numbers) tag[c] = 0;
      back_sum[off] = out_sum[off] ^ 0xBADull;
      return;
    }
    if (it == image.end()) {
      for (const uint32_t c : numbers) tag[c] = 0x4B455054ull;
      back_sum[off] = out_sum[off];
      return;
    }
    for (size_t i = 0; i < numbers.size(); ++i) tag[numbers[i]] = i < it->second.size() ? it->second[i] : 0;
    back_sum[off] = hash(it->second);
  }
  void disk_flush() override { ++flushes; }
  uint64_t last_settle = 0;  // the write that the last disk_settle waited for
  void disk_settle(uint64_t seq) override { ++flushes, last_settle = seq; }
  void sync() override { ++syncs; }
  int quiesces = 0;
  void quiesce() override { ++quiesces; }
  size_t moved_differ(const Nums& from, const Nums& to) override {
    size_t d = 0;
    for (size_t i = 0; i < from.size() && i < to.size(); ++i) d += tag_of(from[i]) != tag_of(to[i]);
    return d;
  }
  void disk_sync() override {
    log("disk_sync");
    if (file) file->sync();
  }
  std::vector<model::fileheader::FileHeader> raised;  // the headers a start wrote anew (with the image encoder's number raised)
  void raise_header(const model::fileheader::FileHeader& h) override {
    log("raise_header");
    raised.push_back(h);
  }
  void disk_keep() override { log("disk_keep"); }
  // A device made after a crash, over the media it left. An image whole on it (every sector of its region from its own write, in order) is
  // read back as written. A region whose first part is what was there and whose last part, the head's, is a new write's (a power cut
  // that kept the end of a block and lost the rest) reads as a head that is valid over data that does not belong to it: the data's tag is neither
  // write's. Any other region that is not whole is `torn`; an offset with nothing on it is unreadable (media_mode).
  void adopt(const FakeFile& f, const FakeFile::Media& m) {
    media_mode = true;
    header_page[0].assign(model::fileheader::kCopyBytes, 0), header_page[1].assign(model::fileheader::kCopyBytes, 0);  // nothing there until a copy is found whole
    std::set<std::pair<size_t, size_t>> regions;
    for (const FakeFile::Ev& e : f.ev)
      if (e.kind == FakeFile::Ev::kWrite) regions.insert({e.off, e.len});
    for (const auto& [off, len] : regions) {
      const std::vector<FakeFile::Run> cov = f.cover(m, off, len);
      if (cov.size() == 1 && cov[0].wid == FakeFile::kHole) continue;  // never written: unreadable, not torn
      const bool one = cov.size() == 1 && cov[0].src == 0 && cov[0].nsec == len / FakeFile::kSector;
      if (one) {
        const FakeFile::Ev& w = f.write_of(cov[0].wid);
        if (w.off != off || w.len != len) {
          torn.insert(off);
          continue;
        }
        const FakeFile::Payload& p = f.payload[cov[0].wid];
        if (p.kind == 3) continue;  // a later block of an image: its first block says whether the image is whole
        if (p.kind == 4) {  // a copy of the file header, whole
          header_page[off == 0 ? 0 : 1] = p.raw;
          continue;
        }
        bool whole = true;
        for (const size_t o : p.later) whole = whole && f.intact(m, o, FakeFile::kBlockLen) >= 0;
        if (!whole) {
          torn.insert(off);
          continue;
        }
        image[off] = p.tags;
        out_sum[off] = hash(p.tags);
        if (p.kind == 1 || p.kind == 2) {
          if (p.zone.empty()) zones.erase(off);
          else zones[off] = p.zone;
        }
        if (p.kind == 1) qimage[off] = QImg{p.tags.empty() ? 0 : p.tags[0], p.head}, latest[off] = p.head;
        if (p.kind == 2) {
          bkimage[off] = BkImg{p.tags, p.head, p.later_heads, p.later};
          latest[off] = p.head;
          for (size_t i = 0; i < p.later.size() && i < p.later_heads.size(); ++i) latest[p.later[i]] = p.later_heads[i];
        }
        continue;
      }
      // the new write's end over what was there: the second stretch is the end of a write B of this region, and the first is what came before (or nothing)
      if (cov.size() == 2 && cov[1].wid != FakeFile::kHole && cov[1].src + cov[1].nsec == len / FakeFile::kSector) {
        const FakeFile::Payload& pb = f.payload[cov[1].wid];
        const bool same = f.write_of(cov[1].wid).off == off && f.write_of(cov[1].wid).len == len && pb.later.empty();
        const FakeFile::Payload* pa = cov[0].wid == FakeFile::kHole ? nullptr : &f.payload[cov[0].wid];
        const bool a_ok = pa == nullptr || (f.write_of(cov[0].wid).off == off && cov[0].src == 0 && pa->kind == pb.kind);
        if (same && a_ok && (pb.kind == 1 || pb.kind == 2)) {
          std::vector<uint64_t> mixed = pb.tags;  // the data is neither write's: every tag changed
          for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = mixed[i] * 0x9E3779B97F4A7C15ull + (pa && i < pa->tags.size() ? pa->tags[i] : 0) + 1;
          image[off] = mixed;
          out_sum[off] = hash(pb.tags);  // what the index recorded: the whole write's
          if (pb.kind == 1) qimage[off] = QImg{mixed.empty() ? 0 : mixed[0], pb.head}, latest[off] = pb.head;
          if (pb.kind == 2) bkimage[off] = BkImg{mixed, pb.head, pb.later_heads, pb.later}, latest[off] = pb.head;
          continue;
        }
      }
      torn.insert(off);
    }
  }
  // one write of this device goes to the crash file, when there is one
  void put(size_t off, size_t len, int kind, const std::vector<uint64_t>& tags, const model::blockhead::BlockHead& t,
           const std::vector<size_t>& later = {}, const std::vector<model::blockhead::BlockHead>& later_heads = {}) {
    if (!file) return;
    FakeFile::Payload p;
    p.kind = kind, p.tags = tags, p.head = t, p.later = later, p.later_heads = later_heads;
    if (const auto z = zones.find(off); z != zones.end() && (kind == 1 || kind == 2)) p.zone = z->second;  // what the block's zone holds, as the media will have it
    file->write(off, len, std::move(p));
  }
  size_t disk_open(const std::string& base, size_t bytes, size_t, bool reuse, const model::fileheader::FileHeader& header) override {
    log("disk_open " + base + " " + std::to_string(bytes) + " " + std::to_string(reuse));
    opened = true;
    file_path = base + ".spill";
    file_size = (size_t)answer("disk_open", (int64_t)bytes);
    if (!reuse && file) {  // a new file starts with its header: copy A, synced, copy B, synced (SpillFile's constructor)
      std::vector<uint8_t> page(model::fileheader::kCopyBytes);
      model::fileheader::pack(header, page.data());
      for (const size_t at : {model::fileheader::kCopyAOff, model::fileheader::kCopyBOff}) {
        FakeFile::Payload p;
        p.kind = 4, p.raw = page;
        file->write(at, page.size(), std::move(p));
        file->sync();
      }
    }
    return file_size;
  }
  // --- the file header and the scan. A device that adopted media reads the header copies that were whole on it (the real chooser over them);
  // any other has a good header of this build, unless a test sets `header_override`.
  // the head that each block of the file holds now is the newest write's, so a block that held a bookmark and was written again as a piece holds the piece's
  std::map<size_t, model::blockhead::BlockHead> latest;
  std::vector<uint8_t> header_page[2];
  bool header_set = false;
  model::fileheader::FileRead header_override;  // test seam, used when header_set
  model::fileheader::FileRead file_header(const std::string&, const model::fileheader::FileHeader& mine) override {
    log("file_header");
    if (header_set) return header_override;
    model::fileheader::FileRead r;
    if (media_mode) {
      std::vector<uint8_t> a = header_page[0], b = header_page[1];
      a.resize(model::fileheader::kCopyBytes), b.resize(model::fileheader::kCopyBytes);
      r.pick = model::fileheader::pick(a.data(), b.data());
      r.ok = r.pick.ok && model::fileheader::layout_ok(r.pick.header);
      if (!r.ok) r.why = "the file's header has no good copy";
      return r;
    }
    r.ok = r.pick.ok = true, r.pick.from = 'A', r.pick.a_good = r.pick.b_good = true, r.pick.header = mine;
    return r;
  }
  // Every head the device holds, as a scan of the file would find it: the images this run wrote (and, after a crash, the whole ones on the
  // media), and the kept file's images a replay told about (kept_at), each with the head of its kind and the continuation heads of a marker's
  // later blocks. `scan_hide` offsets are not found (a block that was never written, or whose head is torn); `scan_fail` makes the scan fail.
  std::set<size_t> scan_hide;
  // the largest save number and handle that any image the device holds has in its head (the scan starts the counters above these)
  uint64_t max_head_save() const {
    uint64_t m = 0;
    for (const auto& [off, h] : latest) m = std::max(m, h.save);
    return m;
  }
  uint32_t max_head_handle() const {
    uint32_t m = 0;
    for (const auto& [off, h] : latest) m = std::max(m, h.handle);
    return m;
  }
  std::set<size_t> scan_unreadable;  // blocks whose read fails twice; they are not found and the scan counts them as failed
  bool scan_fail = false;
  size_t scan_limit = SIZE_MAX;  // the scan sees the file as this long (for a rank whose file is shorter than the others', blocks past this are not found)
  size_t scans = 0;
  bool scan_heads(model::blockhead::ScanResult* out) override {
    log("scan_heads");
    ++scans;
    *out = model::blockhead::ScanResult();
    const size_t blk = model::sgeom::kQuarterDiskBytes;
    const size_t length = std::min(file_size, scan_limit);
    out->blocks = length / blk > 1 ? length / blk - 1 : 0;
    if (scan_fail) return false;
    std::map<size_t, model::blockhead::BlockHead> by_off = latest;
    for (const auto& [off, k] : kept_at) {
      if (by_off.count(off)) continue;
      model::blockhead::BlockHead h;
      h.save = k.save, h.rank = (uint32_t)rank, h.list = k.list, h.piece = k.piece, h.pos = k.piece, h.written = k.written, h.block = (uint32_t)(off / blk);
      h.kind = k.list == (int)model::detail::Store::kBkEnd ? model::blockhead::kEnd : k.list == (int)model::detail::Store::kBkWindow ? model::blockhead::kWindow : model::blockhead::kPiece;
      h.count = (uint32_t)(k.more.size() + 1);
      by_off[off] = h;
      for (size_t i = 0; i < k.more.size(); ++i) {
        model::blockhead::BlockHead c = h;
        c.kind = model::blockhead::kContinuation, c.index = (uint32_t)(i + 1), c.block = (uint32_t)(k.more[i] / blk);
        by_off[k.more[i]] = c;
      }
    }
    for (const size_t off : scan_unreadable)
      if (off % blk == 0 && off >= blk && off + blk <= length) ++out->failed;
    for (const auto& [off, h] : by_off)
      if (off % blk == 0 && off >= blk && off + blk <= length && h.block == off / blk && !scan_hide.count(off) && !scan_unreadable.count(off)) out->note(model::blockhead::scan_head_of(h, off / blk));
    return true;
  }
  size_t disk_size() override { return file_size; }
  size_t room = (size_t)1 << 50;  // what disk_room() offers
  size_t disk_room() override { return room; }
  bool disk_grow(size_t bytes) override {
    log("disk_grow " + std::to_string(bytes));
    file_size = std::max(file_size, bytes);
    return true;
  }
  bool disk_shrink(size_t bytes) override {
    log("disk_shrink " + std::to_string(bytes));
    file_size = std::min(file_size, bytes);
    out_sum.erase(out_sum.lower_bound(file_size), out_sum.end());  // the slots past the new end go, those below stay
    back_sum.erase(back_sum.lower_bound(file_size), back_sum.end());
    sum_given.erase(sum_given.lower_bound(file_size), sum_given.end());
    return true;
  }
  std::string disk_path() override { return file_path; }
  uint64_t sum(size_t off, bool back) override { return back ? back_sum[off] : out_sum[off]; }
  void sum_set(size_t off, uint64_t value) override { out_sum[off] = value, sum_given.insert(off); }
  // --- a kept file's images: written by the run before, named by the kept index (its sums are given to sum_set). The fake cannot know
  // which list and piece an offset belongs to; the replay supplies it (kept_at: offset -> the head's list and piece, and the save number the kept
  // index recorded for the image) once the core has the kept sessions. An offset with no sum given, or not supplied, is not readable.
  std::set<size_t> sum_given;
  struct KeptAt {
    int list = 0, piece = 0;
    uint64_t save = 0;
    std::vector<size_t> more;  // a marker's blocks after the first
    uint32_t written = 0;      // the entries a piece holds, or the bytes of a marker's bookmark
  };
  std::map<size_t, KeptAt> kept_at;
  static constexpr uint64_t kKeptTag = 0x4B455054ull;
  // the four ranks' values: a test that builds four cores gives each fake a `gather` that meets the others; one core is all four
  std::function<void(int, uint32_t, int*)> gather;
  int agree_min(int pos, uint32_t site) override {
    if (!gather) return (int)answer("agree_min", pos);
    int all[4];
    gather(pos, site, all);
    return std::min(std::min(all[0], all[1]), std::min(all[2], all[3]));
  }
  std::function<void(const uint64_t*, uint32_t, uint64_t*)> gather_words;
  // the byte collective chosen for the start (a host all-gather: at most 65,536 bytes per rank); without one, all four ranks hold what this rank holds
  std::function<void(const uint8_t*, size_t, uint32_t, std::vector<uint8_t>*)> gather_bytes_fn;
  void gather_bytes(const uint8_t* mine, size_t n, uint32_t site, std::vector<uint8_t>* all) override {
    if (n > 65536) die("allgather_host: %zu bytes is too large for the bootstrap sockets", n);
    if (gather_bytes_fn) return gather_bytes_fn(mine, n, site, all);
    all->clear();
    for (int r = 0; r < 4; ++r) all->insert(all->end(), mine, mine + n);
  }
  int agree_alls = 0;
  void agree_all(int v, uint32_t site, int all[4]) override {
    ++agree_alls;
    if (gather) return gather(v, site, all);
    for (int r = 0; r < 4; ++r) all[r] = v;
  }
  void agree_words(const uint64_t mine[4], uint32_t site, uint64_t all[16]) override {
    if (gather_words) return gather_words(mine, site, all);
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < 4; ++k) all[r * 4 + k] = mine[k];
  }
  // --- the split: a quarter's content is the piece's tag (every rank holds the same bytes, so one tag stands for the four quarters)
  std::map<uint32_t, uint64_t> slot_tag;         // slot -> the tag of the piece it was made from
  std::vector<uint64_t> stage;                   // the exchange buffer: the tag of each piece exchanged
  std::set<size_t> spoil_pieces;                 // test seam: the exchanged piece at these indexes (in the call's order) arrives different
  size_t exchanged_pieces = 0;
  void quarter(uint32_t c, uint32_t slot, int written) override {
    log("quarter " + std::to_string(c) + " " + std::to_string(slot) + " " + std::to_string(written));
    slot_tag[slot] = tag_of(c);
    slot_entries[slot] = written;
  }
  std::map<uint32_t, int> slot_entries;  // slot -> the entries its recorded sum covers
  void exchange(const std::vector<uint32_t>& slots) override {
    log("exchange " + std::to_string(slots.size()));
    stage.clear();
    for (const uint32_t s : slots) {
      const auto it = slot_tag.find(s);
      uint64_t t = it == slot_tag.end() ? 0 : it->second;
      if (spoil_pieces.count(exchanged_pieces)) t ^= 0xBADull;
      ++exchanged_pieces;
      stage.push_back(t);
    }
  }
  void unquarter(const std::vector<uint32_t>& numbers) override {
    log("unquarter " + std::to_string(numbers.size()));
    for (size_t i = 0; i < numbers.size() && i < stage.size(); ++i) tag[numbers[i]] = stage[i];
  }
  void compare(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& numbers, std::vector<uint8_t>* bad) override {
    log("compare " + std::to_string(slots.size()));
    bad->assign(slots.size(), 0);
    for (size_t i = 0; i < slots.size(); ++i) {
      const auto it = slot_tag.find(slots[i]);
      (*bad)[i] = it == slot_tag.end() || tag_of(numbers[i]) != it->second;
    }
  }
  std::map<uint32_t, std::vector<uint64_t>> bk_content;  // a bookmark's first slot -> the tags of its numbers
  void quarter_bk(const Nums& numbers, const std::vector<uint32_t>& slots) override {
    log("quarter_bk " + std::to_string(numbers.size()) + " " + std::to_string(slots.size()));
    std::vector<uint64_t> t;
    for (const uint32_t c : numbers) t.push_back(tag_of(c));
    bk_content[slots[0]] = t;
  }
  bool join_bk(const Nums& numbers, const std::vector<uint32_t>& slots) override {
    log("join_bk " + std::to_string(numbers.size()) + " " + std::to_string(slots.size()));
    const auto it = bk_content.find(slots[0]);
    if (it == bk_content.end()) return false;
    const bool spoiled = spoil_pieces.count(exchanged_pieces++) != 0;
    for (size_t i = 0; i < numbers.size(); ++i) tag[numbers[i]] = i < it->second.size() ? it->second[i] ^ (spoiled ? 0xBADull : 0) : 0;
    return !spoiled;
  }
  // --- a quarter's image: the piece's tag stands for the four quarters; the head is kept as it was written
  struct QImg {
    uint64_t tag = 0;
    model::blockhead::BlockHead t;
  };
  std::map<size_t, QImg> qimage;
  std::vector<uint64_t> stage_in = std::vector<uint64_t>(8, 0);
  std::set<size_t> spoil_qimg;      // test seam: the image at these offsets reads back with a different sum
  std::set<size_t> spoil_head;      // test seam: the head at these offsets is another rank's
  std::set<size_t> spoil_save;      // test seam: the head at these offsets (a quarter image's, a bookmark image's first block) is of another save
  std::set<size_t> spoil_written;   // test seam: the head at these offsets says another written count
  std::set<size_t> spoil_block;     // test seam: the head at these offsets says it is another block of the file
  std::set<size_t> spoil_count;     // test seam: the first block of a bookmark image at these offsets says another count of blocks
  std::set<size_t> spoil_cont;      // test seam: the head of the block at these offsets (a bookmark image's later block) is of another save
  int rank = 0;
  // the head of a block written now: what the core says of it, with this device's rank and the sums (a tag stands for each)
  model::blockhead::BlockHead made_head(const model::blockhead::BlockHead& info, uint64_t tag, uint32_t index, uint32_t count, size_t off) const {
    model::blockhead::BlockHead h = info;
    for (auto& q : h.qsum) q = tag;
    h.wsum = tag, h.rank = (uint32_t)rank, h.index = index, h.count = count, h.data = (uint32_t)model::quarter::kQuarterBytes;
    h.block = (uint32_t)(off / model::sgeom::kQuarterDiskBytes);
    return h;
  }
  uint64_t slot_out(uint32_t slot, size_t off, const model::blockhead::BlockHead& info, const std::vector<uint8_t>& zone) override {
    log("slot_out " + std::to_string(slot) + " " + std::to_string(off));
    QImg q;
    q.tag = slot_tag[slot];
    q.t = made_head(info, q.tag, 0, 1, off);
    set_zone(&q.t, off, zone);
    qimage[off] = q;
    latest[off] = q.t;
    image[off] = {q.tag};
    out_sum[off] = hash(image[off]);
    put(off, model::sgeom::kQuarterDiskBytes, 1, image[off], q.t);
    return ++seq;
  }
  bool quarter_read(size_t off, int idx, model::blockhead::BlockHead* t) override {
    log("quarter_read " + std::to_string(off) + " " + std::to_string(idx));
    reading(off, "a quarter image read");
    const auto it = qimage.find(off);
    if (it == qimage.end() && media_mode) return false;  // nothing whole is on the media there: not a head
    if (it == qimage.end()) {  // a quarter image this run never wrote (a kept file's): the sum is the one given to sum_set
      const auto k = kept_at.find(off);
      if (k == kept_at.end() || !sum_given.count(off)) return false;
      back_sum[off] = out_sum[off];
      stage_in[(size_t)idx] = kKeptTag;
      *t = model::blockhead::BlockHead();
      t->wsum = kKeptTag;
      for (auto& q : t->qsum) q = kKeptTag;
      t->kind = model::blockhead::kPiece, t->rank = (uint32_t)rank, t->list = k->second.list, t->piece = k->second.piece, t->save = k->second.save;
      t->written = k->second.written, t->block = (uint32_t)(off / model::sgeom::kQuarterDiskBytes);
      if (spoil_save.count(off)) t->save ^= 1;
      if (spoil_written.count(off)) t->written -= 1;  // a piece's image that holds one entry fewer than it needs (one more is no fault, since a rewound piece holds more)
      if (spoil_block.count(off)) t->block += 1;
      return true;
    }
    back_sum[off] = hash(image[off]) ^ (spoil_qimg.count(off) ? 0xBADull : 0);
    stage_in[(size_t)idx] = it->second.tag;
    *t = it->second.t;
    if (spoil_head.count(off)) t->rank ^= 1;
    if (spoil_save.count(off)) t->save ^= 1;
    if (spoil_written.count(off)) t->written += 1;
    if (spoil_block.count(off)) t->block += 1;
    return true;
  }
  size_t batches = 0, batch_max = 0;  // the number of quarter_read_batch calls and the most blocks one carried
  void quarter_read_batch(const std::vector<size_t>& offs, std::vector<model::blockhead::BlockHead>* heads, std::vector<uint8_t>* ok) override {
    ++batches, batch_max = std::max(batch_max, offs.size());
    StoreDev::quarter_read_batch(offs, heads, ok);
  }
  void exchange_staged(int n) override {
    log("exchange_staged " + std::to_string(n));
    stage.assign(stage_in.begin(), stage_in.begin() + n);
  }
  void compare_sums(const std::vector<uint32_t>& numbers, const std::vector<model::blockhead::BlockHead>& heads, std::vector<uint8_t>* bad) override {
    log("compare_sums " + std::to_string(numbers.size()));
    bad->assign(numbers.size(), 0);
    for (size_t i = 0; i < numbers.size(); ++i) (*bad)[i] = tag_of(numbers[i]) != heads[i].wsum;
  }
  bool sum_exact(uint32_t c, uint32_t slot, int written) override {
    log("sum_exact " + std::to_string(c) + " " + std::to_string(slot));
    const auto it = slot_tag.find(slot);
    const auto w = slot_entries.find(slot);
    return it != slot_tag.end() && tag_of(c) == it->second && w != slot_entries.end() && w->second == written;  // the sum covers what was recorded
  }
  std::time_t now() override { return (std::time_t)answer("now", (int64_t)clock_now); }
  // --- the imager: every call below is on the image stream; none of them is a call on the model's. The names say so in the log.
  bool room_ok = true;                   // test seam: staging has no room for the next image
  uint64_t ended = 0, done_cap = UINT64_MAX;  // image_end's highest count; a test caps what image_done reads (one rank's slow stream)
  int waits = 0;                         // image_wait calls
  struct BkImg {
    std::vector<uint64_t> tags;
    model::blockhead::BlockHead t;
    std::vector<model::blockhead::BlockHead> cont;  // the heads of the blocks after the first
    std::vector<size_t> more;                       // and their offsets
  };
  std::map<size_t, BkImg> bkimage;
  std::set<size_t> spoil_bk;             // test seam: the bookmark image at these offsets reads back different
  std::vector<uint64_t> bk_stage;
  bool bk_spoiled = false;
  model::blockhead::BlockHead bk_head;
  size_t room_bytes = SIZE_MAX;          // test seam: this rank's staging takes this many bytes more (each image call spends its block)
  bool image_room(size_t bytes) override { return room_ok && room_bytes >= bytes; }
  // ---- the zones: what each block's pages 3 to 14 hold as written (the whole 12 pages, zero padded), keyed by the block's offset, and the sources the store asks at queue time
  std::map<size_t, std::vector<uint8_t>> zones;
  std::set<size_t> zone_spoil;  // test seam: the zone of the block at this offset reads back other bytes (a torn zone)
  std::set<size_t> zone_unreadable;  // test seam: the zone of the block at this offset cannot be read
  std::function<bool(int h, int pos, int count, std::vector<uint8_t>* out)> ids_of;
  std::function<bool(int h, uint32_t kind, int pos, int saved, size_t cap, std::vector<uint8_t>* out)> server_of;
  size_t zone_reads = 0;
  static std::vector<uint8_t> pad_zone(const std::vector<uint8_t>& z) {
    std::vector<uint8_t> p(model::blockhead::kAfterStampBytes, 0);
    std::copy(z.begin(), z.end(), p.begin());
    return p;
  }
  // the head's zone fields for `z` as the writer thread makes them, and the pages kept
  void set_zone(model::blockhead::BlockHead* t, size_t off, const std::vector<uint8_t>& z) {
    t->zone_len = (uint32_t)z.size();
    const std::vector<uint8_t> p = pad_zone(z);
    t->zone_sum = z.empty() ? model::blockhead::empty_zone_sum() : model::blockhead::zone_sum_of(p.data(), p.size());
    if (z.empty()) zones.erase(off);
    else zones[off] = p;
  }
  bool zone_ids(int h, int pos, int count, std::vector<uint8_t>* out) override {
    out->clear();
    return ids_of && ids_of(h, pos, count, out);
  }
  bool zone_server(int h, uint32_t kind, int pos, int saved, size_t cap, std::vector<uint8_t>* out) override {
    out->clear();
    return server_of && server_of(h, kind, pos, saved, cap, out);
  }
  void zone_read(const std::vector<size_t>& blocks, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok) override {
    out->assign(blocks.size(), {});
    ok->assign(blocks.size(), 0);
    for (size_t i = 0; i < blocks.size(); ++i) {
      ++zone_reads;
      const size_t off = blocks[i] * model::sgeom::kQuarterDiskBytes;
      if (zone_unreadable.count(off)) continue;
      const auto it = zones.find(off);
      (*out)[i] = it == zones.end() ? std::vector<uint8_t>(model::blockhead::kAfterStampBytes, 0) : it->second;
      if (zone_spoil.count(off)) (*out)[i][0] ^= 0x5A;
      (*ok)[i] = 1;
    }
  }
  int64_t trace_answer(const char* name, int64_t computed) override { return answer(name, computed); }
  uint64_t image_quarter(uint32_t c, size_t off, const model::blockhead::BlockHead& info, const std::vector<uint8_t>& zone) override {
    log("image_quarter " + std::to_string(c) + " " + std::to_string(off));
    QImg q;
    q.tag = tag_of(c);
    q.t = made_head(info, q.tag, 0, 1, off);
    set_zone(&q.t, off, zone);
    qimage[off] = q;
    latest[off] = q.t;
    image[off] = {q.tag};
    out_sum[off] = hash(image[off]);
    put(off, model::sgeom::kQuarterDiskBytes, 1, image[off], q.t);
    quarter_bytes_out += model::sgeom::kQuarterDiskBytes;
    if (room_bytes != SIZE_MAX) room_bytes -= std::min(room_bytes, (size_t)model::sgeom::kQuarterDiskBytes);
    return ++seq;
  }
  uint64_t image_bookmark(const Nums& numbers, size_t bytes, const std::vector<size_t>& offs, const model::blockhead::BlockHead& info, const std::vector<uint8_t>& zone) override {
    const size_t off = offs.at(0);
    log("image_bookmark " + std::to_string(numbers.size()) + " " + std::to_string(off));
    const size_t n = model::quarter::bk_blocks(bytes);
    if (offs.size() != n || n > model::blockhead::kMaxMarkerBlocks) throw std::logic_error("an image's blocks are not its bytes");
    BkImg b;
    for (const uint32_t c : numbers) b.tags.push_back(tag_of(c));
    b.t = info;
    b.t.wsum = hash(b.tags), b.t.rank = (uint32_t)rank, b.t.index = 0, b.t.count = (uint32_t)n, b.t.written = (uint32_t)bytes;
    b.t.block = (uint32_t)(off / model::sgeom::kQuarterDiskBytes);
    set_zone(&b.t, off, zone);
    for (size_t i = 1; i < n; ++i) {
      model::blockhead::BlockHead c = b.t;
      c.kind = model::blockhead::kContinuation, c.index = (uint32_t)i, c.block = (uint32_t)(offs[i] / model::sgeom::kQuarterDiskBytes);
      for (auto& q : c.qsum) q = 0;
      c.zone_len = 0, c.zone_sum = model::blockhead::empty_zone_sum();
      c.wsum = 0;
      b.cont.push_back(c);
    }
    b.more.assign(offs.begin() + 1, offs.end());
    bkimage[off] = b;
    latest[off] = b.t;
    for (size_t i = 1; i < offs.size(); ++i) latest[offs[i]] = b.cont[i - 1];
    image[off] = b.tags;
    out_sum[off] = hash(image[off]);
    put(off, model::sgeom::kQuarterDiskBytes, 2, b.tags, b.t, std::vector<size_t>(offs.begin() + 1, offs.end()), b.cont);
    for (size_t i = 1; i < offs.size(); ++i) put(offs[i], model::sgeom::kQuarterDiskBytes, 3, {}, b.cont[i - 1]);
    quarter_bytes_out += n * model::sgeom::kQuarterDiskBytes;
    if (room_bytes != SIZE_MAX) room_bytes -= std::min(room_bytes, n * model::sgeom::kQuarterDiskBytes);
    return ++seq;
  }
  uint64_t quarter_bytes_out = 0;        // what the image calls wrote, in image bytes
  void image_end(uint64_t n) override {
    log("image_end " + std::to_string(n));
    ended = std::max(ended, n);
    ++flushes;
  }
  uint64_t image_done() override { return std::min(ended, done_cap); }
  void image_wait() override {
    log("image_wait");
    ++waits;
  }
  bool bookmark_read(const std::vector<size_t>& offs, size_t bytes, int, model::blockhead::BlockHead* t) override {
    const size_t off = offs.at(0);
    log("bookmark_read " + std::to_string(off));
    if (offs.size() != model::quarter::bk_blocks(bytes)) return false;  // a different number of blocks than this build gives the bookmark is refused, as the engine's device does
    for (const size_t o : offs) reading(o, "a bookmark image read");
    const auto it = bkimage.find(off);
    if (it == bkimage.end() && media_mode) return false;
    std::vector<model::blockhead::BlockHead> cont;
    if (it == bkimage.end()) {  // a bookmark image this run never wrote (a kept file's)
      const auto k = kept_at.find(off);
      if (k == kept_at.end() || !sum_given.count(off)) return false;
      back_sum[off] = out_sum[off];
      bk_stage = {kKeptTag};
      bk_head = model::blockhead::BlockHead();
      bk_head.wsum = hash(bk_stage);
      bk_head.kind = k->second.list == (int)model::detail::Store::kBkEnd ? model::blockhead::kEnd : model::blockhead::kWindow;
      bk_head.rank = (uint32_t)rank, bk_head.list = k->second.list, bk_head.piece = k->second.piece, bk_head.pos = k->second.piece,
      bk_head.save = k->second.save, bk_head.count = (uint32_t)offs.size(), bk_head.written = k->second.written;
      bk_head.block = (uint32_t)(off / model::sgeom::kQuarterDiskBytes);
      for (size_t i = 1; i < offs.size(); ++i) {
        model::blockhead::BlockHead c = bk_head;
        c.kind = model::blockhead::kContinuation, c.index = (uint32_t)i, c.wsum = 0, c.block = (uint32_t)(offs[i] / model::sgeom::kQuarterDiskBytes);
        cont.push_back(c);
      }
      bk_spoiled = spoil_bk.count(off) != 0;
    } else {
      back_sum[off] = hash(image[off]) ^ (spoil_qimg.count(off) ? 0xBADull : 0);
      bk_stage = it->second.tags;
      bk_head = it->second.t;
      cont = it->second.cont;
      bk_spoiled = spoil_bk.count(off) != 0;
    }
    if (spoil_head.count(off)) bk_head.rank ^= 1;
    if (spoil_save.count(off)) bk_head.save ^= 1;
    *t = bk_head;
    if (spoil_written.count(off)) t->written += 1;
    if (spoil_block.count(off)) t->block += 1;
    if (spoil_count.count(off)) t->count += 1;
    for (size_t i = 1; i < offs.size(); ++i) {  // each block after the first is the same save's continuation, in its place
      model::blockhead::BlockHead c = i - 1 < cont.size() ? cont[i - 1] : model::blockhead::BlockHead();
      if (spoil_cont.count(offs[i])) c.save ^= 1;
      if (!model::blockhead::continues(bk_head, c, (uint32_t)i, (uint32_t)(offs[i] / model::sgeom::kQuarterDiskBytes))) return false;
    }
    return true;
  }
  bool bookmark_put(const Nums& numbers, size_t, int, const model::blockhead::BlockHead& t) override {
    log("bookmark_put " + std::to_string(numbers.size()));
    const bool spoiled = bk_spoiled;
    for (size_t i = 0; i < numbers.size(); ++i) tag[numbers[i]] = i < bk_stage.size() ? bk_stage[i] ^ (spoiled ? 0xBADull : 0) : 0;
    return !spoiled && hash(bk_stage) == t.wsum;
  }
};

}  // namespace model::detail
