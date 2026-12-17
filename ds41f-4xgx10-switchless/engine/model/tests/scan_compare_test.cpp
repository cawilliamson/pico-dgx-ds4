// model/scan_compare.h: what makes a conversation's marker whole in a file of blocks, judged through tests/scan_survey.h. A file is made block by block as the store writes it (pieces, window
// markers, the end marker with its record); each defect is put in alone and the marker it touches must stop being whole, and the older one is then taken. Host only.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "model/scan_compare.h"
#include "model/tests/scan_survey.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
namespace bh = model::blockhead;
namespace rec = model::record;
namespace sc = model::scancmp;
namespace sv = model::scansurvey;
namespace sg = model::sgeom;

// a file as the store writes it: blocks from 1, each with a head and a zone
struct File {
  bh::ScanResult scan;
  std::map<size_t, std::vector<uint8_t>> pages;  // block -> pages 3 to 14
  std::map<size_t, bh::ScanHead> head;           // block -> its head
  size_t next_block = 1;
  uint64_t next_save = 1;
  uint32_t rank = 0;
  std::set<size_t> unreadable;    // blocks the scan could not read: no head
  std::set<size_t> zone_unread;   // blocks whose zone cannot be read though the head is there

  size_t add(bh::BlockHead h, const std::vector<uint8_t>& zone) {
    const size_t b = next_block++;
    h.block = (uint32_t)b, h.rank = rank;
    std::vector<uint8_t> p(bh::kAfterStampBytes, 0);
    std::copy(zone.begin(), zone.end(), p.begin());
    h.zone_len = (uint32_t)zone.size();
    h.zone_sum = zone.empty() ? bh::empty_zone_sum() : bh::zone_sum_of(p.data(), p.size());
    pages[b] = p;
    head[b] = bh::scan_head_of(h, b);
    return b;
  }
  // the pieces of a conversation of `saved` positions written by handle `hd`: every list's pieces, each with the entries its positions need; returns the table's entries
  std::vector<rec::PieceRef> pieces(uint32_t hd, int saved, uint64_t conv, int extra_written = 0, bool ids = true) {
    std::vector<rec::PieceRef> out;
    for (int k = 0; k < 4; ++k)
      for (int i = 0; i < sg::pieces_holding(saved, k); ++i) {
        bh::BlockHead h;
        h.kind = bh::kPiece, h.handle = hd, h.list = k, h.piece = i, h.pos = i * sg::kChunkEntries * (k < 3 ? 2 : 1), h.save = next_save++, h.conv = conv;
        h.written = (uint32_t)std::min(sg::kChunkEntries, sg::piece_entries(saved, k, (size_t)i) + extra_written);
        const size_t b = add(h, k == 3 && ids ? std::vector<uint8_t>(4 * (size_t)h.written, 0x11) : std::vector<uint8_t>());
        out.push_back({(uint32_t)k, (uint32_t)i, (uint32_t)b, h.save});
      }
    return out;
  }
  // a marker of `blocks` blocks with the record `t` (the table's tail is filled here); returns its first block
  size_t marker(uint32_t hd, uint32_t kind, int pos, int blocks, rec::Table t, uint64_t conv, bool with_record = true) {
    bh::BlockHead h;
    h.kind = kind, h.handle = hd, h.list = kind == bh::kEnd ? -2 : -1, h.piece = pos, h.pos = pos, h.save = next_save++, h.conv = conv, h.count = (uint32_t)blocks, h.index = 0;
    h.written = 6074368;
    // the first block is added last (its record names the others), so reserve its number
    const size_t first = next_block++;
    std::vector<uint32_t> tail;
    for (int i = 1; i < blocks; ++i) {
      bh::BlockHead c = h;
      c.kind = bh::kContinuation, c.index = (uint32_t)i;
      tail.push_back((uint32_t)add(c, {}));
    }
    t.tail = tail, t.conv = conv, t.kind = kind, t.pos = pos;
    std::vector<uint8_t> z;
    if (with_record) rec::encode(t, &z);
    const size_t keep = next_block;
    next_block = first;
    const size_t b = add(h, z);
    next_block = keep;
    return b;
  }
  void finish() {
    scan = bh::ScanResult();
    for (const auto& [b, h] : head)
      if (!unreadable.count(b)) scan.note(h);
  }
  size_t reads = 0, rounds = 0;
  sc::ZoneReader reader() {
    return [this](const std::vector<size_t>& blocks, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok) {
      ++rounds;
      out->assign(blocks.size(), {});
      ok->assign(blocks.size(), 0);
      for (size_t i = 0; i < blocks.size(); ++i) {
        ++reads;
        const auto it = pages.find(blocks[i]);
        if (it == pages.end() || zone_unread.count(blocks[i])) continue;
        (*out)[i] = it->second, (*ok)[i] = 1;
      }
    };
  }
};

// a conversation of 40,960 positions by handle 7: the end marker and window markers at 16,384 and 32,768; the end marker's save is the largest unless `window_last`
struct Conv {
  File f;
  size_t end_block = 0, w1 = 0, w2 = 0;
  std::vector<rec::PieceRef> p_end;
  uint64_t conv = 0xABCDEF;
  bool server_file = false;  // run() judges this file as rank 0's (ids and the server's part are looked for)
  explicit Conv(bool with_ids = true, int extra_written = 0) {
    p_end = f.pieces(7, 40960, conv, extra_written, with_ids);
    rec::Table t1, t2, te;
    t1.saved = 16384, t1.factor = 16, t2.saved = 32768, t2.factor = 16;
    t1.server.assign(10, 1), t2.server.assign(10, 1);  // every marker of rank 0's file carries the server's part
    for (const rec::PieceRef& r : p_end) {
      if ((int)r.piece * sg::kChunkEntries * (r.list < 3 ? 2 : 1) < 16384) t1.pieces.push_back(r);
      if ((int)r.piece * sg::kChunkEntries * (r.list < 3 ? 2 : 1) < 32768) t2.pieces.push_back(r);
    }
    w1 = f.marker(7, bh::kWindow, 16384, 1, t1, conv);
    t2.marks.push_back({16384, (uint32_t)w1, f.head.at(w1).save});
    w2 = f.marker(7, bh::kWindow, 32768, 1, t2, conv);
    te.saved = 40960, te.end_pos = 40960, te.factor = 16, te.pieces = p_end;
    te.marks.push_back({16384, (uint32_t)w1, f.head.at(w1).save}), te.marks.push_back({32768, (uint32_t)w2, f.head.at(w2).save});
    te.server.assign(40, 9);
    end_block = f.marker(7, bh::kEnd, 40960, 3, te, conv);
  }
  // the record of the marker at `block` changed by `fn` and written again in its place (a record the writer would never make: the reader must refuse it)
  void edit_marker(size_t block, const std::function<void(rec::Table&)>& fn) {
    rec::Table t;
    const bh::ScanHead& m = f.head.at(block);
    if (rec::decode(f.pages.at(block).data(), m.zone_len, &t) != rec::Reading::kOk) return;
    fn(t);
    std::vector<uint8_t> z;
    rec::encode(t, &z);
    std::vector<uint8_t> p(bh::kAfterStampBytes, 0);
    std::copy(z.begin(), z.end(), p.begin());
    f.pages[block] = p;
    f.head.at(block).zone_len = (uint32_t)z.size();
    f.head.at(block).zone_sum = bh::zone_sum_of(p.data(), p.size());
  }
  sv::Summary run() {
    f.finish();
    return sv::survey(f.scan, 0, server_file, f.reader());
  }
};
}  // namespace

int main() {
  {  // a whole conversation: the end marker gives its positions
    Conv c;
    const sv::Summary s = c.run();
    check(s.markers == 3 && s.whole == 1 && s.conversations == 1 && s.best.count(7) && s.best.at(7) == 40960 && s.marks_missing == 0 && s.server_parts == 1 && s.zone_reads == 1,
          "a conversation whole: the end marker alone is read, its positions are the conversation's, its server part is counted (3 markers, 1 read)");
  }
  {  // each defect makes the end marker not whole: the newest whole one (the window marker at 32,768) is taken
    struct Case {
      const char* what;
      std::function<void(Conv&)> spoil;
      size_t unread, bad, not_whole;
    };
    const Case cases[] = {
        {"a piece's block says another save number", [](Conv& c) { c.f.head.at(c.p_end.back().block).save += 1; }, 0, 0, 1},
        {"a piece's block says another list", [](Conv& c) { c.f.head.at(c.p_end[5].block).list ^= 1; }, 0, 0, 1},
        {"a piece's block says another piece", [](Conv& c) { c.f.head.at(c.p_end[2].block).piece += 1; }, 0, 0, 1},
        {"a piece's block holds fewer entries than its positions need", [](Conv& c) { c.f.head.at(c.p_end.back().block).written -= 1; }, 0, 0, 1},
        {"a piece's block holds more entries than a piece does", [](Conv& c) { c.f.head.at(c.p_end[8].block).written = (uint32_t)sg::kChunkEntries + 1; }, 0, 0, 1},
        {"a piece's block says it is a window marker's", [](Conv& c) { c.f.head.at(c.p_end[5].block).kind = bh::kWindow; }, 0, 0, 1},
        {"a piece's block is another rank's", [](Conv& c) { c.f.head.at(c.p_end[8].block).rank = 1; }, 0, 0, 1},
        {"a piece's block was never written", [](Conv& c) { c.f.head.erase(c.p_end[2].block); }, 0, 0, 1},
        {"the marker's second block was never written", [](Conv& c) { c.f.head.erase(c.end_block + 1); }, 0, 0, 1},
        {"the marker's third block is another save's", [](Conv& c) { c.f.head.at(c.end_block + 2).save += 1; }, 0, 0, 1},
        {"the marker's third block is the second's place", [](Conv& c) { c.f.head.at(c.end_block + 2).index = 1; }, 0, 0, 1},
        {"the head and the continuations say two blocks, the record names three", [](Conv& c) { for (size_t b = c.end_block; b < c.end_block + 3; ++b) c.f.head.at(b).count = 2; }, 0, 0, 1},
        {"the marker's zone is torn (a byte differs)", [](Conv& c) { c.f.pages.at(c.end_block)[100] ^= 1; }, 1, 0, 0},
        {"the marker's zone cannot be read", [](Conv& c) { c.f.zone_unread.insert(c.end_block); }, 1, 0, 0},
        {"the marker's head cannot be read (no head)", [](Conv& c) { c.f.unreadable.insert(c.end_block); }, 0, 0, 0},
        {"the record is another conversation's", [](Conv& c) { c.f.head.at(c.end_block).conv += 1; }, 0, 1, 0},
        {"the record's position is not the marker's", [](Conv& c) { c.f.head.at(c.end_block).pos += 1; }, 0, 1, 0},
        {"the head says a window marker, the record an end marker", [](Conv& c) { c.f.head.at(c.end_block).kind = bh::kWindow; }, 0, 1, 0},
    };
    int n = 0;
    for (const Case& k : cases) {
      Conv c;
      k.spoil(c);
      // a torn zone: the head's own sum no longer matches the pages
      const sv::Summary s = c.run();
      const bool ok = s.unread == k.unread && s.bad_record == k.bad && s.not_whole == k.not_whole && s.whole == 1;
      check(ok && s.best.count(7) && s.best.at(7) == 32768,
            std::string(k.what) + ": the end marker is not whole, the window marker at 32,768 is taken (unread " + std::to_string(s.unread) + ", bad " +
                std::to_string(s.bad_record) + ", not whole " + std::to_string(s.not_whole) + ")");
      ++n;
    }
    (void)n;
  }
  {  // no marker is whole: the conversation is not kept
    Conv c;
    c.f.head.at(c.p_end.front().block).save += 1;  // a piece of every marker's table (the first piece of list 0)
    const sv::Summary s = c.run();
    check(s.whole == 0 && s.not_whole == 3 && s.conversations == 0, "a piece every marker names is wrong: no marker is whole, the conversation is not kept");
  }
  {  // a marker written without a record is not looked at; the older ones are
    Conv c;
    c.f.head.at(c.end_block).zone_len = 0;
    c.f.head.at(c.end_block).zone_sum = bh::empty_zone_sum();
    const sv::Summary s = c.run();
    check(s.no_record == 1 && s.whole == 1 && s.best.at(7) == 32768, "an end marker without a record: counted, the window marker below it is taken");
  }
  {  // marks missing: they are counted, and the marker is whole without them
    Conv c;
    c.f.head.erase(c.w1);
    const sv::Summary s = c.run();
    check(s.whole == 1 && s.marks_missing >= 1 && s.best.at(7) == 40960, "a window marker the end marker names is gone: counted, the end marker is whole without it");
  }
  {  // another rank's markers are not this rank's
    Conv c;
    c.f.finish();
    const sv::Summary s = sv::survey(c.f.scan, 1, false, c.f.reader());
    check(s.markers == 0 && s.conversations == 0, "a file whose blocks say another rank gives nothing to this one");
  }
  {  // an older whole marker is not read when the newest is whole (one zone read for a conversation); the newest of either kind decides
    Conv c;
    // the window marker at 32,768 gets a save above the end marker's: it decides, with 32,768 positions
    c.f.head.at(c.w2).save = c.f.head.at(c.end_block).save + 1;
    // its record is as it was, naming its own marker by position, not by save number
    const sv::Summary s = c.run();
    check(s.whole == 1 && s.zone_reads == 1 && s.best.at(7) == 32768, "the largest save number decides, of either kind: a window marker written after the end marker gives its position");
  }
  {  // the table must be the whole conversation: every list's pieces, once, in order, none beyond the positions
    struct Case {
      const char* what;
      std::function<void(rec::Table&)> edit;
    };
    const Case cases[] = {
        {"a piece missing from the middle of a list", [](rec::Table& t) { t.pieces.erase(t.pieces.begin() + 1); }},
        {"the last piece of a list missing", [](rec::Table& t) { t.pieces.erase(t.pieces.begin() + 2); }},
        {"a piece named twice", [](rec::Table& t) { t.pieces.insert(t.pieces.begin() + 1, t.pieces[1]); }},
        {"two pieces in the other order", [](rec::Table& t) { std::swap(t.pieces[0], t.pieces[1]); }},
        {"a piece the positions do not need", [](rec::Table& t) { t.pieces.insert(t.pieces.begin() + 3, rec::PieceRef{0, 3, t.pieces[0].block, t.pieces[0].save}); }},
        {"no pieces at all", [](rec::Table& t) { t.pieces.clear(); }},
        {"a piece the positions do not need at the end of the table", [](rec::Table& t) { t.pieces.push_back(rec::PieceRef{3, 99, t.pieces[0].block, t.pieces[0].save}); }},
    };
    for (const Case& k : cases) {
      Conv c;
      c.edit_marker(c.end_block, k.edit);
      const sv::Summary s = c.run();
      check(s.not_whole == 1 && s.whole == 1 && s.best.at(7) == 32768, std::string(k.what) + " in the end marker's table: it is not whole, the window marker below it is taken");
    }
  }
  {  // list-3 pieces carry ids: rank 0's file needs them, another rank's has none and is judged without them
    Conv c(false);
    c.server_file = true;
    sv::Summary s = c.run();
    check(s.no_ids == 3 && s.whole == 0 && s.conversations == 0 && s.not_whole == 0, "no list-3 piece has ids: on rank 0's file none of the three markers is whole (counted apart from the others)");
    Conv d(false);
    s = d.run();
    check(s.whole == 1 && s.no_ids == 0 && s.best.at(7) == 40960, "the same file judged as another rank's: the end marker is whole (no rank but 0 has ids)");
    Conv e;  // only the last list-3 piece (above the window marker's positions) has no ids
    e.f.head.at(e.p_end.back().block).zone_len = 0;
    e.f.head.at(e.p_end.back().block).zone_sum = bh::empty_zone_sum();
    e.server_file = true;
    s = e.run();
    check(s.no_ids == 1 && s.whole == 1 && s.best.at(7) == 32768, "the last list-3 piece has no ids: the end marker names it and is not whole, the window markers below it are; the newest of them gives 32,768");
    Conv f2(true, 100);  // every piece holds 100 entries more than the positions need (a rewound conversation's), with ids for all of them: the marker is whole, and a reader takes only what it needs
    f2.server_file = true;
    s = f2.run();
    check(s.whole == 1 && s.no_ids == 0 && s.best.at(7) == 40960 && s.not_whole == 0, "pieces that hold more entries than the positions need, with ids for all of them, are whole");
  }
  {  // the server's part: a marker of rank 0's file without it is not whole (the conversation is made from the part); the newest that has it is taken
    Conv c;
    c.edit_marker(c.end_block, [](rec::Table& t) { t.server.clear(); });
    c.server_file = true;
    sv::Summary s = c.run();
    check(s.whole == 1 && s.whole_no_part == 1 && s.best.at(7) == 32768 && s.server_parts == 1 && s.zone_reads == 2,
          "rank 0's file: the end marker has no part, the window marker below it has: that one is taken (8,192 positions less), two zones read, one marker counted without the part");
    Conv d;
    d.edit_marker(d.end_block, [](rec::Table& t) { t.server.clear(); });
    s = d.run();
    check(s.whole == 1 && s.best.at(7) == 40960 && s.zone_reads == 1 && s.whole_no_part == 0, "another rank's file: no part is looked for, the newest whole marker is taken");
    Conv e;
    e.edit_marker(e.end_block, [](rec::Table& t) { t.server.clear(); });
    e.edit_marker(e.w2, [](rec::Table& t) { t.server.clear(); });
    e.edit_marker(e.w1, [](rec::Table& t) { t.server.clear(); });
    e.server_file = true;
    s = e.run();
    check(s.whole == 0 && s.whole_no_part == 3 && s.conversations == 0, "no marker has the part: none is whole, the conversation is not kept (counted without the part)");
  }
  {  // the zones of many conversations are read together
    File f;
    std::vector<int> handles = {7, 8, 9, 10};
    for (const int h : handles) {
      const std::vector<rec::PieceRef> ps = f.pieces((uint32_t)h, 16384, 0x100 + (uint64_t)h);
      rec::Table t;
      t.saved = 16384, t.end_pos = 16384, t.factor = 16, t.pieces = ps;
      f.marker((uint32_t)h, bh::kEnd, 16384, 3, t, 0x100 + (uint64_t)h);
    }
    f.finish();
    const sv::Summary s = sv::survey(f.scan, 0, false, f.reader());
    check(s.conversations == 4 && f.rounds == 1 && f.reads == 4, "four conversations: their zones are read in one round of four reads");
  }
  std::printf("%s\n", fails ? "FAILED" : "scan_compare_test: all checks passed");
  return fails ? 1 : 0;
}
