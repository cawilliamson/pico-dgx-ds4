// model/scan_recover.h: the four ranks' files and the transport between them. A conversation is chosen on all four ranks alike: the newest marker that is whole in every file; no call
// carries more than 65,536 bytes whatever the file holds; a rank whose file lacks a piece makes every rank take the older marker. Host only.
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model/scan_recover.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
namespace bh = model::blockhead;
namespace rec = model::record;
namespace sc = model::scancmp;
namespace sg = model::sgeom;
namespace sr = model::scanrec;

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


// four ranks' collectives over threads: the same call everywhere, at most kWire bytes (the real host all-gather dies above 65,536), the same n on every rank
struct Bus {
  std::mutex mu;
  std::condition_variable cv;
  int arrived = 0;
  uint64_t gen = 0;
  std::vector<std::vector<uint8_t>> slot = std::vector<std::vector<uint8_t>>(4);
  std::vector<std::vector<uint8_t>> out;
  size_t calls = 0, largest = 0, over = 0, unequal = 0;
  std::vector<std::vector<uint8_t>> exchange(int rank, const std::vector<uint8_t>& mine) {
    std::unique_lock<std::mutex> l(mu);
    slot[rank] = mine;
    const uint64_t g = gen;
    if (++arrived == 4) {
      ++calls;
      for (int r = 0; r < 4; ++r) {
        largest = std::max(largest, slot[r].size());
        over += slot[r].size() > 65536;
        unequal += slot[r].size() != slot[0].size();
      }
      out = slot, arrived = 0, ++gen;
      cv.notify_all();
    } else {
      cv.wait(l, [&] { return gen != g; });
    }
    return out;
  }
};
struct Net : sr::Transport {
  Bus& bus;
  int rank;
  Net(Bus& b, int r) : bus(b), rank(r) {}
  int ranks() const override { return 4; }
  void words(const uint64_t mine[4], std::vector<uint64_t>* all) override {
    std::vector<uint8_t> b(32);
    std::memcpy(b.data(), mine, 32);
    const auto got = bus.exchange(rank, b);
    all->assign(16, 0);
    for (int r = 0; r < 4; ++r) std::memcpy(all->data() + 4 * r, got[r].data(), 32);
  }
  void bytes(const uint8_t* mine, size_t n, std::vector<uint8_t>* all, bool) override {
    if (n > sr::kWire) throw std::runtime_error("allgather_host: " + std::to_string(n) + " bytes is too large for the bootstrap sockets");
    const auto got = bus.exchange(rank, std::vector<uint8_t>(mine, mine + n));
    all->clear();
    for (int r = 0; r < 4; ++r) all->insert(all->end(), got[r].begin(), got[r].end());
  }
};

// one conversation written the way the store writes it, in the four ranks' files alike (the save numbers are the same in each: they are the store's)
struct Conv {
  uint64_t conv = 0;
  uint32_t handle = 0;
  int saved = 0;
  size_t w_block[4] = {}, e_block[4] = {};
  std::vector<rec::PieceRef> pieces[4];
};
void write_conv(File f[4], Conv* c, uint64_t conv, uint32_t handle, int saved, bool window_too) {
  c->conv = conv, c->handle = handle, c->saved = saved;
  uint64_t save0 = 0;
  for (int r = 0; r < 4; ++r) {
    f[r].rank = (uint32_t)r;
    if (r) f[r].next_save = save0;
    else save0 = f[0].next_save;
  }
  // the save numbers are the same in each file: rank 0 numbers them, the others start from the same number
  for (int r = 0; r < 4; ++r) {
    f[r].next_save = save0;
    c->pieces[r] = f[r].pieces(handle, saved, conv, 0, r == 0);
    rec::Table tw, te;
    const int wpos = std::max(sg::kChunkEntries, saved / 2 / sg::kChunkEntries * sg::kChunkEntries * 2);
    for (const rec::PieceRef& p : c->pieces[r])
      if ((int)p.piece * sg::kChunkEntries * (p.list < 3 ? 2 : 1) < wpos) tw.pieces.push_back(p);
    tw.saved = wpos, tw.factor = 16;
    if (r == 0) tw.server.assign(12, 7);
    if (window_too) c->w_block[r] = f[r].marker(handle, bh::kWindow, wpos, 1, tw, conv);
    te.saved = saved, te.end_pos = saved, te.factor = 16, te.pieces = c->pieces[r];
    if (window_too) te.marks.push_back({wpos, (uint32_t)c->w_block[r], f[r].head.at(c->w_block[r]).save});
    if (r == 0) te.server.assign(20, 9);
    c->e_block[r] = f[r].marker(handle, bh::kEnd, saved, 3, te, conv);
  }
  const uint64_t after = f[0].next_save;
  for (int r = 0; r < 4; ++r) f[r].next_save = after;
}

struct Run {
  std::vector<std::vector<sr::Chosen>> chosen = std::vector<std::vector<sr::Chosen>>(4);
  std::vector<sr::Stats> stats = std::vector<sr::Stats>(4);
  Bus bus;
  std::string error;
  void go(File f[4]) {
    for (int r = 0; r < 4; ++r) f[r].finish();
    std::vector<std::thread> th;
    std::mutex em;
    for (int r = 0; r < 4; ++r)
      th.emplace_back([&, r] {
        try {
          Net net(bus, r);
          chosen[r] = sr::choose(f[r].scan, (uint32_t)r, f[r].reader(), net, &stats[r]);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> l(em);
          error = e.what();
        }
      });
    for (auto& t : th) t.join();
  }
  // the conversation `conv`'s chosen positions on rank r (-1 means not kept)
  int saved(int r, uint64_t conv) const {
    for (const sr::Chosen& c : chosen[r])
      if (c.conv == conv) return c.table.saved;
    return -1;
  }
  bool same_everywhere() const {
    for (int r = 1; r < 4; ++r) {
      if (chosen[r].size() != chosen[0].size()) return false;
      for (size_t i = 0; i < chosen[0].size(); ++i)
        if (chosen[r][i].conv != chosen[0][i].conv || chosen[r][i].head.save != chosen[0][i].head.save || chosen[r][i].table.saved != chosen[0][i].table.saved) return false;
    }
    return true;
  }
};
}  // namespace

int main() {
  {  // every file whole: the newest marker (the end marker) on all four
    File f[4];
    Conv c;
    write_conv(f, &c, 0xC0DE1, 7, 40960, true);
    Run run;
    run.go(f);
    check(run.error.empty() && run.same_everywhere() && run.saved(0, 0xC0DE1) == 40960 && run.saved(3, 0xC0DE1) == 40960, "all four files whole: the end marker is chosen, the same on every rank");
    check(run.chosen[0][0].table.server.size() == 20, "rank 0's choice carries the server's part");
  }
  {  // one rank lacks a piece only the end marker names: the older marker is taken on all four
    File f[4];
    Conv c;
    write_conv(f, &c, 0xC0DE1, 7, 40960, true);
    f[2].head.at(c.pieces[2].back().block).save += 1;  // the last piece of list 3: above the window marker's positions
    Run run;
    run.go(f);
    check(run.error.empty() && run.same_everywhere(), "one rank lacks a piece: every rank chose the same");
    check(run.saved(0, 0xC0DE1) == run.saved(2, 0xC0DE1) && run.saved(0, 0xC0DE1) > 0 && run.saved(0, 0xC0DE1) < 40960, "the older marker (the window marker) is taken on all four, the end marker's positions are not kept");
    check(run.stats[0].rounds == 1 && run.stats[2].own_not_whole == 1, "found in one round: rank 2 said no to the end marker");
  }
  {  // a rank's file has no marker of the conversation at all: the conversation is not kept on any rank
    File f[4];
    Conv c;
    write_conv(f, &c, 0xC0DE1, 7, 40960, true);
    Conv d;
    write_conv(f, &d, 0xC0DE2, 8, 16384, true);
    for (auto it = f[1].head.begin(); it != f[1].head.end();)
      it = it->second.conv == 0xC0DE2 ? f[1].head.erase(it) : std::next(it);
    Run run;
    run.go(f);
    check(run.error.empty() && run.same_everywhere() && run.saved(0, 0xC0DE1) == 40960 && run.saved(0, 0xC0DE2) == -1 && run.saved(1, 0xC0DE2) == -1, "a conversation one rank has no block of is kept on no rank; the other is kept");
  }
  {  // rank 0's file cannot be read: it offers nothing, and every rank makes the same calls and keeps nothing
    File f[4];
    Conv c;
    write_conv(f, &c, 0xC0DE1, 7, 40960, true);
    for (auto& [b, h] : f[0].head) f[0].zone_unread.insert(b);
    Run run;
    run.go(f);
    check(run.error.empty() && run.same_everywhere() && run.chosen[0].empty() && run.stats[1].header_calls == run.stats[0].header_calls && run.bus.unequal == 0, "rank 0's zones cannot be read: nothing is kept, the other ranks made the same calls");
  }
  {  // a conversation without an id (id 0) is not kept; two conversations are told apart by id
    File f[4];
    Conv a, b;
    write_conv(f, &a, 0, 7, 16384, true);
    write_conv(f, &b, 0xAA, 8, 16384, true);
    Run run;
    run.go(f);
    check(run.error.empty() && run.chosen[0].size() == 1 && run.chosen[0][0].conv == 0xAA, "a conversation with no id (0) is not kept");
  }
  {  // the same conversation id under two handles: the newest save is kept
    File f[4];
    Conv a, b;
    write_conv(f, &a, 0xAA, 7, 16384, true);
    write_conv(f, &b, 0xAA, 9, 24576, true);
    Run run;
    run.go(f);
    check(run.error.empty() && run.chosen[0].size() == 1 && run.chosen[0][0].head.handle == 9 && run.same_everywhere(), "two handles of one conversation id: the one written last is kept, on all four");
  }
  {  // 4,000 conversations: more than one call's worth of candidates; no call carries more than 65,536 bytes
    File f[4];
    std::vector<Conv> cs(4000);
    for (int i = 0; i < 4000; ++i) write_conv(f, &cs[(size_t)i], 0x1000 + (uint64_t)i, (uint32_t)(10 + i), 40960, true);
    // the newest marker of a few hundred is not whole on rank 3: they take their older marker, in the second round for those whose first two candidates are both bad
    int spoiled = 0;
    for (int i = 0; i < 4000; i += 13) {
      f[3].head.at(cs[(size_t)i].pieces[3].back().block).save += 1;
      ++spoiled;
    }
    Run run;
    run.go(f);
    check(run.error.empty(), "4,000 conversations: no call above 65,536 bytes (the transport dies there): " + run.error);
    check(run.same_everywhere() && run.chosen[0].size() == 4000 && run.bus.over == 0 && run.bus.unequal == 0 && run.bus.largest <= 65536,
          "all 4,000 are kept, the same on every rank; the largest call carried " + std::to_string(run.bus.largest) + " bytes, " + std::to_string(run.bus.calls) + " calls, " + std::to_string(run.stats[0].rounds) +
              " round(s), " + std::to_string(run.stats[0].entry_calls) + " candidate chunks");
    int older = 0;
    for (int i = 0; i < 4000; i += 13) older += run.saved(0, 0x1000 + (uint64_t)i) < 40960;
    check(run.stats[0].entry_calls >= 3 && older == spoiled, "the candidates went in " + std::to_string(run.stats[0].entry_calls) + " chunks; the " + std::to_string(spoiled) + " conversations rank 3 lacks a piece of took their older marker");
  }
  std::printf("%s\n", fails ? "FAILED" : "scan_recover_test: all checks passed");
  return fails ? 1 : 0;
}
