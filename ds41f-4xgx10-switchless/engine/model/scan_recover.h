// What a start keeps, chosen from the disk tier's file alone (host only; tested by tests/scan_recover_test.cpp). Each rank looks at the markers of its own file; the four ranks agree on
// ONE marker for each conversation: the newest that is whole in all four files. Nothing else (no index, no file of ids) is read.
//
// A conversation is the set of markers with the same conversation id (the front end's; id 0 means none). Rank 0's file holds the token ids and the server's part, so a candidate is first
// found whole there (scan_compare.h), newest first, and then offered to the other ranks. A candidate is named by its conversation id, handle and save number (the same on every rank:
// the save numbers move with the replicated operations) and the positions it covers.
//
// The calls are the same on every rank and their sizes follow from what the ranks gathered, never from what a rank holds alone: per round one header call (the number of candidates
// rank 0 offers), the candidates in chunks of at most kWire bytes (rank 0's bytes; the other ranks pass as many zeros), and every rank's mask (a bit per candidate: whole in my file), in
// chunks of at most kWire bytes. A host all-gather carries 65,536 bytes at most (comm/ring.cpp), so nothing here depends on how many conversations the file holds. A conversation whose
// candidates of the round are not whole in every file gets the next ones in the next round, until it has one, has no more, or kMaxRounds is reached.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
#include <vector>

#include "model/block_head.h"
#include "model/head_scan.h"
#include "model/record.h"
#include "model/scan_compare.h"

namespace model::scanrec {

constexpr size_t kWire = 65536;       // the most one host all-gather carries
constexpr size_t kEntryBytes = 24;    // conv u64, save u64, handle u32, saved i32
constexpr size_t kEntriesPerCall = kWire / kEntryBytes;
constexpr int kPerRound = 2;          // candidates per conversation offered in a round
constexpr int kMaxRounds = 64;

struct Entry {
  uint64_t conv = 0, save = 0;
  uint32_t handle = 0;
  int32_t saved = 0;
};
inline void put_entry(uint8_t* p, const Entry& e) {
  std::memcpy(p, &e.conv, 8), std::memcpy(p + 8, &e.save, 8), std::memcpy(p + 16, &e.handle, 4), std::memcpy(p + 20, &e.saved, 4);
}
inline Entry get_entry(const uint8_t* p) {
  Entry e;
  std::memcpy(&e.conv, p, 8), std::memcpy(&e.save, p + 8, 8), std::memcpy(&e.handle, p + 16, 4), std::memcpy(&e.saved, p + 20, 4);
  return e;
}

// The ranks' collectives. Every rank makes the same calls in the same order with the same sizes.
class Transport {
 public:
  virtual ~Transport() = default;
  virtual int ranks() const = 0;
  // four words from each rank, in rank order: all = 4 x ranks
  virtual void words(const uint64_t mine[4], std::vector<uint64_t>* all) = 0;
  // n <= kWire bytes from each rank (the same n on every rank), in rank order: all = ranks x n
  // `masks`: true when the call is one of the masks (otherwise it is one of the candidates); the calls of the two kinds have ids of their own
  virtual void bytes(const uint8_t* mine, size_t n, std::vector<uint8_t>* all, bool masks) = 0;
};

struct Chosen {
  uint64_t conv = 0;
  blockhead::ScanHead head;  // this file's first block of the marker
  record::Table table;       // this file's record of it
};

struct Stats {
  size_t rounds = 0, entries = 0, header_calls = 0, entry_calls = 0, mask_calls = 0, zone_reads = 0, conversations = 0, open = 0, own_not_whole = 0;
  size_t why[6] = {};  // rank 0: the candidates it looked at, by scancmp::Why (whole, unread, bad record, not whole, no ids, no part)
};

// One conversation, as a store session is built from it (the blocks of every image, each with the save number it was written under)
struct Image {
  uint32_t block = 0;
  uint64_t save = 0;
  std::vector<uint32_t> tail;  // the marker's blocks after the first
};
struct Recovered {
  uint64_t conv = 0;
  int h = 0, saved = 0, end_pos = -1, factor = 16;
  uint64_t used = 0;
  std::vector<Image> ents[4];  // list k's pieces, in order
  std::map<int, Image> snaps;  // window markers by position (the chosen one too when it is one)
  bool has_end = false;
  Image end;
  std::vector<uint8_t> server;  // rank 0's part
  size_t marks_missing = 0;
};

// The conversation that `c` names, built from this file; false when it cannot be built from it (a layout this build does not keep)
inline bool recovered_of(const Chosen& c, const blockhead::ScanResult& scan, const scancmp::Continuations& cont, int max_ctx, Recovered* out) {
  using namespace blockhead;
  const record::Table& t = c.table;
  Recovered r;
  r.conv = c.conv, r.h = (int)c.head.handle, r.saved = t.saved, r.factor = t.factor, r.used = c.head.used, r.server = t.server;
  if (r.h <= 0 || t.saved < 0 || t.saved > max_ctx || (t.factor != 16 && t.factor != 32 && t.factor != 64)) return false;
  for (const record::PieceRef& p : t.pieces) {
    if (p.list > 3) return false;
    Image im;
    im.block = p.block, im.save = p.save;
    r.ents[p.list].push_back(im);
  }
  Image own;
  own.block = c.head.block, own.save = c.head.save, own.tail = t.tail;
  if (t.kind == kEnd) {
    r.has_end = true, r.end = own, r.end_pos = t.pos;
    if (t.pos < 0 || t.pos > t.saved) return false;
  } else {
    if (t.pos <= 0) return false;
    r.snaps[t.pos] = own;
  }
  for (const record::MarkRef& k : t.marks) {
    const ScanHead* w = scan.find(k.block);
    Image im;
    im.block = k.block, im.save = k.save;
    bool ok = w && w->kind == kWindow && w->save == k.save && w->pos == k.pos && k.pos > 0 && k.pos <= t.saved;
    for (uint32_t i = 1; ok && i < w->count; ++i) {
      const auto it = cont.find((k.save << 8) | i);
      const ScanHead* ch = it == cont.end() ? nullptr : scan.find(it->second);
      ok = ch && continues(head_of(*w), head_of(*ch), i, it->second);
      if (ok) im.tail.push_back(it->second);
    }
    if (!ok) return false;  // (a marker with a mark that is not whole is itself not whole; choose never gets here)
    if (!r.snaps.count(k.pos)) r.snaps[k.pos] = im;
  }
  *out = std::move(r);
  return true;
}

// The conversations the four files keep. `rank` is this file's rank, `read` reads this file's zones; the result is the same set of conversations, with the same marker, on every rank.
inline std::vector<Chosen> choose(const blockhead::ScanResult& scan, uint32_t rank, const scancmp::ZoneReader& read, Transport& net, Stats* stats) {
  using namespace blockhead;
  Stats local;
  Stats& st = stats ? *stats : local;
  const int nr = net.ranks();
  const scancmp::Continuations cont = scancmp::continuations_of(scan);
  std::map<uint64_t, const ScanHead*> by_save;  // this file's markers by save number
  for (const ScanHead& h : scan.heads)
    if ((h.kind == kWindow || h.kind == kEnd) && h.index == 0 && h.rank == rank) by_save[h.save] = &h;
  struct Walk {
    uint64_t conv = 0;
    std::vector<const ScanHead*> cand;  // newest first, with a record
    size_t next = 0;
    int offered = 0;
  };
  std::vector<Walk> walks;  // rank 0's: one per conversation
  if (rank == 0) {
    std::map<uint64_t, std::vector<const ScanHead*>> by_conv;
    for (const auto& [save, h] : by_save)
      if (h->conv != 0 && h->zone_len != 0) by_conv[h->conv].push_back(h);
    for (auto& [conv, v] : by_conv) {
      std::sort(v.begin(), v.end(), [](const ScanHead* a, const ScanHead* b) { return a->save > b->save; });
      walks.push_back(Walk{conv, std::move(v), 0, 0});
    }
  }
  std::map<uint64_t, Chosen> chosen;
  for (int round = 0; round < kMaxRounds; ++round) {
    // 1. rank 0 finds the next candidates of the conversations that have none yet
    std::vector<Entry> mine_entries;
    std::map<uint64_t, record::Table> tables;  // this round's candidates' records, by save number
    if (rank == 0) {
      for (Walk& w : walks) w.offered = 0;
      for (;;) {
        std::vector<size_t> blocks;
        std::vector<size_t> who;
        for (size_t i = 0; i < walks.size(); ++i) {
          Walk& w = walks[i];
          if (chosen.count(w.conv) || w.offered >= kPerRound || w.next >= w.cand.size()) continue;
          blocks.push_back(w.cand[w.next]->block), who.push_back(i);
        }
        if (blocks.empty()) break;
        std::vector<std::vector<uint8_t>> pages;
        std::vector<uint8_t> ok;
        read(blocks, &pages, &ok);
        st.zone_reads += blocks.size();
        for (size_t j = 0; j < who.size(); ++j) {
          Walk& w = walks[who[j]];
          const ScanHead* m = w.cand[w.next++];
          record::Table t;
          const scancmp::Why why = scancmp::detail::whole(scan, *m, rank, true, j < pages.size() && ok[j] ? pages[j] : std::vector<uint8_t>(), &t, nullptr, &cont);
          ++st.why[why];
          if (why != scancmp::kWhole) continue;
          ++w.offered;
          mine_entries.push_back({w.conv, m->save, m->handle, t.saved});
          tables.emplace(m->save, std::move(t));
        }
      }
    }
    // 2. how many candidates rank 0 offers: every rank makes the calls that follow from it
    uint64_t hw[4] = {(uint64_t)mine_entries.size(), 0, 0, 0};
    std::vector<uint64_t> all;
    net.words(hw, &all), ++st.header_calls;
    const size_t n_entries = (size_t)all[0];
    if (!n_entries) break;
    ++st.rounds, st.entries += n_entries;
    // 3. the candidates, rank 0's bytes, in chunks
    std::vector<Entry> entries(n_entries);
    for (size_t at = 0; at < n_entries; at += kEntriesPerCall) {
      const size_t n = std::min(kEntriesPerCall, n_entries - at);
      std::vector<uint8_t> buf(n * kEntryBytes, 0), got;
      if (rank == 0)
        for (size_t i = 0; i < n; ++i) put_entry(buf.data() + i * kEntryBytes, mine_entries[at + i]);
      net.bytes(buf.data(), buf.size(), &got, false), ++st.entry_calls;
      for (size_t i = 0; i < n; ++i) entries[at + i] = get_entry(got.data() + i * kEntryBytes);  // rank 0's slot
    }
    // 4. this file's answer to each: whole here (rank 0 found them whole; the others look)
    std::vector<uint8_t> mask((n_entries + 7) / 8, 0);
    {
      std::vector<size_t> blocks, who;
      for (size_t i = 0; i < n_entries; ++i) {
        const Entry& e = entries[i];
        if (rank == 0) {
          if (tables.count(e.save)) mask[i / 8] |= (uint8_t)(1u << (i % 8));
          continue;
        }
        const auto it = by_save.find(e.save);
        if (it == by_save.end() || it->second->handle != e.handle || it->second->conv != e.conv || it->second->zone_len == 0) continue;
        blocks.push_back(it->second->block), who.push_back(i);
      }
      if (!blocks.empty()) {
        std::vector<std::vector<uint8_t>> pages;
        std::vector<uint8_t> ok;
        read(blocks, &pages, &ok);
        st.zone_reads += blocks.size();
        for (size_t j = 0; j < who.size(); ++j) {
          const Entry& e = entries[who[j]];
          record::Table t;
          const scancmp::Why why = scancmp::detail::whole(scan, *by_save.at(e.save), rank, false, j < pages.size() && ok[j] ? pages[j] : std::vector<uint8_t>(), &t, nullptr, &cont);
          if (why != scancmp::kWhole || t.saved != e.saved) {
            ++st.own_not_whole;
            continue;
          }
          mask[who[j] / 8] |= (uint8_t)(1u << (who[j] % 8));
          tables.emplace(e.save, std::move(t));
        }
      }
    }
    // 5. every rank's mask, in chunks
    std::vector<std::vector<uint8_t>> masks(nr, std::vector<uint8_t>(mask.size(), 0));
    for (size_t at = 0; at < mask.size(); at += kWire) {
      const size_t n = std::min(kWire, mask.size() - at);
      std::vector<uint8_t> got;
      net.bytes(mask.data() + at, n, &got, true), ++st.mask_calls;
      for (int r = 0; r < nr; ++r) std::memcpy(masks[r].data() + at, got.data() + (size_t)r * n, n);
    }
    // 6. each conversation takes its first candidate that is whole in every file
    for (size_t i = 0; i < n_entries; ++i) {
      const Entry& e = entries[i];
      if (chosen.count(e.conv)) continue;
      bool all_ok = true;
      for (int r = 0; r < nr; ++r) all_ok = all_ok && (masks[r][i / 8] >> (i % 8) & 1);
      if (!all_ok) continue;
      Chosen c;
      c.conv = e.conv, c.head = *by_save.at(e.save), c.table = std::move(tables.at(e.save));
      chosen.emplace(e.conv, std::move(c));
    }
  }
  std::vector<Chosen> out;
  for (auto& [conv, c] : chosen) out.push_back(std::move(c));
  st.conversations = out.size();
  return out;
}

}  // namespace model::scanrec
