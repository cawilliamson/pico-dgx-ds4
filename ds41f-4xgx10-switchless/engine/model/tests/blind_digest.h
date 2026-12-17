// A digest of the store's state that does not know where on the disk tier's file anything is. Every image of the disk tier is named by the
// place its file space begins; here each is named by the order the state first mentions it in (the sessions in handle order, then the
// slots, the queued jobs, the bookmarks' ghost groups), so two cores that hold the same conversations, the same sharing of images and the
// same numbers give the same digest whatever allocator put the images where it did. What the file space itself is (which blocks are free,
// retired or named, the file's bytes in images, the bytes written and read) is left out; so is whatever only the later layout has (the
// blocks after an image's first, the save numbers).
//
// It is written to run on the core as it was before the disk tier used blocks and on the core as it is: it reads only what both have. A
// trace gets its `o=` field from the old core (store_core_test --blind), and the new core must reproduce it at every record.
#pragma once
#include <algorithm>
#include <map>
#include <vector>

#include "model/store_core.h"
#include "model/store_trace.h"

namespace model::detail {

inline uint64_t blind_digest(const StoreCore& c) {
  store_trace::Mixer x;
  x.mix(c.calloc ? c.calloc->digest() : 0), x.mix(c.calloc ? (uint64_t)c.calloc->numbers() : 0), x.mix(c.calloc ? (uint64_t)c.calloc->free() : 0);
  if (c.calloc && c.calloc->split_digest()) x.mix(c.calloc->split_digest());
  for (const uint32_t r : c.refs) x.mix(r);
  for (int t = 0; t < c.nslots; ++t) x.mix_i(c.resv[t]), x.mix_i(c.resv_img[t]), x.mix_i(c.mapped_upto[t]);
  for (int u = 0; u < c.nunits; ++u) x.mix_i(c.line_h[u]);
  x.mix(c.sum_cuts), x.mix(c.stale_cuts);
  x.mix(c.tier_loss.cut_pieces), x.mix(c.tier_loss.cut_bookmarks), x.mix(c.tier_loss.freed_for_room), x.mix(c.tier_loss.copies_for_room), x.mix(c.tier_loss.freed_no_tier);
  x.mix(c.tier.spills), x.mix(c.tier.restores), x.mix(c.tier.restored_pos);  // the bytes written and read are not included: an end marker's image is three blocks (it was two before)
  const auto& sc = c.split_counts;
  x.mix(sc.split_pieces), x.mix(sc.split_deferred), x.mix(sc.revives), x.mix(sc.shares), x.mix(sc.exchanged), x.mix(sc.joins), x.mix(sc.imaged), x.mix(sc.image_cmds);
  x.mix(sc.image_voids), x.mix(sc.returns_read), x.mix(sc.marked_bk), x.mix(sc.unspill_cmds);
  if (!c.store_s) return x.h;
  const Store& s = *c.store_s;
  // an image's number: the order the state first names it in
  std::map<size_t, uint64_t> rank;
  const auto id = [&](size_t off) -> uint64_t {
    if (off == Pool::kNone) return ~0ull;
    return rank.emplace(off, rank.size()).first->second;
  };
  for (const auto& [h, e] : s.sess) {
    x.mix_i(h), x.mix(e.used), x.mix_i(e.factor), x.mix_i(e.saved), x.mix_i(e.end_pos), x.mix_i(e.line), x.mix(e.kept);
    for (int a = 0; a < kKvSlots; ++a) {
      x.mix(e.lists[a].size());
      for (size_t i = 0; i < e.lists[a].size(); ++i) x.mix(e.lists[a][i].v), x.mix(i < e.dl[a].size() ? id(e.dl[a][i]) : ~0ull);
    }
    for (const auto& [pos, b] : e.snaps) {
      x.mix_i(pos), x.mix(b.size());
      for (const uint32_t n : b) x.mix(n);
      const auto d = e.dsnaps.find(pos);
      x.mix(d == e.dsnaps.end() ? ~0ull : id(d->second));
    }
    for (const auto& [pos, d] : e.dsnaps)
      if (!e.snaps.count(pos)) x.mix_i(pos), x.mix(id(d));
    for (const uint32_t n : e.end) x.mix(n);
    for (const auto& q : e.qsnaps) {
      x.mix_i(q.first);
      for (const Ref r : q.second) x.mix(r.v);
    }
    for (const Ref r : e.qend) x.mix(r.v | 1ull << 41);
    x.mix(id(e.dend));
  }
  for (const size_t o : s.ndisk) x.mix(id(o));
  for (const auto& [slot, off] : s.slot_disk) x.mix(slot), x.mix(id(off));
  for (const auto& [slot, w] : s.slot_written) x.mix(slot), x.mix_i(w);
  x.mix(s.ghost_seq), x.mix(s.twin_c.size());
  for (const auto& [sl, n] : s.twin_c) x.mix(sl), x.mix(n);
  for (const uint32_t t : s.twin_s) x.mix(t);
  x.mix(s.img_seq), x.mix(s.job_id);
  for (const Store::ImgJob& j : s.jobs) {
    x.mix(j.id), x.mix(j.seq), x.mix_i(j.h), x.mix_i(j.k), x.mix_i(j.piece), x.mix(j.dead), x.mix_i(j.written), x.mix(id(j.off));
    for (const uint32_t n : j.blocks) x.mix(n);
    for (const auto& hd : j.holders) x.mix_i(hd[0]), x.mix_i(hd[1]), x.mix_i(hd[2]);
  }
  {  // the bookmarks' ghost groups, in the order of their first number (the map is by offset)
    std::vector<std::pair<uint32_t, const std::pair<const size_t, Nums>*>> g;
    for (const auto& kv : s.bk_ghost) g.push_back({kv.second.empty() ? 0u : kv.second[0], &kv});
    std::sort(g.begin(), g.end());
    for (const auto& [first, kv] : g) {
      x.mix(id(kv->first));
      for (const uint32_t n : kv->second) x.mix(n);
    }
    for (const auto& [n, off] : s.ghost_bk) x.mix(n), x.mix(id(off));
  }
  // what each image the state names has: its references, the number holding its content, whether it is a quarter image, and a zero where the index's naming of it was (the recorded digests include it)
  uint64_t named_loose = 0;
  std::vector<size_t> by_id(rank.size());  // in the order of the numbers, not of the offsets
  for (const auto& [off, r] : rank) by_id[r] = off;
  for (const size_t off : by_id) {
    const auto d = s.drefs.find(off);
    const auto n = s.dnum.find(off);
    x.mix(d == s.drefs.end() ? 0 : d->second), x.mix(n == s.dnum.end() ? ~0ull : n->second), x.mix(s.qimg.count(off)), x.mix(0);
  }
  x.mix(named_loose);
  uint64_t loose = 0, loose_sum = 0;  // references to images that nothing names: how many images, and how many references in all
  for (const auto& [off, n] : s.drefs)
    if (!rank.count(off)) ++loose, loose_sum += n;
  x.mix(loose), x.mix(loose_sum);
  x.mix(s.clock), x.mix(s.ver), x.mix(0), x.mix(0);  // (two zeros stand where the kept and loaded generations were)
  for (const int k : s.pinned) x.mix_i(k);
  for (const int k : s.live) x.mix_i(k);
  for (const int k : s.last) x.mix_i(k);
  for (const int k : s.to_mark) x.mix_i(k);
  for (const auto& [k, v] : s.restoring) x.mix_i(k), x.mix(v.first), x.mix(v.second);
  s.img.each([&](int key, const imgrows::Ledger::Rows& r) {
    x.mix_i(key), x.mix(r.rows);
    for (const uint32_t n : r.nums) x.mix(n);
  });
  return x.h;
}

}  // namespace model::detail
