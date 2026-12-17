// What makes a conversation's marker whole in a file of blocks (host only; tested by tests/scan_compare_test.cpp through tests/scan_survey.h). scan_recover.h chooses with it.
//
// A marker is the first block of a window marker or of the end marker (block_head.h). It is WHOLE when its zone's sum is the head's, its record reads, the record names the marker
// itself (kind, position, conversation), every further block of its image is the continuation of the same save in its place, the table names every piece of every list the
// positions need, once and in order, each is a block that says it is that list's and that piece's, of that save number, holds at least the entries the positions need, and every
// list-3 piece carries its ids. The window markers the table names are looked at too: one that is not there is counted, and the marker is whole without it (a restart there reads more).
// A conversation is the markers one writer handle made; its newest whole marker (the largest save number, of either kind) gives its positions: the end marker's `saved`, a window
// marker's own position. Rank 0's file also holds the server's part of each record; there a marker without the part is not whole (a conversation is made from the part).
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#include "model/block_head.h"
#include "model/head_scan.h"
#include "model/record.h"
#include "model/store_geom.h"

namespace model::scancmp {

// The pages 3 to 14 of each of `blocks` (blockhead::kAfterStampBytes bytes), read together; ok[i] is 0 when block i is unreadable
using ZoneReader = std::function<void(const std::vector<size_t>& blocks, std::vector<std::vector<uint8_t>>* out, std::vector<uint8_t>* ok)>;

enum Why { kWhole = 0, kUnread, kBadRecord, kNotWhole, kNoIds, kNoPart };

// The continuation blocks of the file, by (save, index): the image of an older window marker is found through them
using Continuations = std::unordered_map<uint64_t, uint32_t>;
inline Continuations continuations_of(const blockhead::ScanResult& scan) {
  Continuations c;
  for (const blockhead::ScanHead& h : scan.heads)
    if (h.kind == blockhead::kContinuation) c[(h.save << 8) | h.index] = h.block;
  return c;
}

namespace detail {
// whether the marker `m` is whole, given its zone's pages (empty means unread); its table is put in *t, and the window markers its table names that are not there
// are added to *marks_missing
inline Why whole(const blockhead::ScanResult& scan, const blockhead::ScanHead& m, uint32_t rank, bool server_file, const std::vector<uint8_t>& pages, record::Table* t,
                 size_t* marks_missing, const Continuations* cont = nullptr) {
  size_t scratch = 0;
  if (!marks_missing) marks_missing = &scratch;
  using namespace blockhead;
  if (pages.size() != kAfterStampBytes || !zone_ok(pages.data(), head_of(m))) return kUnread;
  if (record::decode(pages.data(), m.zone_len, t) != record::Reading::kOk) return kBadRecord;
  if (t->kind != m.kind || t->pos != m.pos || t->conv != m.conv || t->saved < 0 || (m.kind == kWindow && t->saved != t->pos)) return kBadRecord;
  if (t->tail.size() + 1 != m.count) return kNotWhole;
  const BlockHead first = head_of(m);
  for (size_t i = 0; i < t->tail.size(); ++i) {
    const ScanHead* c = scan.find(t->tail[i]);
    if (!c || !continues(first, head_of(*c), (uint32_t)(i + 1), t->tail[i])) return kNotWhole;
  }
  size_t at = 0;
  bool ids = true;
  for (int k = 0; k < 4; ++k)  // the table is every list's pieces, in order, none twice, none missing
    for (int i = 0; i < sgeom::pieces_holding(t->saved, k); ++i, ++at) {
      if (at >= t->pieces.size() || t->pieces[at].list != (uint32_t)k || t->pieces[at].piece != (uint32_t)i) return kNotWhole;
      const record::PieceRef& r = t->pieces[at];
      const ScanHead* p = scan.find(r.block);
      const int need = sgeom::piece_entries(t->saved, k, (size_t)i);
      if (!p || p->kind != kPiece || p->rank != rank || (uint32_t)p->list != r.list || (uint32_t)p->piece != r.piece || p->save != r.save || need <= 0 || (int)p->written < need ||
          p->written > (uint32_t)sgeom::kChunkEntries)
        return kNotWhole;
      if (server_file && k == 3 && p->zone_len != 4 * p->written) ids = false;  // a list-3 piece's zone is its ids, one 4-byte id per entry (rank 0's file only: no other rank has them)
    }
  if (at != t->pieces.size()) return kNotWhole;
  for (const record::MarkRef& k : t->marks) {
    const ScanHead* w = scan.find(k.block);
    bool ok = w && w->kind == kWindow && w->save == k.save && w->pos == k.pos;
    if (!ok) ++*marks_missing;
    // a start that keeps the conversation keeps its restart points too, the same on every rank: one that is not whole in this file makes the marker not whole
    for (uint32_t i = 1; cont && ok && i < w->count; ++i) {
      const auto it = cont->find((k.save << 8) | i);
      const ScanHead* c = it == cont->end() ? nullptr : scan.find(it->second);
      ok = c && continues(head_of(*w), head_of(*c), i, it->second);
    }
    if (cont && !ok) return kNotWhole;
  }
  if (!ids) return kNoIds;
  if (server_file && (t->flags & record::kHasServer) == 0) return kNoPart;  // rank 0's file: the server's part is what the conversation is made from
  return kWhole;
}
}  // namespace detail

}  // namespace model::scancmp
