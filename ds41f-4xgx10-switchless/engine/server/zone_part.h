// The server's part of a marker's record (host only; tested by tests/zone_part_test.cpp): what prefix.h's record keeps of a session, for a marker at `pos` that covers `saved` positions.
// The record describes the conversation AT the marker: a window marker has no end bookmark and no later snapshot, and no count of ids or of reported positions is above the positions the
// record covers (the history may be longer than what the store holds, and a window marker's conversation ends at its position).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "server/prefix.h"

namespace zonepart {

template <class Img>
struct Input {
  uint64_t key = 0, owner = 0, used = 0, epoch = 0, reported = 0;  // the session's key in the table, the conversation it answers to, its use number, its epoch, the size the last DONE reported
  double t_used = 0;
  int32_t h = 0, factor = 16, pe_snap = -1, pe_enc = -1, end_lo = 0, end_clo = 0, end_w = 0, end_dec_lo = 0;
  size_t len = 0;                    // positions the history holds
  const std::vector<int>* enc_snaps = nullptr;
  const std::vector<Img>* img = nullptr;  // each with start, rows and hash
};

// The record's bytes, at most `cap`: the oldest encoder snapshots go first (in blocks of 64); returns false (nothing in *out) when it still does not fit
template <class Img>
inline bool build(const Input<Img>& s, bool end_marker, int pos, int saved, size_t cap, std::vector<uint8_t>* out) {
  prefix::KeptRec k;
  const int64_t covers = std::max(0, saved);
  const int64_t upto = std::min<int64_t>(end_marker ? (int64_t)s.len : std::min<int64_t>(pos, covers), std::min<int64_t>((int64_t)s.len, covers));
  k.id = s.key, k.h = s.h, k.used = s.used, k.t_used = s.t_used, k.factor = s.factor, k.owner = s.owner;
  // the end bookmark's ranges and the snapshot its prompt ended at are the conversation's now, when they are inside the positions the record covers; a window marker has none
  const bool end_inside = end_marker && pos <= covers;
  if (end_inside) k.end_lo = s.end_lo, k.end_clo = s.end_clo, k.end_w = s.end_w, k.end_dec_lo = s.end_dec_lo;
  else k.end_lo = k.end_clo = k.end_w = k.end_dec_lo = 0;
  k.pe_snap = end_marker && s.pe_snap <= covers ? s.pe_snap : -1;
  k.ids_n = (int32_t)upto, k.ids_sum = 0, k.ids_seq = 0;
  k.epoch = s.epoch, k.reported = std::min<uint64_t>(s.reported, (uint64_t)k.ids_n);
  if (s.enc_snaps)
    for (const int e : *s.enc_snaps)
      if (e <= k.ids_n) k.enc_snaps.push_back(e);
  k.pe_enc = s.pe_enc <= k.ids_n ? s.pe_enc : -1;
  if (s.img)
    for (const Img& m : *s.img)
      if ((int64_t)m.start + m.rows <= (int64_t)k.ids_n) k.img.push_back(prefix::KeptImg{m.start, m.rows, m.hash});
  out->clear();
  prefix::put_rec(*out, k);
  while (out->size() > cap && !k.enc_snaps.empty()) {
    k.enc_snaps.erase(k.enc_snaps.begin(), k.enc_snaps.begin() + (std::ptrdiff_t)std::min<size_t>(k.enc_snaps.size(), 64));
    out->clear();
    prefix::put_rec(*out, k);
  }
  if (out->size() > cap) return out->clear(), false;
  return true;
}

}  // namespace zonepart
