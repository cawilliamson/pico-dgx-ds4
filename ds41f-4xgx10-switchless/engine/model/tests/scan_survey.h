// What a start would keep of a file, one rank's view: the markers of each writer handle, newest save first, the zones of every conversation's next candidate read together
// (one round), the first whole one taken (host only; the part of the old scan_compare.h that the tests used as their oracle; scan_recover.h is the engine's own).
// `rank`: this rank (the heads of its own file say it). `server_file`: rank 0's file, which alone holds the token ids and the server's part: a marker needs its ids, and one with the part is
// preferred.
#pragma once
#include <algorithm>
#include <map>
#include <vector>

#include "model/scan_compare.h"

namespace model::scansurvey {

namespace sc = model::scancmp;

struct Summary {
  size_t markers = 0, no_record = 0, unread = 0, bad_record = 0, not_whole = 0, no_ids = 0, whole = 0, whole_no_part = 0, marks_missing = 0, server_parts = 0, conversations = 0, zone_reads = 0;
  std::map<int, int> best;  // maps handle to the positions that its chosen (newest whole) marker gives
};

inline Summary survey(const blockhead::ScanResult& scan, uint32_t rank, bool server_file, const sc::ZoneReader& read) {
  using namespace blockhead;
  Summary s;
  struct Walk {
    uint32_t handle = 0;
    std::vector<const ScanHead*> cand;  // newest first, those with a record
    size_t next = 0;
    bool done = false;
    int saved = -1;     // the positions of the marker chosen so far
    bool part = false;  // and whether it carries the part
  };
  std::map<uint32_t, std::vector<const ScanHead*>> by_handle;
  for (const ScanHead& h : scan.heads)
    if ((h.kind == kWindow || h.kind == kEnd) && h.index == 0 && h.rank == rank) by_handle[h.handle].push_back(&h), ++s.markers;
  std::vector<Walk> walks;
  for (auto& [handle, v] : by_handle) {
    std::sort(v.begin(), v.end(), [](const ScanHead* a, const ScanHead* b) { return a->save > b->save; });
    Walk w;
    w.handle = handle;
    for (const ScanHead* m : v) {
      if (m->zone_len == 0) ++s.no_record;
      else w.cand.push_back(m);
    }
    walks.push_back(std::move(w));
  }
  for (;;) {
    std::vector<size_t> blocks;
    std::vector<size_t> who;
    for (size_t i = 0; i < walks.size(); ++i) {
      Walk& w = walks[i];
      if (w.done || w.next >= w.cand.size()) continue;
      blocks.push_back(w.cand[w.next]->block), who.push_back(i);
    }
    if (blocks.empty()) break;
    std::vector<std::vector<uint8_t>> pages;
    std::vector<uint8_t> ok;
    read(blocks, &pages, &ok);
    s.zone_reads += blocks.size();
    for (size_t j = 0; j < who.size(); ++j) {
      Walk& w = walks[who[j]];
      const ScanHead* m = w.cand[w.next++];
      record::Table t;
      const sc::Why why = sc::detail::whole(scan, *m, rank, server_file, j < pages.size() && ok[j] ? pages[j] : std::vector<uint8_t>(), &t, &s.marks_missing);
      s.unread += why == sc::kUnread, s.bad_record += why == sc::kBadRecord, s.not_whole += why == sc::kNotWhole, s.no_ids += why == sc::kNoIds, s.whole_no_part += why == sc::kNoPart;
      if (why != sc::kWhole) continue;
      ++s.whole;
      w.saved = t.saved, w.part = (t.flags & record::kHasServer) != 0, w.done = true;  // the newest whole one
    }
  }
  for (const Walk& w : walks)
    if (w.saved >= 0) s.best[(int)w.handle] = w.saved, s.server_parts += w.part;
  s.conversations = s.best.size();
  return s;
}

}  // namespace model::scansurvey
