// Whether a start reuses the disk tier's files, and how big the tier is (host only; tested by tests/four_rank_test.cpp and store_crash_test.cpp). Each rank brings what it found: the
// offer of space, whether its file is fit to reuse (its header is whole and written with this build's sizes and version numbers; none with --cache-wipe), the file's size and the
// identity of its header (the file set and the three version numbers). The four reuse their files when every one is fit and the sizes and identities are the same, and the file fits
// the smallest offer; otherwise all four make new files of the smallest offer. Nothing about the program, the weights or the options is in it.
#pragma once
#include <algorithm>
#include <cstdint>

namespace model::startrule {

struct Check {
  uint64_t offer = 0;  // the bytes this rank can give the tier
  uint64_t fit = 0;    // its file can be reused (0 for no file, a bad header, another layout or version, or --cache-wipe)
  uint64_t bytes = 0;  // the file's size
  uint64_t ident = 0;  // the header's file set and version numbers
};
struct Decision {
  bool reuse = false;
  uint64_t bytes = 0;  // the tier's size: the files' size when reused, otherwise the smallest offer
};

inline Decision decide(const Check all[4]) {
  Decision d;
  d.bytes = all[0].offer;
  d.reuse = all[0].fit != 0;
  for (int r = 0; r < 4; ++r) {
    d.bytes = std::min(d.bytes, all[r].offer);
    d.reuse = d.reuse && all[r].fit != 0 && all[r].bytes == all[0].bytes && all[r].ident == all[0].ident;
  }
  d.reuse = d.reuse && all[0].bytes <= d.bytes;
  if (d.reuse) d.bytes = all[0].bytes;
  return d;
}

}  // namespace model::startrule
