// server/zone_part.h: the server's part of a marker's record describes the conversation as it is AT the marker (host only).
#include <cstdio>
#include <string>
#include <vector>

#include "server/prefix.h"
#include "server/zone_part.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
struct Img {
  uint32_t start, rows;
  uint64_t hash;
};
prefix::KeptRec read_back(const std::vector<uint8_t>& b) {
  keepfile::Reader r{b.data(), b.size()};
  prefix::KeptRec k;
  const bool ok = prefix::get_rec(r, &k, 1 << 22, 4096, 600);
  if (!ok) k.id = 0;
  return k;
}
}  // namespace

int main() {
  const std::vector<int> enc = {1024, 8192, 16384, 24576, 32768, 40960};
  const std::vector<Img> img = {{100, 50, 0xA}, {20000, 300, 0xB}, {38000, 400, 0xC}};
  zonepart::Input<Img> in;
  in.key = 0x77, in.owner = 0, in.used = 99, in.epoch = 0xE0, in.reported = 45000, in.t_used = 12.5;
  in.h = 4, in.factor = 32, in.pe_snap = 40000, in.pe_enc = 40960, in.end_lo = 1, in.end_clo = 2, in.end_w = 3, in.end_dec_lo = 4, in.len = 45000;
  in.enc_snaps = &enc, in.img = &img;
  std::vector<uint8_t> b;
  {  // an end marker over 41,000 positions the store holds of the 45,000 the history has: nothing above 41,000
    check(zonepart::build(in, true, 41000, 41000, 1 << 20, &b), "the end marker's part is made");
    const prefix::KeptRec k = read_back(b);
    check(k.id == 0x77 && k.h == 4 && k.factor == 32 && k.epoch == 0xE0 && k.ids_n == 41000 && k.reported == 41000 && k.pe_snap == 40000 && k.end_w == 3 && k.end_dec_lo == 4,
          "an end marker: the end ranges and the snapshot its prompt ended at are the conversation's, the count of ids and the reported size are the 41,000 the record covers (the history has 45,000)");
    check(k.enc_snaps.size() == 6 && k.enc_snaps.back() == 40960 && k.img.size() == 3 && k.pe_enc == 40960, "the snapshots and images inside 41,000 are kept, with the encoder's snapshot of the last prompt (40,960)");
    in.len = 40000, in.reported = 39000;
    check(zonepart::build(in, true, 40000, 41000, 1 << 20, &b), "made");
    const prefix::KeptRec k2 = read_back(b);
    check(k2.ids_n == 40000 && k2.reported == 39000 && k2.enc_snaps.back() == 32768 && k2.pe_enc == -1 && k2.img.size() == 3,
          "a history shorter than the store's positions: the count is the history's, the snapshot of the last prompt (40,960) is above it and goes");
    in.len = 45000, in.reported = 45000;
  }
  {  // the end marker, where the store holds as much as the history
    in.len = 41000;
    check(zonepart::build(in, true, 40960, 41000, 1 << 20, &b), "made");
    const prefix::KeptRec k = read_back(b);
    check(k.ids_n == 41000 && k.reported == 41000 && k.pe_enc == 40960 && k.enc_snaps.size() == 6 && k.img.size() == 3, "the history and the store alike: everything is kept");
    in.len = 45000;
  }
  {  // the store holds fewer positions than the end bookmark's (cut for want of room): the snapshot of the last prompt and the end ranges lie above the record, so there are none
    in.len = 45000, in.reported = 45000;
    check(zonepart::build(in, true, 40960, 30000, 1 << 20, &b), "made");
    const prefix::KeptRec k = read_back(b);
    check(k.ids_n == 30000 && k.pe_snap == -1 && k.end_lo == 0 && k.end_clo == 0 && k.end_w == 0 && k.end_dec_lo == 0,
          "an end marker over 30,000 positions whose bookmark is at 40,960: no snapshot of the prompt's end (it was 40,000) and no end ranges, as for pe_enc");
    check(zonepart::build(in, true, 30000, 30000, 1 << 20, &b), "made");
    const prefix::KeptRec k2 = read_back(b);
    check(k2.pe_snap == -1 && k2.end_w == 3 && k2.end_dec_lo == 4, "a bookmark at 30,000 with the record over 30,000: its end ranges are kept, the snapshot at 40,000 is above and goes");
  }
  {  // a window marker at 16,384: no end bookmark, no later snapshot, nothing above its position
    check(zonepart::build(in, false, 16384, 16384, 1 << 20, &b), "a window marker's part is made");
    const prefix::KeptRec k = read_back(b);
    check(k.pe_snap == -1 && k.end_lo == 0 && k.end_clo == 0 && k.end_w == 0 && k.end_dec_lo == 0, "a window marker has no end bookmark and no snapshot of a prompt's end");
    check(k.ids_n == 16384 && k.reported == 16384 && k.enc_snaps == std::vector<int32_t>({1024, 8192, 16384}) && k.img.size() == 1 && k.pe_enc == -1,
          "its count of ids and reported size are its position, the snapshots and images are those inside it, the encoder's last-prompt snapshot (40,960) is not its own");
  }
  {  // the record covers fewer positions than the window marker's own position (the store cut): no count above it
    check(zonepart::build(in, false, 16384, 9000, 1 << 20, &b), "made");
    const prefix::KeptRec k = read_back(b);
    check(k.ids_n == 9000 && k.reported == 9000, "ids and reported never above what the record covers");
  }
  {  // the room: the oldest snapshots go first, in blocks of 64; a part that cannot fit is left out
    zonepart::Input<Img> big = in;
    std::vector<int> many;
    for (int i = 1; i <= 3000; ++i) many.push_back(i * 10);
    big.enc_snaps = &many, big.len = 40000;
    check(zonepart::build(big, true, 30000, 30000, 1 << 20, &b), "a long list of snapshots is made");
    const size_t whole = b.size();
    check(zonepart::build(big, true, 30000, 30000, whole - 100, &b) && b.size() <= whole - 100 && read_back(b).enc_snaps.back() == 30000, "over the room: the oldest are cut (the newest, 30,000, stays)");
    check(!zonepart::build(big, true, 30000, 30000, 50, &b) && b.empty(), "a room that holds not even the fixed part: none, nothing written");
  }
  std::printf("%s\n", fails ? "FAILED" : "zone_part_test: all checks passed");
  return fails ? 1 : 0;
}
