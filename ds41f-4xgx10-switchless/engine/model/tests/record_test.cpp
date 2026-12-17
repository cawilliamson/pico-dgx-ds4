// model/record.h: the bytes of a marker's record. Every field comes back; every count that does not add up to the zone's length is refused; the most a record holds
// fits the pages (Host only).
#include <cstdio>
#include <string>
#include <vector>

#include "model/record.h"
#include "server/prefix.h"
#include "server/win_snaps.h"

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}
struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ull;
  uint64_t next() {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return s;
  }
};
namespace rec = model::record;
namespace bh = model::blockhead;

rec::Table random_table(Rng& r) {
  rec::Table t;
  t.conv = r.next() | 1;
  t.kind = r.next() % 2 ? bh::kEnd : bh::kWindow;
  t.pos = (int32_t)(r.next() % 4000000), t.saved = (int32_t)(r.next() % 4000000), t.end_pos = r.next() % 3 ? (int32_t)(r.next() % 4000000) : -1, t.factor = 16 << (r.next() % 3);
  t.tail.resize(r.next() % 3);
  for (uint32_t& b : t.tail) b = (uint32_t)r.next();
  t.pieces.resize(r.next() % 60);
  for (rec::PieceRef& p : t.pieces) p.list = (uint32_t)(r.next() % 4), p.piece = (uint32_t)(r.next() % 1000000), p.block = (uint32_t)r.next(), p.save = r.next();
  t.marks.resize(r.next() % 30);
  for (rec::MarkRef& m : t.marks) m.pos = (int32_t)(r.next() % 4000000), m.block = (uint32_t)r.next(), m.save = r.next();
  if (r.next() % 2) {
    t.server.resize(1 + r.next() % 3000);
    for (uint8_t& b : t.server) b = (uint8_t)r.next();
  }
  return t;
}
bool same(const rec::Table& a, const rec::Table& b) {
  if (a.conv != b.conv || a.kind != b.kind || a.pos != b.pos || a.saved != b.saved || a.end_pos != b.end_pos || a.factor != b.factor || a.tail != b.tail || a.server != b.server) return false;
  if (a.pieces.size() != b.pieces.size() || a.marks.size() != b.marks.size()) return false;
  for (size_t i = 0; i < a.pieces.size(); ++i)
    if (a.pieces[i].list != b.pieces[i].list || a.pieces[i].piece != b.pieces[i].piece || a.pieces[i].block != b.pieces[i].block || a.pieces[i].save != b.pieces[i].save) return false;
  for (size_t i = 0; i < a.marks.size(); ++i)
    if (a.marks[i].pos != b.marks[i].pos || a.marks[i].block != b.marks[i].block || a.marks[i].save != b.marks[i].save) return false;
  return true;
}
}  // namespace

int main() {
  Rng rng;
  {  // every field comes back, and the bytes are the size the formula says
    int back = 0, sized = 0, flagged = 0;
    const int n = 3000;
    for (int i = 0; i < n; ++i) {
      const rec::Table t = random_table(rng);
      std::vector<uint8_t> b;
      const bool enc = rec::encode(t, &b);
      rec::Table r;
      back += enc && rec::decode(b.data(), b.size(), &r) == rec::Reading::kOk && same(t, r);
      sized += enc && b.size() == rec::bytes_of(t);
      flagged += enc && ((b[36] & rec::kHasServer) != 0) == !t.server.empty();
    }
    check(back == n, "every field of a record comes back, the piece's list, piece, block and save number, the marks and the server's bytes");
    check(sized == n && flagged == n, "the record is the size the formula says, and the flag says whether the server's part is there");
  }
  {  // what is refused
    rec::Table t = random_table(rng);
    t.tail.assign(2, 7), t.server.assign(100, 3), t.kind = bh::kEnd;
    std::vector<uint8_t> b;
    rec::encode(t, &b);
    rec::Table r;
    int refused = 0, cases = 0;
    const auto bad = [&](const char* what, std::vector<uint8_t> v, rec::Reading want) {
      ++cases;
      const rec::Reading got = rec::decode(v.data(), v.size(), &r);
      refused += got == want;
      if (got != want) std::printf("  not refused as expected: %s (%d)\n", what, (int)got);
    };
    { auto v = b; v[0] ^= 1; bad("magic", v, rec::Reading::kMagic); }
    { auto v = b; v[4] = 2; bad("version", v, rec::Reading::kVersion); }
    { auto v = b; v[16] = bh::kPiece; bad("kind: a piece is no marker", v, rec::Reading::kKind); }
    { auto v = b; v[56] = 1; bad("the reserved word", v, rec::Reading::kCounts); }
    { auto v = b; v.pop_back(); bad("one byte short", v, rec::Reading::kCounts); }
    { auto v = b; v.push_back(0); bad("one byte over", v, rec::Reading::kCounts); }
    { auto v = b; v[44] += 1; bad("one piece more than the bytes hold", v, rec::Reading::kCounts); }
    { auto v = b; v[40] = 4; bad("more tail blocks than a marker has", v, rec::Reading::kCounts); }
    { auto v = b; v[36] &= ~rec::kHasServer; bad("the server's bytes with the flag clear", v, rec::Reading::kCounts); }
    { auto v = b; v[36] |= 2; bad("a flag nobody defines", v, rec::Reading::kCounts); }
    { std::vector<uint8_t> v(b.begin(), b.begin() + 40); bad("shorter than the head", v, rec::Reading::kShort); }
    check(refused == cases, "a record whose magic, version, kind, reserved word, counts, flags or length do not add up is refused, with its reason (" + std::to_string(refused) + " of " + std::to_string(cases) + ")");
  }
  {  // the most a record holds
    rec::Table t;
    t.kind = bh::kEnd, t.conv = 1;
    t.tail.assign(2, 9);
    t.pieces.resize(rec::pieces_for(rec::kMaxPositions));
    for (size_t i = 0; i < t.pieces.size(); ++i) t.pieces[i] = {(uint32_t)(i % 4), (uint32_t)(i / 4), (uint32_t)i + 1, (uint64_t)i + 1};
    t.marks.resize(rec::kMaxMarks);
    t.server.assign(rec::kServerWorst, 5);
    std::vector<uint8_t> b;
    const bool enc = rec::encode(t, &b);
    check(enc && b.size() == rec::kWorstBytes && b.size() <= bh::kAfterStampBytes, "the most a record holds (4,194,304 positions, 1,280 pieces, 64 marks, 600 images, 4,096 snapshots) is " +
                                                                                       std::to_string(b.size()) + " of " + std::to_string(bh::kAfterStampBytes) + " bytes");
    rec::Table r;
    check(rec::decode(b.data(), b.size(), &r) == rec::Reading::kOk && same(t, r), "and it reads back whole");
    rec::Table over = t;
    over.marks.resize(rec::kMaxMarks + 100);
    std::vector<uint8_t> c;
    check(!rec::encode(over, &c), "a record over the pages is not written (encode says no, the store trims first)");
    check(rec::pieces_fit(2, rec::pieces_for(rec::kMaxPositions)) && !rec::pieces_fit(2, 3100), "the pieces alone fit up to the most positions and not at 3,100 pieces");
    check(rec::room_for_server(2, 1280, 64) == bh::kAfterStampBytes - (64 + 8 + 1280 * 16 + 64 * 16), "the room the server's part has is what the table leaves");
    check(rec::marks_room(2, 1280) == 64 && rec::marks_room(2, 3060) == 7 && rec::marks_room(2, 3067) == 0 && rec::marks_room(2, 4000) == 0,
          "the window markers a table may name: 64, fewer when the pieces leave less room (7 beside 3,060 pieces, none beside 3,067)");
  }
  {  // the server's part is the size prefix.h writes, at its worst
    prefix::KeptRec k;
    k.enc_snaps.assign(rec::kMaxEncSnaps, 7);
    k.img.assign(rec::kMaxImages, prefix::KeptImg{1, 2, 3});
    std::vector<uint8_t> f;
    prefix::put_rec(f, k);
    check(f.size() == rec::kServerWorst, "prefix.h's record with 4,096 encoder snapshots and 600 images is " + std::to_string(f.size()) + " bytes, the constant says " + std::to_string(rec::kServerWorst));
    prefix::KeptRec z;
    std::vector<uint8_t> g;
    prefix::put_rec(g, z);
    check(g.size() == rec::kServerFixed, "and with none of either, " + std::to_string(g.size()) + " bytes, the fixed part");
  }
  {  // the marks: the most that winsnaps::keep_snap keeps at the most positions, for the `every` values the engine runs and smaller ones
    size_t worst = 0;
    for (const int every : {1024, 512, 256, 128})
      for (const int E : {1048576, 2097152, 4194304 - 1}) {
        size_t kept = 0;
        for (int s = every; s <= E; s += every) kept += winsnaps::keep_snap(s, E, every);
        worst = std::max(worst, kept);
        if (every == 1024 && E == 4194303) check(kept <= 44, "at 4,194,303 positions with an every of 1,024 the thinning keeps " + std::to_string(kept) + " snapshots (the plan said 44)");
      }
    check(worst + 3 <= rec::kMaxMarks, "the most the thinning keeps over every in {1024, 512, 256, 128} and up to 4M positions is " + std::to_string(worst) + ", with the fork point, the last prompt's end and the encoder's " +
                                          std::to_string(worst + 3) + " <= " + std::to_string(rec::kMaxMarks));
  }
  std::printf("%s\n", fails ? "FAILED" : "record_test: all checks passed");
  return fails ? 1 : 0;
}
