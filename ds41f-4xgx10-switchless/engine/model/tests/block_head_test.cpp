// model/block_head.h on the host: the words the head's function makes (the same function the device builds a head with) against an oracle
// written here from the layout alone, for random fields; every byte of the used words and of the rest of the first 512 bytes; every
// reason a reader refuses a head (the magic, the check, the kind, another rank's, another list's, another piece's, another save's);
// a page torn between two writes; a marker's blocks (a continuation of another save, another place, another count); the sizes of a
// marker with and without the draft module's windows.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/block_head.h"
#include "model/quarter_map.h"

namespace bh = model::blockhead;

namespace {
int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
  }
}

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
};

bh::BlockHead random_head(Rng& r) {
  bh::BlockHead b;
  b.save = r.next() | 1;
  b.kind = 1 + (uint32_t)(r.next() % 5), b.rank = (uint32_t)(r.next() % 4), b.handle = (uint32_t)r.next();
  b.list = (int32_t)(r.next() % 6) - 2, b.piece = (int32_t)(uint32_t)r.next(), b.pos = (int32_t)(uint32_t)r.next();
  b.written = (uint32_t)r.next(), b.factor = (uint32_t)r.next();
  b.used = r.next();
  b.index = (uint32_t)(r.next() % 3), b.count = 1 + (uint32_t)(r.next() % 3), b.data = (uint32_t)(r.next() % 729089);
  for (auto& q : b.qsum) q = r.next();
  b.wsum = r.next();
  b.zone_len = (uint32_t)(r.next() % (bh::kAfterStampBytes + 1)), b.zone_sum = r.next(), b.conv = r.next();
  b.wall = r.next(), b.block = (uint32_t)r.next();
  return b;
}

// the oracle: the layout written byte by byte from its description (little endian words, the first twenty-four of the page), and the check
// as the description gives it: a running value that starts at the magic and, for each of the twenty-three words before the check, is xored with the word,
// multiplied by 0xFF51AFD7ED558CCD, and xored with itself shifted right by 33
void put64(uint8_t* page, int word, uint64_t v) {
  for (int i = 0; i < 8; ++i) page[word * 8 + i] = (uint8_t)(v >> (8 * i));
}
uint64_t get64(const uint8_t* page, int word) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (uint64_t)page[word * 8 + i] << (8 * i);
  return v;
}
void oracle_page(const bh::BlockHead& b, uint8_t* page) {
  std::memset(page, 0, bh::kPageBytes);
  put64(page, 0, 0x3130484247514344ull);  // "DCGQBH01"
  put64(page, 1, b.save);
  put64(page, 2, (uint64_t)b.handle | ((uint64_t)(uint32_t)b.list << 32));
  put64(page, 3, (uint64_t)(uint32_t)b.piece | ((uint64_t)(uint32_t)b.pos << 32));
  put64(page, 4, (uint64_t)b.written | ((uint64_t)b.factor << 32));
  put64(page, 5, (uint64_t)b.kind | ((uint64_t)b.rank << 32));
  put64(page, 6, b.used);
  put64(page, 7, (uint64_t)b.index | ((uint64_t)b.count << 32));
  put64(page, 8, b.data);
  for (int i = 0; i < 4; ++i) put64(page, 9 + i, b.qsum[i]);
  put64(page, 13, b.wsum);
  put64(page, 14, b.zone_len);
  put64(page, 15, b.zone_sum);
  put64(page, 16, b.conv);
  put64(page, 17, b.wall);
  put64(page, 18, b.block);
  uint64_t h = 0x3130484247514344ull;
  for (int i = 0; i < 23; ++i) {
    h ^= get64(page, i);
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
  }
  put64(page, 23, h);
}

bh::Expect expect_of(const bh::BlockHead& b) {
  bh::Expect e;
  e.kind = b.kind, e.rank = b.rank, e.list = b.list, e.piece = b.piece, e.save = b.save, e.written = b.written, e.count = b.count, e.block = b.block;
  return e;
}
}  // namespace

int main() {
  Rng rng{0x5EEDBEEF};

  // the layout's constants
  check(bh::kBlockBytes == 786432 && bh::kDataBytes == 729088 && bh::kZoneBytes == 57344 && bh::kHeadOff == 729088 && bh::kStampOff == 733184 &&
            bh::kAfterStampOff == 737280 && bh::kAfterStampBytes == 49152 && bh::kAtomicBytes == 512 && bh::kWords == 24 && bh::kWords * 8 <= (int)bh::kAtomicBytes,
        "the places in a block");
  check(model::quarter::kQuarterBytes == bh::kDataBytes && model::quarter::kDiskBytes == bh::kBlockBytes, "a quarter is a block's data area");

  // the words and the page against the oracle, and back
  {
    int words_equal = 0, page_equal = 0, back = 0, rest_zero = 0;
    const int n = 20000;
    for (int t = 0; t < n; ++t) {
      const bh::BlockHead b = random_head(rng);
      uint8_t want[bh::kPageBytes], got[bh::kPageBytes];
      oracle_page(b, want);
      uint64_t w[bh::kWords];
      bh::head_words(b, w);
      uint8_t from_words[bh::kWords * 8];
      for (int i = 0; i < bh::kWords; ++i) put64(from_words, i, w[i]);
      words_equal += std::memcmp(from_words, want, sizeof from_words) == 0;
      std::memset(got, 0xEE, sizeof got);
      bh::head_pack(b, got);
      page_equal += std::memcmp(got, want, sizeof got) == 0;
      bool z = true;
      for (size_t i = bh::kWords * 8; i < bh::kPageBytes; ++i) z &= got[i] == 0;
      rest_zero += z;
      bh::BlockHead r;
      back += bh::head_unpack(want, &r) == bh::Reading::kOk && std::memcmp(r.qsum, b.qsum, sizeof r.qsum) == 0 && r.wsum == b.wsum &&
              r.save == b.save && r.kind == b.kind && r.rank == b.rank && r.handle == b.handle && r.list == b.list && r.piece == b.piece &&
              r.pos == b.pos && r.written == b.written && r.factor == b.factor && r.used == b.used && r.index == b.index &&
              r.count == b.count && r.data == b.data && r.zone_len == b.zone_len && r.zone_sum == b.zone_sum && r.conv == b.conv;
    }
    check(words_equal == n, "the head's words are the oracle's, for random fields (" + std::to_string(words_equal) + " of " + std::to_string(n) + ")");
    check(page_equal == n && rest_zero == n, "the packed page is the oracle's, the rest of the page zero");
    check(back == n, "every field comes back from the oracle's page (" + std::to_string(back) + " of " + std::to_string(n) + ")");
  }

  // every byte of the used words and of the rest of the first 512 bytes, changed alone, makes the page refused; bytes past 512 are not read
  {
    const bh::BlockHead b = random_head(rng);
    uint8_t page[bh::kPageBytes];
    bh::head_pack(b, page);
    bh::BlockHead r;
    check(bh::head_unpack(page, &r) == bh::Reading::kOk, "the page of a head is read");
    int accepted_used = 0, magic = 0, chk = 0;
    for (size_t i = 0; i < bh::kWords * 8; ++i) {
      for (const uint8_t flip : {(uint8_t)0x01, (uint8_t)0x80, (uint8_t)0xFF}) {
        uint8_t s[bh::kPageBytes];
        std::memcpy(s, page, sizeof s);
        s[i] ^= flip;
        const bh::Reading rd = bh::head_unpack(s, &r);
        accepted_used += rd == bh::Reading::kOk;
        magic += i < 8 && rd == bh::Reading::kMagic;
        chk += i >= 8 && rd == bh::Reading::kCheck;
      }
    }
    check(accepted_used == 0, "no change of a byte of the used words is accepted");
    check(magic == 8 * 3 && chk == (int)(bh::kWords * 8 - 8) * 3, "the magic's bytes are refused as a wrong magic, the others by the check");
    int accepted_rest = 0, ignored_tail = 0;
    for (size_t i = bh::kWords * 8; i < bh::kAtomicBytes; ++i) {
      uint8_t s[bh::kPageBytes];
      std::memcpy(s, page, sizeof s);
      s[i] ^= 0x04;
      accepted_rest += bh::head_unpack(s, &r) == bh::Reading::kOk;
    }
    for (size_t i = bh::kAtomicBytes; i < bh::kPageBytes; i += 61) {
      uint8_t s[bh::kPageBytes];
      std::memcpy(s, page, sizeof s);
      s[i] ^= 0x04;
      ignored_tail += bh::head_unpack(s, &r) == bh::Reading::kOk;
    }
    check(accepted_rest == 0, "a byte set in the rest of the first 512 bytes is refused");
    check(ignored_tail == (int)((bh::kPageBytes - bh::kAtomicBytes + 60) / 61), "the page past its first 512 bytes is not read");
    uint8_t zero[bh::kPageBytes] = {};
    check(bh::head_unpack(zero, &r) == bh::Reading::kMagic, "a page of zeros (a block written without a head) is refused: no magic");
  }

  // a kind that is none of ours is refused with a good check; the reserved word must be zero
  {
    bh::BlockHead b = random_head(rng);
    int refused = 0;
    for (const uint32_t kind : {0u, (uint32_t)bh::kKinds, (uint32_t)bh::kKinds + 1, 0xFFFFFFFFu}) {
      b.kind = kind;
      uint64_t w[bh::kWords];
      bh::head_words(b, w);
      bh::BlockHead r;
      refused += bh::head_from_words(w, &r) == bh::Reading::kKind;
    }
    check(refused == 4, "a kind that is none of ours is refused though the check is right");
    b.kind = bh::kPiece;
    b.zone_len = 100;
    uint64_t w[bh::kWords];
    bh::head_words(b, w);
    bh::BlockHead r;
    check(bh::head_from_words(w, &r) == bh::Reading::kOk, "the head of a piece with a zone of 100 bytes is read");
    int range = 0;
    for (int i = 19; i < bh::kWords - 1; ++i) {  // a reserved word that is not zero
      uint64_t v[bh::kWords];
      std::memcpy(v, w, sizeof v);
      v[i] = 1;
      v[bh::kWords - 1] = bh::head_check(v);
      range += bh::head_from_words(v, &r) == bh::Reading::kRange;
    }
    uint64_t v[bh::kWords];
    std::memcpy(v, w, sizeof v);
    v[14] |= 1ull << 32;  // the zone length's upper half is reserved
    v[bh::kWords - 1] = bh::head_check(v);
    range += bh::head_from_words(v, &r) == bh::Reading::kRange;
    std::memcpy(v, w, sizeof v);
    v[18] |= 1ull << 32;  // so is the block number's
    v[bh::kWords - 1] = bh::head_check(v);
    range += bh::head_from_words(v, &r) == bh::Reading::kRange;
    std::memcpy(v, w, sizeof v);
    v[14] = bh::kAfterStampBytes + 1;  // more than the 12 pages hold
    v[bh::kWords - 1] = bh::head_check(v);
    range += bh::head_from_words(v, &r) == bh::Reading::kRange;
    std::memcpy(v, w, sizeof v);
    v[14] = bh::kAfterStampBytes;  // exactly what they hold
    v[bh::kWords - 1] = bh::head_check(v);
    check(range == (bh::kWords - 20) + 3 && bh::head_from_words(v, &r) == bh::Reading::kOk,
          "a reserved word that is not zero and a zone longer than its pages are refused though the check is right; a full zone is read");
  }

  // what a reader expects: each of kind, rank, list, piece and save changed alone is refused with its reason; the writer's handle is not asked
  {
    int ok = 0, kind = 0, rank = 0, list = 0, piece = 0, save = 0, written = 0, count = 0, block = 0, handle_ignored = 0, other_fields_ignored = 0;
    const int n = 2000;
    for (int t = 0; t < n; ++t) {
      const bh::BlockHead b = random_head(rng);
      const bh::Expect e = expect_of(b);
      ok += bh::refusal(b, e) == bh::Refusal::kNone;
      bh::Expect x = e;
      x.kind ^= 1u, kind += bh::refusal(b, x) == bh::Refusal::kKind;
      x = e, x.rank ^= 1u, rank += bh::refusal(b, x) == bh::Refusal::kRank;
      x = e, x.list += 1, list += bh::refusal(b, x) == bh::Refusal::kList;
      x = e, x.piece += 1, piece += bh::refusal(b, x) == bh::Refusal::kPiece;
      x = e, x.save += 1, save += bh::refusal(b, x) == bh::Refusal::kSave;
      x = e, x.written += 1, written += bh::refusal(b, x) == bh::Refusal::kWritten;
      x = e, x.count += 1, count += bh::refusal(b, x) == bh::Refusal::kCount;
      x = e, x.block += 1, block += bh::refusal(b, x) == bh::Refusal::kBlock;
      bh::BlockHead o = b;
      o.handle ^= 0x55u;
      handle_ignored += bh::refusal(o, e) == bh::Refusal::kNone;
      o = b, o.factor += 1, o.used += 1, o.pos += 1, o.data += 1, o.wsum ^= 1, o.wall += 1, o.conv += 1;
      other_fields_ignored += bh::refusal(o, e) == bh::Refusal::kNone;
    }
    check(ok == n, "the head of what the reader looks for is accepted");
    check(kind == n && rank == n && list == n && piece == n && save == n && written == n && count == n && block == n,
          "another kind, rank, list, piece, save number, written count, block count and block number are each refused, with their reason");
    check(handle_ignored == n, "the writer's handle is not asked (a shared piece is written under one handle)");
    // a piece's written count must be at least the entries the reader needs and at most the most a piece holds; a marker's (written_max 0) must be exact
    int more_ok = 0, equal_ok = 0, less_refused = 0, over_refused = 0, exact_more_refused = 0, exact_less_refused = 0;
    for (int t = 0; t < n; ++t) {
      bh::BlockHead b = random_head(rng);
      b.written = 1 + (uint32_t)(rng.next() % 8000);
      bh::Expect e = expect_of(b);
      e.written_max = 8192;
      bh::Expect need = e;
      need.written = b.written - (b.written > 1 ? 1 + (uint32_t)(rng.next() % (b.written - 1)) : 0);  // what is needed is less than the image holds
      more_ok += bh::refusal(b, need) == bh::Refusal::kNone;
      equal_ok += bh::refusal(b, e) == bh::Refusal::kNone;
      bh::Expect over = e;
      over.written = b.written + 1;  // the image holds less than is needed
      less_refused += bh::refusal(b, over) == bh::Refusal::kWritten;
      bh::BlockHead big = b;
      big.written = 8193;  // more than a piece can hold
      bh::Expect small = e;
      small.written = 1;
      over_refused += bh::refusal(big, small) == bh::Refusal::kWritten;
      bh::Expect exact = expect_of(b);
      bh::Expect more = exact;
      more.written = b.written - (b.written > 1 ? 1 : 0);
      exact_more_refused += b.written > 1 ? bh::refusal(b, more) == bh::Refusal::kWritten : 1;
      more.written = b.written + 1;
      exact_less_refused += bh::refusal(b, more) == bh::Refusal::kWritten;
    }
    check(more_ok == n && equal_ok == n, "a piece's image that holds more entries than the reader needs is accepted, and one that holds exactly as many");
    check(less_refused == n && over_refused == n, "an image that holds fewer entries than needed, or more than a piece can hold, is refused");
    check(exact_more_refused == n && exact_less_refused == n, "a marker's bytes stay exact: more or fewer than expected is refused");
    check(other_fields_ignored == n, "the fields the reader does not name do not decide (the sums are compared by their own check)");
  }

  // another save number at the right place: the same piece, rank and list, written again
  {
    bh::BlockHead old = random_head(rng), now = old;
    old.kind = now.kind = bh::kPiece;
    now.save = old.save + 1;
    check(bh::refusal(old, expect_of(now)) == bh::Refusal::kSave && bh::refusal(now, expect_of(now)) == bh::Refusal::kNone,
          "a block of an older save at the right place is refused, the newest is read");
  }

  // a page torn between two writes of the same place: the first k words from one head and the rest from the other
  {
    int accepted = 0, tried = 0;
    for (int t = 0; t < 400; ++t) {
      bh::BlockHead a = random_head(rng), b = random_head(rng);
      b.rank = a.rank, b.list = a.list, b.piece = a.piece, b.kind = a.kind;  // the same place, another write
      uint8_t pa[bh::kPageBytes], pb[bh::kPageBytes];
      bh::head_pack(a, pa), bh::head_pack(b, pb);
      for (int k = 1; k < bh::kWords; ++k) {  // a drive writes the 512 bytes whole, but a smaller tear is covered too: after every one of the used words
        uint8_t s[bh::kPageBytes];
        std::memcpy(s, pb, sizeof s);
        std::memcpy(s, pa, (size_t)k * 8);
        if (!std::memcmp(s, pa, sizeof s) || !std::memcmp(s, pb, sizeof s)) continue;
        ++tried;
        bh::BlockHead r;
        accepted += bh::head_unpack(s, &r) == bh::Reading::kOk;
      }
    }
    check(tried >= 8000 && accepted == 0, "a page torn between two writes is refused at every word (" + std::to_string(tried) + " tears)");
  }

  // a marker's blocks: the first says what the marker is, each block after it is the continuation of the same save in its place
  {
    bh::BlockHead first = random_head(rng);
    first.kind = bh::kEnd, first.index = 0, first.count = 3, first.list = -2;
    auto cont = [&](uint32_t index) {
      bh::BlockHead c = first;
      c.kind = bh::kContinuation, c.index = index, c.block = first.block + index;
      for (auto& q : c.qsum) q = 0;
      c.wsum = 0;
      c.data = 1000 + index;
      return c;
    };
    check(bh::continues(first, cont(1), 1, first.block + 1) && bh::continues(first, cont(2), 2, first.block + 2), "the second and third block of a marker continue its first");
    check(!bh::continues(first, cont(1), 2, first.block + 1) && !bh::continues(first, cont(2), 1, first.block + 2), "a block in another place of the marker is refused");
    check(!bh::continues(first, cont(1), 1, first.block + 5), "a block found at another block of the file than its own number is refused");
    int refused = 0, n = 0;
    auto bad = [&](auto edit) {
      bh::BlockHead c = cont(1);
      edit(c);
      ++n;
      refused += !bh::continues(first, c, 1, first.block + 1);
    };
    bad([](bh::BlockHead& c) { c.save += 1; });
    bad([](bh::BlockHead& c) { c.save -= 1; });
    bad([](bh::BlockHead& c) { c.rank ^= 1; });
    bad([](bh::BlockHead& c) { c.handle ^= 1; });
    bad([](bh::BlockHead& c) { c.list += 1; });
    bad([](bh::BlockHead& c) { c.piece += 1; });
    bad([](bh::BlockHead& c) { c.pos += 1; });
    bad([](bh::BlockHead& c) { c.count += 1; });
    bad([](bh::BlockHead& c) { c.index += 1; });
    bad([](bh::BlockHead& c) { c.conv += 1; });
    bad([](bh::BlockHead& c) { c.block += 1; });
    bad([](bh::BlockHead& c) { c.written += 1; });
    bad([](bh::BlockHead& c) { c.kind = bh::kEnd; });
    bad([](bh::BlockHead& c) { c.kind = bh::kPiece; });
    bad([](bh::BlockHead& c) { c.kind = bh::kWindow; });
    check(refused == n, "a continuation of another save, rank, list, position or count, or of another kind, is refused (" + std::to_string(refused) + " of " + std::to_string(n) + ")");
    // another marker's block of the same save number cannot be mistaken either: a window marker is no continuation
    check(!bh::continues(first, first, 0, first.block), "a first block is not a continuation");
  }

  // the zone the writer thread makes: all 14 pages, whatever the slot held; the sums taken from the slot's page 1; the zone's own length and sum
  {
    std::vector<uint8_t> slot(bh::kZoneBytes);
    const auto dirty = [&](uint8_t v) { std::memset(slot.data(), v, slot.size()); };
    const auto pages_from = [&](size_t first) {  // pages first..14 (1-based) all zero
      for (size_t i = (first - 1) * bh::kPageBytes; i < bh::kZoneBytes; ++i)
        if (slot[i]) return false;
      return true;
    };
    bh::ZoneFill f;
    f.head = random_head(rng);
    f.head.kind = bh::kPiece, f.head.zone_len = 77, f.head.zone_sum = 5;  // the fill makes these two itself; what the host put there does not stay
    uint64_t sums[5];
    for (auto& v : sums) v = rng.next();
    f.take_sums = true;
    dirty(0xEE);
    std::memcpy(slot.data() + bh::kSumsInPage, sums, sizeof sums);
    check(bh::fill_zone(slot.data(), f), "a zone with no ids is made");
    bh::BlockHead h;
    check(bh::head_unpack(slot.data(), &h) == bh::Reading::kOk && h.save == f.head.save && h.conv == f.head.conv, "the head of the zone is read");
    check(h.wsum == sums[4] && h.qsum[0] == sums[0] && h.qsum[1] == sums[1] && h.qsum[2] == sums[2] && h.qsum[3] == sums[3],
          "the five sums come from the slot's page 1, as the stream left them");
    check(h.zone_len == 0 && bh::zone_ok(slot.data() + 2 * bh::kPageBytes, h), "a zone with no ids says so, and its pages are its own");
    check(pages_from(2), "pages 2 to 14 are zero though the slot held 0xEE");

    // the same slot made for a block that has ids, then for one that has none (a slot used twice)
    std::vector<uint8_t> ids(32768);
    for (auto& b : ids) b = (uint8_t)rng.next();
    f.payload = ids;
    dirty(0x5A);
    std::memcpy(slot.data() + bh::kSumsInPage, sums, sizeof sums);
    check(bh::fill_zone(slot.data(), f) && bh::head_unpack(slot.data(), &h) == bh::Reading::kOk, "a zone with 32 KiB of ids is made");
    check(h.zone_len == ids.size() && bh::zone_ok(slot.data() + 2 * bh::kPageBytes, h) && std::memcmp(slot.data() + 2 * bh::kPageBytes, ids.data(), ids.size()) == 0,
          "the ids lie from page 3, the head names their length, the sum holds");
    bool stamp_zero = true;
    for (size_t i = bh::kPageBytes; i < 2 * bh::kPageBytes; ++i) stamp_zero &= slot[i] == 0;
    bool tail_zero = true;
    for (size_t i = 2 * bh::kPageBytes + ids.size(); i < bh::kZoneBytes; ++i) tail_zero &= slot[i] == 0;
    check(stamp_zero && tail_zero, "the stamp page and the pages after the ids are zero");
    const std::vector<uint8_t> with_ids = slot;  // the slot as the write of P1 leaves it
    f.payload.clear();
    f.head.save += 1, f.head.list = 0;
    std::memcpy(slot.data() + bh::kSumsInPage, sums, sizeof sums);  // P2's sums, which the stream puts over the slot's page 1
    check(bh::fill_zone(slot.data(), f) && bh::head_unpack(slot.data(), &h) == bh::Reading::kOk && h.zone_len == 0, "P2, with no ids, is made in P1's slot");
    check(pages_from(2), "P2 reads zero in pages 2 to 14: none of P1's ids is left (a reused slot)");
    check(bh::zone_ok(slot.data() + 2 * bh::kPageBytes, h), "and P2's zone is its own");

    // the writer's wall time and block number go into the head; the empty zone's sum is the sum of 12 pages of zeros
    {
      bh::ZoneFill e;
      e.head = random_head(rng);
      e.head.kind = bh::kPiece, e.head.wall = 7, e.head.block = 7;  // what the queue-time fields carry is not kept
      std::vector<uint8_t> z(bh::kZoneBytes, 0x33);
      check(bh::fill_zone(z.data(), e, 1767225600ull, 4242) && bh::head_unpack(z.data(), &h) == bh::Reading::kOk && h.wall == 1767225600ull && h.block == 4242 &&
                h.zone_len == 0 && h.zone_sum == bh::empty_zone_sum(),
            "the head carries the writer's time and the block's own number, and the sum of an empty zone");
      const std::vector<uint8_t> zeros(bh::kAfterStampBytes, 0);
      check(bh::empty_zone_sum() == bh::zone_sum_of(zeros.data(), zeros.size()), "the constant for the empty zone's sum is the sum of 12 pages of zeros");
    }
    // a zone that is half of one write and half of another is refused although its head is good
    bh::BlockHead h1, h2;
    bh::head_unpack(with_ids.data(), &h1);
    bh::head_unpack(slot.data(), &h2);
    int refused = 0, tried2 = 0;
    for (size_t pg = 3; pg <= 14; ++pg) {  // one page of P1 under P2's head, and the other way
      std::vector<uint8_t> mix(slot.begin() + 2 * bh::kPageBytes, slot.end());
      std::memcpy(mix.data() + (pg - 3) * bh::kPageBytes, with_ids.data() + (pg - 1) * bh::kPageBytes, bh::kPageBytes);
      if (std::memcmp(mix.data() + (pg - 3) * bh::kPageBytes, slot.data() + (pg - 1) * bh::kPageBytes, bh::kPageBytes) == 0) continue;  // the two pages are alike
      ++tried2;
      refused += !bh::zone_ok(mix.data(), h2);
      std::vector<uint8_t> mix1(with_ids.begin() + 2 * bh::kPageBytes, with_ids.end());
      std::memcpy(mix1.data() + (pg - 3) * bh::kPageBytes, slot.data() + (pg - 1) * bh::kPageBytes, bh::kPageBytes);
      ++tried2;
      refused += !bh::zone_ok(mix1.data(), h1);
    }
    check(tried2 >= 16 && refused == tried2, "a zone with one page of the other write is refused (" + std::to_string(refused) + " of " + std::to_string(tried2) + ")");
    check(!bh::zone_ok(slot.data() + 2 * bh::kPageBytes, h1) && !bh::zone_ok(with_ids.data() + 2 * bh::kPageBytes, h2), "P2's pages under P1's head, and P1's under P2's, are refused");
    std::vector<uint8_t> flipped(slot.begin() + 2 * bh::kPageBytes, slot.end());
    int flips = 0;
    for (size_t i = 0; i < flipped.size(); i += 4093) {
      flipped[i] ^= 0x10;
      flips += !bh::zone_ok(flipped.data(), h2);
      flipped[i] ^= 0x10;
    }
    check(flips == (int)((flipped.size() + 4092) / 4093), "a flipped byte anywhere in pages 3 to 14 is refused");
    bh::BlockHead longer = h2;
    longer.zone_len = bh::kAfterStampBytes + 8;
    check(!bh::zone_ok(slot.data() + 2 * bh::kPageBytes, longer), "a zone length past the 12 pages is refused");

    // no sums asked for (a continuation): the head says zero, whatever the slot held at page 1
    f.take_sums = false;
    dirty(0xEE);
    check(bh::fill_zone(slot.data(), f) && bh::head_unpack(slot.data(), &h) == bh::Reading::kOk && h.wsum == 0 && h.qsum[0] == 0 && h.qsum[3] == 0,
          "a block that takes no sums has none in its head, whatever its slot held");
    // too many bytes: refused, and the slot is left as it was
    f.payload.assign(bh::kAfterStampBytes + 1, 1);
    dirty(0xEE);
    const std::vector<uint8_t> before = slot;
    check(!bh::fill_zone(slot.data(), f) && slot == before, "more than 12 pages of payload is refused and the slot is left as it was");
    f.payload.assign(bh::kAfterStampBytes, 7);
    check(bh::fill_zone(slot.data(), f) && bh::head_unpack(slot.data(), &h) == bh::Reading::kOk && h.zone_len == bh::kAfterStampBytes &&
              bh::zone_ok(slot.data() + 2 * bh::kPageBytes, h),
          "a payload of exactly 12 pages is made and its zone holds");
  }

  // the blocks a marker's slice takes, with and without the draft module's windows, and for the sizes between
  {
    namespace q = model::quarter;
    check(bh::slice_blocks(0) == 1 && bh::slice_blocks(1) == 1 && bh::slice_blocks(bh::kDataBytes) == 1 && bh::slice_blocks(bh::kDataBytes + 1) == 2 &&
              bh::slice_blocks(2 * bh::kDataBytes) == 2 && bh::slice_blocks(2 * bh::kDataBytes + 1) == 3 && bh::slice_blocks(3 * bh::kDataBytes) == 3,
          "the blocks of a slice, at the edges of a data area");
    check(q::bk_slice(2906112) == 726528 && q::bk_blocks(2906112) == 1, "a window marker with the drafter's windows: one block");
    check(q::bk_slice(2703360) == 675840 && q::bk_blocks(2703360) == 1, "a window marker without them: one block");
    check(q::bk_slice(6074368) == 1518592 && q::bk_blocks(6074368) == 3, "the end marker with them: three blocks");
    check(q::bk_slice(5668864) == 1417216 && q::bk_blocks(5668864) == 2, "the end marker without them: two blocks");
    size_t most = 0;
    for (size_t bytes = 0; bytes <= 6074368; bytes += 4093) most = std::max(most, q::bk_blocks(bytes));
    check(most == 3 && q::bk_blocks(6074368) == 3 && bh::kMaxMarkerBlocks == 3, "no marker up to the end marker's largest size takes more than the three blocks the buffers are made for");
  }

  if (g_fail) std::printf("FAILED %d of %d\n", g_fail, g_checks);
  else std::printf("block_head_test: all %d checks passed\n", g_checks);
  return g_fail != 0;
}
