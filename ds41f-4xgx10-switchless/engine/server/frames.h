// The frames whose layout depends on the connection's protocol version (HelloFe.version): the SUBMIT's head and the DONE (host only;
// tested by tests/prefix_test.cpp). A connection of fe::kVersion sees the base frames: DONE is the 56-byte header and the error text, and
// a SUBMIT with kFlagPrefix is malformed (the reader closes the connection, as it does for any malformed frame). A connection of
// fe::kVersionPrefix gets the 16-byte DoneTail on every DONE of a request that ran, and may send kFlagPrefix. A connection of
// fe::kVersionWait gets all of that and the kWait frames (wait_frame); an older one is sent none. A connection of fe::kVersionRefuse gets
// all of that and the DONE reasons kRefused, kTooLong and kUnavailable (done_reason); an older one reads kError for each. A connection of
// fe::kVersionPull gets all of that and the kCaps and kPull frames, and may send kFlagPixelsPull and kPixels (has_pull); on an older one
// either is malformed.
//
// PICO_OLD_RULES (never defined by the engine) builds the policy without the rule: every connection gets the tail and may send the flag.
// The reasons each version reads (done_reason) are the protocol and the same in every build.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../common/frontend_protocol.h"

namespace frames {

// The versions the engine accepts at HELLO
inline bool version_ok(uint32_t v) {
  return v == fe::kVersion || v == fe::kVersionPrefix || v == fe::kVersionWait || v == fe::kVersionRefuse || v == fe::kVersionPull ||
         v == fe::kVersionLease || v == fe::kVersionKeys;
}
// Whether a connection of version `v` sends kFlagPrefix and gets the DoneTail
inline bool has_prefix(uint32_t v) { return v >= fe::kVersionPrefix && v <= fe::kVersionKeys; }
// Whether a connection of version `v` pulls pixels: it may send kFlagPixelsPull and kPixels, and it is sent kCaps and kPull
inline bool has_pull(uint32_t v) { return v == fe::kVersionPull || v == fe::kVersionLease || v == fe::kVersionKeys; }
// Whether a connection of version `v` names its images by key (kFlagImageKeys): protocol 10
inline bool has_keys(uint32_t v) { return v == fe::kVersionKeys; }

// The DONE reason a connection of version `ver` reads for `reason`: kRefused, kTooLong and kUnavailable are kError to a connection older
// than kVersionRefuse (it knows no other end of a request the engine will not run); every other reason is itself.
// The protocol, not a rule under test: the same in every build, PICO_OLD_RULES included.
inline uint32_t done_reason(uint32_t ver, uint32_t reason) {
  const bool refusal = reason == fe::kRefused || reason == fe::kTooLong || reason == fe::kUnavailable;
  if (refusal && ver < fe::kVersionRefuse) return fe::kError;
  return reason;
}

// The head of a SUBMIT payload `p` (n bytes) on a connection of version `ver`: the header, the SubmitPrefix (zeros without the flag),
// and `*base`, the payload's size up to the end of the prompt ids (stop ids and prompt included; an image part follows). False: a
// malformed frame: shorter than the header, kFlagPrefix on a connection that did not say kVersionPrefix or newer, kFlagPixelsPull on one that
// did not say kVersionPull or without kFlagPixels, or a length the header does not account for (an image request, rows or pixels, is longer
// by its image part, at least 4 bytes; both flags together are malformed).
inline bool parse_submit_head(const char* p, size_t n, uint32_t ver, fe::SubmitHeader* h, fe::SubmitPrefix* px, size_t* base) {
  if (n < sizeof *h) return false;
  std::memcpy(h, p, sizeof *h);
  const bool pfx = h->flags & fe::kFlagPrefix;
#ifndef PICO_OLD_RULES
  if (pfx && !has_prefix(ver)) return false;
#else
  (void)ver;
#endif
  *px = fe::SubmitPrefix{};
  *base = sizeof *h + (pfx ? sizeof *px : 0) + 4 * (size_t(h->n_stop_ids) + h->n_prompt);
#ifndef PICO_OLD_RULES
  if ((h->flags & fe::kFlagImages) && (h->flags & fe::kFlagPixels)) return false;
  if ((h->flags & fe::kFlagPixelsPull) && (!(h->flags & fe::kFlagPixels) || !has_pull(ver))) return false;
  if ((h->flags & fe::kFlagImageKeys) && (!(h->flags & fe::kFlagPixelsPull) || !has_keys(ver))) return false;
  if (!(h->flags & (fe::kFlagImages | fe::kFlagPixels)) ? n != *base : n < *base + 4) return false;
#else
  if (h->flags & fe::kFlagPixelsPull) return false;  // without the rule: the flag is not known
  if (!(h->flags & fe::kFlagImages) ? n != *base : n < *base + 4) return false;
#endif
  if (pfx) std::memcpy(px, p + sizeof *h, sizeof *px);
  return true;
}

// A DONE frame (its 8-byte header included) for a connection of version `ver`: `tail` goes in only on a connection of kVersionPrefix or newer;
// the reason is the one that version reads (done_reason).
inline std::vector<char> done_frame(uint32_t ver, const fe::DoneHeader& d, const fe::DoneTail* tail, const std::string& err) {
  std::vector<char> b(sizeof(fe::FrameHeader));
  auto add = [&](const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    b.insert(b.end(), c, c + n);
  };
  fe::DoneHeader dv = d;
  dv.reason = done_reason(ver, d.reason);
  add(&dv, sizeof dv);
#ifndef PICO_OLD_RULES
  if (tail && has_prefix(ver)) add(tail, sizeof *tail);
#else
  if (tail) add(tail, sizeof *tail), (void)ver;
#endif
  add(err.data(), err.size());
  const fe::FrameHeader fh{uint32_t(b.size() - sizeof(fe::FrameHeader)), fe::kDone, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  return b;
}

// A kWait frame (its 8-byte header included) for a connection of version `ver`: empty on a connection older than kVersionWait, which is
// sent none. `kind` is a fe::WaitKind (kWaitNone: the wait is over).
inline std::vector<char> wait_frame(uint32_t ver, uint64_t req_id, uint32_t kind, uint32_t seconds, const std::string& text) {
#ifndef PICO_OLD_RULES
  if (ver < fe::kVersionWait) return {};
#endif
  const fe::Wait w{req_id, kind, seconds, (uint32_t)text.size(), 0};
  std::vector<char> b(sizeof(fe::FrameHeader) + sizeof w + text.size());
  const fe::FrameHeader fh{(uint32_t)(sizeof w + text.size()), fe::kWait, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &w, sizeof w);
  if (!text.empty()) std::memcpy(b.data() + sizeof fh + sizeof w, text.data(), text.size());
  return b;
}

// A kPull frame (its 8-byte header included) for image `image` of request `req_id`: empty on a connection older than kVersionPull, which
// is sent none (and never has a pulling request: the flag is malformed there).
inline std::vector<char> pull_frame(uint32_t ver, uint64_t req_id, uint32_t image) {
#ifndef PICO_OLD_RULES
  if (!has_pull(ver)) return {};
#endif
  const fe::Pull x{req_id, image, 0};
  std::vector<char> b(sizeof(fe::FrameHeader) + sizeof x);
  const fe::FrameHeader fh{(uint32_t)sizeof x, fe::kPull, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &x, sizeof x);
  return b;
}

// The kCaps frame (its 8-byte header included) for a connection of version `ver`: empty on a connection older than kVersionPull.
inline std::vector<char> caps_frame(uint32_t ver, uint64_t max_image_rows) {
#ifndef PICO_OLD_RULES
  if (!has_pull(ver)) return {};
#endif
  fe::Caps x{};
  x.max_images = fe::kMaxImages, x.max_image_rows = max_image_rows;
  constexpr size_t kV8 = offsetof(fe::Caps, lease_max_bytes);  // the fields a kVersionPull front-end reads: Caps' first 16 bytes
  std::vector<char> b(sizeof(fe::FrameHeader) + kV8);
  const fe::FrameHeader fh{(uint32_t)kV8, fe::kCaps, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &x, kV8);
  return b;
}

// The head of a kPixels payload `p` (n bytes) on a connection of version `ver`: false when the frame is malformed (shorter than its head,
// or sent on a connection older than kVersionPull): the connection closes. `*bytes`: the image's bytes after the head.
inline bool parse_pixels_head(const char* p, size_t n, uint32_t ver, fe::PixelsHeader* h, size_t* bytes) {
#ifndef PICO_OLD_RULES
  if (!has_pull(ver)) return false;
#else
  (void)ver;
#endif
  if (n < sizeof *h) return false;
  std::memcpy(h, p, sizeof *h);
  *bytes = n - sizeof *h;
  return true;
}

// ---- protocol 9 (fe::kVersionLease): image memory lent per request

// Whether a connection of version `v` holds image memory by leases: it may send kStage and kPixelsGone, and it is sent kStaged, kWait
// kWaitLease and the longer Caps. An engine of version 9 refuses every image request of an older connection.
inline bool has_lease(uint32_t v) { return v == fe::kVersionLease || v == fe::kVersionKeys; }
// The lease fields of Caps (kVersionLease)
struct LeaseCaps {
  uint64_t lease_max_bytes = 0, lease_unit_bytes = 0, pull_window_bytes = 0, text_frame_max_bytes = 0;
  uint32_t linger_ms = 0;
};
// The kCaps frame for a connection of version `ver` with the lease fields: the v8 head alone on a kVersionPull connection, the whole Caps on
// a kVersionLease one, empty on an older one
// `dropped`: the HELLO asked for kDropped
inline std::vector<char> caps_frame(uint32_t ver, uint64_t max_image_rows, const LeaseCaps& lc, bool dropped = false) {
  if (!has_lease(ver)) return caps_frame(ver, max_image_rows);  // the v8 head (or nothing) to an older connection
  fe::Caps x{};
  x.max_images = fe::kMaxImages, x.max_image_rows = max_image_rows;
  x.lease_max_bytes = lc.lease_max_bytes, x.lease_unit_bytes = lc.lease_unit_bytes, x.pull_window_bytes = lc.pull_window_bytes;
  x.text_frame_max_bytes = lc.text_frame_max_bytes, x.linger_ms = lc.linger_ms;
  x.flags = fe::kCapsHeldFollows;  // every protocol-9 connect gets kHeld after this CAPS (or, on a stop during the start, a close)
  if (dropped) x.flags |= fe::kCapsDroppedFollows;
  std::vector<char> b(sizeof(fe::FrameHeader) + sizeof x);
  const fe::FrameHeader fh{(uint32_t)sizeof x, fe::kCaps, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &x, sizeof x);
  return b;
}
// The kStaged frame (its header included) for a connection of version `ver`: empty on a connection older than kVersionLease
inline std::vector<char> staged_frame(uint32_t ver, const fe::Staged& x) {
  if (!has_lease(ver)) return {};
  std::vector<char> b(sizeof(fe::FrameHeader) + sizeof x);
  const fe::FrameHeader fh{(uint32_t)sizeof x, fe::kStaged, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &x, sizeof x);
  return b;
}
// A kStage payload `p` (n bytes) on a connection of version `ver`: false when malformed (not 40 bytes, a reserved field set, or a
// connection older than kVersionLease): the connection closes
inline bool parse_stage(const char* p, size_t n, uint32_t ver, fe::Stage* x) {
  if (!has_lease(ver) || n != sizeof *x) return false;
  std::memcpy(x, p, sizeof *x);
  return x->reserved == 0 && (x->flags & ~(uint32_t)fe::kStageFinal) == 0;
}
// The answer to a kStage on an engine without --leases (Caps' lease fields 0): the reader answers it at once, so a front-end that stages
// anyway never waits: a growing ask granted as asked (nothing is lent, nothing is checked), a close (all 0) closed
inline fe::Staged staged_without_leases(const fe::Stage& x) {
  fe::Staged a{};
  a.req_id = x.req_id;
  const bool shut = x.f_bytes == 0 && x.e_bytes == 0 && x.w_bytes == 0;
  a.state = shut ? fe::kStagedClosed : fe::kStagedGranted;
  if (!shut) a.f_bytes = x.f_bytes, a.e_bytes = x.e_bytes, a.w_bytes = x.w_bytes;
  return a;
}
// The kReconciled frame for a connection of version `ver` (empty below kVersionLease): ReconcileHead, then the open leases' req_ids
inline std::vector<char> reconciled_frame(uint32_t ver, const std::vector<uint64_t>& ids) {
  if (!has_lease(ver)) return {};
  const fe::ReconcileHead rh{(uint32_t)ids.size(), 0};
  const size_t body = sizeof rh + ids.size() * sizeof(uint64_t);
  std::vector<char> b(sizeof(fe::FrameHeader) + body);
  const fe::FrameHeader fh{(uint32_t)body, fe::kReconciled, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &rh, sizeof rh);
  if (!ids.empty()) std::memcpy(b.data() + sizeof fh + sizeof rh, ids.data(), ids.size() * sizeof(uint64_t));
  return b;
}
// A list of session ids as kHeld and kDropped carry it, with its frame header; empty below kVersionLease
inline std::vector<char> ids_frame(uint32_t ver, uint16_t type, const std::vector<uint64_t>& ids) {
  if (!has_lease(ver)) return {};
  const fe::ReconcileHead rh{(uint32_t)ids.size(), 0};
  const size_t body = sizeof rh + ids.size() * sizeof(uint64_t);
  std::vector<char> b(sizeof(fe::FrameHeader) + body);
  const fe::FrameHeader fh{(uint32_t)body, type, 0};
  std::memcpy(b.data(), &fh, sizeof fh);
  std::memcpy(b.data() + sizeof fh, &rh, sizeof rh);
  if (!ids.empty()) std::memcpy(b.data() + sizeof fh + sizeof rh, ids.data(), ids.size() * sizeof(uint64_t));
  return b;
}
// kHeld (kVersionLease only): every session the engine holds, sent once at the connect right after kCaps
// and before any SUBMIT is read.
inline std::vector<char> held_frame(uint32_t ver, const std::vector<uint64_t>& ids) { return ids_frame(ver, fe::kHeld, ids); }
// kDropped (kVersionLease, when the HELLO asked): ids the engine held and no longer holds, in kHeld's layout
inline std::vector<char> dropped_frame(uint32_t ver, const std::vector<uint64_t>& ids) { return ids_frame(ver, fe::kDropped, ids); }
// Whether a HELLO asks for kDropped: protocol 9 with kHelloDropped
inline bool wants_dropped(uint32_t ver, const fe::HelloFe& hi) { return has_lease(ver) && (hi.flags & fe::kHelloDropped) != 0; }
// A kReconcile payload `p` (n bytes): false when malformed (below kVersionLease, a reserved field set, or a length its count does not
// account for): the connection closes
inline bool parse_reconcile(const char* p, size_t n, uint32_t ver, std::vector<uint64_t>* ids) {
  if (!has_lease(ver) || n < sizeof(fe::ReconcileHead)) return false;
  fe::ReconcileHead rh;
  std::memcpy(&rh, p, sizeof rh);
  if (rh.reserved != 0 || n != sizeof rh + (size_t)rh.n * sizeof(uint64_t)) return false;
  ids->resize(rh.n);
  if (rh.n) std::memcpy(ids->data(), p + sizeof rh, (size_t)rh.n * sizeof(uint64_t));
  return true;
}
// Whether a kPixels head says the front-end has no bytes for the image (kPixelsGone, kVersionLease): the request ends at once
inline bool pixels_gone(uint32_t ver, const fe::PixelsHeader& h, size_t bytes) {
  return has_lease(ver) && (h.reserved & fe::kPixelsGone) != 0 && bytes == 0;
}

}  // namespace frames
