"""dsgx10 media worker: images and clips read into pixels, in a small process with no model and no GPU.

Image parsers and a video demuxer stay out of the engine process (untrusted bytes). The worker reads an
image (Image.open(...).convert("RGB")), plans its grid and pads it as the checkpoint's reference does
(inference/image_processor.py: plan_image_grid, ImageOps.pad), and answers its rows, hash and grid with the
padded image as u8 [n_vit_h * 14][n_vit_w * 14][3]. The grid functions repeat the reference's, which
imports torch; this process never does. The engine takes the pixels through its 256-entry table
(bf16((v / 255 - 0.5) / 0.5)) into the ViT's patches: test_media_worker.py holds the bits equal to the
reference's own patches.

Protocol (TCP; --host 127.0.0.1 by default, a fabric address when the front-end on another Spark spreads its images over the workers;
then --allow names the peers answered, rank 0's fabric addresses):
request = u32 len, JSON, one of
  {"req": R, "plan": record, "max_side": N, "timeout_ms": T}     one image read and checked: its grid, rows, hash and size; for an http(s)
                                        record the fetched bytes come back, so the front-end never fetches it again (PIXELS takes them);
                                        an inline image's bytes come raw after the JSON: the record {"raw": n (, "detail")}
  {"req": R, "pixels": record, "max_side": N, "timeout_ms": T}   one image's padded pixels (the engine asked for it): read from the record, or
                                        from the bytes PLAN fetched, which the front-end sends raw after the JSON: the record is then
                                        {"raw": n (, "detail")} and n bytes follow the JSON (no base64)
  {"images": [record, ...], "max_rows": N}   every image of a request at once (an engine of protocol version 7, and the
                                        encoder-container path): the frames below
  {"videos": [record, ...], "frame_budget": N}
"req" (first) is the request's key: the lanes are shared fairly between requests; a call without it is a request of its own.
{"ping": 1} is answered {"ok": true} at once, before any lane (the front-end's liveness probe of a worker that has answered nothing
for a while: busy, or hung).
"timeout_ms" is the time the front-end gives the call (then it asks another worker): past it the call is dropped before its decode,
and so is a call whose client has closed its connection; nothing is answered and the connection is closed.
A reply is a run of frames, each u32 len, JSON, u64 len, bytes. PLAN: one frame {"ok": true, "image": {rows, hash, grid, bytes,
width, height, ms}} with the fetched bytes of an http(s) record (none for an inline one). PIXELS: one frame {"ok": true, "image":
{rows, hash, grid, ms, bytes}} with the image padded, u8 [n_vit_h * 14][n_vit_w * 14][3]. Images: one such frame per image, in
order, then the end frame {"ok": true, "images": n} with no bytes. An error at any image ends the reply with {"ok": false, "error",
"code"?} and no bytes; a reader drops the frames before it. Videos: one frame {"ok": true, "videos": [...]} (timestamped frames,
each an image record), no bytes.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}, with "detail" when the client
asked for "low": the image downscaled to fit 512 x 512 (area interpolation, as deepseek-recipe) before the usual plan, and the detail
in its hash (low and original of the same bytes are different images). "high", "original" and "auto" are the original (DeepSeek).
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply ends with {"ok": false, "code": "too_many_rows", "error"} and work stops at that image.

DeepSeek's limits (api-docs.deepseek.com/guides/vision): JPEG, PNG, GIF and WebP only, told from the content (no other Pillow plugin
opens a file); an image at most 8,192 pixels a side, 4,096 when a request has 15 or more images ("max_side" says which; an "images"
request counts its own), checked from the header before anything is decoded, and the decoded image must be the header's size; 32 MiB
an image (--max-bytes); a URL at most 8,192 characters, downloaded within 60 s (--fetch-timeout-s). A URL's host this worker cannot
connect to (no name, refused, unroutable, connect timeout) is answered with code "unreachable" (the front-end asks another worker);
once connected, a failure is final. PLAN checks that the whole file decodes, at the least cost its format allows: a PNG by
Image.verify() (its chunks and their CRCs) and an inflate of its image data (a broken or short deflate stream), a JPEG by a draft at
1/8 of each side (the whole entropy-coded stream is read at 1/64 of the pixels: a truncated file raises), GIF and WebP by a full
load; a broken file is refused before the request goes to the engine. PIXELS reopens the bytes and decodes them whole (the
reference's path, bit for bit).

Lanes, fairness and memory: each thing is held once, and every lane is shared fairly between requests (`FairLane`, `Intake`: each
call names its request first, {"req": N, ...}; one user's images never hold up another's). PLAN calls (and whole-request and video
calls) read their bodies under --intake-mib (a
body that would pass it waits in the sender), download a URL on one of --fetches slots (never in a decode slot; the slot and its
bytes are held until the call's decode starts) and decode on one of --decodes slots. PIXELS calls have a lane of their own,
--pixel-decodes wide, taken before the body is read, so the engine's pulls never wait behind PLANs. A clip goes to its file in pieces
(the request's string is dropped before the frame process starts) and the frame process opens the file; an image is padded and sent
before the next one is read, so a call never holds two padded images. The container's memory: idle + --intake-mib + --fetches x 32
MiB + (--decodes + --pixel-decodes) x one image's decode (about 1 GiB for an image of 8,192 x 8,192, estimated from the measured
40 MP peak) + --pixel-decodes x one PIXELS body (at most 32 MiB raw, ~43 MiB inline). The calls are stateless: any worker answers
any call.
"""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageOps

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")  # only inference/config.json is read from it
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=600)  # DeepSeek's API limit: images a request (an "images" call)
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
# The most bytes one request frame may carry. The memory cap holds idle + one request + one image's decode, so the
# worker bounds the one thing the sender sizes. A larger frame is read and thrown away in pieces and answered
# with an error frame; the connection lives.
p.add_argument("--max-request-bytes", type=int, default=72 << 20)
p.add_argument("--linger-bytes", type=int, default=64 << 20)
p.add_argument("--linger-s", type=float, default=5)
# DeepSeek's side rule (read from the header before anything is decoded): at most 8,192 pixels a side, 4,096 for a request of 15 or
# more images. --max-side lowers the first for this worker; a call's "max_side" lowers it for the call.
p.add_argument("--max-side", type=int, default=8192)
# The lanes (a call's way through the worker; the container's memory is sized for all of them at once):
# --decodes: PLAN and whole-request calls decoded at once (each holds one image's decode); 3, so a lone request keeps two.
# --pixel-decodes: PIXELS calls decoded at once, a lane of their own that PLAN never takes: a running prefill waits on them, so the
#   engine's pulls never queue behind other requests' PLANs; 2, so one user's pull never waits behind another user's 8K decode.
# --fetches: URL downloads at once, outside the decode lanes (a download is network time, not a decode): a fetch slot is held from the
#   download's start until its call's decode starts, so at most this many downloaded images are held. --fetches-per-request: the most
#   one request holds, so a flood of slow URLs takes its own share and the other requests find theirs.
# --intake-mib: the bodies of the calls in the PLAN lane held at once (read, waiting or running); a body that would pass it waits in
#   the sender. A PIXELS body is held only inside its lane.
# Every lane is shared fairly between requests (the "req" a call names first; the front-end gives each request its own): a free slot
# goes to the waiting call whose request holds the fewest of that lane's slots, the longest waiting among equals. One request never
# holds every decode slot (all but one at most), and the calls that hold a decode slot for long (a whole request's images, a video)
# hold all but one at most together, so a PLAN waits at most one short decode. One user's images never hold up another user's.
p.add_argument("--decodes", type=int, default=3)
p.add_argument("--pixel-decodes", type=int, default=2)
p.add_argument("--fetches", type=int, default=16)
p.add_argument("--fetches-per-request", type=int, default=2)
p.add_argument("--intake-mib", type=int, default=160)
# A call's deadline: the time the front-end gives it ("timeout_ms"), at most this. Past it a call is dropped before its decode (its
# client has gone on to another worker): no work for nobody.
p.add_argument("--max-call-s", type=float, default=90)
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
# The most one URL's download may take, whole: DeepSeek's 60 s (api-docs.deepseek.com/guides/vision). urllib's own timeout is per
# socket operation: a server that sends a byte every few seconds never trips it.
p.add_argument("--fetch-timeout-s", type=float, default=60)
# The peers answered (comma separated addresses; rank 0's fabric addresses when the worker listens on the fabric): any other peer's
# connection is closed unread. Empty: any peer (the worker on loopback).
p.add_argument("--allow", default="")
# The memory lend: the container's own idle line, never lent; calls named by a lease are charged against
# the lease's W and against the container's memory.max less this line
p.add_argument("--idle-mib", type=int, default=128)
a = p.parse_args()
if not 1 <= a.max_side <= 8192 or a.decodes < 1 or a.pixel_decodes < 1 or a.fetches < 1 or a.fetches_per_request < 1:
    raise SystemExit("media worker: --max-side 1 to 8192, --decodes, --pixel-decodes, --fetches and --fetches-per-request at least 1")
if not (a.allow or "").strip() and not (a.host == "localhost" or a.host == "::1" or a.host.startswith("127.")):
    # a worker beyond loopback with no allow list would answer any peer of that network (the fabric's, the office's)
    raise SystemExit("media worker: --host %s is not loopback: --allow must name the peers it answers (rank 0's fabric addresses)" % a.host)
if a.intake_mib << 20 < a.max_request_bytes:
    raise SystemExit("media worker: --intake-mib must hold one request of --max-request-bytes")
# PIL's own bomb check warns over this and refuses over twice it: the side rule refuses first, from the header
Image.MAX_IMAGE_PIXELS = a.max_side * a.max_side

SIDE_MANY = 4096  # DeepSeek: the side limit of a request of MANY_IMAGES or more images
MANY_IMAGES = 15
# DeepSeek's formats ("detected from the actual file content"): no other Pillow plugin opens a file here
FORMATS = ("JPEG", "PNG", "GIF", "WEBP")
# deepseek-recipe's words for an image that is missing, undecodable or of another format (UNSUPPORTED_IMAGE_ERROR_MESSAGE)
UNSUPPORTED = ("You have uploaded an unsupported image. Please make sure your image is valid and has one of the following formats: "
               "webp, png, jpeg, and gif.")
# `detail: low` (DeepSeek: "downscaled to 512x512 before inference"): the long side at most this, before the usual plan
LOW_SIDE = 512
# The longest image URL taken (DeepSeek's 8,192 characters; deepseek-recipe-core MAX_IMAGE_URL_LEN)
MAX_URL_LEN = 8192

MMAP_THRESHOLD = 1 << 20


def fix_mmap_threshold():
    """Every block of 1 MiB or more is its own mapping, returned to the system when freed, whichever thread freed it
    (glibc's M_MMAP_THRESHOLD, -3; setting it also turns off the rule that raises the threshold as large blocks are
    freed). The worker does not start without it: another C library, or a refused call, would let a finished
    request's memory stay behind."""
    import ctypes

    try:
        libc = ctypes.CDLL(None)
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        done = libc.mallopt(-3, MMAP_THRESHOLD)
    except (OSError, AttributeError):
        done = 0
    if done != 1:
        raise SystemExit("media worker: mallopt(M_MMAP_THRESHOLD, 1 MiB) was not accepted by the C library; refusing to start")


fix_mmap_threshold()

class FairLane:
    """A lane's slots, given out fairly between requests (a request is the key its calls name): a free slot goes to the waiting call
    whose request holds the fewest of this lane's slots, then whose request was served least recently (turn by turn: a request with a
    queue never goes twice before another that waits), then the longest waiting; a request holds at most `per_request`; the
    long calls (`long`: a whole request's images, a video) hold at most `long_slots` together. A call that waits past its time gets no
    slot (False)."""

    def __init__(self, slots, per_request=None, long_slots=None):
        self.slots, self.per_request, self.long_slots = slots, per_request or slots, long_slots or slots
        self.used = self.long_used = self.seq = 0
        self.held, self.waiting, self.cv = {}, [], threading.Condition()
        self.last, self.grants = {}, 0  # request -> the number of its last grant, kept while it holds or waits

    def _rank(self, w):
        return self.held.get(w[0], 0), self.last.get(w[0], 0), w[1]

    def _may(self, w):
        req, _, long = w
        return self.held.get(req, 0) < self.per_request and not (long and self.long_used >= self.long_slots)

    def _turn(self, me):
        if self.used >= self.slots or not self._may(me):
            return False
        return min((self._rank(w) for w in self.waiting if self._may(w))) == self._rank(me)

    def acquire(self, req, timeout, long=False):
        deadline = time.monotonic() + max(0.0, timeout)
        with self.cv:
            self.seq += 1
            me = (req, self.seq, long)
            self.waiting.append(me)
            try:
                while not self._turn(me):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    self.cv.wait(left)
                self.used += 1
                self.long_used += long
                self.held[req] = self.held.get(req, 0) + 1
                self.grants += 1
                self.last[req] = self.grants
                return True
            finally:
                self.waiting.remove(me)
                self._forget(req)
                self.cv.notify_all()  # the next in line may be another call now

    def _forget(self, req):
        if req not in self.held and not any(w[0] == req for w in self.waiting):
            self.last.pop(req, None)

    def release(self, req, long=False):
        with self.cv:
            self.used -= 1
            self.long_used -= long
            n = self.held[req] - 1
            if n:
                self.held[req] = n
            else:
                del self.held[req]
            self._forget(req)
            self.cv.notify_all()


# the PLAN lane: its decodes at once; one request holds all but one at most, and so do the long calls together
_decode = FairLane(a.decodes, per_request=max(1, a.decodes - 1), long_slots=max(1, a.decodes - 1))
# the PIXELS lane: a call holds it from its body to the end of its reply; one request holds all but one at most, so another request's
# pull never waits behind its decodes
_pixel = FairLane(a.pixel_decodes, per_request=max(1, a.pixel_decodes - 1))
_fetch = FairLane(a.fetches, per_request=a.fetches_per_request)  # downloads at once (with their bytes, until their decode starts)
_args = None


class Intake:
    """The bytes of the PLAN lane's call bodies held at once (--intake-mib): a call takes its body's length before it reads the body
    and gives it back when its reply is sent. A body that would pass the limit waits, unread, in the sender; room that frees goes to
    the waiting body whose request holds the fewest bytes, then whose request was served least recently, then the longest waiting. A
    small body (at most SMALL) that fits goes at once, never behind a big one at the head (the small ones together at most
    SMALL_TOTAL, so the head's turn comes)."""

    SMALL = 64 << 10  # a small body (a URL's PLAN, a small inline image): never waits behind a big one
    SMALL_TOTAL = 1 << 20  # the small bodies that pass the line, together: the head's room is late by this much at most

    def __init__(self, limit):
        self.limit, self.held, self.cv = limit, 0, threading.Condition()
        self.by_req, self.waiting, self.seq, self.last, self.grants = {}, [], 0, {}, 0
        self.small_held = 0

    def _rank(self, w):
        return self.by_req.get(w[0], 0), self.last.get(w[0], 0), w[1]

    def _turn(self, me):
        fits = self.held == 0 or self.held + me[2] <= self.limit
        if me[2] <= self.SMALL and self.small_held + me[2] <= self.SMALL_TOTAL and fits:
            return True  # a small body that fits goes at once, whatever waits at the head
        return min(self._rank(w) for w in self.waiting) == self._rank(me) and fits

    def _forget(self, req):
        if req not in self.by_req and not any(w[0] == req for w in self.waiting):
            self.last.pop(req, None)

    def take(self, req, n, deadline):
        with self.cv:
            self.seq += 1
            me = (req, self.seq, n)
            self.waiting.append(me)
            try:
                while not self._turn(me):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    self.cv.wait(left)
                self.held += n
                self.small_held += n if n <= self.SMALL else 0
                self.by_req[req] = self.by_req.get(req, 0) + n
                self.grants += 1
                self.last[req] = self.grants
                return True
            finally:
                self.waiting.remove(me)
                self._forget(req)
                self.cv.notify_all()

    def give(self, req, n):
        with self.cv:
            self.held -= n
            self.small_held -= n if n <= self.SMALL else 0
            left = self.by_req[req] - n
            if left:
                self.by_req[req] = left
            else:
                del self.by_req[req]
            self._forget(req)
            self.cv.notify_all()


_intake = Intake(a.intake_mib << 20)


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def vision_args():
    """The checkpoint's vision settings (inference/config.json), read once."""
    global _args
    if _args is None:
        with open(os.path.join(a.model, "inference", "config.json")) as f:
            _args = SimpleNamespace(**json.load(f))
    return _args


# ---- the reference's grid plan (inference/image_processor.py) --------------------------------------------

IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int):
    """Token grid the aligner produces from a patch grid of this pixel size."""
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    """Largest aspect-preserving pixel size whose token grid still fits in max_n_token."""
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:  # very tall: collapse to a single column
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: collapse to a single row
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token):
    """Shrink the pixel size until the image costs at most max_n_token LLM tokens."""
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, args):
    """Resize plan for an image of the given original size; a pure function of its arguments."""
    p = args.vision_patch_size
    if args.vision_max_wh_ratio is not None and width > height * args.vision_max_wh_ratio:
        width = height * args.vision_max_wh_ratio
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, args.vision_downsample_ratio, args.vision_max_n_token)


def load_image_bytes(record) -> bytes:
    """Image bytes from raw or base64 data, an Anthropic source with data, or a data: URL (the reference's
    load_image_bytes without its URL and path branches: `fetch` takes those, with its limits)."""
    data = record.get("data")
    if isinstance(data, (bytes, bytearray)):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return base64.b64decode(source["data"])
        if source.get("url"):
            return load_image_bytes({"url": source["url"]})

    url = record.get("url")
    if isinstance(url, str) and url.startswith("data:"):
        header, _, payload = url.partition(",")
        if ";base64" not in header:
            raise ValueError(f"Unsupported data URL encoding: {header}")
        return base64.b64decode(payload)

    raise ValueError(f"Cannot load image from record: {list(record.keys())}")


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


class Unreachable(MediaError):
    """A URL's host could not be connected to from this worker (its name did not resolve, the connection was refused or unroutable, the
    connect timed out): the error frame says code "unreachable", and the front-end asks another worker, which may reach it. Anything
    after the connection was made (an HTTP error, a slow or cut body, a body too large, bytes that are no image) is not this: the
    host was reached, another worker would only download it again, and the answer is final."""


class NoConnect(OSError):
    """Raised by the fetch's connect (name resolution and the TCP connect): the one failure that is `Unreachable`."""


class Dropped(Exception):
    """The call is past its deadline, or its client has gone: it is dropped before (more of) its work, and nothing is answered."""


def _public(host, kind="image"):
    """The address a fetch connects to for `host`: resolved here once, and public (no loopback, private, link-local or
    reserved: no SSRF into the cluster). Every address the name resolves to must be public. `kind` names the input in the
    message."""
    import ipaddress

    nat64 = ipaddress.ip_network("64:ff9b::/96")

    def carried(ip):
        """The IPv4 address an IPv6 one reaches through a translator (mapped, NAT64, 6to4, Teredo), or None: is_global looks only at
        the IPv6 prefix, which is global for NAT64 and 6to4."""
        if ip.version != 6:
            return None
        if ip.ipv4_mapped:
            return ip.ipv4_mapped
        if ip in nat64:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if ip.sixtofour:
            return ip.sixtofour
        if ip.teredo:
            return ip.teredo[1]
        return None

    first = None
    for fam, _, _, _, sa in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(sa[0])
        inner = carried(ip)
        if not ip.is_global or ip.is_multicast or (inner is not None and (not inner.is_global or inner.is_multicast)):
            raise MediaError("%s URL host %s is not a public address" % (kind, host))
        first = first or sa[0]
    if first is None:
        raise MediaError("%s URL host %s does not resolve" % (kind, host))
    return first


class Watch:
    """One download's whole-time watch: at `until` (time.monotonic(), DeepSeek's 60 s or the call's deadline, the
    earlier) or once `gone()` says the call's client has left, every socket of the download is shut down, whatever it is doing:
    connecting, TLS, the status line, the headers, the body, a redirect. urllib's own timeout is per socket operation, so a host
    that sends a byte every few seconds would otherwise hold the call (and its fetch slot) for good. `why` says what ended it."""

    def __init__(self, until, gone=None):
        self.until, self.gone, self.why = until, gone, None
        self.socks, self.lock, self.done = [], threading.Lock(), threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, sock):
        """Watch the connection of `sock`: a duplicate of its descriptor is kept, since https wraps the socket and detaches the
        original (its descriptor becomes -1); a shutdown on the duplicate ends the one connection both name."""
        dup = sock.dup()
        with self.lock:
            self.socks.append(dup)
            if self.why is not None:
                self._cut(dup)

    def left(self):
        return self.until - time.monotonic()

    def expired(self):
        """The download's end as its call's answer, once its time is up (fetch sets the real one: its 60 s, or the call's deadline)."""
        return MediaError("the download took longer than its time")

    def retire(self):
        """Every connection watched so far ends now (a redirect is taken: they are finished hops; the next has not connected yet):
        their bodies stop streaming into the worker's buffers."""
        with self.lock:
            for sock in self.socks:
                self._cut(sock)
                try:
                    sock.close()
                except OSError:
                    pass
            self.socks = []

    def _cut(self, sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _run(self):
        while not self.done.wait(0.25):
            why = "time" if time.monotonic() >= self.until else ("gone" if self.gone is not None and self.gone() else None)
            if why is not None:
                with self.lock:
                    self.why = why
                    for sock in self.socks:
                        self._cut(sock)
                return

    def close(self):
        self.done.set()
        with self.lock:
            for sock in self.socks:
                try:
                    sock.close()
                except OSError:
                    pass
            self.socks = []


_abandoned = {"n": 0, "lock": threading.Lock()}
_LATE = object()  # _resolve_within's answer for a lookup that took longer than its time (None is a lookup's own answer)


def abandoned_lookups():
    """The name lookups still running whose downloads gave up waiting for them (each ends when the resolver gives up)."""
    with _abandoned["lock"]:
        return _abandoned["n"]


def _resolve_within(name, kind, left):
    """`_public(name, kind)` given at most `left` seconds (it runs in a thread of its own; a lookup still running after that is let
    finish there, counted in `abandoned_lookups` and logged, so a resolver that hangs shows): its answer (an address; None from a
    stand-in: the name itself), or _LATE when it took longer. Its errors are raised here."""
    out = {"left_behind": False}

    def run():
        try:
            out["at"] = _public(name, kind)
        except BaseException as e:  # noqa: BLE001  (raised in the caller's thread)
            out["error"] = e
        finally:
            with _abandoned["lock"]:
                out["done"] = True
                if out["left_behind"]:
                    _abandoned["n"] -= 1
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(max(0.0, left))
    with _abandoned["lock"]:
        if not out.get("done"):
            out["left_behind"] = True
            _abandoned["n"] += 1
            n = _abandoned["n"]
        else:
            n = None
    if n is not None:
        log("a name lookup for %s outlived its download's time (%d such lookups still running)" % (name, n))
        return _LATE
    if "error" in out:
        raise out["error"]
    return out["at"]


def _pinned(conn_class, kind, watch=None):
    """A connection factory for urllib: the name is resolved and checked once (`_public`) and the socket is made to that
    address, so the name cannot answer another address at the connect; the Host header and the TLS name stay the host's. With
    `watch`, every socket made is the watch's to cut, and a connect takes at most the time the watch leaves."""

    def make(host, **kw):
        conn = conn_class(host, **kw)

        def connect_to(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
            name, port = address
            try:
                if watch is None:
                    at = _public(name, kind)
                else:
                    # the name's lookup inside the download's time too: in a thread, waited for as long as the watch leaves
                    at = _resolve_within(name, kind, watch.left())
                    if at is _LATE:
                        raise watch.expired()
                    timeout = max(0.01, min(timeout if isinstance(timeout, (int, float)) else 20, watch.left()))
                sock = socket.create_connection((at or name, port), timeout, source_address)
            except OSError as e:  # no name, refused, unroutable, the connect timed out: this worker did not reach the host
                if watch is not None and watch.left() <= 0:
                    raise watch.expired() from e  # the download's time ran out during the connect: its deadline, not "unreachable"
                raise NoConnect(str(e)) from e
            if watch is not None:
                watch.add(sock)
            return sock

        conn._create_connection = connect_to
        return conn

    return make


_PIECE = 1 << 20  # what a clip is read, or decoded from its base64, at a time
_NOT_BASE64 = bytes(set(range(256)) - set(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="))


def _inline(record):
    """(holder, key) of the record's inline payload (its base64 text or raw bytes), in load_image_bytes's order,
    or None."""
    if isinstance(record.get("data"), (bytes, bytearray, str)):
        return record, "data"
    source = record.get("source")
    if isinstance(source, dict) and source.get("data") is not None:
        return source, "data"
    url = record.get("url")
    if isinstance(url, str) and url.startswith("data:"):
        return record, "url"
    return None


def _inline_into(record, into, limit, kind):
    """A record's inline payload decoded in pieces into the open file `into`, the limit counted as it goes; the
    payload is then dropped from the record, so the request does not keep the text beside the file. Returns the
    byte count."""
    found = _inline(record)
    if found is None:
        raise ValueError(f"Cannot load image from record: {list(record.keys())}")
    holder, key = found
    value = holder[key]
    total = 0

    def put(chunk):
        nonlocal total
        total += len(chunk)
        if total > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        into.write(chunk)

    if isinstance(value, (bytes, bytearray)):
        put(value)
    else:
        start = 0
        if key == "url":
            comma = value.find(",")
            header = value if comma < 0 else value[:comma]
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            start = len(value) if comma < 0 else comma + 1
        carry = b""
        for at in range(start, len(value), _PIECE):
            piece = carry + value[at:at + _PIECE].encode("ascii").translate(None, _NOT_BASE64)
            cut = len(piece) - len(piece) % 4
            carry = piece[cut:]
            if cut:
                put(base64.b64decode(piece[:cut]))
        if carry:
            put(base64.b64decode(carry))
    del value
    del holder[key]
    return total


# ---- the memory lend: the per-call charge and the leases ----

START_ID = __import__("uuid").uuid4().hex[:12]  # a new one at every start: the front-end sends a restarted worker its leases again
CHARGE_SLACK = 32 << 20
CHARGE_OUT = 9216 * 588  # the padded output at its largest (9,216 patches of 588 B)
CHARGE_STRIP = 1 << 20  # a baseline JPEG's working strip at a first look
FETCH_CHARGE = (32 << 20) + (2 << 20)  # a fetch-only call: the download (at most --max-bytes, 32 MiB) and its send
CLIP_CHARGE = (202 << 20) + CHARGE_SLACK  # a clip's measured worst case (128 MiB by URL: 202 MiB)


def charge_of(c):
    """The memory a call may use, an upper bound from the image's header (the memory lend's rule, the same as
    the front-end's `charge.rs`; both are held to charge_cases.json): {"look": a first look's, "pixel": a pixel call's}. `c` has
    "kind" (image, fetch, clip) and, for an image, the fields `charge_fields` reads."""
    kind = c.get("kind", "image")
    if kind == "fetch":
        return {"look": FETCH_CHARGE, "pixel": FETCH_CHARGE}
    if kind == "clip":
        return {"look": CLIP_CHARGE, "pixel": CLIP_CHARGE}
    f, w, h, b = c["format"], int(c["width"]), int(c["height"]), int(c["file_bytes"])
    px = w * h
    if f == "PNG":
        decoded = px * int(c["bpp"]) * (2 if c.get("interlaced") else 1)  # an Adam7 image is decoded whole, then merged
        return {"look": b + (2 << 20) + CHARGE_SLACK, "pixel": b + decoded + px * 4 + CHARGE_OUT + CHARGE_SLACK}
    if f == "JPEG":
        coef = px * int(c.get("components", 3)) * 2 if c.get("progressive") else 0  # libjpeg's whole coefficient buffer
        draft = px // 64 * 4
        return {"look": b + coef + draft + CHARGE_STRIP + CHARGE_SLACK, "pixel": b + coef + px * 4 + px * 4 + CHARGE_OUT + CHARGE_SLACK}
    if f == "GIF":
        return {"look": b + px * 4 + CHARGE_SLACK, "pixel": b + px * 4 + px * 4 + CHARGE_OUT + CHARGE_SLACK}
    if f == "WEBP":
        # Pillow decodes every WebP with libwebp's animation decoder: the canvases, the frame and the image
        # are all alive at once (16.0 B a pixel, charge_peak.py), and the file is held twice. A pixel call
        # peaks at the same load.
        load = 4 * px * 4
        return {"look": 2 * b + load + CHARGE_SLACK, "pixel": 2 * b + load + CHARGE_OUT + CHARGE_SLACK}
    raise MediaError(UNSUPPORTED)


def charge_fields(raw):
    """The charge's inputs from an image's header, nothing decoded: format, size, bytes a decoded pixel (PNG), Adam7 (PNG),
    progressive and components (JPEG), animated (WebP), the file's bytes."""
    try:
        with Image.open(io.BytesIO(raw), formats=FORMATS) as im:
            f = {"kind": "image", "format": im.format, "width": im.width, "height": im.height, "file_bytes": len(raw), "bpp": 4,
                 "interlaced": False, "progressive": False, "components": 3, "animated": False}
            if im.format == "PNG":
                f["bpp"] = 1 if im.mode in ("1", "L", "P") else 4
                f["interlaced"] = bool(im.info.get("interlace"))
            elif im.format == "JPEG":
                f["progressive"] = bool(im.info.get("progressive") or im.info.get("progression"))
                f["components"] = len(im.getbands())
            elif im.format == "WEBP":
                f["animated"] = bool(getattr(im, "is_animated", False))
            return f
    except Image.DecompressionBombError as e:
        raise MediaError("the image is larger than %d pixels a side" % a.max_side) from e
    except (Image.UnidentifiedImageError, OSError, SyntaxError) as e:
        raise MediaError(UNSUPPORTED) from e


# the largest pixel call a legal image needs: a WebP or progressive CMYK JPEG at the side limit, 32 MiB file
LARGEST_PIXEL_CHARGE = max(charge_of({"kind": "image", "format": "JPEG", "width": a.max_side, "height": a.max_side, "file_bytes": a.max_bytes,
                                      "progressive": True, "components": 4})["pixel"],
                           charge_of({"kind": "image", "format": "WEBP", "width": a.max_side, "height": a.max_side, "file_bytes": a.max_bytes})["pixel"])

# `charged`: bytes the calls in flight hold; `replying`: of them, calls already sending their answers.
_leases = {"by_id": {}, "charged": 0, "replying": 0, "lock": threading.Lock()}
_leases["cond"] = threading.Condition(_leases["lock"])
# The longest a call that does not fit its lease waits for sending calls to give their charges back.
LEASE_GIVE_WAIT_S = 5.0


def memory_max():
    """The container's memory.max in bytes (its own cgroup: the unit runs it with --cgroupns=private), or None when unlimited or
    unreadable (a worker outside a container: no kernel limit to keep within)."""
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            v = f.read().strip()
        return None if v == "max" else int(v)
    except (OSError, ValueError):
        return None


def lease_w(lease_id):
    with _leases["lock"]:
        l = _leases["by_id"].get(lease_id)
        return None if l is None else l["w"]


def lease_charged(lease_id):
    with _leases["lock"]:
        l = _leases["by_id"].get(lease_id)
        return 0 if l is None else l["charged"]


def lease_set(lease_id, w=None, end=False):
    """A lease's W from the front-end (each call names it; control calls set it or end it). An ended lease's calls in flight keep
    their charges until they end."""
    with _leases["lock"]:
        if end:
            _leases["by_id"].pop(lease_id, None)
        elif w is not None:
            _leases["by_id"].setdefault(lease_id, {"w": 0, "charged": 0, "replying": 0})["w"] = int(w)


def lease_take(lease_id, w, charge, until=None):
    """Charge a call to its lease: True when it fits the lease's W and the container's limit, else False.
    A call that fits after the sending calls give back waits for them, up to LEASE_GIVE_WAIT_S and `until`."""
    mx = memory_max()
    room = None if mx is None else mx - (a.idle_mib << 20)
    stop = time.monotonic() + LEASE_GIVE_WAIT_S
    if until is not None:
        stop = min(stop, until)
    with _leases["cond"]:
        while True:
            l = _leases["by_id"].setdefault(lease_id, {"w": 0, "charged": 0, "replying": 0})
            l["w"] = int(w)
            if l["charged"] + charge <= l["w"] and (room is None or _leases["charged"] + charge <= room):
                l["charged"] += charge
                _leases["charged"] += charge
                return True
            after = l["charged"] - l.get("replying", 0) + charge <= l["w"] and (room is None or _leases["charged"] - _leases["replying"] + charge <= room)
            left = stop - time.monotonic()
            if not after or left <= 0:
                return False
            _leases["cond"].wait(left)


def lease_replying(lease_id, charge):
    """Marks the call holding `charge` as sending its answer: waiting calls may wait for it."""
    with _leases["lock"]:
        _leases["replying"] += charge
        l = _leases["by_id"].get(lease_id)
        if l is not None:
            l["replying"] = l.get("replying", 0) + charge


def lease_give(lease_id, charge, replying=False):
    """A replying call's charge goes back, and the calls that wait for room are told."""
    with _leases["cond"]:
        _leases["charged"] -= charge
        l = _leases["by_id"].get(lease_id)
        if l is not None:
            l["charged"] -= charge
        if replying:
            _leases["replying"] -= charge
            if l is not None:
                l["replying"] = l.get("replying", 0) - charge
        _leases["cond"].notify_all()


class OverLease(Exception):
    """A call that does not fit its lease (or the container's limit): answered at once with its charge."""

    def __init__(self, charge):
        super().__init__("the call's charge %d does not fit its lease" % charge)
        self.charge = charge


def fetch(record, max_bytes=None, kind="image", into=None, deadline=None, gone=None):
    """Image (or, for kind "video", clip) bytes from a record (image_processor.load_image_bytes, with a
    size cap for URLs). The messages name the input by `kind`. With `into`, an open binary file, the bytes are
    written to it in pieces, never held whole, and the byte count is returned. A download stops, whatever it is doing (`Watch`),
    at DeepSeek's 60 s (--fetch-timeout-s, final), at the call's `deadline` (time.monotonic(); Dropped) or when `gone()` says its
    client has left (Dropped)."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        url = src.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")) and len(url) > MAX_URL_LEN:
        raise MediaError("%s URL is %d characters long; at most %d characters" % (kind, len(url), MAX_URL_LEN))
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        import http.client
        import time
        from urllib.parse import urlsplit
        from urllib.request import (HTTPDefaultErrorHandler, HTTPErrorProcessor, HTTPHandler, HTTPRedirectHandler, HTTPSHandler,
                                    OpenerDirector, Request, UnknownHandler)

        limit_at = time.monotonic() + a.fetch_timeout_s
        watch = Watch(min(limit_at, deadline) if deadline is not None else limit_at, gone)

        class Http(HTTPHandler):
            def http_open(self, req):
                return self.do_open(_pinned(http.client.HTTPConnection, kind, watch), req)

        class Https(HTTPSHandler):
            def https_open(self, req):
                return self.do_open(_pinned(http.client.HTTPSConnection, kind, watch), req, context=self._context)

        class Redirect(HTTPRedirectHandler):  # a redirect goes on only to http(s), through the same checked connection
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                if urlsplit(newurl).scheme not in ("http", "https"):
                    raise MediaError("%s url redirects to a scheme other than http(s)" % kind)
                if len(newurl) > MAX_URL_LEN:
                    raise MediaError("%s url redirects to a URL %d characters long; at most %d characters" % (kind, len(newurl), MAX_URL_LEN))
                new = super().redirect_request(req, fp, code, msg, headers, newurl)
                if new is not None:
                    fp.close()  # its body is never read: http_error_302 would read it whole (fp.read()) before following
                    watch.retire()  # and the hop's connection ends (the watch's duplicate kept it open)
                return new

        # only these handlers: build_opener would add FTP and file handlers too, which a redirect could reach unchecked
        opener = OpenerDirector()
        for h in (Http(), Https(), Redirect(), HTTPDefaultErrorHandler(), HTTPErrorProcessor(), UnknownHandler()):
            opener.add_handler(h)
        def ended():
            """The download's end by its watch, as the call's answer: past DeepSeek's 60 s final, past the call's deadline or with its
            client gone dropped; None when the watch has not ended it."""
            if watch.why == "gone":
                return Dropped("its client went during its download")
            if watch.why == "time" or time.monotonic() >= watch.until:
                if deadline is not None and deadline <= limit_at and time.monotonic() >= deadline:
                    return Dropped("the call's deadline passed during its download")
                return MediaError("%s url took longer than %g s to download" % (kind, a.fetch_timeout_s))
            return None

        watch.expired = lambda: ended() or MediaError("%s url took longer than %g s to download" % (kind, a.fetch_timeout_s))

        def piece(r, n):  # what has arrived (one receive, at most n bytes); past a deadline the download stops
            e = ended()
            if e is not None:
                raise e
            return r.read1(n)

        from urllib.error import HTTPError, URLError

        try:
            with opener.open(Request(url, headers={"User-Agent": "dsgx10-vision/1"}), timeout=min(20, a.fetch_timeout_s)) as r:
                # one buffer that grows as the bytes come (never also their pieces joined: a download is held once)
                total, held = 0, bytearray()
                while True:
                    b = piece(r, _PIECE)
                    if not b:
                        e = ended()  # an end of the stream the watch made is no whole download
                        if e is not None:
                            raise e
                        return held if into is None else total
                    total += len(b)
                    if total > limit:
                        raise MediaError("%s larger than %d bytes" % (kind, limit))
                    if into is None:
                        held += b
                    else:
                        into.write(b)
        except (MediaError, Dropped):
            raise
        except HTTPError:
            raise  # the host answered: final
        except URLError as e:
            if ended() is not None:  # the watch cut it (its time, its deadline, its client gone)
                raise ended() from e
            if isinstance(e.reason, NoConnect):  # never connected: another worker may reach the host
                raise Unreachable("%s url's host could not be reached: %s" % (kind, e.reason)) from e
            if isinstance(e.reason, OSError):  # connected, then the request or its answer failed: final
                raise MediaError("%s url's host did not answer: %s" % (kind, e.reason)) from e
            raise
        except (OSError, http.client.HTTPException) as e:  # connected, then cut or silent while its body was read: final
            if ended() is not None:
                raise ended() from e
            raise MediaError("%s url's download failed: %s" % (kind, e)) from e
        finally:
            watch.close()
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind, into, deadline, gone)
    if into is not None:
        return _inline_into(record, into, limit, kind)
    raw = load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record, into):
    """A clip's bytes, written to the open file `into` (the byte count is returned). Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video", into)
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


# the most frames one clip gives (the frame decoder's own bound, video_frames.py)
MAX_CLIP_FRAMES = 100


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= a.max_images:
        raise MediaError("invalid video frame budget")
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    for record in videos:
        count = record.get("max_frames", 32)
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= MAX_CLIP_FRAMES:
            raise MediaError("max_frames must be an integer between 1 and %d" % MAX_CLIP_FRAMES)
        count = min(count, budget // len(videos))
        with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
            clip = Path(tmp) / "clip"
            with open(clip, "wb") as f:
                size = fetch_video(record, f)
            try:
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                    capture_output=True, timeout=a.video_timeout_s, check=False,
                )
            except subprocess.TimeoutExpired as e:
                raise MediaError("video decoding timed out") from e
        # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
        # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
        # client is told the clip is not a readable video.
        if result.stderr.strip():
            log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
        try:
            decoded = json.loads(result.stdout)
        except (ValueError, UnicodeError):
            decoded = None
        if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
            said = decoded.get("error") if isinstance(decoded, dict) else None
            if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                said = "not a readable video"
            raise MediaError(said)
        if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
            raise MediaError("not a readable video")
        results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
        log(f"video {size} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


def side_limit(asked=None, n_images=None):
    """The longest side an image may have: --max-side, a call's own "max_side" when lower, 4,096 for a request of 15 or more images."""
    limit = a.max_side
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    if n_images is not None and n_images >= MANY_IMAGES:
        limit = min(limit, SIDE_MANY)
    return limit


def check_side(width, height, limit):
    """DeepSeek's side rule on the header's size: nothing is decoded before it."""
    if width > limit or height > limit:
        raise MediaError("the image is %d x %d pixels; at most %d pixels a side%s" % (
            width, height, limit, " (a request of %d or more images)" % MANY_IMAGES if limit == SIDE_MANY else ""))
    if width < 1 or height < 1:
        raise MediaError("the image has no pixels")


def open_image(raw, limit):
    """Image.open on the bytes, as one of DeepSeek's four formats only (FORMATS, detected from the content; no other Pillow plugin
    reads a client's file). PIL refuses at its open an image of more than twice Image.MAX_IMAGE_PIXELS (--max-side squared): such an
    image has a side over the limit, and is refused in the side rule's words."""
    try:
        return Image.open(io.BytesIO(raw), formats=FORMATS)
    except Image.DecompressionBombError as e:
        raise MediaError("the image is larger than %d pixels a side" % limit) from e
    except Image.UnidentifiedImageError as e:
        raise MediaError(UNSUPPORTED) from e


def check_decoded(image, width, height):
    """The decoded image is the size its header said (the side rule and the plan were made from the header): no format may decode
    larger, or otherwise, than it said."""
    if image.size != (width, height):
        raise MediaError("the image decodes to %d x %d pixels, not the %d x %d its header says" % (image.width, image.height, width, height))


def low_size(width, height):
    """The size `detail: low` gives an image: its long side at most LOW_SIDE, the aspect kept, each side rounded half away from zero
    and at least 1 (deepseek-recipe-image `limit_image_mat`); a smaller image keeps its size."""
    long_side = max(width, height)
    if long_side <= LOW_SIDE:
        return width, height
    ratio = LOW_SIDE / long_side
    return max(1, math.floor(width * ratio + 0.5)), max(1, math.floor(height * ratio + 0.5))


def is_low(record):
    return isinstance(record, dict) and record.get("detail") == "low"


def at_detail(image, low):
    """The image as the plan takes it: at `detail: low`, downscaled to `low_size` with area interpolation (Pillow's BOX filter, the
    counterpart of OpenCV's INTER_AREA that deepseek-recipe uses); otherwise as it is (high, original and auto keep the original)."""
    if not low:
        return image
    size = low_size(image.width, image.height)
    return image if size == image.size else image.resize(size, Image.Resampling.BOX)


# the passes of an Adam7-interlaced PNG: x start, y start, x step, y step
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _png_need(width, height, depth, colour, interlace):
    """The bytes a PNG's rows take inflated: height x (1 + row bytes), per Adam7 pass when interlaced."""
    bits = depth * _PNG_CHANNELS[colour]

    def size(w, h):
        return h * (1 + (w * bits + 7) // 8) if w and h else 0
    if not interlace:
        return size(width, height)
    return sum(size((width - xs + dx - 1) // dx if width > xs else 0, (height - ys + dy - 1) // dy if height > ys else 0)
               for xs, ys, dx, dy in _ADAM7)


def png_inflates(raw):
    """PLAN's check of a PNG's image data, which Image.verify() (chunks and CRCs) does not read: the IDAT stream is inflated in 1 MiB
    pieces, thrown away as they come, and must give at least the bytes its rows take (height x (1 + row bytes), per pass when
    interlaced). A broken deflate stream whose CRCs are good fails here, at PLAN (400), not in PIXELS mid-read; so does a stream too
    short for its rows, which Pillow would decode with the missing rows blank. The inflate stops at the bytes the rows take (the
    decode reads no further): a deflate bomb (32 MiB inflating to ~33 GB) costs what its rows take, never its whole stream. About the cost of the inflate alone, a part of a whole decode."""
    need = None
    d = zlib.decompressobj()
    out, at = 0, 8
    while at + 8 <= len(raw):
        n, kind = struct.unpack(">I4s", raw[at:at + 8])
        data = memoryview(raw)[at + 8:at + 8 + n]
        at += 12 + n
        if kind == b"IHDR":
            width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", bytes(data[:13]))
            if colour not in _PNG_CHANNELS:
                raise MediaError(UNSUPPORTED)
            need = _png_need(width, height, depth, colour, interlace)
        elif kind == b"IDAT":
            if need is None:
                raise MediaError(UNSUPPORTED)  # image data before its header
            buf = data
            try:
                while out < need:
                    got = len(d.decompress(buf, min(_PIECE, need - out)))
                    out += got
                    buf = d.unconsumed_tail
                    if not buf and got == 0:
                        break
            except zlib.error as e:
                raise MediaError("the PNG image's data is broken (%s)" % e) from e
            if out >= need:
                return
        elif kind == b"IEND":
            break
    if need is None:
        raise MediaError(UNSUPPORTED)
    if out < need:
        raise MediaError("the PNG image's data is cut short: %d of the %d bytes its rows take" % (out, need))


def grid_of(width, height, args=None):
    """(rows, grid) of an image of this size: the reference's plan (inference/image_processor.py)."""
    args = args or vision_args()
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(width, height, args)
    p = args.vision_patch_size
    return num_image_tokens(n_llm_h, n_llm_w), (best_height // p, best_width // p, n_llm_h, n_llm_w)


def plan(raw: bytes, args=None, limit=None, low=False):
    """One image read and its grid planned (the reference's load_image up to the padding): the RGB image,
    the rows its span will take and the grid (n_vit_h, n_vit_w, n_llm_h, n_llm_w). CPU work. The side rule is
    checked from the header first (`limit`, else --max-side); the decoded image must be the header's size; at `low`
    detail the image is downscaled (`at_detail`) before its plan."""
    args = args or vision_args()
    limit = a.max_side if limit is None else limit
    with open_image(raw, limit) as source:
        width, height = source.width, source.height
        check_side(width, height, limit)  # the header's size: nothing is decoded yet
        image = source.convert("RGB")
    check_decoded(image, width, height)
    image = at_detail(image, low)
    rows, grid = grid_of(image.width, image.height, args)
    return image, rows, grid


def verify(raw: bytes, limit, args=None):
    """PLAN's check that the whole file decodes, at the least cost its format allows, and its size from the header:
    (width, height, format). A PNG: Image.verify() (every chunk read, its CRC checked; it leaves the image unusable, so
    nothing is read from it after), then its image data inflated (`png_inflates`). A JPEG: a draft at 1/8 of each side,
    then load(): the whole entropy-coded stream is read at 1/64 of the pixels, and a truncated file raises
    (LOAD_TRUNCATED_IMAGES stays off). GIF and WebP: a full load, its size checked against the header. The side rule is
    checked from the header before any of it."""
    with open_image(raw, limit) as im:
        width, height, fmt = im.width, im.height, im.format
        check_side(width, height, limit)
        if fmt == "PNG":
            im.verify()
        elif fmt == "JPEG":
            im.draft("RGB", (max(1, width // 8), max(1, height // 8)))
            im.load()
        else:
            im.load()
            check_decoded(im, width, height)
    if fmt == "PNG":
        png_inflates(raw)
    return width, height, fmt


def pad(image, grid, args=None):
    """The image at its planned pixel size as u8 [n_vit_h * p][n_vit_w * p][3] (the reference's resize or
    ImageOps.pad with grey 127)."""
    import numpy as np

    args = args or vision_args()
    p = args.vision_patch_size
    height, width = grid[0] * p, grid[1] * p
    if args.vision_max_wh_ratio is not None and image.width >= args.vision_max_wh_ratio * image.height:
        image = image.resize((width, height))
    else:
        image = ImageOps.pad(image, (width, height), color=(127, 127, 127))
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def measure(raw: bytes, args=None, low=False):
    """(padded u8 pixels, rows, grid) of one image."""
    image, rows, grid = plan(raw, args, low=low)
    return pad(image, grid, args), rows, grid


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def is_url(record):
    """Whether the record's bytes come from an http(s) URL (PLAN sends them back, so nothing fetches them twice)."""
    url = record.get("url")
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        url = src.get("url")
    return isinstance(url, str) and url.startswith(("http://", "https://"))


def digest_full(raw, low=False):
    """The image's SHA-256: its bytes', and at `detail: low` the detail's mark too (low and original of the same bytes are different images:
    their rows differ, and neither a conversation nor the engine's stored results may take one for the other)."""
    h = hashlib.sha256(raw)
    if low:
        h.update(b"\0detail=low")
    return h.digest()


def digest_of(raw, low=False):
    """The first 64 bits of the image's SHA-256 (digest_full): enough inside one conversation."""
    return int.from_bytes(digest_full(raw, low)[:8], "little")


def plan_call(req, raw=None):
    """PLAN: one image's grid, rows, hash and size, the file checked (verify). Returns (header, bytes): the fetched
    bytes of an http(s) record, none for an inline one (the front-end holds that). `raw`: the record's bytes, already
    fetched (the lanes fetch outside the decode); else they are fetched here. At `detail: low` the grid is the
    downscaled image's (`low_size` of the header's size) and the hash says low; the width and height are the file's."""
    record = req.get("plan")
    if not isinstance(record, dict):
        raise MediaError("a plan call names one image record")
    t0 = time.time()
    if raw is None:
        raw = fetch(record)
    low = is_low(record)
    width, height, fmt = verify(raw, side_limit(req.get("max_side")))
    rows, grid = grid_of(*(low_size(width, height) if low else (width, height)))
    ms = 1e3 * (time.time() - t0)
    log(f"plan {fmt} {width}x{height}{' low' if low else ''} {len(raw)} B -> {grid[2]}x{grid[3]} tokens ({rows} rows) in {ms:.0f} ms")
    full = digest_full(raw, low)
    hdr = {"rows": rows, "hash": int.from_bytes(full[:8], "little"), "sha": full.hex(), "low": low, "grid": grid, "bytes": len(raw), "width": width,
           "height": height, "ms": round(ms, 1)}
    return hdr, raw if is_url(record) else b""


def pixels_call(req, gone=None):
    """PIXELS: one image's padded pixels, read from the record: an inline record, or an image's bytes as the front-end sent them raw
    after the call's JSON (the record is then {"data": bytes}). Returns (header, padded u8 pixels). `gone`: whether the call's client
    has gone, asked once the decode is done: a call nobody waits for is not padded or answered (Dropped)."""
    record = req.get("pixels")
    if not isinstance(record, dict):
        raise MediaError("a pixels call names one image record")
    t0 = time.time()
    raw = fetch(record)
    low = is_low(record)
    size, digest = len(raw), digest_of(raw, low)
    image, rows, grid = plan(raw, limit=side_limit(req.get("max_side")), low=low)
    del raw
    if gone is not None and gone():
        raise Dropped("its client went during its decode")
    pixels = pad(image, grid)
    del image
    ms = 1e3 * (time.time() - t0)
    log(f"pixels {size} B{' low' if low else ''} -> {grid[2]}x{grid[3]} tokens ({rows} rows) in {ms:.0f} ms")
    return {"rows": rows, "hash": digest, "grid": grid, "ms": round(ms, 1), "bytes": size}, pixels


def handle(req):
    """The images of a request, one at a time: yields (record, padded u8 pixels) for each, in order. An image is
    fetched, planned and padded only when the one before it has been taken (the caller sends it and lets go), so
    no two padded images are held. Raises at the first image that cannot be taken; the images before it were
    already yielded. The side rule counts the request's own images (4,096 a side at 15 or more)."""
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    side = side_limit(n_images=len(recs))
    for k, r in enumerate(recs, 1):
        t0 = time.time()
        raw = fetch(r)
        size = len(raw)
        low = is_low(r)
        digest = digest_of(raw, low)
        image, rows, grid = plan(raw, limit=side, low=low)
        del raw
        total += rows
        if total > limit:  # stop here, before this image is padded: it and the rest are never taken
            raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                              % (limit, k, len(recs), total))
        pixels = pad(image, grid)
        del image
        ms = 1e3 * (time.time() - t0)
        log(f"image {size} B -> {grid[2]}x{grid[3]} tokens ({rows} rows) in {ms:.0f} ms")
        yield {"rows": rows, "hash": digest, "grid": grid, "ms": round(ms, 1), "bytes": size}, pixels
        del pixels


def recv_exact(s, n):
    """n bytes from the socket, read straight into the one buffer that is returned."""
    b = bytearray(n)
    view = memoryview(b)
    got = 0
    while got < n:
        k = s.recv_into(view[got:])
        if not k:
            raise ConnectionError("closed")
        got += k
    return b


class ClientGone(Exception):
    """The peer stopped reading its reply."""


def send_frame(s, hdr, data=b""):
    """One reply frame: u32 len, JSON, u64 len, bytes (the bytes are sent as they are, not joined to the header)."""
    j = json.dumps(hdr).encode()
    try:
        s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", len(data)))
        if len(data):
            s.sendall(data)
    except OSError as e:
        raise ClientGone() from e


def call_deadline(req, t0):
    """When a call stops being worth doing: its arrival `t0` (time.monotonic()) plus the time the front-end gives it ("timeout_ms",
    after which it has asked another worker), at most --max-call-s."""
    ms = req.get("timeout_ms") if isinstance(req, dict) else None
    seconds = a.max_call_s
    if isinstance(ms, (int, float)) and not isinstance(ms, bool) and ms > 0:
        seconds = min(seconds, ms / 1e3)
    return t0 + seconds


def client_gone(s):
    """Whether the peer has closed its end (its call is not wanted any more): nothing to read means it is there. The socket has a
    timeout (--max-call-s), and CPython waits for readability before any recv on such a socket, MSG_DONTWAIT or not: so a
    zero-time poll first (poll, not select: no 1,024-descriptor limit), and the peek only when there is something to read (an end
    of stream, or bytes of a next call)."""
    import select

    try:
        p = select.poll()
        p.register(s, select.POLLIN | select.POLLHUP | select.POLLERR)
        if not p.poll(0):
            return False
        return s.recv(1, socket.MSG_PEEK) == b""
    except (BlockingIOError, InterruptedError, socket.timeout):
        return False
    except (OSError, ValueError):  # reset, or the socket already closed (fileno -1)
        return True


def enter(lane, s, deadline, req, long=False):
    """Take `lane` for a call of request `req` (its fair turn; `long`: a call that holds the slot for long); Dropped when the call's
    deadline passes first, or its client has gone by the time it is taken. The caller releases the lane."""
    if not lane.acquire(req, max(0.0, deadline - time.monotonic()), long):
        raise Dropped("its deadline passed while it waited for a decode")
    if time.monotonic() > deadline or client_gone(s):
        lane.release(req, long)
        raise Dropped("its deadline passed" if time.monotonic() > deadline else "its client has gone")


def read_raw(s, record):
    """A PLAN or PIXELS record {"raw": n}: the n bytes after the call's JSON, read into one buffer (at most --max-bytes; a larger
    part is thrown away in pieces, so the connection stays in step, and refused). Returns the record to decode: {"data": bytes,
    "detail"}."""
    n = record.get("raw")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ConnectionError("a raw part of no length")
    if n > a.max_bytes:
        # checked by the call's handler before this read: never read or thrown away, the connection closed after the answer
        raise MediaError("image larger than %d bytes" % a.max_bytes)
    out = {"data": recv_exact(s, n)}  # the one buffer it was read into
    if "detail" in record:
        out["detail"] = record["detail"]
    return out


def error_frame(s, e):
    log("error:", repr(e))
    hdr = {"ok": False, "error": str(e)[:500]}
    if isinstance(e, TooManyRows):
        hdr["code"] = "too_many_rows"
    if isinstance(e, Unreachable):
        hdr["code"] = "unreachable"  # the front-end asks another worker (a failure to connect is no answer of the host)
    send_frame(s, hdr)


def answer(s, n, t0, pixel_lane, req):
    """Read one call of n bytes (and a PIXELS call's raw part) of request `req` and send its reply. `pixel_lane`: the call holds the
    PIXELS lane already (taken before its body was read); otherwise its download, if any, runs on a fetch slot and its decode takes the PLAN
    lane. A call past its deadline, or whose client has gone, is dropped before its decode: nothing is answered and the connection
    is closed. False when the connection is done (closed, out of step, or a call dropped)."""
    try:
        body = recv_exact(s, n)
    except ConnectionError:
        return False
    lane = None
    long = False
    fetching = False
    raw_held = 0
    stepped = False  # the call's raw part (if any) read: the next bytes on the connection are the next call's
    lease_id, charged, replying = None, 0, False

    def reply_starts():
        """The call's answer is about to be sent: its charge goes back when the send ends."""
        nonlocal replying
        if charged and not replying:
            replying = True
            lease_replying(lease_id, charged)

    def send(hdr, data=b""):
        reply_starts()
        send_frame(s, hdr, data)
    try:
        call = json.loads(body)
        body = None  # the call is its parsed form from here on
        deadline = call_deadline(call, t0)
        # the memory lend: a call that names its lease is charged before it uses memory (a pixel call here, in its lane slot; any
        # other before its lane slot); one that does not fit is answered over_lease at once, its raw part read and thrown away
        lease = call.get("lease") if isinstance(call, dict) else None
        # a raw part's length is checked before anything is read or thrown away for it: past --max-bytes the call is refused, its
        # bytes thrown away only within --max-request-bytes, else its connection closed (a length of 10^18 would hold this thread for
        # as long as the peer drips bytes)
        raw_part = next((call[k]["raw"] for k in ("pixels", "plan") if isinstance(call, dict) and isinstance(call.get(k), dict)
                         and "raw" in call[k]), 0)
        if not whole(raw_part, a.max_bytes):
            if whole(raw_part, a.max_request_bytes):
                # within one request's bound: read and thrown away, so the answer reaches its client on a connection still in step
                if not discard(s, raw_part):
                    return False
                stepped = True
            raise MediaError("image larger than %d bytes" % a.max_bytes if isinstance(raw_part, int) and not isinstance(raw_part, bool)
                             and raw_part > 0 else "a raw part of no length")
        if isinstance(lease, dict) and lease.get("id") is not None:
            lease_id, claim, w = lease["id"], call.get("charge", 0), lease.get("w", 0)
            if not whole(claim, CHARGE_MAX) or not whole(w, CHARGE_MAX) or not whole(lease_id, CHARGE_MAX):
                # nothing charged; its raw part (within --max-bytes) read and thrown away, so the answer reaches its client
                lease_id = None
                if raw_part > 0 and not discard(s, raw_part):
                    return False
                stepped = True
                raise MediaError("a leased call's id, charge and w are whole numbers from 0 to %d" % CHARGE_MAX)
            if raw_part > claim:
                # every image charge counts the file's own bytes: a claim under them is an under-claim, nothing charged; its raw part
                # (within --max-bytes, checked above) read and thrown away, so the over_lease answer reaches the front-end, which retries
                lease_id = None
                if raw_part > 0 and not discard(s, raw_part):
                    return False
                stepped = True
                raise OverLease(raw_part)
            if not lease_take(lease_id, w, claim, deadline):
                if isinstance(raw_part, int) and raw_part > 0 and not discard(s, raw_part):
                    return False
                stepped = True
                raise OverLease(claim)
            charged = claim
        if isinstance(call, dict) and isinstance(call.get("pixels"), dict) and "raw" in call["pixels"]:
            call["pixels"] = read_raw(s, call["pixels"])
        if isinstance(call, dict) and isinstance(call.get("plan"), dict) and "raw" in call["plan"]:
            # an inline image's bytes raw after the JSON (no base64 to parse under the interpreter's lock): its room at the intake
            # first, while they wait in the sender (a leased call's bytes are in its charge instead)
            n_raw = call["plan"]["raw"]
            if lease_id is None and isinstance(n_raw, int) and not isinstance(n_raw, bool) and 0 < n_raw <= a.max_bytes:
                if not _intake.take(req, n_raw, deadline):
                    raise Dropped("its deadline passed while its bytes waited for room")
                raw_held = n_raw
            call["plan"] = read_raw(s, call["plan"])
        stepped = True
        if lease_id is not None:
            # the front-end's claim (its charge.rs) checked against the worker's own rule once the header is here: a lower claim is a
            # charge bug, answered with the worker's charge before anything is decoded
            own = FETCH_CHARGE if "fetch" in call else CLIP_CHARGE if "videos" in call else None
            for k, which in (("pixels", "pixel"), ("plan", "look")):
                rec = call.get(k)
                if isinstance(rec, dict) and isinstance(rec.get("data"), (bytes, bytearray)):
                    own = charge_of(charge_fields(bytes(rec["data"])))[which]
            if own is not None and own > claim:
                raise OverLease(own)
        if pixel_lane:
            if time.monotonic() > deadline or client_gone(s):
                raise Dropped("its deadline passed" if time.monotonic() > deadline else "its client has gone")
            if "pixels" not in call:
                raise MediaError("this connection's call is not a pixels call")
            hdr, pixels = pixels_call(call, gone=lambda: client_gone(s))
            send({"ok": True, "image": hdr}, memoryview(pixels).cast("B"))
            return True
        if "fetch" in call:
            # a fetch-only call (the lend's URL path): the URL's bytes, on a fetch slot, no decode and no check; the front-end then
            # sends them back for their first look as raw bytes with their exact charge
            if not _fetch.acquire(req, max(0.0, deadline - time.monotonic())):
                raise Dropped("its deadline passed while it waited for a download slot")
            fetching = True
            got = fetch(call["fetch"], deadline=deadline, gone=lambda: client_gone(s))
            send({"ok": True, "bytes": len(got)}, got)
        elif "plan" in call:
            raw = None
            record = call.get("plan")
            if isinstance(record, dict) and is_url(record):
                # the download on a fetch slot, never on a decode slot; the slot held with its bytes until they are sent (at once:
                # the front-end took room for them before it sent the call), so the worker's downloads held at once stay --fetches
                # (each at most 32 MiB), --fetches-per-request of them one request's
                if not _fetch.acquire(req, max(0.0, deadline - time.monotonic())):
                    raise Dropped("its deadline passed while it waited for a download slot")
                fetching = True
                raw = fetch(record, deadline=deadline, gone=lambda: client_gone(s))
            enter(_decode, s, deadline, req)
            lane = _decode
            hdr, data = plan_call(call, raw)
            raw = None
            lane.release(req, long)  # the check is done: the reply's send holds no decode slot
            lane = None
            # the front-end took room for the bytes before it sent the call and reads them at once; a reader that stalls is cut at
            # the socket's bound (--max-call-s for the whole send; TCP_USER_TIMEOUT for a peer gone), and the fetch slot is freed
            send({"ok": True, "image": hdr}, data)
        elif "pixels" in call:  # a PIXELS call that did not say so first (its JSON's first keys): the PLAN lane
            enter(_decode, s, deadline, req)
            lane = _decode
            hdr, pixels = pixels_call(call, gone=lambda: client_gone(s))
            send({"ok": True, "image": hdr}, memoryview(pixels).cast("B"))
            pixels = None
        elif "videos" in call:
            enter(_decode, s, deadline, req, long=True)
            lane, long = _decode, True
            try:
                videos = decode_videos(call)
            except MediaError:
                raise
            except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                log("video error:", repr(e))
                raise MediaError("the video could not be processed") from e
            send({"ok": True, "videos": videos})
        else:
            # a whole request (an engine of protocol version 7, the encoder container): its images, URLs included, read in turn in its
            # decode slot, as before the lanes
            enter(_decode, s, deadline, req, long=True)
            lane, long = _decode, True
            count = 0
            for item in handle(call):
                count += 1
                send({"ok": True, "image": item[0]}, memoryview(item[1]).cast("B"))
                item = None
            send({"ok": True, "images": count})
    except ClientGone:
        raise
    except OverLease as e:
        log("over_lease:", e)
        send({"ok": False, "code": "over_lease", "charge": e.charge, "error": str(e)})
        return stepped
    except Dropped as e:
        log("call dropped:", e)
        return False
    except (ConnectionError, socket.timeout):  # the peer gone, or a send or read past the socket's bound: the connection ends (an
        return False                           # error frame now would land in the middle of a frame)
    except Exception as e:  # noqa: BLE001  (the error goes back to the client as a 400)
        reply_starts()
        error_frame(s, e)
        if not stepped:
            # its JSON did not parse, or failed before its raw part was read: what follows cannot be told from the next call
            return False
    finally:
        if charged:
            lease_give(lease_id, charged, replying)
        if fetching:
            _fetch.release(req)
        if lane is not None:
            lane.release(req, long)
        if raw_held:
            _intake.give(req, raw_held)
    return True


# the most a charge or a W may name (1 PiB): a whole number from 0 to this, nothing negative or fractional
CHARGE_MAX = 1 << 50


def whole(x, top):
    """Whether x is a whole number from 0 to top (a JSON true is no number)."""
    return isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= top


def discard(s, n):
    """Read and throw away n bytes in 1 MiB pieces; False when the peer closed first."""
    piece = bytearray(min(n, _PIECE))
    view = memoryview(piece)
    while n > 0:
        k = s.recv_into(view[:min(n, len(piece))])
        if not k:
            return False
        n -= k
    return True


_HEAD = re.compile(rb'^\{\s*"req"\s*:\s*(\d{1,20})\s*,\s*"(\w+)"|^\{\s*"(\w+)"')


def call_head(s, n, own):
    """The request a call names and its kind ("plan", "pixels", "ping", ...), from its body's first bytes (peeked, not read): the
    front-end writes {"req": N, "plan" | "pixels": ...}, and {"ping": 1} to learn that the worker lives. A call that names no request
    is a request of its own (`own`, the connection's key); one that does not name its kind first goes the PLAN lane's way."""
    try:
        head = s.recv(min(n, 64), socket.MSG_PEEK | socket.MSG_WAITALL)
    except OSError:
        return own, ""
    m = _HEAD.match(head)
    if not m:
        return own, ""
    if m.group(1) is not None:
        return int(m.group(1)), m.group(2).decode()
    return own, m.group(3).decode()


def lease_control(s, n):
    """A lease's control call, answered at once like a ping (before any lane): {"lease": id, "w": W} sets its W, {"lease": id,
    "end": true} ends it."""
    if n > 256:
        return discard(s, n) and False
    try:
        c = json.loads(recv_exact(s, n))
        if not whole(c["lease"], CHARGE_MAX) or (c.get("w") is not None and not whole(c["w"], CHARGE_MAX)):
            raise ValueError("a lease's id and w are whole numbers from 0 to %d" % CHARGE_MAX)
        lease_set(c["lease"], c.get("w"), bool(c.get("end")))
    except (ValueError, KeyError, TypeError) as e:
        send_frame(s, {"ok": False, "error": "a lease control call: %s" % e})
        return False
    send_frame(s, {"ok": True})
    return True


def lease_reconcile(ids):
    """The front-end's open leases (it sends them every 30 s): a record the list left out twice running,
    with nothing charged, is dropped (a lease whose end call was lost); one in the list, or with a call in flight, stays."""
    keep = set(int(i) for i in ids)
    with _leases["lock"]:
        for lid, l in list(_leases["by_id"].items()):
            if lid in keep:
                l["missed"] = 0
                continue
            l["missed"] = l.get("missed", 0) + 1
            if l["missed"] >= 2 and l["charged"] == 0:
                del _leases["by_id"][lid]
        return len(_leases["by_id"])


def leases_call(s, n):
    """{"leases": [id, ...]}: the front-end's open leases, answered at once like a ping (before any lane)."""
    if n > (1 << 20):
        return discard(s, n) and False
    try:
        c = json.loads(recv_exact(s, n))
        held = lease_reconcile(c["leases"])
    except (ValueError, KeyError, TypeError) as e:
        send_frame(s, {"ok": False, "error": "a leases call: %s" % e})
        return False
    send_frame(s, {"ok": True, "held": held})
    return True


def pong(s, n):
    """A ping's answer, at once: the body read (a few bytes, never more than 64) and {"ok": true} sent from this connection's own
    thread, before any lane or intake: a worker busy with decodes and downloads answers it; a hung one does not."""
    if n > 64:
        return discard(s, n) and False
    recv_exact(s, n)
    send_frame(s, {"ok": True, "pong": round(time.time(), 3), "start": START_ID})
    return True


def tune_call_socket(s):
    """A call's connection gives up on a peer that has vanished at the call's bound: TCP_USER_TIMEOUT (--max-call-s) ends it when
    sent data stays unacknowledged that long, where the kernel would retry for about 15 minutes."""
    try:
        s.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_USER_TIMEOUT", 18), int(a.max_call_s * 1000))
    except OSError:
        pass


def linger_close(s):
    """Closes a connection after a refused call: the answer is sent, the write side shut, and what the peer
    still sends is read and thrown away (--linger-bytes, --linger-s), so that the close does not reset it."""
    try:
        s.shutdown(socket.SHUT_WR)
        end = time.monotonic() + a.linger_s
        left = a.linger_bytes
        piece = bytearray(min(left, _PIECE) or 1)
        view = memoryview(piece)
        while left > 0:
            wait = end - time.monotonic()
            if wait <= 0:
                break
            s.settimeout(wait)
            k = s.recv_into(view[:min(left, len(piece))])
            if not k:
                break
            left -= k
    except OSError:
        pass


class H(socketserver.BaseRequestHandler):
    def handle(self):
        s = self.request
        tune_call_socket(s)
        # no socket operation waits longer than a call may take (--max-call-s): a peer that sends a length and then nothing, or
        # stops reading its answer, holds this thread and its intake room no longer than that (the front-end connects per call)
        s.settimeout(a.max_call_s)
        try:
            self.calls(s)
        except OSError:  # a timeout, or the peer gone: the connection ends
            return
        linger_close(s)

    def calls(self, s):
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            t0 = time.monotonic()
            try:
                if n > a.max_request_bytes:  # no lane and nothing held: the bytes are thrown away as they arrive
                    msg = "the request is %d bytes; the media worker takes at most %d" % (n, a.max_request_bytes)
                    log("error:", msg)
                    if not discard(s, n):
                        return
                    send_frame(s, {"ok": False, "code": "request_too_large", "error": msg})
                    continue
                req, kind = call_head(s, n, ("connection", id(self)))
                if kind == "ping":
                    if not pong(s, n):
                        return
                    continue
                if kind == "lease":
                    if not lease_control(s, n):
                        return
                    continue
                if kind == "leases":
                    if not leases_call(s, n):
                        return
                    continue
                if kind == "pixels":
                    # the PIXELS lane, taken (in the request's fair turn) before the body is read: the bytes wait in the sender
                    if not _pixel.acquire(req, a.max_call_s):
                        log("call dropped: no PIXELS lane within --max-call-s")
                        return
                    try:
                        if not answer(s, n, t0, True, req):
                            return
                    finally:
                        _pixel.release(req)
                    continue
                if not _intake.take(req, n, t0 + a.max_call_s):  # the body's bytes, before it is read
                    log("call dropped: no room for its body within --max-call-s")
                    return
                try:
                    if not answer(s, n, t0, False, req):
                        return
                finally:
                    _intake.give(req, n)
            except ClientGone:
                return


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    # the listen backlog: every call the front-end may have in flight here (its requests' calls, pings) is queued by the kernel
    # while the accept loop lags behind decodes holding the interpreter, and waits its turn in the lanes and the intake. socketserver's
    # 5 let the kernel drop or reset the rest ("Possible SYN flooding": 2 of 43 calls at once were reset
    # after 1.0 s). The kernel caps it at net.core.somaxconn.
    request_queue_size = socket.SOMAXCONN

    def verify_request(self, request, client_address):
        """Only the peers --allow names (rank 0's fabric addresses) are answered; any other connection is closed unread."""
        allow = [x.strip() for x in (a.allow or "").split(",") if x.strip()]
        if allow and client_address[0] not in allow:
            log("refused a connection from %s (not in --allow)" % client_address[0])
            return False
        return True


if __name__ == "__main__":
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port} ({a.decodes} decodes, {a.pixel_decodes} pixel decodes, {a.fetches} downloads at once; "
        f"images at most {a.max_side} pixels a side; peers {a.allow or 'any'}; mmap threshold {MMAP_THRESHOLD >> 20} MiB)")
    srv.serve_forever()
