#!/usr/bin/env python3
"""A SUBMIT that carries its images as pixels (kFlagPixels), on the tests' one Connection (serve_test.Engine), then a text request on the
same connection. Until the encoder is in the engine every well-formed pixel request is answered DONE kError "this engine has no image
encoder" and the connection lives; a refused frame (a grid that does not match its span, rows over 1,024) is answered with its reason;
a malformed frame (both flags, a wrong byte count) closes the connection.

  python3 engine/server/tests/pixel_client.py --socket S --tokens T.npy --image noise_544.u8:39x39 [--image F:HxW ...]
        [--version 5] [--prefix] [--bad rows|bytes|both]

An image file is the media worker's padded u8 image, exactly 588 * H * W bytes (H x W patches), as the reference run's tests/images make them
(tools/vision/make_test_images.py: noise_544 39 x 39, noise_768 55 x 55, checker_770x1022 73 x 55, strip_42x42882 3 x 3,063,
tall_42x42882 1,533 x 3, each planned by the reference's image_processor.plan_image_grid; write the planned image's bytes to FILE.u8).

Settings: an engine of any build with this frame reader, started with the served settings or with --keep-gib 0; tokens file T.npy of at least
2,000 ids; no encoder needed. The run prints each answer. Pass line: every pixel request answered with the reason above (kind 'error') or
the refusal text; the text request after it runs ('stop' or 'length', tokens present) on the same socket; with --bad bytes or both the
engine closes the socket (EOFError on the next read) and a new connection serves the text request.
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine, SUBMIT, F_KEEP, F_LOGPROBS, F_PREFIX, load_npy_i32  # noqa: E402

F_IMAGES, F_PIXELS, F_PULL = 8, 32, 128
IMAGE_ID = 129264
PIXELS, PULL, CAPS = 0x07, 0x87, 0x88  # version 8: the front-end's image frame, the engine's ask for one, what the engine takes
VERSION_PULL = 8


class PullEngine(Engine):
    """A connection of version 8 (kVersionPull): the engine's kCaps after its second HELLO is read, and every kPull it sends while a frame
    is awaited is answered at once from `self.images[req_id]` (a list of (h, w, bytes)) with a kPixels frame, unless `self.answer` says
    otherwise: answer(req_id, k, bytes) returns the bytes to send, or None to send nothing (a front-end that never answers). Each kPull is
    recorded in `self.pulls` as (req_id, k)."""

    def __init__(self, path, version=VERSION_PULL):
        self.images, self.pulls, self.caps, self.answer = {}, [], None, None
        super().__init__(path, version)
        if version >= VERSION_PULL:
            t, p = Engine.frame(self)
            assert t == CAPS, t
            self.caps = struct.unpack('<IIQ', p[:16])  # max_images, 0, max_image_rows

    def frame(self):
        while True:
            t, p = Engine.frame(self)
            if t != PULL:
                return t, p
            rid, k, _ = struct.unpack('<QII', p[:16])
            self.pulls.append((rid, k))
            imgs = self.images.get(rid)
            if imgs is None:
                continue
            b = imgs[k][2]
            if self.answer is not None:
                b = self.answer(rid, k, b)
            if b is not None:
                self.send(PIXELS, struct.pack('<QII', rid, k, 0) + b)


def rows_of(h, w):
    return -(-h // 3) * (-(-w // 3) + 1) + 2


def pad8(n):
    return (n + 7) & ~7


def pixel_submit(e, session, text_ids, images, prefix=None, bad=None, max_new=8, top=0, gaps=None, tail=None, pull=False, keep=True):
    """images: [(h, w, bytes)]. The prompt is the text ids with each image's span of IMAGE_ID ids after them. pull: the frame carries the
    spans and grids only (kFlagPixelsPull, a PullEngine of version 8); the images are sent as the engine asks for them. keep: the
    session is kept after the request (F_KEEP)."""
    rid = e.next_id
    e.next_id += 1
    flags = (F_KEEP if keep else 0) | F_PIXELS | (F_IMAGES if bad == 'both' else 0) | (F_PREFIX if prefix else 0) | (F_LOGPROBS if top else 0) | (F_PULL if pull else 0)
    prompt = list(text_ids)
    spans = b''
    for i, (h, w, _) in enumerate(images):
        if gaps:  # text before image i (gaps[i] ids): the images sit apart instead of one after the other
            prompt += list(gaps[i])
        rows = rows_of(h, w) + (1 if bad == 'rows' else 0)
        spans += struct.pack('<IIQ', len(prompt), rows, 0x1234)
        prompt += [IMAGE_ID] * rows
    if tail:  # text ids after the last image: the engine refuses a span that ends at the prompt's end
        prompt += list(tail)
    hdr = struct.pack('<QQQQffIIIIIIII', rid, session, 0, 0, 0.0, 1.0, 0, max_new, flags, top, 0, 1, len(prompt), 0)
    px = struct.pack('<QII', prefix[0], prefix[1], 0) if prefix else b''
    grids = b''.join(struct.pack('<HH', h, w) for h, w, _ in images)
    grids += b'\0' * (pad8(len(grids)) - len(grids))
    data = b''
    for h, w, b in images:
        assert len(b) == 588 * h * w, (len(b), h, w)
        if not pull:
            data += b + b'\0' * (pad8(len(b)) - len(b))
    if pull:
        e.images[rid] = images
    if bad == 'bytes':
        data = data[:-1]
    body = hdr + px + struct.pack('<I', 1) + struct.pack('<%dI' % len(prompt), *prompt) + struct.pack('<I', len(images)) + spans + grids + data
    stage = getattr(e, 'lease_stage', None)
    if stage is not None:  # a protocol-9 front-end stages the request's lease right before its SUBMIT (enable_leases)
        stage(rid, len(body), pull)
    e.send(SUBMIT, body)
    return rid, top


STAGE, STAGE_FINAL = 0x08, 1
STAGED, STAGED_GRANTED, STAGED_CLOSED, STAGED_REFUSED = 0x89, 1, 3, 4
PULL_WINDOW_BYTES = 2 * 9216 * 588  # pull.h kWindowBytes: a pulling request's E


def enable_leases(e, f_bytes=4 << 20, w_bytes=0):
    """Protocol 9 (an engine with --leases): every pixel_submit on `e` first stages its lease's final size (kStage): F f_bytes, E the
    read's window for a pulling request or twice the frame for a whole one (the payload and the request's copy), W w_bytes (no workers
    here). A whole-frame SUBMIT is sent only once its lease is granted (the engine's reader reads it only within
    half its granted E); the frames read while it waits come back in their order, from `e.kept` when the caller keeps one (pull_serve_test's
    gather reads it first), else from e.frame(). A refused or closed lease raises
    RuntimeError and no SUBMIT goes. A pulling request's SUBMIT goes at once (the engine admits it once its lease is held)."""
    held = []
    read = e.frame  # the connection's own reader (a PullEngine answers each kPull inside it)

    def frame():
        return held.pop(0) if held else read()

    def stage(rid, frame_bytes, pull):
        ee = PULL_WINDOW_BYTES if pull else 2 * frame_bytes
        e.send(STAGE, struct.pack('<QQQQII', rid, f_bytes, ee, w_bytes, STAGE_FINAL, 0))
        if pull:
            return
        while True:
            t, p = read()
            kept = getattr(e, 'kept', None)
            (kept if isinstance(kept, list) else held).append((t, p))
            if t == STAGED and struct.unpack('<Q', p[:8])[0] == rid:
                st = struct.unpack('<I', p[32:36])[0]
                if st == STAGED_GRANTED:
                    return
                if st in (STAGED_CLOSED, STAGED_REFUSED):
                    raise RuntimeError('the lease of request %d was not granted (kStaged state %d): no SUBMIT' % (rid, st))
    e.lease_stage = stage
    e.frame = frame
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', action='append', required=True, help='FILE:HxW')
    ap.add_argument('--version', type=int, default=5)
    ap.add_argument('--prefix', action='store_true', help='send a SubmitPrefix block (epoch 0, 0 ids: a refused build is not reached)')
    ap.add_argument('--bad', choices=['rows', 'bytes', 'both'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    images = []
    for spec in a.image:
        f, hw = spec.rsplit(':', 1)
        h, w = (int(x) for x in hw.split('x'))
        images.append((h, w, open(f, 'rb').read()))
    e = Engine(a.socket, a.version)
    try:
        r = e.collect(pixel_submit(e, 1, T[:200], images, prefix=(0, 0) if a.prefix else None, bad=a.bad))
        print('pixel request: reason %s, error %r' % (r['reason'], r['error']))
    except EOFError:
        print('pixel request: the engine closed the connection (a malformed frame)')
        e = Engine(a.socket, a.version)
    t = e.run(2, T[:500], max_new=16)
    print('text request: reason %s, %d tokens' % (t['reason'], len(t['ids'])))
    ok = t['reason'] in ('stop', 'length') and t['ids']
    e.release(2)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
