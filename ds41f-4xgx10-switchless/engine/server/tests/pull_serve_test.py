#!/usr/bin/env python3
"""Pulled pixels (kFlagPixelsPull, protocol version 8) against a running engine, without the front-end. Each case prints PASS or FAIL lines;
the exit code is the number of failed lines (a case whose premise was not reached prints NOT REACHED and exits 100).

  python3 engine/server/tests/pull_serve_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 [--image F:HxW ...] [CASE]

  base        (the default) the same images sent whole and pulled give the same reply bit for bit; each image is asked for once; 600 small
              images in one request (--many); a frame of the wrong length ends its request in an error and the connection lives; a cancel
              and a dead connection end a request whose image never comes; a version-7 connection gets no kCaps and may not send the flag.
  The engine never waits for pixels on its main thread:
  besidebits  the encoder beside decode: four text decoders' replies with a late pulling request's images encoded beside them (STATS
              encode_beside_us_total; nothing in place) are those of the same four alone, ids and logprobs; the null control: the four
              alone twice repeat themselves.
  beside      two text requests decode; a TEXT prompt of the subject's token count is read beside them (the control), then a pulling
              request whose front-end answers each kPull 1 s late (--delay-s), both kept. The decoders lose to the image request's read at
              most the text control's loss (+ --tol) and their rate over the encoder's own measured time (no switching overhead granted;
              the strict bar printed as information); each subject's
              loss is against the decoders' rate alone in the 2 s before and after it (their rate drifts as their replies run on). Never
              silent longer than 1.5 x the gap. Their share of their rate during the read is printed (information,
              --min-share: a request's pixels arrive together within the byte window and its read is short, so the share can fall with
              no more work done). It fails on a build that stalls (the fault build's DSGB10_PULL_STALL_MS=400: each unit's 400 ms on the
              main thread is lost by the decoders and is in no allowance) and on a build whose read waits out each image's pixels with
              the decoders stopped (thousands of tokens lost against an allowance of about a hundred).
  beside-off  the same with interleaving off (an engine started with --no-interleave, or --exact): the decoders keep running while the
              pixels trickle (the request's images are encoded ahead, then it is read whole; no decoder stops for the pixel supply).
  phases      a pulling request read whole whose images come late (each --delay-s after its kPull) is read in two phases (its images
              encoded ahead, then the whole read) and replies exactly as the same request sent whole (pixels in the frame, read whole
              through go()): ids and logprobs. On an engine with interleaving off (--no-interleave or --exact) and on the served one
              with nobody decoding (the gap rule reads it whole).
  idle        on an engine with nobody decoding, a text request sent while a pulling request's image is held back starts at once (the
              engine's main thread never waits for that image); the pulling request's reply, once its image comes, equals its reply
              alone, bit for bit.
  view        a whole-frame image request admitted and read while a pulling request's second image is held back (its first encoded): both
              replies equal their replies alone, bit for bit (the pulling read's pieces set its images' view again after the other
              request's read changed it).
  hello       a HELLO of version 7 on a version-8 connection while its pulling request waits for an image: that request ends in an error
              naming the version change within seconds (it never waits for ever), and the connection serves a text request.
  timeout     a pulling request whose image never comes ends in an error naming --pull-timeout-s at that bound (--timeout-s, the engine's
              setting), nothing taken for that image while it waits and its rows given back (STATS image_numbers 0), and the connection
              serves a text request.
  quarter     --many images read in pieces beside a decoder: STATS image_numbers while it is read stays within a rank's quarters of
              its rows and one piece (its rows grow as encoded and go back behind the read; whole rows held up front would be 4x more).
  yield       a --yield-tokens (200,000) text prompt sent while a --many image request's pixels come --delay-s late
              each (the image request the front reader, waiting): its first token comes as alone (within --tol and 2 s), not after the
              image request's read (minutes). The image request must still be
              reading then and end only by the test's cancel; the bound adds what it encoded and read meanwhile (it reads first when a
              pixel lands): its encoder time from STATS and its rows at the text prompt's rate alone.
  yieldwait   on a fault build with --setenv DSGB10_YIELD_WAITS=200: the yielded prompt's first 200 begins answer Waits
              (as where the count and the pool disagree); meanwhile the image request stays the front and asks for its next images, then
              the prompt begins. Its host-side counterpart is interleave_test's yield_swaps check (a prompt is moved to the front only
              once its begin answered Began).
  base --save-ref F / --ref F: the three-image replies written by one build and compared bit for bit by another (an older build's against
              this one: the quarters held on each rank and exchanged at each piece are the same bytes).

The images are the media worker's padded u8 images as pixel_client.py takes them (588 * H * W bytes, FILE:HxW); the first --image is the
one repeated (the reference run's noise_544, 39 x 39 patches, 184 rows: 600 of them are 110,400 rows). Engine settings: the served ones with
the vision weights (a work area), --max-ctx above the many-image prompt, caches as served; beside-off adds --no-interleave (phases runs on
both: the served engine and one with --no-interleave, or --exact); timeout adds
--pull-timeout-s 5 (and the test --timeout-s 5). Every other case runs on the served settings as they are (--pull-timeout-s 120).
The negative control of the main-thread cases is their run against a build whose main thread waits for pixels: beside, beside-off, idle,
hello and timeout fail there; view passes there (that engine admits nobody while a read waits) and guards the view's restore of this build.
"""
import argparse
import heapq
import json
import os
import select
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import CANCEL, DONE, HELLO, TOKENS, Engine, bits, load_npy_i32  # noqa: E402
from pixel_client import PIXELS, PULL, PullEngine, enable_leases, pixel_submit, rows_of  # noqa: E402
from stats_test import NAMES, STATS, STATS_REQ  # noqa: E402
import notreached  # noqa: E402

WAIT = 0x86  # frontend_protocol.h kWait: (req_id, kind, seconds); kind 2 the pool (kWaitPool)

fails = 0
S = 0x70756c6c73760000  # 'pullsv': this test's sessions


class NotReached(Exception):
    pass


def case(ok, what):
    global fails
    print('%s %s' % ('PASS' if ok else 'FAIL', what))
    sys.stdout.flush()
    if not ok:
        fails += 1


def need(ok, what):
    print('%s %s' % ('ok  ' if ok else 'NOT REACHED', what))
    sys.stdout.flush()
    if not ok:
        raise NotReached(what)


def until_pull(e):
    """Frames until the engine's next kPull, which is not answered; returns (req_id, image)."""
    while True:
        t, p = Engine.frame(e)
        assert t != DONE, 'DONE before any kPull'
        if t == PULL:
            rid, k, _ = struct.unpack('<QII', p[:16])
            e.pulls.append((rid, k))
            return rid, k


class Front(PullEngine):
    """A front-end stand-in on one version-8 connection. Every send under one lock (a thread of its own answers late kPulls); a kPull is
    answered at once, held back while `hold(rid, k)` is true (until give(rid, k)), or `delay_s` late for the requests in `delayed`. Every
    kPull is logged with its time (`pull_t`); frames are read by the caller only (read(): a deadline instead of a blocking read)."""

    def __init__(self, path, version=8):
        self.lock, self.hl = threading.Lock(), threading.Lock()
        self.late, self.delayed, self.delay_s, self.hold, self.pull_t, self.given_t = [], set(), 0.0, None, {}, {}
        self.serial, self.serial_next = set(), {}  # requests answered one image at a time, each delay_s after the one before (a serial front)
        super().__init__(path, version)
        self.answer = self._answer
        threading.Thread(target=self._sender, daemon=True).start()

    def send(self, t, payload):
        with self.lock:
            Engine.send(self, t, payload)

    def _answer(self, rid, k, b):
        self.pull_t.setdefault((rid, k), time.time())
        if self.hold is not None and self.hold(rid, k):
            return None
        if rid in self.serial:  # one at a time: delay_s after the previous answer of this request, and at least delay_s after its ask
            with self.hl:
                due = max(time.time(), self.serial_next.get(rid, 0.0)) + self.delay_s
                self.serial_next[rid] = due
                heapq.heappush(self.late, (due, rid, k))
            return None
        if rid in self.delayed:
            with self.hl:
                heapq.heappush(self.late, (time.time() + self.delay_s, rid, k))
            return None
        return b

    def give(self, rid, k):
        self.send(PIXELS, struct.pack('<QII', rid, k, 0) + self.images[rid][k][2])
        self.given_t[(rid, k)] = time.time()

    def _sender(self):
        while True:
            time.sleep(0.005)
            due = []
            with self.hl:
                while self.late and self.late[0][0] <= time.time():
                    due.append(heapq.heappop(self.late))
            for _, rid, k in due:
                self.give(rid, k)

    def read(self, deadline):
        """The next frame, or None at the deadline (time.time()): it waits for the socket only between frames, never inside one. A kPull is
        answered here (as above) and returned like any other frame."""
        if len(self.buf) < 8:
            left = deadline - time.time()
            if left <= 0 or not select.select([self.s], [], [], left)[0]:
                return None
        t, p = Engine.frame(self)
        if t == PULL:
            rid, k, _ = struct.unpack('<QII', p[:16])
            self.pulls.append((rid, k))
            imgs = self.images.get(rid)
            if imgs is not None:
                b = self.answer(rid, k, imgs[k][2]) if self.answer is not None else imgs[k][2]
                if b is not None:
                    self.send(PIXELS, struct.pack('<QII', rid, k, 0) + b)
        return t, p


def stats(e):
    """One STATS frame (the engine publishes at most twice a second), as {name: value}; frames before it are kept for gather()."""
    time.sleep(0.6)
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = PullEngine.frame(e)
        if t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
        e.kept.append((t, p))


def gather(e, reqs, until=None, deadline_s=600, on_frame=None):
    """Reads frames until every request in `reqs` ((rid, top) pairs) has its DONE, `until(out)` is true, or the deadline passes. Returns
    {rid: {'ids', 'lp', 'reason', 'error', 't_first', 't_done', 't_tok': [(time, n)]}}; a request with no DONE has reason None."""
    out = getattr(e, 'out', {})
    e.out = out
    blank = lambda: {'ids': [], 'lp': [], 'reason': None, 'error': '', 't_first': None, 't_done': None, 't_tok': [], 'waits': []}
    for r in reqs:
        out.setdefault(r[0], blank())
    end = time.time() + deadline_s
    while not all(out[r[0]]['reason'] is not None for r in reqs) and not (until and until(out)):
        f = e.kept.pop(0) if getattr(e, 'kept', None) else e.read(min(end, time.time() + 0.05))
        if f is None:
            if time.time() >= end:
                break
            continue
        t, p = f
        now = time.time()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r >= 1:  # every request's frames are kept, those of requests this call does not name too (a later call reads them)
                o = out.setdefault(r, blank())
                o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                if fl & 1:
                    o['lp'] += struct.unpack('<%df' % n, p[16 + 4 * n:16 + 8 * n])
                o['t_tok'].append((now, n))
                if o['t_first'] is None:
                    o['t_first'] = now
        elif t == WAIT:
            r, kind, _ = struct.unpack('<QII', p[:16])
            if r >= 1:
                out.setdefault(r, blank())['waits'].append((now, kind))
        elif t == DONE:
            r, reason, _, cached, n_done, _, p_us, d_us, el, _ = struct.unpack('<QIIIIQQQII', p[:56])
            if r >= 1:
                out.setdefault(r, blank())
                out[r]['cached'], out[r]['prefill_us'] = cached, p_us  # the engine's own: positions reused, its prompt's read (DONE)
                out[r]['decode_us'], out[r]['completion'] = d_us, n_done  # ... its reply from its first token to its DONE, and its tokens
                REASONS = ['stop', 'length', 'cancelled', 'context', 'error', 'too_large', 'prefix_gone', 'refused', 'too_long', 'unavailable']
                out[r]['reason'] = REASONS[reason] if reason < len(REASONS) else str(reason)
                out[r]['error'] = p[len(p) - el:].decode(errors='replace')
                out[r]['t_done'] = now
        if on_frame:
            on_frame(t, p, now)
    return out


def pixel_rows(img):
    return rows_of(img[0], img[1])


def ended(o):
    return o['reason'] in ('stop', 'length')


def one(e, req, deadline_s=600):
    """gather() of one request: its result"""
    return gather(e, [req], deadline_s=deadline_s)[req[0]]


def connect(a):
    """Another front-end connection like the test's own: protocol 9 with its leases staged when the engine lends image memory
    (--leases refuses a protocol-8 front-end's images), else protocol 8"""
    c = PullEngine(a.socket, 9 if a.leases else 8)
    return enable_leases(c) if a.leases else c


def t_base(a, e, T, images):
    three = (images * 3)[:3]
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(3)]
    case(e.caps is not None and e.caps[0] == 600 and e.caps[2] >= 1, 'kCaps after the second HELLO: %s' % (e.caps,))

    # the same three images whole and pulled: the reply bit for bit (ids and logprobs), each image asked for once
    whole = e.collect(pixel_submit(e, 101, T[:200], three, max_new=48, top=1, gaps=gaps, tail=T[500:520]))
    n0 = len(e.pulls)
    pulled = e.collect(pixel_submit(e, 102, T[:200], three, max_new=48, top=1, gaps=gaps, tail=T[500:520], pull=True))
    asked = [k for _, k in e.pulls[n0:]]
    case(whole['reason'] in ('stop', 'length') and pulled['reason'] in ('stop', 'length'), 'both ran: %s / %s %s' % (whole['reason'], pulled['reason'], pulled['error']))
    case(bits('pulled vs whole', pulled, whole), 'the pulled request\'s reply is the whole frame\'s, bit for bit')
    if a.save_ref:
        json.dump({'whole': {'ids': whole['ids'], 'lp': whole['lp']}, 'pulled': {'ids': pulled['ids'], 'lp': pulled['lp']}}, open(a.save_ref, 'w'))
    if a.ref:
        ref = json.load(open(a.ref))
        case(bits('whole vs the reference', whole, ref['whole']) and bits('pulled vs the reference', pulled, ref['pulled']),
             'both replies equal the reference build\'s (%s), bit for bit: the quarters held and exchanged are the same bytes' % a.ref)
    case(sorted(asked) == [0, 1, 2], 'each image asked for once, in order: %s' % asked)
    e.release(101), e.release(102)

    # many small images in one request
    many = [images[0]] * a.many
    n0 = len(e.pulls)
    t0 = time.time()
    o = e.collect(pixel_submit(e, 103, T[:100], many, max_new=16, top=1, tail=T[500:520], pull=True))
    asked = [k for _, k in e.pulls[n0:]]
    case(o['reason'] in ('stop', 'length') and sorted(asked) == list(range(a.many)),
         '%d images in one request: %s in %.1f s (prompt %d), %d asks, each once' % (a.many, o['reason'], time.time() - t0, o['prompt'], len(asked)))
    e.release(103)

    # a frame one byte short: that request's DONE error; the connection lives
    e.answer = lambda rid, k, b: b[:-1]
    o = e.collect(pixel_submit(e, 104, T[:200], three, max_new=8, pull=True, tail=T[500:520]))
    e.answer = None
    case(o['reason'] == 'error' and 'grid takes' in (o.get('error') or ''), 'a frame of the wrong length: %s %r' % (o['reason'], o.get('error')))
    t = e.run(105, T[:300], max_new=8)
    case(t['reason'] in ('stop', 'length'), 'the connection lives: a text request after it %s' % t['reason'])
    e.release(104), e.release(105)

    # a cancel while the engine waits for an image (never answered): DONE cancelled within a slice or two
    e.answer = lambda rid, k, b: None
    req = pixel_submit(e, 106, T[:200], three, max_new=8, pull=True, tail=T[500:520])
    until_pull(e)
    t0 = time.time()
    e.send(CANCEL, struct.pack('<Q', req[0]))
    o = e.collect(req)
    e.answer = None
    case(o['reason'] == 'cancelled' and time.time() - t0 < 2.0, 'a cancel during the wait: %s in %.2f s' % (o['reason'], time.time() - t0))
    e.release(106)

    # a front-end that goes while the engine waits for an image: a new connection is served
    d = connect(a)
    d.answer = lambda rid, k, b: None
    pixel_submit(d, 107, T[:200], three, max_new=8, pull=True, tail=T[500:520])
    until_pull(d)
    d.s.shutdown(socket.SHUT_RDWR)
    d.s.close()
    t0 = time.time()
    n = connect(a)
    t = n.run(108, T[:300], max_new=8)
    case(t['reason'] in ('stop', 'length') and time.time() - t0 < 30, 'a dead connection during the wait: the next connection served in %.1f s' % (time.time() - t0))
    n.release(108)

    # a version-7 connection: no kCaps, and the flag closes the connection (malformed)
    v7 = Engine(a.socket, 7)
    try:
        v7.s.settimeout(1.0)
        got = v7.frame()
        case(False, 'a version-7 connection was sent a frame unasked: %s' % (got[0],))
    except (socket.timeout, TimeoutError):
        case(True, 'a version-7 connection is sent no kCaps')
    v7.s.settimeout(None)
    v7.images = {}
    try:
        pixel_submit(v7, 109, T[:200], three, max_new=8, pull=True, tail=T[500:520])
        v7.frame()
        case(False, 'the pull flag on version 7 was answered')
    except (EOFError, ConnectionResetError):
        case(True, 'the pull flag on version 7: the connection closes (malformed)')
    w = Engine(a.socket, 7)
    t = w.run(110, T[:300], max_new=8)
    case(t['reason'] in ('stop', 'length'), 'a version-7 front-end is served as before')
    w.release(110)


def t_beside(a, e, T, images, interleave):
    """Two text decoders, then a TEXT prompt of the subject's token count (the control), then a pulling request whose front-end answers each
    kPull --delay-s late. Judged by the acceptance rule: the decoders' tokens lost over the image request's read at most the text control's
    (1 + --tol) plus their rate over the encoder's own time (STATS encode_us_total), as image_ab_test judges. The share of their rate during
    the read and the longest silence are printed; the silence is judged (at most 1.5 x the gap, and at most the text control's longest
    silence (1 + --tol) and the most encoder time between two decode steps, STATS encode_gap_max_us), the share is information only: within
    the byte window the pixels of a request arrive together and its read is short, so the same work is a smaller share of a shorter
    read (e.g. 67 % over a 2.2 s read with about 100 tokens lost, where a 5.4 s read keeps 100 %)."""
    st = stats(e)
    need(st['il_on'] == (1 if interleave else 0), 'the engine reads with interleaving %s (STATS il_on %d)' % ('on' if interleave else 'off', st['il_on']))
    gap = st['il_gap_ms']
    dec = [e.submit(S + 1 + i, T[20000 + 20000 * i:20000 + 20000 * i + a.dec_prompt], max_new=a.dec_new, keep=False, stop=()) for i in range(2)]
    ids = [d[0] for d in dec]
    gather(e, dec, until=lambda o: all(o[r]['t_first'] for r in ids), deadline_s=300)
    need(all(e.out[r]['t_first'] for r in ids), 'both decoders decode')
    t_b = time.time()
    gather(e, dec, until=lambda o: time.time() - t_b >= a.base_s, deadline_s=a.base_s + 5)
    base = sum(n for r in ids for t, n in e.out[r]['t_tok'] if t >= t_b) / (time.time() - t_b)
    k = a.k
    imgs = [images[0]] * k
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(k)]
    n_subject = 200 + sum(len(g) for g in gaps) + k * pixel_rows(images[0]) + 20  # the image request's prompt (its spans' rows and the text)

    def rate(t0, t1):  # the decoders' tokens a second over [t0, t1)
        return sum(n for r in ids for t, n in e.out[r]['t_tok'] if t0 <= t < t1) / max(1e-3, t1 - t0)

    def window(t0, t1, base_k):  # the decoders' rate over [t0, t1), the tokens they lost to it against base_k, the longest silence
        made = sum(n for r in ids for t, n in e.out[r]['t_tok'] if t0 <= t < t1)
        silence = 0.0
        for r in ids:
            ts = [t0] + [t for t, _ in e.out[r]['t_tok'] if t0 <= t < t1] + [t1]
            silence = max(silence, max(b - a_ for a_, b in zip(ts, ts[1:])))
        return made / max(1e-3, t1 - t0), base_k * (t1 - t0) - made, silence

    # Each subject's "alone" rate is the decoders' rate in the 2 s just before it and the 2 s just after it, alone both times: their
    # tokens a second drift as their replies run on (the copy drafter's acceptance grows: e.g. 4.73 tokens a step in the first 8 s, 7.75 to
    # 9.75 later), so a rate read once at the start is too low for a later window (136 % "kept", -120 tokens "lost")
    # the control: a TEXT prompt of the subject's token count beside the same decoders (fresh ids: nothing of it is cached)
    tt0 = time.time()
    txt = e.submit(S + 8, T[100000:100000 + n_subject], max_new=8, keep=True, stop=())
    gather(e, [txt], until=lambda o: o[txt[0]]['t_first'] is not None or o[txt[0]]['reason'] is not None, deadline_s=300)
    tt1 = e.out[txt[0]]['t_first'] or time.time()
    gather(e, [txt], deadline_s=60)
    s0 = stats(e)  # before the alone window: a STATS read holds frames back, and gather stamps them when it reads them
    t_b2 = time.time()  # 2 s alone between the two reads: the text's after-window and the image's before-window
    gather(e, dec, until=lambda o: time.time() - t_b2 >= 2.0, deadline_s=7)
    t_b3 = time.time()
    r_before_txt, r_between = rate(tt0 - 2.0, tt0), rate(t_b2, t_b3)
    base_txt = (r_before_txt + r_between) / 2
    t_during, t_lost, t_sil = window(tt0, tt1, base_txt)
    # the subject, right after that window
    e.delay_s = a.delay_s
    t0 = time.time()
    req = pixel_submit(e, S + 9, T[:200], imgs, max_new=8, top=1, gaps=gaps, tail=T[600:620], pull=True)
    e.delayed.add(req[0])
    gather(e, [req], until=lambda o: o[req[0]]['t_first'] is not None or o[req[0]]['reason'] is not None, deadline_s=k * a.delay_s + 120)
    t1 = e.out[req[0]]['t_first'] or time.time()
    gather(e, [req], deadline_s=60)
    t_a0 = time.time()  # 2 s alone after it
    gather(e, dec, until=lambda o: time.time() - t_a0 >= 2.0, deadline_s=7)
    r_after = rate(t_a0, time.time())
    base_img = (r_between + r_after) / 2
    during, lost, silence = window(t0, t1, base_img)
    s1 = stats(e)  # after the alone window
    enc_s = (s1['encode_us_total'] - s0['encode_us_total']) / 1e6
    # the images encoded beside decode at their in-place time (STATS encode_equiv_us_total, the engine's cost model), as image_ab_test grants
    enc_s += (s1.get('encode_equiv_us_total', 0) - s0.get('encode_equiv_us_total', 0)) / 1e6
    for d in dec:
        e.send(CANCEL, struct.pack('<Q', d[0]))
    out = gather(e, dec + [req], deadline_s=300)
    o = out[req[0]]
    asked = sorted(k_ for r_, k_ in e.pulls if r_ == req[0])
    strict = max(0.0, t_lost) * (1 + a.tol)  # information: the text control's alone
    allow = strict + base_img * enc_s  # the text's and the encoder's own measured time; no switching overhead granted
    print('  decoders alone %.1f tok/s at the start; the text control (%d tokens, kept): alone around it %.1f (before %.1f, after %.1f), its read %.1f s, '
          '%.1f tok/s (%.0f %%), %.0f tokens lost, longest silence %.0f ms'
          % (base, n_subject, base_txt, r_before_txt, r_between, tt1 - tt0, t_during, 100 * t_during / max(1e-9, base_txt), t_lost, 1e3 * t_sil))
    print('  the image request (%d images %.1f s late each, %d tokens, kept): alone around it %.1f (after %.1f; before: the window after the text), its read %.1f s, %.1f tok/s (%.0f %%), '
          '%.0f tokens lost, longest silence %.0f ms (gap %d ms); the encoder %.2f s (STATS); allowed %.0f (information: the strict bar, the text\'s alone, %.0f)'
          % (k, a.delay_s, n_subject, base_img, r_after, t1 - t0, during, 100 * during / max(1e-9, base_img), lost, 1e3 * silence, gap, enc_s, allow, strict))
    case(ended(o) and asked == list(range(k)), 'the pulling request ran (%s %s), each image asked once' % (o['reason'], o['error']))
    # the premise: pixels were still arriving during its read: its last image's pixels were sent at least one delay after it was sent,
    # and before its first token
    last = max((t for (r_, _), t in e.given_t.items() if r_ == req[0]), default=0.0)
    need(t0 + a.delay_s <= last <= t1, 'its pixels trickled through its read (the last sent %.1f s after it, its first token %.1f s after it)'
         % (last - t0, t1 - t0))
    case(lost <= allow, 'the decoders lost %.0f tokens to the image request\'s read, at most the text control\'s %.0f (+%.0f %%) and their '
         'rate over the encoder\'s own %.2f s (allowed %.0f; no switching granted)' % (lost, t_lost, 100 * a.tol, enc_s, allow))
    print('  information: the decoders kept %.0f %% of their rate while the pixels trickled (--min-share: %.0f %%)' % (100 * during / max(1e-9, base_img),
                                                                                                                  100 * a.min_share))
    case(silence <= 1.5 * gap / 1e3, 'no decoder silent longer than 1.5 x the gap (%.0f ms, gap %d ms)' % (1e3 * silence, gap))
    # the same bar in time: the longest silence of the image request's read at most the text control's (1 + --tol) and the most encoder
    # time that ran between two of the decoders' steps (STATS encode_gap_max_us: one slot's encode, or a piece's images run as one
    # overlapped unit), not the whole encoder's: a wait inside a unit is silence no rule grants (a 400 ms stall, DSGB10_PULL_STALL_MS,
    # passes the tokens verdict at 741 ms of silence; 1.5 x the gap is 900 ms, and the text's 371 ms (+10 %) and the whole encoder's
    # 310 ms make 718). The most since the start is this request's only when nothing was encoded before it
    need(s0['encode_images_total'] == 0, 'no image encoded before the image request (STATS encode_images_total %d): the encoder\'s most '
         'between two steps is its own' % s0['encode_images_total'])
    gap_enc_s = s1['encode_gap_max_us'] / 1e6
    sil_allow = t_sil * (1 + a.tol) + gap_enc_s
    case(silence <= sil_allow, 'the decoders\' longest silence in the image request\'s read %.0f ms, at most the text control\'s %.0f ms (+%.0f %%) and '
         'the most encoder time between two of their steps %.0f ms (allowed %.0f ms; the whole encoder %.0f ms, information)'
         % (1e3 * silence, 1e3 * t_sil, 100 * a.tol, 1e3 * gap_enc_s, 1e3 * sil_allow, 1e3 * enc_s))


def t_phases(a, e, T, images):
    """The two phases of a whole read against the same request read whole with its pixels in the frame."""
    st = stats(e)
    three = (images * 3)[:3]
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(3)]
    whole = one(e, pixel_submit(e, S + 60, T[:200], three, max_new=48, top=1, gaps=gaps, tail=T[500:520]), 300)
    need(ended(whole), 'the request sent whole ran (%s)' % whole['reason'])
    e.release(S + 60)
    e.delay_s = a.delay_s
    req = pixel_submit(e, S + 61, T[:200], three, max_new=48, top=1, gaps=gaps, tail=T[500:520], pull=True)
    e.delayed.add(req[0])
    t0 = time.time()
    o = one(e, req, 300)
    took = (o['t_first'] or time.time()) - t0
    print('  interleaving %s; its first token %.1f s after it was sent (images %.1f s late each)' % ('on' if st['il_on'] else 'off', took, a.delay_s))
    need(took >= 2 * a.delay_s, 'its images came late (%.1f s >= %.1f s): its read went in two phases' % (took, 2 * a.delay_s))
    case(ended(o) and bits('two phases vs whole', o, whole), 'the images encoded ahead, then the whole read: the whole read\'s reply, bit for bit')
    e.release(S + 61)


def t_besidebits(a, e, T, images):
    """The encoder beside decode: four text decoders' replies, ids and logprobs, with a pulling
    request's --k images encoded beside them (late, --delay-s, so its read goes in pieces while they decode; max_new 1, so it never joins
    their batch), bit for bit those of the same four decoding alone. The null control first: the four alone twice repeat themselves.
    The premise: its images were encoded beside them (STATS encode_beside_us_total rises; nothing in place: encode_us_total does not)."""
    def four(sid):
        reqs = [e.submit(sid + i, T[40000 + 20000 * i:40000 + 20000 * i + a.dec_prompt], max_new=a.bits_new, n_top=1, keep=False, stop=())
                for i in range(4)]
        return reqs

    def run_four(sid):
        reqs = four(sid)
        out = gather(e, reqs, deadline_s=900)
        need(all(ended(out[r[0]]) for r in reqs), 'the four decoders ran (%s)' % [out[r[0]]['reason'] for r in reqs])
        return [out[r[0]] for r in reqs]

    alone = run_four(S + 70)
    again = run_four(S + 74)
    need(all(bits('control: alone, decoder %d' % (i + 1), again[i], alone[i]) for i in range(4)),
         'the null control: the four decoders alone repeat themselves bit for bit (else this engine cannot be judged so)')
    s0 = stats(e)
    dec = four(S + 80)
    ids = [d[0] for d in dec]
    gather(e, dec, until=lambda o: all(o[r]['t_first'] for r in ids), deadline_s=300)
    e.delay_s = a.delay_s
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(a.k)]
    req = pixel_submit(e, S + 89, T[:200], [images[0]] * a.k, max_new=1, top=1, gaps=gaps, tail=T[600:620], pull=True)
    e.delayed.add(req[0])
    o = gather(e, [req], deadline_s=a.k * a.delay_s + 300)[req[0]]
    late = [e.out[r]['reason'] is None for r in ids]
    out = gather(e, dec, deadline_s=900)
    s1 = stats(e)
    case(ended(o), 'the pulling request ran (%s %s)' % (o['reason'], o['error']))
    need(all(late), 'the four decoders were still decoding when its read ended (%s)' % late)
    beside_ms = (s1.get('encode_beside_us_total', 0) - s0.get('encode_beside_us_total', 0)) / 1e3
    inplace_ms = (s1['encode_us_total'] - s0['encode_us_total']) / 1e3
    case(beside_ms > 0 and inplace_ms == 0, 'its %d images were encoded beside the decoders (STATS: %.1f ms beside, %.1f ms in place)'
         % (a.k, beside_ms, inplace_ms))
    case(all(bits('beside vs alone, decoder %d' % (i + 1), out[ids[i]], alone[i]) for i in range(4)),
         'the four decoders\' replies with the images encoded beside them are those alone, bit for bit (ids and logprobs)')
    for r in [S + 80 + i for i in range(4)] + [S + 89]:
        e.release(r)


def t_freeze(a, e, T, images):
    """On a fault build started with --setenv DSGB10_VIT_FREEZE=rank:R,ms:M (M = 1000 x --freeze-s): rank R's
    encoder worker waits M ms before its first job while its peers' gathers spin on their green contexts. Main never waits on the encoder,
    so four decoders beside it do not notice: over the frozen window their rate stays within the encoder's measured slowdown of decode
    beside it (decode steps up to 6.9 % slower) and --tol of their rate
    alone, and their longest silence within twice their p99 alone + 0.1 s. The image request runs after (its own wait is the freeze)."""
    def rate_gaps(ids, t0, t1):
        n, gaps = 0, []
        for r in ids:
            last = None
            for (t, k) in e.out[r]['t_tok']:
                if t0 <= t < t1:
                    n += k
                    if last is not None:
                        gaps.append(t - last)
                    last = t
        gaps.sort()
        p99 = gaps[min(len(gaps) - 1, int(0.99 * len(gaps)))] if gaps else 0.0
        return n / max(1e-6, t1 - t0), p99, (gaps[-1] if gaps else 0.0)

    dec = [e.submit(S + 90 + i, T[40000 + 20000 * i:40000 + 20000 * i + a.dec_prompt], max_new=4000, keep=False, stop=()) for i in range(4)]
    ids = [d[0] for d in dec]
    gather(e, dec, until=lambda o: all(o[r]['t_first'] for r in ids), deadline_s=300)
    t0 = time.time()
    gather(e, dec, until=lambda o: time.time() - t0 >= 5.0, deadline_s=10)
    t1 = time.time()
    alone, p99_alone, _ = rate_gaps(ids, t0, t1)
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(a.k)]
    req = pixel_submit(e, S + 99, T[:200], [images[0]] * a.k, max_new=8, gaps=gaps, tail=T[600:620], pull=True)
    t2 = time.time()
    gather(e, dec + [req], until=lambda o: time.time() - t2 >= a.freeze_s, deadline_s=a.freeze_s + 5)
    t3 = time.time()
    during, _, longest = rate_gaps(ids, t2, t3)
    o = gather(e, [req], deadline_s=a.freeze_s + 300)[req[0]]
    for d in dec:
        e.send(CANCEL, struct.pack('<Q', d[0]))
    gather(e, dec, deadline_s=120)
    print('  decoders alone %.1f tok/s (p99 gap %.0f ms); over the %.1f s frozen window %.1f tok/s, longest silence %.0f ms' % (
        alone, 1e3 * p99_alone, t3 - t2, during, 1e3 * longest))
    case(during >= alone * (1 - 0.069 - a.tol), 'the decoders\' rate while an encoder worker is frozen: %.1f of %.1f tok/s (within decode steps up to 6.9 %% slower and --tol)'
         % (during, alone))
    case(longest <= 2 * p99_alone + 0.1, 'their longest silence then: %.0f ms (at most twice their p99 alone + 100 ms: %.0f ms)'
         % (1e3 * longest, 1e3 * (2 * p99_alone + 0.1)))
    case(ended(o), 'the image request ran after the freeze (%s %s)' % (o['reason'], o['error']))
    for r in [S + 90 + i for i in range(4)] + [S + 99]:
        e.release(r)


def t_slots(a, e, T, images):
    """The encoder's output slots: twelve of the smallest images in one pulling request, their pixels
    answered at once, beside one decoder that ends (cancelled) --slots-after-s after the last of them was asked for (or --slots-s after
    the request at the latest), so the read leaves the encoder beside decode (the read goes whole, or in place) with jobs queued and not
    copied out. The last image is asked for only once the ones before it were queued (the read's window moves as they are), so by then the
    request holds its lease and the work areas and its images are being encoded beside the decoder (a decoder cancelled after the first
    asks, while the request still waits for the work areas, leaves nothing encoded beside: NOT REACHED). Slots given in turn would hang
    every rank: the fifth job would wait for the first's copy, which the engine issues only after its drain of the worker. A job is queued
    only into a free slot and done jobs are copied out at every pass: the image request ends, and a text request after it."""
    st = stats(e)
    need(st['il_on'] == 1, 'the engine reads with interleaving on (STATS il_on %d)' % st['il_on'])
    dec = e.submit(S + 70, T[20000:20000 + a.dec_prompt], max_new=4000, keep=False, stop=())
    gather(e, [dec], until=lambda o: o[dec[0]]['t_first'] is not None, deadline_s=300)
    need(e.out[dec[0]]['t_first'] is not None, 'the decoder decodes')
    k = 12
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(k)]
    s0 = stats(e)
    req = pixel_submit(e, S + 71, T[:200], [images[0]] * k, max_new=8, top=1, gaps=gaps, tail=T[600:620], pull=True)
    t0 = time.time()
    asked = lambda: len({k_ for r_, k_ in e.pulls if r_ == req[0]})
    all_asked = [None]  # when its last image was asked for

    def decoder_ends(o):
        if o[req[0]]['reason'] is not None or time.time() - t0 >= a.slots_s:
            return True
        if all_asked[0] is None and asked() >= k:
            all_asked[0] = time.time()
        return all_asked[0] is not None and time.time() - all_asked[0] >= a.slots_after_s

    gather(e, [dec, req], until=decoder_ends, deadline_s=a.slots_s + 60)
    t_end = time.time()
    n_asked, first = asked(), e.out[req[0]]['t_first']
    e.send(CANCEL, struct.pack('<Q', dec[0]))
    out = gather(e, [dec, req], deadline_s=120)
    o = out[req[0]]
    s1 = stats(e)
    beside = s1.get('encode_beside_us_total', 0) - s0.get('encode_beside_us_total', 0)
    print('  the decoder cancelled %.2f s after the image request, %d of its %d images asked by then; its first token %s; the encoder beside '
          'decode %.1f ms (STATS)' % (t_end - t0, n_asked, k, '%.2f s after it' % (first - t0) if first else 'not yet then', beside / 1e3))
    need(first is None or first > t_end, 'the premise: the image request was still being read when its decoder ended')
    need(beside > 0, 'the premise: images of it were encoded beside decode (STATS encode_beside_us_total rose)')
    case(ended(o), 'the image request ended after its decoder did (%s %s): no rank waits for a copy' % (o['reason'], o['error']))
    t = one(e, e.submit(S + 72, T[5000:5100], max_new=8, keep=False, stop=()), deadline_s=120)
    case(ended(t), 'a text request after it runs (%s %s)' % (t['reason'], t['error']))
    for r in (S + 70, S + 71, S + 72):
        e.release(r)


def t_quarter(a, e, T, images):
    """600 images read in pieces beside a decoder: the store holds at most a rank's quarters of the rows ahead of the read."""
    PER = 819  # a rank's quarters of image rows in a store number (img_rows.h)
    dec = e.submit(S + 70, T[20000:23000], max_new=a.dec_new, keep=False, stop=())
    gather(e, [dec], until=lambda o: o[dec[0]]['t_first'] is not None, deadline_s=300)
    many = [images[0]] * a.many
    rows = a.many * pixel_rows(images[0])
    req = pixel_submit(e, S + 71, T[:100], many, max_new=8, top=1, tail=T[500:520], pull=True)
    samples = []
    while True:
        o = gather(e, [req], until=lambda o: o[req[0]]['t_first'] is not None or o[req[0]]['reason'] is not None, deadline_s=0.7)[req[0]]
        if o['t_first'] is not None or o['reason'] is not None:
            break
        samples.append(stats(e)['image_numbers'])
    e.send(CANCEL, struct.pack('<Q', dec[0]))
    o = gather(e, [req, dec], deadline_s=300)[req[0]]
    bound = -(-rows // PER) + -(-16384 // PER)
    print('  %d images, %d rows: image_numbers during the read %s (peak %d; all its quarters %d numbers; whole rows would be %d)'
          % (a.many, rows, samples[:20], max(samples or [0]), -(-rows // PER), -(-rows // 204)))
    case(ended(o), 'the request ran (%s %s)' % (o['reason'], o['error']))
    case(len(samples) >= 3 and max(samples) <= bound,
         'its rows grow as encoded and go back behind the read: at most %d numbers a rank (peak %d)' % (bound, max(samples or [0])))
    case(stats(e)['image_numbers'] == 0, 'image_numbers 0 after it')
    e.release(S + 71)


def t_yield(a, e, T, images):
    """A long text prompt sent while a many-image request's pixels trickle starts as if alone."""
    text = [T[i % len(T)] for i in range(a.yield_tokens)]
    alone = one(e, e.submit(S + 80, text, max_new=8, keep=False, stop=()), 1800)
    need(ended(alone), 'the text prompt alone ran (%s)' % alone['reason'])
    many = [images[0]] * a.many
    e.delay_s = a.delay_s
    req = pixel_submit(e, S + 81, T[:100], many, max_new=8, top=1, tail=T[500:520], pull=True)
    e.delayed.add(req[0])
    gather(e, [req], until=lambda o: len([1 for (r, _) in e.pull_t if r == req[0]]) >= 2, deadline_s=120)
    need(len([1 for (r, _) in e.pull_t if r == req[0]]) >= 2, 'the image request reads, its pixels %.1f s late each' % a.delay_s)
    s0 = stats(e)
    t0 = time.time()
    txt = e.submit(S + 82, text, max_new=8, keep=False, stop=())
    o = gather(e, [txt], until=lambda o: o[txt[0]]['t_first'] is not None or o[txt[0]]['reason'] is not None, deadline_s=1800)[txt[0]]
    took = (o['t_first'] or time.time()) - t0
    w = e.out[req[0]]
    img_live = w['reason'] is None and w['t_first'] is None  # still reading: neither ended (an error, a timeout) nor at its first token
    s1 = stats(e)
    # the image request reads first whenever a pixel lands (the second reader): its encoder time and its rows' read
    # during the text prompt's read are added to the bound (its rows at the text prompt's own rate alone)
    alone_s = alone['prefill_us'] / 1e6
    enc_s = (s1['encode_us_total'] - s0['encode_us_total']) / 1e6
    w_imgs = s1['encode_images_total'] - s0['encode_images_total']
    w_rows_s = w_imgs * pixel_rows(images[0]) * alone_s / a.yield_tokens
    bound = alone_s * (1 + a.tol) + 2.0 + enc_s + w_rows_s
    print('  the text prompt of %d tokens: its read alone %.1f s; beside the trickling image request its first token after %.1f s (bound %.1f s: '
          'the image request encoded %d images in %.1f s meanwhile, ~%.1f s of their rows; image request %s)'
          % (a.yield_tokens, alone_s, took, bound, w_imgs, enc_s, w_rows_s, 'still reading' if img_live else 'ended or done (%s)' % w['reason']))
    case(o['t_first'] is not None and took <= bound and img_live,
         'the text prompt started as if alone (%.1f s against %.1f s alone, bound %.1f s; the image request still reading)' % (took, alone_s, bound))
    e.send(CANCEL, struct.pack('<Q', req[0]))
    gather(e, [req, txt], deadline_s=600)
    case(w['reason'] == 'cancelled', 'the image request lived until it was cancelled (%s %r)' % (w['reason'], w['error']))
    e.release(S + 81)


def t_yieldwait(a, e, T, images):
    """On a fault build started with --setenv DSGB10_YIELD_WAITS=200: the first 200 begins of a prompt that yields answer
    Waits (each retried 50 ms later while the image request waits: some 10 s or more). The waiting image request must stay the front and read on (each pixel that lands is encoded, the next asked for) while the
    prompt waits; then the prompt begins and starts within the yield's bound. A prompt moved to the front before its begin would leave the
    image request with nothing to read or end it while that begin waits (interleave_test's yield_swaps check, on the host)."""
    text = [T[i % len(T)] for i in range(a.yield_tokens)]
    many = [images[0]] * a.many
    e.delay_s = a.delay_s
    req = pixel_submit(e, S + 85, T[:100], many, max_new=8, top=1, tail=T[500:520], pull=True)
    e.delayed.add(req[0])
    gather(e, [req], until=lambda o: len([1 for (r, _) in e.pull_t if r == req[0]]) >= 2, deadline_s=120)
    need(len([1 for (r, _) in e.pull_t if r == req[0]]) >= 2, 'the image request reads, its pixels %.1f s late each' % a.delay_s)
    txt = e.submit(S + 86, text, max_new=8, keep=False, stop=())
    o = gather(e, [txt], until=lambda o: o[txt[0]]['t_first'] is not None or o[txt[0]]['reason'] is not None, deadline_s=1800)[txt[0]]
    # its wait: from the note that it waits for the pool (kind 2, said once) to the frame that clears it at its begin (kind 0)
    t_a = next((t for t, k in o['waits'] if k == 2), None)
    t_b = next((t for t, k in o['waits'] if k == 0 and t_a is not None and t >= t_a), None)
    need(t_a is not None and t_b is not None and t_b - t_a >= 2.0,
         'the fault fired: the text prompt waited for the pool before its begin (DSGB10_YIELD_WAITS; notes %s)' % [(round(t - o['waits'][0][0], 1), k) for t, k in o['waits']])
    asked = sorted(t for (r, _), t in e.pull_t.items() if r == req[0] and t_a <= t <= t_b)
    w = e.out[req[0]]
    print('  the text prompt waited %.1f s for its begin; the image request asked for %d images meanwhile (pixels %.1f s late)'
          % (t_b - t_a, len(asked), a.delay_s))
    case(len(asked) >= max(1, int((t_b - t_a) / max(a.delay_s, 0.1) / 2)),
         'while the yielded prompt\'s begin waited, the image request stayed the front and read on (%d images asked for in %.1f s)' % (len(asked), t_b - t_a))
    case(o['t_first'] is not None, 'the text prompt began once its begin no longer waited, and ran to its first token')
    case(w['reason'] is None, 'the image request was still reading (not ended) when the text prompt started (%s)' % w['reason'])
    e.send(CANCEL, struct.pack('<Q', req[0]))
    gather(e, [req, txt], deadline_s=600)
    case(w['reason'] == 'cancelled', 'the image request lived until it was cancelled (%s %r)' % (w['reason'], w['error']))
    e.release(S + 85)


def t_idle(a, e, T, images):
    """Nobody decodes; a pulling request's first image is held back; a text request sent meanwhile starts at once."""
    three = (images * 3)[:3]
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(3)]
    alone = one(e, pixel_submit(e, S + 20, T[:200], three, max_new=24, top=1, gaps=gaps, tail=T[500:520], pull=True), 300)
    need(ended(alone), 'the pulling request alone ran (%s)' % alone['reason'])
    e.release(S + 20)
    held = {}
    e.hold = lambda rid, k: rid == held.get('rid') and k == 0 and not held.get('given')
    req = pixel_submit(e, S + 21, T[:200], three, max_new=24, top=1, gaps=gaps, tail=T[500:520], pull=True)
    held['rid'] = req[0]
    gather(e, [req], until=lambda o: (req[0], 0) in e.pull_t, deadline_s=120)
    need((req[0], 0) in e.pull_t, 'its first image was asked for (and is held back)')
    t0 = time.time()
    txt = e.submit(S + 22, T[1000:1300], max_new=8, keep=False)
    t = one(e, txt, a.idle_s + 30)
    case(t['t_first'] is not None and t['t_first'] - t0 <= a.idle_s,
         'a text request sent while the image is held back starts at once (first token %s s after it was sent; at most %.0f s)'
         % ('%.1f' % (t['t_first'] - t0) if t['t_first'] else 'never in %.0f' % (a.idle_s + 30), a.idle_s))
    held['given'] = True
    e.give(req[0], 0)
    o = one(e, req, 300)
    case(ended(o) and bits('held back vs alone', o, alone), 'the pulling request, once its image came, replied as alone, bit for bit')
    e.release(S + 21)


def t_view(a, e, T, images):
    """A whole-frame image request admitted and read while a pulling request's second image is held back (its first encoded)."""
    three = (images * 3)[:3]
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(3)]
    img1 = [images[-1]]
    p_alone = one(e, pixel_submit(e, S + 30, T[:200], three, max_new=24, top=1, gaps=gaps, tail=T[500:520], pull=True), 300)
    b_alone = one(e, pixel_submit(e, S + 31, T[2000:2150], img1, max_new=24, top=1, tail=T[2500:2520]), 300)
    need(ended(p_alone) and ended(b_alone), 'both ran alone (%s, %s)' % (p_alone['reason'], b_alone['reason']))
    e.release(S + 30), e.release(S + 31)
    held = {}
    e.hold = lambda rid, k: rid == held.get('rid') and k >= 1 and not held.get('given')
    s0 = stats(e)
    req = pixel_submit(e, S + 32, T[:200], three, max_new=24, top=1, gaps=gaps, tail=T[500:520], pull=True)
    held['rid'] = req[0]
    # its first image encoded (STATS encode_images_total; the window asks for all three at once when they are small, so the asks no longer
    # say it): from then on the read is pending at image 2, held back
    end = time.time() + 120
    enc = 0
    while time.time() < end:
        gather(e, [req], until=lambda o: True, deadline_s=1)
        enc = stats(e)['encode_images_total'] - s0['encode_images_total']
        if enc >= 1:
            break
    need(enc == 1 and (req[0], 1) in e.pull_t, 'its first image encoded (%d) and its second asked for and held back' % enc)
    ob = one(e, pixel_submit(e, S + 33, T[2000:2150], img1, max_new=24, top=1, tail=T[2500:2520]), 120)
    case(ended(ob) and bits('whole beside a held read', ob, b_alone), 'the whole-frame request read while the other\'s image was held back: as alone, bit for bit')
    held['given'] = True
    e.give(req[0], 1), e.give(req[0], 2)
    o = one(e, req, 300)
    case(ended(o) and bits('pulled after another read', o, p_alone), 'the pulling request after another image request read between its units: as alone, bit for bit')
    e.release(S + 32), e.release(S + 33)


def t_hello(a, e, T, images):
    """A HELLO of version 7 while a pulling request waits for its first image."""
    three = (images * 3)[:3]
    e.hold = lambda rid, k: True
    req = pixel_submit(e, S + 40, T[:200], three, max_new=8, pull=True, tail=T[500:520])
    gather(e, [req], until=lambda o: (req[0], 0) in e.pull_t, deadline_s=120)
    need((req[0], 0) in e.pull_t, 'its first image was asked for (and is never sent)')
    t0 = time.time()
    e.send(HELLO, struct.pack('<II', 7, 0))
    o = one(e, req, a.hello_s)
    case(o['reason'] == 'error' and 'version' in o['error'] and time.time() - t0 <= a.hello_s,
         'a HELLO of version 7 ends the waiting pulling request: %s %r in %.1f s' % (o['reason'], o['error'], time.time() - t0))
    e.hold = None
    t = one(e, e.submit(S + 41, T[:300], max_new=8, keep=False), 120)
    case(ended(t), 'the connection serves a text request after it (%s)' % t['reason'])


def t_timeout(a, e, T, images):
    """A pulling request whose image never comes ends at --pull-timeout-s."""
    three = (images * 3)[:3]
    e.hold = lambda rid, k: True
    t0 = time.time()
    req = pixel_submit(e, S + 50, T[:200], three, max_new=8, pull=True, tail=T[500:520])
    gather(e, [req], until=lambda o: (req[0], 0) in e.pull_t, deadline_s=60)
    held = stats(e)['image_numbers']
    case(held == 0, 'while its first image never comes, nothing is taken for it (image_numbers %d)' % held)
    o = one(e, req, a.timeout_s + 30)
    took = (o['t_done'] or time.time()) - t0
    case(o['reason'] == 'error' and 'did not arrive within' in o['error'] and a.timeout_s - 1 <= took <= a.timeout_s + 15,
         'an image that never comes ends its request at --pull-timeout-s %.0f: %s %r after %.1f s' % (a.timeout_s, o['reason'], o['error'], took))
    e.hold = None
    st = stats(e)
    case(st['image_numbers'] == 0, 'its rows went back to the store (image_numbers %d)' % st['image_numbers'])
    t = one(e, e.submit(S + 51, T[:300], max_new=8, keep=False), 120)
    case(ended(t), 'the connection serves a text request after it (%s)' % t['reason'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', action='append', required=True, help='FILE:HxW')
    ap.add_argument('--many', type=int, default=600, help='base: the images of the many-image request')
    ap.add_argument('--k', type=int, default=8, help='beside: the pulling request\'s images')
    ap.add_argument('--slots-s', type=float, default=30.0, help='slots: the decoder is cancelled this long after the image request at the latest')
    ap.add_argument('--slots-after-s', type=float, default=0.5, help='slots: the decoder is cancelled this long after the request\'s last image was asked for')
    ap.add_argument('--freeze-s', type=float, default=10.0, help='freeze: the encoder worker\'s freeze (DSGB10_VIT_FREEZE ms / 1000)')
    ap.add_argument('--delay-s', type=float, default=1.0, help='beside: how late each kPull is answered')
    ap.add_argument('--dec-prompt', type=int, default=3000, help='beside: each decoder\'s prompt tokens')
    ap.add_argument('--dec-new', type=int, default=4000, help='beside: each decoder\'s max_new (cancelled at the end)')
    ap.add_argument('--base-s', type=float, default=8.0, help='beside: the decoders\' rate alone is read over this long')
    ap.add_argument('--min-share', type=float, default=0.75, help='beside: a bar for the share of their rate during the read (information)')
    ap.add_argument('--idle-s', type=float, default=10.0, help='idle: the text request\'s first token, at most this after it is sent')
    ap.add_argument('--hello-s', type=float, default=10.0, help='hello: the pulling request ends within this')
    ap.add_argument('--timeout-s', type=float, default=120.0, help='timeout: the engine\'s --pull-timeout-s')
    ap.add_argument('--save-ref', help='base: write the three-image replies (ids, logprobs) to this file (a reference from another build)')
    ap.add_argument('--ref', help='base: compare the three-image replies with this file, bit for bit (the quarters held and exchanged are the same bytes)')
    ap.add_argument('--bits-new', type=int, default=1500, help='besidebits: each decoder\'s tokens (they decode through the image request\'s read)')
    ap.add_argument('--yield-tokens', type=int, default=200000, help='yield: the text prompt\'s tokens')
    ap.add_argument('--tol', type=float, default=0.10, help='yield: its first token at most this much later than alone (and 2 s); beside: the text control\'s loss tolerance')
    ap.add_argument('--leases', action='store_true', help='protocol 9 against an engine with --leases: each image request stages its lease first')
    ap.add_argument('--engine-log', default=notreached.default_log('pull_serve_test'), help='rank 0\'s engine log, kept when NOT REACHED')
    ap.add_argument('case', nargs='?', default='base', choices=['base', 'beside', 'beside-off', 'besidebits', 'freeze', 'slots', 'phases', 'quarter', 'yield', 'yieldwait', 'idle', 'view', 'hello', 'timeout'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    images = []
    for spec in a.image:
        f, hw = spec.rsplit(':', 1)
        h, w = (int(x) for x in hw.split('x'))
        images.append((h, w, open(f, 'rb').read()))
    e = Front(a.socket, 9 if a.leases else 8)
    if a.leases:  # protocol 9: every image request stages its lease first (pixel_client.enable_leases)
        enable_leases(e)
    e.kept = []
    try:
        if a.case == 'base':
            t_base(a, e, T, images)
        elif a.case in ('beside', 'beside-off'):
            t_beside(a, e, T, images, a.case == 'beside')
        else:
            {'phases': t_phases, 'besidebits': t_besidebits, 'freeze': t_freeze, 'slots': t_slots, 'quarter': t_quarter, 'yield': t_yield, 'yieldwait': t_yieldwait, 'idle': t_idle, 'view': t_view, 'hello': t_hello, 'timeout': t_timeout}[a.case](a, e, T, images)
    except NotReached as x:
        notreached.keep('pull_serve_test', a.engine_log, sorted(getattr(e, 'out', {}).keys()))
        print('pull_serve_test %s: NOT REACHED (%s)' % (a.case, x))
        sys.exit(100)
    print('pull_serve_test %s: %s' % (a.case, 'PASS' if fails == 0 else '%d FAILED' % fails))
    sys.exit(fails)


if __name__ == '__main__':
    main()
