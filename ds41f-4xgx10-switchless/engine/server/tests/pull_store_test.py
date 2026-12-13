#!/usr/bin/env python3
"""A pulling request's image rows in the store (protocol version 8, kFlagPixelsPull), through rank 0's socket without the front-end.
Each subcommand exits 0 on pass, 1 on a failure, 2 when the run did not reach the path it tests.

The engine's start floor holds one conversation of --max-ctx and one request of --max-image-rows together (main.cpp), so a store is
never so small that one text request keeps an image request out: the cases that need a full store fill it with several requests or
kept conversations, on an engine started with a small --max-ctx and a pool just above that floor, and read STATS to see that the
store is full before they go on (NOT REACHED with the numbers when it is not).

  wait      A pulling request the store cannot give room now WAITS (kWait) and starts once running requests that hold the room end: text
            runners, each sized from STATS, are added until the room left (free and unreserved, and idle lines' and stored conversations,
            which give way; not the runners' bookmarks, which do not) is under what the giant needs to
            go on (its own conversation and its first image's rows: its rows grow image by image and go back behind its read), the
            giant is sent, and the runners are cancelled once it waits. Then kept conversations are added until the store cannot hold them
            beside the room the engine keeps between requests (STATS conv_on_disk > 0: they went to the SSD tier for it), and a second giant
            runs beside them; none of them is lost (conv_on_disk does not fall). Kept conversations never leave less free than a giant needs
            to go on: that room (max(256 MiB, 1/16 of the pool), serve.cpp Server()) is above any giant's (e.g. 24 kept, 0 in
            memory, 23 on the SSD, 15 free against a giant's 4). Neither giant is refused; STATS image_numbers is 0 after both. The count
            cannot see every number the engine gives (a lent prefill set gives way first): a giant that begins without waiting is cancelled
            and one more runner (--runner / 2 tokens) is added before the next, up to --runners-max. When a premise is NOT REACHED rank 0's
            engine log is kept beside the test's output (--engine-log) and the giants' and runners' lines are printed (notreached.py).
  readagain A pulling request's rows are freed at its read's end (STATS image_numbers 0 at its first token), and when it loses its state
            and is read again it pulls its images again (a second kPull of image 1); its reply equals its alone run, ids and logprobs. The
            one way a request in flight loses its state on this engine is the crossing: its prompt ends --before positions short of the
            1,048,576-position window and its reply goes past it, so it goes on at the next factor in a session of its own, read again
            from position 0 (serve.cpp cross()). A full store cannot do it: a line with a request in flight is never another request's
            (reclaim::idle_for_taker), so no request loses its line to pool pressure. About four reads of 1M positions (its alone run
            and itself, each read twice): some 20 minutes.
  followup  A kept conversation's second turn whose restart is past every image (the first turn's images, its reply, a question) takes
            no image rows (STATS image_numbers stays 0), sends no kPull and evicts nothing (conversations in memory and on the SSD).
  newest    A kept conversation's second turn with one new image, its restart past every image of the first turn, takes
            the rows of that image only: STATS image_numbers while its read waits for that image (held back by the test, a text
            decoder running beside so the engine publishes) is at most that image's numbers (0: rows are taken when the image
            is encoded), never the conversation's (--images 40 of 184 rows: 10 numbers against 1, a rank's quarters); it asks for that
            image only.
  standstill A --many image pulling request (each pixel --pixel-delay-s late, so it is mid-read)
            and text decoders that fill the store with short horizons (--grow-ahead 1024; --runners-max of them, 1 for the one-decoder
            arm): the giant must read on to its first token within --deadline-s and never wait for the store's room once the decoders
            run (its rows' allowance), with or without a disk tier (STATS disk_cap_bytes names the arm). The defect it guards against: its
            next image's rows and the decoders' extensions wait for each other until a cancel (with several decoders and a disk tier a park
            breaks it; with one decoder or no disk tier nothing does). Premise, the same on every build: a decoder heard that its reservation
            cannot grow (kWait pool) while the giant was still reading (NOT REACHED when the store never ran out). STATS park_total is
            printed, not judged.
  overcap   A request whose images take more rows than the engine's --max-image-rows (kCaps says it) ends DONE refused, and the
            connection serves the next request.

The images are the media worker's padded u8 images (588 * H * W bytes, FILE:HxW as pixel_client.py takes them; the reference run's
noise_544 is 39 x 39 patches, 184 rows). Engine settings (MAXCTX=N engine-test.sh BIN "SETTINGS" pull_store_test.py ...), each with the
vision weights. The image encoder's work area (two areas for two images in flight: three groups, 192 numbers, 534 MiB on rank 0) is
taken from the pool AFTER the start floor
is checked, and the Engram cache takes every whole group the pool can lend beyond one --max-ctx conversation (and by default never gives
it back), so a pool sized for the KV store alone leaves the encoder no work area or a KV store of some 64 numbers whatever its size
(every image request 'unavailable', a twin's turn 2 refused). The start floor counts the work areas, so the
Engram cache gets min(its size, max_total_groups(pool, whole + the image term) - 3) groups: with --engram-cache-mib 1 one group where
that room is 1 or more, none where it is 0. So every pool below is the KV store wanted + the work area's 192 + 64 for each Engram group
(wait, standstill: 1; the one-decoder arm: 0); every image case first needs STATS tenant_groups_3 > 0, and STATS pool_numbers is
the KV store. KV stores just above the floor (one --max-ctx line of 131,072 positions, 42 numbers, and the --max-image-rows request;
5 numbers per 16,384 positions):
  wait:      MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1114112 --engram-cache-mib 1 --max-image-rows 8000 --disk-gib 64 --keep-gib 0
             --disk-tag pullst" (KV 84 numbers against a floor of 42 + 10; the giant 40 images of 184 rows, 9 numbers of a rank's quarters
             and its prompt's 3)
  readagain, followup, newest: the served settings (--max-ctx 4194304 with extend on: STATS extend 1; a store of thousands of numbers,
             the SSD tier)
  standstill: MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1677722 --engram-cache-mib 1 --max-image-rows 110400 --grow-ahead 1024
             --kv-split off --disk-gib 64 --keep-gib 0 --disk-tag pullst" (KV 256 numbers; the giant's 600 images, 2 s late each);
             the no-disk arm: the same with --disk-gib 0 (engine-test.sh needs a --disk-tag: "--disk-gib 0 --keep-gib 0 --disk-tag pullst");
             the one-decoder arm read in pieces: the test's --decoders-first --runners-max 1 --runner 125000
             --runner-new 6000 --many 347 (63,848 rows, above whole_rows) on MAXCTX=131072 "--slots 4 --big-slots 0 --pool-tokens 1048576
             --engram-cache-mib 1 --max-image-rows 63848 --grow-ahead 1024 --kv-split off --disk-gib 64 --keep-gib 0 --disk-tag pullst"
             (a store of 320 numbers, the start floor's least for the three-group work area (two images in flight) beside one
             conversation and 78 numbers of image rows (rules::tenant_floor_numbers): KV 128, the Engram cache none; the decoder's window
             bookmarks take what one decoder of 41 and the giant's 78 leave, 9)
  overcap:   "--max-image-rows 1000"

  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 wait
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 --images 4 readagain
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 followup
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 newest
  python3 engine/server/tests/pull_store_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 overcap
"""
import argparse
import os
import struct
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_test  # noqa: E402
from serve_test import DONE, TOKENS, load_npy_i32  # noqa: E402
from pixel_client import PIXELS, PullEngine, pixel_submit, rows_of  # noqa: E402
from stats_test import NAMES, STATS, STATS_REQ  # noqa: E402
import notreached  # noqa: E402

# the DONE reasons of a connection of version 7 and newer (frontend_protocol.h DoneReason)
if len(serve_test.REASONS) == 7:
    serve_test.REASONS += ['refused', 'too_long', 'unavailable']
WAIT = 0x86
PER_NUMBER = 819  # image rows a store number holds on a rank: its quarter of each (img_rows.h)
S0 = 0x70756c6c73740000  # 'pullst'
fails = 0
watch = []  # the requests whose engine lines are printed when a premise is NOT REACHED (notreached.keep)


class NotReached(Exception):
    pass


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def need(cond, what):
    print('  %s: %s' % ('ok' if cond else 'NOT REACHED', what))
    sys.stdout.flush()
    if not cond:
        raise NotReached(what)


class Conn(PullEngine):
    """One connection (version 8, or 9 for an engine with --leases): kPulls answered as PullEngine answers them; STATS asked on it, the
    frames that come before its answer kept for the next frame() calls; every frame seen is logged with its time (`log`: (t, type, payload))."""

    def __init__(self, path, version=8):
        self.q, self.log = deque(), []
        super().__init__(path, version)

    def frame(self):
        if self.q:
            return self.q.popleft()
        t, p = PullEngine.frame(self)
        self.log.append((time.time(), t, p))
        return t, p

    def stats(self):
        time.sleep(0.6)  # the engine publishes at most twice a second
        self.send(STATS_REQ, struct.pack('<II', 0, 0))
        while True:
            t, p = PullEngine.frame(self)
            self.log.append((time.time(), t, p))
            if t == STATS:
                n = struct.unpack('<II', p[:8])[1]
                return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
            self.q.append((t, p))

    def pulls_of(self, rid):
        return [k for r, k in self.pulls if r == rid]


def run_many(e, reqs, on_tokens=None, until=None, until_first=False):
    """Collects several requests at once: {rid: {'ids', 'lp', 'reason', 'error', 't_first', 't_done', 'waits'}}, until each ended, or
    `until(out)` is true, or (until_first) each has its first token. A request's results carry over from an earlier call on the same
    connection (e.res)."""
    res = e.__dict__.setdefault('res', {})
    for r in reqs:
        res.setdefault(r[0], {'ids': [], 'lp': [], 'reason': None, 'error': '', 't_first': None, 't_done': None, 'waits': []})
    out = {r[0]: res[r[0]] for r in reqs}
    while any(o['reason'] is None for o in out.values()):
        if until is not None and until(out):
            break
        if until_first and all(o['t_first'] is not None or o['reason'] is not None for o in out.values()):
            break
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r in res:  # any request this connection collects, in this call or not
                o = res[r]
                o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                if fl & 1:
                    o['lp'] += struct.unpack('<%df' % n, p[16 + 4 * n:16 + 8 * n])
                if o['t_first'] is None:
                    o['t_first'] = time.time()
                    if on_tokens:
                        on_tokens(r)
        elif t == WAIT:
            r, kind, secs = struct.unpack('<QII', p[:16])
            if r in res:
                res[r]['waits'].append(kind)
                res[r].setdefault('wait_t', []).append(time.time())
        elif t == DONE:
            r, reason, _, _, _, _, _, _, el, _ = struct.unpack('<QIIIIQQQII', p[:56])
            if r in res:
                res[r]['reason'] = serve_test.REASONS[reason] if reason < len(serve_test.REASONS) else str(reason)
                res[r]['error'] = p[len(p) - el:].decode(errors='replace')
                res[r]['t_done'] = time.time()
    return out


def encoder_ready(e):
    """The image encoder has its work area (STATS tenant_groups_3, the store's tenant 3): the start floor does not count it, so an engine
    started with a small --pool-tokens (or one the Engram cache fills) serves with no encoder and every image request ends 'unavailable'
    (a giant then 'begins without waiting' and the wait case sees nothing)."""
    st = e.stats()
    need(st['tenant_groups_3'] > 0, 'the image encoder has its work area (STATS tenant_groups_3 %d, KV store %d numbers): with 0, the pool needs the '
         'work area\'s 192 numbers and an Engram cache that leaves room (--engram-cache-mib 1)' % (st['tenant_groups_3'], st['pool_numbers']))


def numbers(positions):
    """The store's numbers for a conversation of so many positions (5 every 16,384)"""
    return -(-positions * 5 // 16384)


def t_wait(a, e, T, img):
    giant = [img] * a.images
    rows = a.images * rows_of(img[0], img[1])
    # what the giant needs at the least to go on: its own conversation's numbers and its first image's rows. Its rows are taken image by
    # image as they are encoded and go back behind its read, so the store must lack even that for it to wait
    g_need = numbers(100 + rows + 20 + 16) + 1
    # what a new request's line can be given: free and unreserved numbers, and the conversations of idle lines and stored ones (evicted
    # to the SSD tier). Not the running requests' window bookmarks: they do not give way to a new line (with numbers in bookmarks and
    # none free and unreserved, every further runner waits for an earlier one to end)
    room = lambda st: st['pool_free'] - st['pool_reserved'] + st['held_idle'] + st['held_with_image'] + st['held_without_image']
    s0 = e.stats()
    print('  store: %d numbers, room %d; the giant: %d images, %d rows (%d numbers in all; it needs %d to go on)'
          % (s0['pool_numbers'], room(s0), a.images, rows, -(-rows // PER_NUMBER) + g_need - 1, g_need))
    # (a) running requests hold the room: text runners, each sized to what is left, are added until the giant cannot go on; the giant is
    # sent and waits; the runners go
    runners, free = [], room(s0)
    while free >= g_need and len(runners) < a.runners_max:
        i = len(runners)
        size = max(1000, min(a.runner, (free - g_need + 1) * 16384 // 5 - a.runner_new - 64))  # its prompt and horizon: about the room left less g_need
        r = e.submit(S0 + 1 + i, T[a.runner * i:a.runner * i + size], max_new=a.runner_new, keep=False, stop=())
        runners.append(r)
        o = run_many(e, [r], until_first=True)
        need(o[r[0]]['t_first'] is not None, 'runner %d decodes' % (i + 1))
        st = e.stats()
        free = room(st)
        print('  %d runners decoding (the last of %d tokens): room %d numbers (%d free, %d reserved, %d bookmarks, %d idle lines, %d stored)'
              % (len(runners), size, free, st['pool_free'], st['pool_reserved'], st['held_bookmarks'], st['held_idle'],
                 st['held_with_image'] + st['held_without_image']))
    need(free < g_need, 'the runners hold the room: %d under the %d the giant needs to go on' % (free, g_need))
    # the count above cannot see every number the engine can give (a lent prefill set gives way first, give_back's tier 0; and the
    # giant's begin also asks its rows' allowance): the giant is sent, and when it begins without waiting it is cancelled, one more
    # runner is added and a new giant is sent, until one waits (a giant can begin at a counted room of 0)
    for attempt in range(a.runners_max + 1):
        gq = pixel_submit(e, S0 + 20 + attempt, T[200000:200100], giant, max_new=16, top=1, tail=T[300000:300020], pull=True)
        watch.append(gq[0])
        got = run_many(e, runners + [gq], until=lambda o: o[gq[0]]['waits'] or o[gq[0]]['reason'] is not None or o[gq[0]]['t_first'] is not None)
        g = got[gq[0]]
        if g['waits']:
            break
        st = e.stats()
        print('  giant %d began without waiting (%s; first token %s): room %d by the count (%d free, %d reserved, %d bookmarks); one more runner'
              % (attempt + 1, g['reason'] or 'running', 'yes' if g['t_first'] else 'no', room(st), st['pool_free'], st['pool_reserved'], st['held_bookmarks']))
        if g['reason'] is None:
            e.send(serve_test.CANCEL, struct.pack('<Q', gq[0]))
            run_many(e, [gq])
        e.release(S0 + 20 + attempt)
        if len(runners) >= a.runners_max:
            break
        i = len(runners)
        r = e.submit(S0 + 1 + i, T[a.runner * i:a.runner * i + a.runner // 2], max_new=a.runner_new, keep=False, stop=())
        runners.append(r)
        watch.append(r[0])
        run_many(e, [r], until=lambda o: o[r[0]]['t_first'] is not None or o[r[0]]['waits'] or o[r[0]]['reason'] is not None)
    need(bool(got[gq[0]]['waits']), 'a giant waits (kWait kinds %s; %d giants sent, %d runners)' % (got[gq[0]]['waits'], attempt + 1, len(runners)))
    for r in runners:
        e.send(serve_test.CANCEL, struct.pack('<Q', r[0]))
    out = run_many(e, runners + [gq])
    g = out[gq[0]]
    first_end = min(out[r[0]]['t_done'] for r in runners)
    check(g['reason'] in ('stop', 'length'), 'the giant was not refused: it ran (%s %s)' % (g['reason'], g['error']))
    check(g['t_first'] is not None and g['t_first'] >= first_end, 'it started once a runner had ended (its first token %.1f s after)' % ((g['t_first'] or 0) - first_end))
    check(e.stats()['image_numbers'] == 0, 'image_numbers 0 after it')
    # (b) kept conversations beside a giant: the engine keeps a room free between requests (max(256 MiB, 1/16 of the pool), serve.cpp
    # Server()) and sends idle conversations to the SSD tier to keep it, so kept conversations never leave less free than a giant needs to
    # go on (e.g. 24 kept, 0 in memory, 23 on the SSD, 15 free against a giant's 4). The premise is what that room costs them: they are added
    # until the store cannot hold them beside it (some on the SSD tier), then a giant runs beside them and none of them is lost
    kept, s1 = 0, e.stats()
    unres = lambda st: st['pool_free'] - st['pool_reserved']
    while s1['conv_on_disk'] < 2 and kept < a.kept_max:
        k = e.run(S0 + 40 + kept, T[10000 * kept:10000 * kept + a.kept_tokens], max_new=4, keep=True)
        check(k['reason'] in ('stop', 'length'), 'kept conversation %d' % (kept + 1))
        kept += 1
        s1 = e.stats()
    print('  %d kept conversations: %d numbers free and unreserved, %d in memory, %d on the SSD (spills %d)'
          % (kept, unres(s1), s1['conv_in_memory'], s1['conv_on_disk'], s1['spills_total']))
    need(s1['conv_on_disk'] >= 1, 'the store cannot hold the kept conversations beside the room it keeps: %d of %d on the SSD tier'
         % (s1['conv_on_disk'], kept))
    g2 = run_many(e, [pixel_submit(e, S0 + 39, T[200000:200100], giant, max_new=16, top=1, tail=T[300000:300020], pull=True)])
    g2 = list(g2.values())[0]
    s2 = e.stats()
    check(g2['reason'] in ('stop', 'length'), 'the giant beside kept conversations ran (%s %s)' % (g2['reason'], g2['error']))
    check(s2['conv_in_memory'] + s2['conv_on_disk'] >= s1['conv_in_memory'] + s1['conv_on_disk'],
          'no kept conversation was lost to it (in memory %d -> %d, on the SSD %d -> %d)'
          % (s1['conv_in_memory'], s2['conv_in_memory'], s1['conv_on_disk'], s2['conv_on_disk']))
    check(s2['image_numbers'] == 0, 'image_numbers 0 after it')


def t_readagain(a, e, T, img):
    # The one way a flight loses its state and is read again on this engine: its response reaches its window and it goes on at the next
    # factor in a session of its own, made cold (serve.cpp cross(): its prompt and reply so far read again at the new factor). Pool pressure
    # cannot do it: a line with a request in flight is never idle for another request (reclaim::idle_for_taker), so no flight loses its line.
    st = e.stats()
    need(st['extend'] == 1 and st['ctx_limit'] > a.window, 'the engine runs past the %d-position window (extend %d, context %d)' % (a.window, st['extend'], st['ctx_limit']))
    imgs = [img] * a.images
    tail = list(T[5000:5020])
    n_img = a.images * rows_of(img[0], img[1])
    long_text = [T[i % len(T)] for i in range(a.window - a.before - n_img - len(tail))]  # the prompt ends a.before positions before the window
    def one(session):
        req = pixel_submit(e, session, long_text, imgs, max_new=a.before + a.past, top=1, tail=tail, pull=True)
        seen = {}

        def first(r):
            if r == req[0]:
                seen['numbers'] = e.stats()['image_numbers']  # while it decodes: its rows went at its read's end
        o = run_many(e, [req], on_tokens=first)[req[0]]
        return req, o, seen.get('numbers')
    req0, alone, _ = one(S0 + 50)
    need(alone['reason'] in ('stop', 'length') and len(alone['ids']) > a.before, 'the request alone ran past the window (%s, %d tokens)' % (alone['reason'], len(alone['ids'])))
    need(e.pulls_of(req0[0]).count(0) >= 2, 'alone, it crossed and was read again: image 1 pulled again (%s)' % e.pulls_of(req0[0])[:8])
    e.release(S0 + 50)
    req, o, numbers_then = one(S0 + 51)
    pulls = e.pulls_of(req[0])
    check(numbers_then == 0, 'image_numbers %s at its first token (its rows freed at its read\'s end)' % numbers_then)
    check(pulls.count(0) >= 2 and sorted(set(pulls)) == list(range(a.images)), 'read again at the next factor, it pulled its images again (%s)' % pulls)
    check(o['ids'] == alone['ids'] and o['lp'] == alone['lp'], 'its reply equals its alone run, ids and logprobs (%d tokens)' % len(alone['ids']))
    check(e.stats()['image_numbers'] == 0, 'all ended: image_numbers 0')
    e.release(S0 + 51)


def t_followup(a, e, T, img):
    imgs = [img] * a.images
    text, tail = T[7000:7100], T[9000:9020]
    one = run_many(e, [pixel_submit(e, S0 + 30, text, imgs, max_new=32, top=1, tail=tail, pull=True)])
    one = list(one.values())[0]
    need(one['reason'] in ('stop', 'length') and one['ids'], 'turn 1 ran (%d tokens)' % len(one['ids']))
    s0 = e.stats()
    # turn 2: the same prompt, the reply, and a question; the same spans (the images where they were)
    rid = e.next_id
    req = pixel_submit(e, S0 + 30, text, imgs, max_new=16, top=1, tail=list(tail) + list(one['ids']) + list(T[11000:11030]), pull=True)
    assert req[0] == rid
    samples = []

    def first(r):
        samples.append(e.stats()['image_numbers'])
    two = run_many(e, [req], on_tokens=first)
    two = list(two.values())[0]
    s1 = e.stats()
    check(two['reason'] in ('stop', 'length'), 'turn 2 ran (%s %s)' % (two['reason'], two['error']))
    check(e.pulls_of(rid) == [], 'turn 2 sent no kPull (its restart is past every image): %s' % e.pulls_of(rid))
    check(samples == [0] and s1['image_numbers'] == 0, 'turn 2 took no image rows (image_numbers %s at its first token, %d after)' % (samples, s1['image_numbers']))
    # spills_total counts every write to the SSD tier, the store's write-behind copies included (store_core.cpp slot_image /
    # chunk images / bookmarks), so it rises without any eviction: an eviction shows as a conversation leaving memory or going to disk
    check(s1['conv_in_memory'] >= s0['conv_in_memory'] and s1['conv_on_disk'] <= s0['conv_on_disk'],
          'turn 2 evicted nothing (in memory %d -> %d, on the SSD %d -> %d; SSD writes %d -> %d, write-behind included)'
          % (s0['conv_in_memory'], s1['conv_in_memory'], s0['conv_on_disk'], s1['conv_on_disk'], s0['spills_total'], s1['spills_total']))
    e.release(S0 + 30)


def t_newest(a, e, T, img):
    imgs = [img] * a.images
    text, tail = T[7000:7100], T[9000:9020]
    one = run_many(e, [pixel_submit(e, S0 + 60, text, imgs, max_new=32, top=1, tail=tail, pull=True)])
    one = list(one.values())[0]
    need(one['reason'] in ('stop', 'length') and one['ids'], 'turn 1 ran (%d tokens)' % len(one['ids']))
    # a text decoder beside it: the engine publishes STATS from its decode steps while turn 2's read waits for its new image
    dec = e.submit(S0 + 61, T[60000:66000], max_new=a.dec_new, keep=False, stop=())
    run_many(e, [dec], until_first=True)
    # turn 2: the same prompt, the reply, a question and one new image; the old images where they were
    gaps = [[] for _ in range(a.images)] + [list(tail) + list(one['ids']) + list(T[11000:11030])]
    rid = e.next_id
    e.answer = lambda r, k, b: None if (r == rid and k == a.images) else b  # the new image is held back until STATS was read
    req = pixel_submit(e, S0 + 60, text, imgs + [img], max_new=16, top=1, gaps=gaps, tail=T[12000:12020], pull=True)
    assert req[0] == rid
    run_many(e, [req, dec], until=lambda o: a.images in e.pulls_of(rid) or o[rid]['reason'] is not None)
    need(e.pulls_of(rid) == [a.images], 'turn 2 asked for its new image only (its restart past every older image): %s' % e.pulls_of(rid))
    held = [e.stats()['image_numbers'] for _ in range(2)]
    e.answer = None
    e.send(PIXELS, struct.pack('<QII', rid, a.images, 0) + img[2])
    e.send(serve_test.CANCEL, struct.pack('<Q', dec[0]))
    out = run_many(e, [req, dec])
    want = -(-rows_of(img[0], img[1]) // PER_NUMBER)
    allr = -(-(a.images + 1) * rows_of(img[0], img[1]) // PER_NUMBER)
    check(out[rid]['reason'] in ('stop', 'length'), 'turn 2 ran (%s %s)' % (out[rid]['reason'], out[rid]['error']))
    # its rows are taken when the image is encoded: while it waits for the pixels it holds none, at most that image's
    check(held and max(held) <= want, 'while its read waited for the new image it held at most that image\'s %d numbers (STATS image_numbers %s), '
          'never the conversation\'s %d' % (want, held, allr))
    check(e.stats()['image_numbers'] == 0, 'image_numbers 0 after it')
    e.release(S0 + 60)


def t_standstill(a, e, T, img):
    """A pulling reader and decoders that wait to grow in a full store do not wait for each other for
    ever, whatever the count of decoders and whether a disk tier exists: the giant reads on to its first token and never waits for room."""
    import threading
    giant = [img] * a.many
    rows = a.many * rows_of(img[0], img[1])
    # the giant first, its pixels a little late, so that it is begun and mid-read when the store runs out
    late = []
    def answer_late(r, k, b):
        late.append((time.time() + a.pixel_delay_s, r, k, b))
        return None
    def sender():
        while True:
            time.sleep(0.02)
            due = [x for x in list(late) if x[0] <= time.time()]
            for x in due:
                late.remove(x)
                e.send(PIXELS, struct.pack('<QII', x[1], x[2], 0) + x[3])
    lock, send0 = threading.Lock(), e.send

    def send_locked(t, p):  # the sender thread and this one write to one socket: whole frames, one at a time
        with lock:
            send0(t, p)
    e.send = send_locked
    threading.Thread(target=sender, daemon=True).start()
    e.answer = answer_late
    unres = lambda st: st['pool_free'] - st['pool_reserved']
    decs = []

    def add_decoders(leave):
        # decoders that fill what is left but `leave` numbers; their horizons are short (--grow-ahead 1024), so they keep asking for extensions.
        # Each is sized with a margin (the engine's need is its prompt, the horizon and its draft rows: more than the count here) and one that
        # waits for its line is cancelled and sent again smaller, so no decoder waits out the giant's read unadmitted (a decoder one number
        # too big waits for a slot until the giant has its first token, and the store never runs out beside it)
        free = unres(e.stats())
        shrink, tries = 0, 0
        while free > leave + 2 and len(decs) < a.runners_max and tries < 8:
            tries += 1
            size = max(1000, min(a.runner, (free - leave - 4 - shrink) * 16384 // 5 - 1024 - 64))
            sid = S0 + 71 + tries
            d = e.submit(sid, T[a.runner * len(decs):a.runner * len(decs) + size], max_new=a.runner_new, keep=False, stop=())
            o = run_many(e, [d], until=lambda o: o[d[0]]['t_first'] is not None or o[d[0]]['waits'] or o[d[0]]['reason'] is not None)[d[0]]
            if o['t_first'] is None:  # it waits for its line (or ended): not one of the decoders; a smaller one next
                e.send(serve_test.CANCEL, struct.pack('<Q', d[0]))
                run_many(e, [d])
                shrink += 3
                print('  a decoder of %d tokens waited for its line (%s): sent again %d numbers smaller' % (size, o['waits'] or o['reason'], shrink))
                free = unres(e.stats())
                continue
            decs.append(d)
            watch.append(d[0])
            free = unres(e.stats())
            print('  %d decoders (the last of %d tokens): %d numbers free and unreserved' % (len(decs), size, free))
    if a.decoders_first:
        # the decoders first, leaving the giant its line and its rows' allowance (estimated: --giant-room); beside a
        # decoder the gap rule reads the giant in pieces (and above whole_rows rows it is read in pieces anyway)
        room = a.giant_room or (numbers(100 + rows + 20 + 1024) + -(-min(rows, 16384 + 2 * rows_of(img[0], img[1])) // PER_NUMBER) + 2)
        add_decoders(room)
    gq = pixel_submit(e, S0 + 70, T[:100], giant, max_new=8, top=1, tail=T[500:520], pull=True)
    watch.append(gq[0])
    run_many(e, [gq] + decs, until=lambda o: len(e.pulls_of(gq[0])) >= 4 or o[gq[0]]['reason'] is not None)
    need(len(e.pulls_of(gq[0])) >= 4, 'the giant (%d images, %d rows) is begun and reading' % (a.many, rows))
    t_dec = time.time()  # from here a wait for the store's room is one in the middle of its read
    s0 = e.stats()
    arm = '%s, %s%s' % ('a disk tier' if s0['disk_cap_bytes'] > 0 else 'no disk tier', 'one decoder' if a.runners_max == 1 else 'up to %d decoders' % a.runners_max,
                        ', decoders first' if a.decoders_first else '')
    if not a.decoders_first:
        add_decoders(0)
    t0 = time.time()
    out = run_many(e, [gq] + decs, until=lambda o: o[gq[0]]['t_first'] is not None or o[gq[0]]['reason'] is not None or time.time() - t0 > a.deadline_s)
    g = out[gq[0]]
    t_end = g['t_first'] or time.time()
    s1 = e.stats()
    # the premise, the same on every build: a decoder was told its reservation cannot grow while the giant was still reading
    grow_waits = sum(1 for d in decs for k, t in zip(out[d[0]]['waits'], out[d[0]].get('wait_t', [])) if k == 2 and t_dec <= t <= t_end)
    room_waits = sum(1 for k, t in zip(g['waits'], g.get('wait_t', [])) if k == 2 and t_dec <= t <= t_end)
    print('  %s: the giant: %s after %.0f s (deadline %.0f s); decoders told they cannot grow %d times, the giant told it waits for room %d times;'
          ' parked by a standstill %d -> %d, went on %d -> %d'
          % (arm, 'first token' if g['t_first'] else 'nothing', time.time() - t0, a.deadline_s, grow_waits, room_waits, s0['park_total'], s1['park_total'],
             s0['park_return_total'], s1['park_return_total']))
    check(g['t_first'] is not None, 'the giant read on to its first token beside decoders that wait for their extensions (no lock; %s)' % arm)
    check(room_waits == 0, 'once the decoders ran, the giant never waited for the store\'s room (its rows\' allowance)')
    for d in decs:
        e.send(serve_test.CANCEL, struct.pack('<Q', d[0]))
    if g['t_first'] is None:
        e.send(serve_test.CANCEL, struct.pack('<Q', gq[0]))
    e.answer = None
    run_many(e, [gq] + decs)
    need(grow_waits > 0, 'the store ran out while the giant read: a decoder heard that its reservation cannot grow (%d times)' % grow_waits)


def t_overcap(a, e, T, img):
    cap = e.caps[2]
    need(cap < 1_000_000 and cap < 614400, 'the engine says a cap under the default in kCaps (%d): started with --max-image-rows' % cap)
    per = rows_of(img[0], img[1])
    n = cap // per + 1
    req = pixel_submit(e, S0 + 40, T[:100], [img] * n, max_new=8, tail=T[200:220], pull=True)
    o = run_many(e, [req])[req[0]]
    check(o['reason'] == 'refused' and '--max-image-rows' in o['error'], '%d images of %d rows (%d > %d): %s %r' % (n, per, n * per, cap, o['reason'], o['error']))
    check(e.pulls_of(req[0]) == [], 'no image of it was asked for')
    t = e.run(S0 + 41, T[:300], max_new=8, keep=False)
    check(t['reason'] in ('stop', 'length'), 'the connection serves the next request (%s)' % t['reason'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', required=True, help='FILE:HxW (the first one is the image used)')
    ap.add_argument('--images', type=int, default=40)
    ap.add_argument('--runner', type=int, default=40000, help='wait: each text runner\'s prompt tokens')
    ap.add_argument('--runner-new', type=int, default=6000, help='wait: each runner\'s max_new (they are cancelled once the giant waits)')
    ap.add_argument('--runners-max', type=int, default=6, help='wait: at most this many runners')
    ap.add_argument('--kept-max', type=int, default=24, help='wait: at most this many kept conversations')
    ap.add_argument('--kept-tokens', type=int, default=15000)
    ap.add_argument('--window', type=int, default=1048576, help='readagain: the window of the prompt\'s factor')
    ap.add_argument('--before', type=int, default=64, help='readagain: the prompt ends this many positions before the window')
    ap.add_argument('--past', type=int, default=32, help='readagain: tokens generated past the window')
    ap.add_argument('--dec-new', type=int, default=4000, help='newest: the decoder\'s max_new (cancelled at the end)')
    ap.add_argument('--many', type=int, default=600, help='standstill: the giant\'s images')
    ap.add_argument('--pixel-delay-s', type=float, default=2.0, help='standstill: each image this late (the giant stays mid-read: with the byte window 12 '
                    'small images come at once, so 600 of them take 50 delays; the decoders need some 1,024 tokens to reach their reservation\'s end)')
    ap.add_argument('--deadline-s', type=float, default=1500)
    ap.add_argument('--decoders-first', action='store_true', help='standstill: the decoders before the giant, leaving it --giant-room numbers')
    ap.add_argument('--giant-room', type=int, default=0, help='standstill --decoders-first: the numbers left for the giant (0: its line and allowance, estimated)')
    ap.add_argument('--engine-log', default=notreached.default_log('pull_store_test'), help='rank 0\'s engine log, kept when NOT REACHED')
    ap.add_argument('case', choices=['wait', 'readagain', 'followup', 'newest', 'standstill', 'overcap'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    f, hw = a.image.rsplit(':', 1)
    h, w = (int(x) for x in hw.split('x'))
    img = (h, w, open(f, 'rb').read())
    e = Conn(a.socket)
    try:
        if a.case != 'overcap':
            encoder_ready(e)
        {'wait': t_wait, 'readagain': t_readagain, 'followup': t_followup, 'newest': t_newest, 'standstill': t_standstill,
         'overcap': t_overcap}[a.case](a, e, T, img)
    except NotReached as x:
        notreached.keep('pull_store_test', a.engine_log, watch)
        print('pull_store_test %s: NOT REACHED (%s)' % (a.case, x))
        sys.exit(2 if fails == 0 else 1)
    print('pull_store_test %s: %s' % (a.case, 'PASS' if fails == 0 else '%d FAILED' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
