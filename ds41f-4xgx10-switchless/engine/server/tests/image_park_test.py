#!/usr/bin/env python3
"""An image conversation parked on the SSD in the middle of its reply, then brought back: its reply must
equal the one it gives alone. The store is filled with running conversations until none can grow; the
engine parks the one that holds the most (reclaim::park_pick). The image conversation is one image of
about 700 rows and --long tokens of text; --others text conversations run beside it, and a last one is
sized from STATS so that only --slack numbers stay free. Exit 2 (NOT REACHED) unless rank 0's log shows
that it was parked and went on from the SSD.

  engine-test.sh BIN "ARGS" image_park_test.py --text TOKENS.npy --log LOG
  ARGS: --slots 5 --big-slots 0 --pool-tokens 2097152 --disk-gib 64 --disk-tag imgpark --grow-ahead 64
  (MAXCTX=524288; TOKENS: at least 800,000 ids; LOG: ~/dsgb10/logs/engine-image_park_test.log)
"""
import argparse
import os
import re
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from image_store_test import Conn9, image_submit, collect
from pixel_client import PullEngine
from serve_test import DONE, TOKENS, load_npy_i32
from stats_test import NAMES, STATS, STATS_REQ
import notreached

POS = 16384 / 5.0  # positions a number holds
S0 = 0x696d677061726b00


def stats(e):
    """a fresh STATS; a PULL that arrives first is answered, other frames are kept for frame()"""
    time.sleep(0.6)
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = PullEngine.frame(e)
        if t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
        e.q.append((t, p))


class Run:

    def __init__(self, e):
        self.e, self.ids, self.lp, self.end, self.look_at = e, {}, {}, {}, 0.0

    def looked(self):
        now = time.time()
        if now < self.look_at:
            return False
        self.look_at = now + 1.0
        return True

    def add(self, rid):
        self.ids[rid], self.lp[rid] = [], []
        return rid

    def step(self):
        t, p = self.e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r in self.ids:
                self.ids[r] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                if fl & 1:
                    self.lp[r] += struct.unpack('<%df' % n, p[16 + 4 * n:16 + 8 * n])
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            el = struct.unpack('<QIIIIQQQII', p[:56])[8]
            self.end[r] = p[len(p) - el:].decode() if el else 'reason %d' % reason

    def until(self, cond, what, seconds):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > seconds:
                raise SystemExit('image_park_test: FAIL: %s not within %d s' % (what, seconds))
            self.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', help='engine-test.sh gives its own file: too short here, not used')
    ap.add_argument('--text', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--long', type=int, default=420000)
    ap.add_argument('--beside', type=int, default=380000)
    ap.add_argument('--others', type=int, default=3)
    ap.add_argument('--slack', type=int, default=4)
    ap.add_argument('--new', type=int, default=24000)
    a = ap.parse_args()
    T = [int(x) for x in load_npy_i32(a.text)]
    assert len(T) >= 800000, 'the text is too short'
    log_off = os.path.getsize(a.log)
    e = Conn9(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx), flush=True)
    image = lambda s: image_submit(e, s, T[:1500 + a.long], [(1500, 700)], 5, max_new=a.new, keep=False, tail=a.long)
    t0 = time.time()
    alone = collect(e, image(S0))
    assert not alone['error'] and len(alone['ids']) == a.new, (alone['error'], len(alone['ids']))
    print('alone: %d tokens in %.0f s' % (len(alone['ids']), time.time() - t0), flush=True)
    time.sleep(35)
    print('before: %d numbers free' % stats(e)['pool_free'], flush=True)
    r = Run(e)
    img = r.add(image(S0 + 1)[0])
    r.until(lambda: r.ids[img] or img in r.end, 'the image request\'s first token', 300)
    others = []
    parked = lambda: 'serve: req %d parked at' % img in open(a.log, 'rb').read()[log_off:].decode(errors='replace')
    for k in range(a.others):
        rid = r.add(e.submit(S0 + 2 + k, T[7000 + 9000 * k:7000 + 9000 * k + a.beside], max_new=a.new, keep=False, stop=())[0])
        others.append(rid)
        r.until(lambda: r.ids[rid] or rid in r.end or (r.looked() and parked()), 'a text request\'s first token, or the park', 900)
        if parked():
            break
    if not parked():
        free = stats(e)['pool_free']
        n = int((free - a.slack) * POS)
        print('beside the image and %d texts: %d numbers free; the last text: %d tokens' % (a.others, free, n), flush=True)
        assert 4000 < n < a.beside, 'the last text must fit and stay smaller than the image conversation: change --others or --beside'
        others.append(r.add(e.submit(S0 + 2 + a.others, T[70000:70000 + n], max_new=a.new, keep=False, stop=())[0]))
    r.until(lambda: len(r.end) == len(others) + 1, 'the end of them all', 2400)
    txt = open(a.log, 'rb').read()[log_off:].decode(errors='replace')
    parks = re.findall(r'serve: req %d parked at \d+ tokens, (\d+) of them its reply' % img, txt)
    backs = re.findall(r'serve: req %d goes on from the SSD at \d+ tokens, \d+ of them its reply \(parked ([\d.]+) s\)' % img, txt)
    print('rank 0: the image request parked %d time(s) at reply tokens %s, back after %s s; the others parked %d time(s)' %
          (len(parks), ', '.join(parks) or '-', ', '.join(backs) or '-', sum(len(re.findall(r'serve: req %d parked at' % x, txt)) for x in others)))
    print('ends: %s' % {k: v for k, v in r.end.items()})
    same = r.ids[img] == alone['ids'] and r.lp[img] == alone['lp']
    if not same:
        k = next((i for i, (x, y) in enumerate(zip(r.ids[img], alone['ids'])) if x != y), min(len(r.ids[img]), len(alone['ids'])))
        d = next((i for i, (x, y) in enumerate(zip(r.lp[img], alone['lp'])) if x != y), -1)
        print('  the first id that differs: %d of %d / %d; the first log-probability: %d' % (k, len(r.ids[img]), len(alone['ids']), d))
    if not (parks and backs):
        notreached.keep('image_park_test', a.log, [img] + others)
        print('image_park_test: NOT REACHED (the image request was not parked and brought back); replies %s' % ('equal' if same else 'DIFFER'))
        return 1 if not same else 2
    print('image_park_test: %s: %d tokens and their log-probabilities %s the run alone' % ('PASS' if same else 'FAIL', len(r.ids[img]), 'equal' if same else 'differ from'))
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
