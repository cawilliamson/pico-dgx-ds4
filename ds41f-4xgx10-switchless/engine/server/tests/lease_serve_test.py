#!/usr/bin/env python3
"""Image memory lent per request against a running engine started with --leases (protocol 9): each case
prints PASS or FAIL lines; the exit code is the number of failed lines (NOT REACHED: exit 100).

  python3 engine/server/tests/lease_serve_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 CASE

  grant    a staged final lease is granted (kStaged granted), its pulling request runs, no kStagedReadEnded (held to its end) (no
           kMayReadAgain for a short reply), its end kStagedClosed; STATS leases_open 1 while it lives and 0 after, lease_groups > 0 while it
           lives (tenant 2 lent)
  refused  a lease over Caps.lease_max_bytes is answered kStagedRefused and nothing is held (STATS leases_open 0)
  old      a protocol-8 front-end's pixel request is refused (DONE refused, 'protocol 9'); its text request runs
  gone     a kPixels with kPixelsGone ends the request at once (DONE error 'let its images go', within 5 s, never --pull-timeout-s)
  noleases an engine WITHOUT --leases (Caps.lease_max_bytes 0, no --vision-weights) answers a stager at once: granted as asked,
           a close closed, a kReconcile with no ids (a v9 front-end never hangs on it)
  areas    the encoder's work areas are taken at the first image request (STATS tenant_groups_3 0 before, > 0 after) and with the
           leases' groups go back after the linger (--linger-s, Caps' 30 s + 10): tenant_groups_3 0 and lease_groups 0
  givedecode  the work areas given back after the linger while four decoders decode, then taken again by a second image request
           encoded beside them: no hang, both image requests end normally, the decoders run to their length (--decode-tokens)
  charge   a kStage that grows the lease after its SUBMIT ends the request with an error (its images answered late so it still reads)

Settings: the served configuration with --leases (and the vision weights); a tokens file of 40,000 ids or more.
"""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import DONE, TOKENS, load_npy_i32  # noqa: E402
from pixel_client import PullEngine, pixel_submit  # noqa: E402
from stats_test import NAMES, STATS, STATS_REQ  # noqa: E402
import lease_client as lc  # noqa: E402

REASONS = ['stop', 'length', 'cancelled', 'context', 'error', 'too_large', 'prefix_gone', 'refused', 'too_long', 'unavailable']
fails = 0
S = 0x6c65617365000000  # 'lease': this test's sessions


class NotReached(Exception):
    pass


def case(ok, what):
    global fails
    print('%s %s' % ('PASS' if ok else 'FAIL', what))
    sys.stdout.flush()
    fails += not ok


def need(ok, what):
    print('  %s: %s' % ('ok' if ok else 'NOT REACHED', what))
    if not ok:
        raise NotReached(what)


def stats(e):
    time.sleep(0.6)
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = e.frame()
        if t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))


def until_done(e, rid, deadline_s=600, during=None):
    """Frames until rid's DONE: {'reason', 'error', 'ids', 't_done'}; `during(o)` once after its first token"""
    o = {'ids': [], 'reason': None, 'error': ''}
    end = time.time() + deadline_s
    while time.time() < end:
        t, p = e.frame()
        if t == TOKENS:
            r, n, _ = struct.unpack('<QII', p[:16])
            if r == rid:
                if not o['ids'] and during:
                    during(o)
                o['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            el = struct.unpack('<I', p[48:52])[0]
            if r == rid:
                o['reason'], o['error'], o['t_done'] = REASONS[reason] if reason < len(REASONS) else str(reason), p[len(p) - el:].decode(), time.time()
                return o
    return o


def lease_for(e, images):
    """A lease that covers a pulling request: E its read's window (Caps), F and W a little per image"""
    return 4 << 20, e.pull_window, (16 << 20) * len(images)


def staged_request(e, sid, T, images, max_new=8, f_e_w=None):
    rid = e.next_id
    f, ee, w = f_e_w or lease_for(e, images)
    e.stage(rid, f, ee, w, final=True)
    gaps = [T[300 + 40 * i:300 + 40 * i + 20] for i in range(len(images))]
    got = pixel_submit(e, sid, T[:200], images, max_new=max_new, top=1, gaps=gaps, tail=T[600:620], pull=True)
    assert got[0] == rid
    return rid


def run_seen(e, rid, deadline_s=600):
    """rid's frames until its DONE, and one STATS read after its first token: (until_done's result, that STATS). Its DONE may come
    before the STATS answer (a 16-token reply can end in ~200 ms, inside stats()'s 0.6 s)."""
    P = Pump(e)  # every frame read once: a DONE read while the STATS answer is awaited is kept
    seen = {}
    if P.until(lambda: P.n.get(rid, 0) > 0 or rid in P.done, deadline_s):
        seen.update(P.stats())
    P.until(lambda: rid in P.done, deadline_s)
    P.until(lambda: P.asked == 0, 30)  # no STATS answer left in flight for a later stats() to take as its own
    reason, err = P.done.get(rid, (None, ''))
    return {'reason': reason, 'error': err, 'ids': [], 't_done': time.time() if reason else None}, seen


def t_grant(a, e, T, images):
    s0 = stats(e)
    rid = staged_request(e, S + 1, T, images[:1] * 3, max_new=16)
    o, seen = run_seen(e, rid)
    time.sleep(1.0)
    s1 = stats(e)
    st = e.states(rid)
    case(o['reason'] in ('stop', 'length'), 'the request on its lease ran (%s %s)' % (o['reason'], o['error']))
    case(lc.GRANTED in st, 'its lease was granted (kStaged states %s)' % st)
    re = [x for x in e.staged.get(rid, []) if x[1] == lc.READ_ENDED]
    case(not re, "hold to request end: no kStagedReadEnded, F and E held to its DONE (%s)" % re)
    case(lc.CLOSED in st and st.index(lc.CLOSED) > st.index(lc.GRANTED), 'its end: kStagedClosed')
    case(seen.get('leases_open', 0) >= 1 and seen.get('lease_groups', 0) > 0, 'while it lived: STATS leases_open %d, lease_groups %d (tenant 2 lent)'
         % (seen.get('leases_open', 0), seen.get('lease_groups', 0)))
    case(s1['leases_open'] == 0 and s0['leases_open'] == 0, 'after it: no lease open (%d)' % s1['leases_open'])


def t_refused(a, e, T, images):
    rid = e.next_id
    e.stage(rid, e.lease_max, 1, 0, final=True)
    end = time.time() + 10
    while time.time() < end and not e.staged.get(rid):
        e.send(0x05, struct.pack('<II', 0, 0))  # a STATS request: a frame to read while the answer comes
        t, p = e.frame()
    case(e.states(rid) == [lc.REFUSED], 'over Caps.lease_max_bytes: kStagedRefused (%s)' % e.states(rid))
    case(stats(e)['leases_open'] == 0, 'nothing held')


def t_old(a, e, T, images):
    old = PullEngine(a.socket, 8)
    rid = pixel_submit(old, S + 3, T[:200], images[:1], max_new=8, tail=T[600:620], pull=True)[0]
    o = until_done(old, rid, 60)
    case(o['reason'] == 'refused' and 'protocol 9' in o['error'], 'a protocol-8 front-end: its images refused (%s %r)' % (o['reason'], o['error']))
    r2 = old.submit(S + 4, T[1000:1100], max_new=8, keep=False)
    o2 = until_done(old, r2[0], 60)
    case(o2['reason'] in ('stop', 'length'), 'its text runs (%s)' % o2['reason'])


def t_gone(a, e, T, images):
    rid = e.next_id
    e.gone.add(rid)
    t0 = time.time()
    staged_request(e, S + 5, T, images[:1] * 2)
    o = until_done(e, rid, 120)
    took = (o.get('t_done') or time.time()) - t0
    case(o['reason'] == 'error' and 'let its images go' in o['error'] and took < 5, 'kPixelsGone: the request ends at once (%s %r in %.1f s)' % (o['reason'], o['error'], took))


def t_areas(a, e, T, images):
    s0 = stats(e)
    need(s0['leases_open'] == 0, 'no lease open at the start')
    print('  before: tenant_groups_3 %d, lease_groups %d' % (s0['tenant_groups_3'], s0['lease_groups']))
    case(s0['tenant_groups_3'] == 0, 'no image request yet: the work areas are not taken (tenant_groups_3 %d)' % s0['tenant_groups_3'])
    rid = staged_request(e, S + 6, T, images[:1] * 2)
    o = until_done(e, rid)
    s1 = stats(e)
    case(o['reason'] in ('stop', 'length') and s1['tenant_groups_3'] > 0, 'the first image request took them and ran (%s; tenant_groups_3 %d)'
         % (o['reason'], s1['tenant_groups_3']))
    time.sleep(a.linger_s)
    s2 = stats(e)
    case(s2['tenant_groups_3'] == 0 and s2['lease_groups'] == 0, 'after the linger (%.0f s) both back in the store (tenant_groups_3 %d, lease_groups %d)'
         % (a.linger_s, s2['tenant_groups_3'], s2['lease_groups']))


class Pump:
    """Every frame read once: each request's tokens and DONE, the latest STATS (stats() and until_done drop the frames of others)"""

    def __init__(self, e):
        self.e, self.n, self.done, self.st, self.asked = e, {}, {}, None, 0

    def ask(self):
        self.e.send(STATS_REQ, struct.pack('<II', 0, 0))
        self.asked += 1

    def step(self):
        t, p = self.e.frame()
        if t == TOKENS:
            r, n, _ = struct.unpack('<QII', p[:16])
            self.n[r] = self.n.get(r, 0) + n
        elif t == DONE:
            r, reason = struct.unpack('<QI', p[:12])
            el = struct.unpack('<I', p[48:52])[0]
            self.done[r] = (REASONS[reason] if reason < len(REASONS) else str(reason), p[len(p) - el:].decode())
        elif t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            self.st = dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
            self.asked -= 1

    def stats(self, deadline_s=30):
        self.st = None
        self.ask()
        end = time.time() + deadline_s
        while self.asked > 0 and time.time() < end:  # the answer to this ask: every earlier one answered first
            self.step()
        need(self.asked == 0 and self.st is not None, 'a STATS answer within %d s (the engine answers)' % deadline_s)
        return self.st

    def until(self, pred, deadline_s):
        end = time.time() + deadline_s
        while not pred() and time.time() < end:
            if self.asked == 0:
                self.ask()  # a frame to read while nothing else comes, one at a time
            self.step()
        return pred()


def t_givedecode(a, e, T, images):
    """The work areas' give-back while decoders decode (the engine thread drains the beside worker, synchronises and frees at the
    command's place on every rank), then taken again by a second image request encoded beside the decoders: no hang, the decoders run
    to their length, both image requests end normally."""
    P = Pump(e)
    s0 = P.stats()
    need(s0['leases_open'] == 0 and s0['tenant_groups_3'] == 0, 'no lease open and no work area at the start')
    dec = [e.submit(S + 20 + i, T[2000 + 600 * i:2000 + 600 * i + 400], max_new=a.decode_tokens, keep=False)[0] for i in range(4)]
    case(P.until(lambda: all(P.n.get(r, 0) > 0 for r in dec), 120), 'four decoders decode (tokens %s)' % [P.n.get(r, 0) for r in dec])
    r1 = staged_request(e, S + 30, T, images[:1] * 4)
    ok1 = P.until(lambda: r1 in P.done, 300)
    s1 = P.stats()
    live1 = [r for r in dec if r not in P.done]
    case(ok1 and P.done[r1][0] in ('stop', 'length') and s1['tenant_groups_3'] > 0 and len(live1) == 4,
         'the first image request took the work areas and ran beside the decoders, all four still decoding at its end (%s; tenant_groups_3 %d; '
         'decoders running %d of 4)' % (P.done.get(r1), s1['tenant_groups_3'], len(live1)))
    t_end = time.time() + a.linger_s
    P.until(lambda: time.time() >= t_end, a.linger_s + 5)
    s2 = P.stats()
    live = [r for r in dec if r not in P.done]
    case(s2['tenant_groups_3'] == 0 and len(live) == 4,
         'given back after the linger while all four decoders still decode (tenant_groups_3 %d, decoders running %d of 4)' % (s2['tenant_groups_3'], len(live)))
    r2 = staged_request(e, S + 31, T, images[:1] * 4)
    ok2 = P.until(lambda: r2 in P.done, 300)
    s3 = P.stats()
    case(ok2 and P.done[r2][0] in ('stop', 'length') and s3['tenant_groups_3'] > 0,
         'a second image request took them again and ran (%s; tenant_groups_3 %d)' % (P.done.get(r2), s3['tenant_groups_3']))
    case(s3['encode_beside_us_total'] > s1['encode_beside_us_total'] > 0,
         'both encoded beside the decoders (STATS encode_beside_us_total %d -> %d us)' % (s1['encode_beside_us_total'], s3['encode_beside_us_total']))
    okd = P.until(lambda: all(r in P.done for r in dec), 600)
    case(okd and all(P.done[r][0] in ('stop', 'length') for r in dec), 'the four decoders ran to their end, the model\'s own or their length (%s)' % [P.done.get(r) for r in dec])


def t_noleases(a, e, T, images):
    need(e.lease_max == 0, 'the engine lends no image memory (started without --leases: Caps.lease_max_bytes %d)' % e.lease_max)
    rid = e.next_id + 1000
    e.stage(rid, 4 << 20, 10 << 20, 0, final=True)
    end = time.time() + 5
    while time.time() < end and not e.staged.get(rid):
        e.send(0x05, struct.pack('<II', 0, 0))  # a STATS request: a frame to read while the answer comes
        e.frame()
    st = e.staged.get(rid, [])
    case(st and st[0][1] == lc.GRANTED and st[0][3] == 4 << 20, 'a kStage is answered at once, granted as asked (%s)' % st)
    e.stage(rid, 0, 0, 0)
    end = time.time() + 5
    while time.time() < end and len(e.staged.get(rid, [])) < 2:
        e.send(0x05, struct.pack('<II', 0, 0))
        e.frame()
    case(lc.CLOSED in e.states(rid), 'a close is answered closed (%s)' % e.states(rid))
    e.send(0x09, struct.pack('<II', 1, 0) + struct.pack('<Q', rid))  # kReconcile: one id
    got = None
    end = time.time() + 5
    while time.time() < end and got is None:
        t, p = e.frame()
        if t == 0x8A:
            got = struct.unpack('<II', p[:8])[0]
    case(got == 0, 'a kReconcile is answered kReconciled with no ids (%s)' % got)


def t_charge(a, e, T, images):
    late = set()
    e.answer = lambda r, k, b: None if r in late else b
    rid = e.next_id
    late.add(rid)
    f, ee, w = lease_for(e, images)
    staged_request(e, S + 7, T, images[:1] * 2)
    time.sleep(1.0)
    e.stage(rid, f, ee, w * 4, final=False)  # grows after its SUBMIT: a charge bug
    o = until_done(e, rid, 120)
    case(o['reason'] == 'error' and 'after the request began' in o['error'], 'a lease grown after its SUBMIT: the request ends in an error (%s %r)'
         % (o['reason'], o['error']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', action='append', required=True, help='FILE:HxW')
    ap.add_argument('--linger-s', type=float, default=40.0, help='areas: how long to wait for the linger (Caps 30 s + 10)')
    ap.add_argument('--decode-tokens', type=int, default=12000, help='givedecode: each decoder\'s length (past the linger and both image requests)')
    ap.add_argument('case', choices=['grant', 'refused', 'old', 'gone', 'areas', 'givedecode', 'charge', 'noleases'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    images = []
    for spec in a.image:
        f, hw = spec.rsplit(':', 1)
        h, w = (int(x) for x in hw.split('x'))
        images.append((h, w, open(f, 'rb').read()))
    e = lc.LeaseEngine(a.socket)
    if a.case != 'noleases':
        need(e.lease_max > 0, 'the engine lends image memory (--leases: Caps.lease_max_bytes %d)' % e.lease_max)
    try:
        {'grant': t_grant, 'refused': t_refused, 'old': t_old, 'gone': t_gone, 'areas': t_areas, 'givedecode': t_givedecode, 'charge': t_charge, 'noleases': t_noleases}[a.case](a, e, T, images)
    except NotReached as x:
        print('lease_serve_test %s: NOT REACHED (%s)' % (a.case, x))
        sys.exit(100)
    print('lease_serve_test %s: %s' % (a.case, 'PASS' if fails == 0 else '%d FAILED' % fails))
    sys.exit(fails)


if __name__ == '__main__':
    main()
