#!/usr/bin/env python3
"""Host only, no engine: lease_serve_test's run_seen (a request's frames until its DONE, and one STATS read while it lives) sees the
DONE when it comes before the STATS answer. A short request (16 tokens, length) can end in ~200 ms, so its DONE can arrive while
stats() waits for its answer; a pump that dropped it there would wait for it until the case's bound.
Exit code: the number of failed lines."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lease_serve_test as L  # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print('%s %s' % ('ok  ' if ok else 'FAIL', what))
    fails += not ok


class Fake:
    """An engine connection: the scripted frames in order, and each STATS request answered after every frame already due (`st`)"""

    def __init__(self, script, st):
        self.sent, self.script, self.st = [], list(script), st

    def send(self, t, p):
        self.sent.append(t)
        if t == L.STATS_REQ:
            self.script.append(stats_frame(**self.st))

    def frame(self):
        if not self.script:
            raise EOFError('no frame left')
        return self.script.pop(0)


def tokens(rid, n):
    return (L.TOKENS, struct.pack('<QII', rid, n, 0) + struct.pack('<%dI' % n, *range(n)))


def done(rid, reason=1):
    return (L.DONE, struct.pack("<QI", rid, reason) + bytes(48 - 12) + struct.pack("<I", 0) + bytes(4))  # el at 48 (pull_serve_test gather)


def stats_frame(**kv):
    v = [kv.get(n, 0) for n in L.NAMES]
    return (L.STATS, struct.pack('<II', 0, len(v)) + struct.pack('<%dQ' % len(v), *v))


L.time.sleep = lambda s: None  # stats()'s pause: no engine to wait for here
e = Fake([tokens(1, 4), tokens(1, 12), done(1)], {'leases_open': 1, 'lease_groups': 1})  # its DONE before any STATS answer
try:
    o, seen = L.run_seen(e, 1, deadline_s=5)
    got = o.get('reason')
except EOFError as x:
    got, seen = 'lost (%s)' % x, {}
check(got == 'length', "the DONE that came before the STATS answer is seen (%s)" % got)
check(seen.get('leases_open') == 1, 'and the STATS read while it lived (leases_open %s)' % seen.get('leases_open'))

e2 = Fake([tokens(1, 4)], {'leases_open': 1})
e2.script_after = None
o2, seen2 = None, {}
try:
    e2.script += []  # the STATS answer comes first (asked after the first token), then the rest
    orig = e2.send

    def send_then_rest(t, p):
        orig(t, p)
        if t == L.STATS_REQ and not seen2.get('asked'):
            seen2['asked'] = 1
            e2.script += [tokens(1, 12), done(1)]
    e2.send = send_then_rest
    o2, s2 = L.run_seen(e2, 1, deadline_s=5)
    ok2 = o2.get('reason') == 'length' and s2.get('leases_open') == 1
except EOFError:
    ok2 = False
check(ok2, 'control: the STATS answer first, then the DONE: both seen')

print('lease_pump_selftest: %s' % ('FAIL' if fails else 'PASS'))
sys.exit(fails)
