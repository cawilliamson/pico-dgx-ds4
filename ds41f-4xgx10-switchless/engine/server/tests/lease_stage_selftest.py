#!/usr/bin/env python3
"""Host only, no engine: the protocol-9 stand-in (pixel_client.enable_leases) sends a whole-frame image SUBMIT only after its lease is
granted (kStaged granted for that request): the engine's reader reads a whole-frame pixel SUBMIT only within half its granted E and
refuses it unread otherwise (a SUBMIT sent right after its kStage finds 0 MiB of E, and the request ends too_large). The frames read while it waits are handed back by e.frame() in
their order. A pulling request is not held (its E is its read's window, granted before admission; the reader reads its SUBMIT under
the text bound). Exit code: the number of failed lines."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pixel_client import SUBMIT, enable_leases, pixel_submit  # noqa: E402

STAGE, STAGED, TOKENS = 0x08, 0x89, 0x82
fails = 0


def check(ok, what):
    global fails
    print('%s %s' % ('ok  ' if ok else 'FAIL', what))
    fails += not ok


class Fake:
    """An engine connection: send() records (type, payload); frame() returns the scripted frames in order"""

    def __init__(self, script):
        self.sent, self.script, self.next_id, self.images = [], list(script), 1, {}

    def send(self, t, p):
        self.sent.append((t, p))

    def frame(self):
        if not self.script:
            raise EOFError('no frame left: the stand-in waited for one the engine would not send')
        return self.script.pop(0)


def staged(rid, state):
    return (STAGED, struct.pack('<QQQQII', rid, 0, 0, 0, state, 0))


img = (3, 3, bytes(588 * 9))
other = (TOKENS, struct.pack('<QII', 7, 0, 0))  # another request's frame, read while the stand-in waits

# a whole-frame request: kStage, then (another frame, a kStaged granted) read, then the SUBMIT
e = Fake([other, staged(1, 1)])
enable_leases(e)
try:
    pixel_submit(e, 0x10, [5] * 8, [img], tail=[6] * 4, pull=False)
except EOFError as x:
    check(False, 'the whole-frame SUBMIT went: %s' % x)
kinds = [t for t, _ in e.sent]
check(kinds == [STAGE, SUBMIT], 'kStage then SUBMIT were sent (%s)' % kinds)
check(not e.script, 'the stand-in read up to its kStaged granted before the SUBMIT (%d scripted frames left unread)' % len(e.script))
check(e.frame() == other, "the other request's frame read meanwhile comes back from e.frame()")
check(e.frame() == staged(1, 1), 'and the kStaged after it, in order')

# a caller that keeps frames (pull_serve_test's e.kept, read first by its gather): they go there, in order
e4 = Fake([other, staged(1, 1)])
enable_leases(e4)
e4.kept = []
pixel_submit(e4, 0x13, [5] * 8, [img], tail=[6] * 4, pull=False)
check(e4.kept == [other, staged(1, 1)], "with e.kept the frames read while it waited are kept there, in order")

# the negative control: a reader that never grants: the stand-in does not send the SUBMIT
e2 = Fake([staged(1, 4)])  # refused
enable_leases(e2)
try:
    pixel_submit(e2, 0x11, [5] * 8, [img], tail=[6] * 4, pull=False)
    sent_submit = SUBMIT in [t for t, _ in e2.sent]
except (EOFError, RuntimeError):
    sent_submit = False
check(not sent_submit, 'control: a lease refused, no SUBMIT sent')

# a pulling request: no wait (its SUBMIT is under the text bound)
e3 = Fake([])
enable_leases(e3)
pixel_submit(e3, 0x12, [5] * 8, [img], tail=[6] * 4, pull=True)
check([t for t, _ in e3.sent] == [STAGE, SUBMIT], 'a pulling request: kStage and SUBMIT at once, nothing read')

print('lease_stage_selftest: %s' % ('FAIL' if fails else 'PASS'))
sys.exit(fails)
