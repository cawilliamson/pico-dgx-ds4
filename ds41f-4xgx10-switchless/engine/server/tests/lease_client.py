#!/usr/bin/env python3
"""A front-end stand-in of protocol 9 (kVersionLease): pixel_client's PullEngine that reads the 56-byte
Caps, stages a request's lease (kStage, its whole size) before its SUBMIT, and keeps every kStaged and kWait kWaitLease it is sent
(self.staged[req_id], self.lease_waits[req_id]) instead of returning them. Used by lease_serve_test.py."""
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import Engine  # noqa: E402
from pixel_client import CAPS, PIXELS, PULL, PullEngine  # noqa: E402

VERSION_LEASE = 9
STAGE, STAGED, WAIT = 0x08, 0x89, 0x86
STAGE_FINAL = 1
GRANTED, READ_ENDED, CLOSED, REFUSED = 1, 2, 3, 4
MAY_READ_AGAIN = 1
WAIT_LEASE = 5
PIXELS_GONE = 1


class LeaseEngine(PullEngine):
    def __init__(self, path, version=VERSION_LEASE):
        self.staged, self.lease_waits, self.gone = {}, {}, set()
        Engine.__init__(self, path, version)  # the HELLOs; Caps read below (56 bytes on protocol 9)
        self.images, self.pulls, self.answer = {}, [], None
        t, p = Engine.frame(self)
        assert t == CAPS, t
        self.caps = struct.unpack('<IIQ', p[:16])
        if version >= VERSION_LEASE:
            assert len(p) == 56, len(p)
            (self.lease_max, self.lease_unit, self.pull_window, self.text_frame_max, self.linger_ms, _) = struct.unpack('<QQQQII', p[16:56])

    def stage(self, rid, f, e, w, final=False):
        self.send(STAGE, struct.pack('<QQQQII', rid, f, e, w, STAGE_FINAL if final else 0, 0))

    def frame(self):
        """The next frame that is not a kStaged, a kWait kWaitLease or a kPull (those are kept, or answered: a request in `gone` is
        answered kPixelsGone with no bytes)."""
        while True:
            t, p = Engine.frame(self)
            if t == STAGED:
                rid, fb, eb, wb, st, fl = struct.unpack('<QQQQII', p[:40])
                self.staged.setdefault(rid, []).append((time.time(), st, fl, fb, eb, wb))
                continue
            if t == WAIT and len(p) >= 8 and struct.unpack('<QI', p[:12])[1] == WAIT_LEASE:
                self.lease_waits.setdefault(struct.unpack('<Q', p[:8])[0], []).append(time.time())
                continue
            if t == PULL:
                rid, k, _ = struct.unpack('<QII', p[:16])
                self.pulls.append((rid, k))
                if rid in self.gone:
                    self.send(PIXELS, struct.pack('<QII', rid, k, PIXELS_GONE))
                    continue
                imgs = self.images.get(rid)
                if imgs is not None:
                    b = imgs[k][2] if self.answer is None else self.answer(rid, k, imgs[k][2])
                    if b is not None:
                        self.send(PIXELS, struct.pack('<QII', rid, k, 0) + b)
                continue
            return t, p

    def states(self, rid):
        return [s[1] for s in self.staged.get(rid, [])]
