"""CPU tests of the media worker's side of the memory lend: the
per-call charge from an image's header (one rule with the front-end's, held to the shared table charge_cases.json), the lease each
call names (a call that does not fit its lease, or the container's limit, is answered `over_lease` at once and never waits), a pixel
call charged when it takes its lane slot, the fetch-only call, and the worker's start id in its ping answer.

    python3 -m unittest test_media_worker_lend -v
"""
import http.server
import io
import json
import os
import socket
import struct
import threading
import time
import unittest

import numpy as np
from PIL import Image

from test_media_worker_pull import Served, encoded, record, worker

HERE = os.path.dirname(os.path.abspath(__file__))
MiB = 1 << 20


def frame_call(port, body, raw=b"", timeout=10):
    """One call; its first frame (JSON, bytes), or None when the worker closed the connection."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        j = json.dumps(body).encode()
        s.sendall(struct.pack("<I", len(j)) + j + raw)
        f = s.makefile("rb")
        head = f.read(4)
        if len(head) < 4:
            return None
        (n,) = struct.unpack("<I", head)
        h = json.loads(f.read(n))
        (m,) = struct.unpack("<Q", f.read(8))
        return h, f.read(m)


def saved(image, fmt, **kw):
    b = io.BytesIO()
    image.save(b, format=fmt, **kw)
    return b.getvalue()


def noise(w, h, mode="RGB", seed=1):
    bands = {"RGB": 3, "RGBA": 4, "CMYK": 4, "L": 1}[mode]
    a = np.random.default_rng(seed).integers(0, 256, (h, w, bands) if bands > 1 else (h, w), dtype=np.uint8)
    return Image.fromarray(a, mode=mode)


class ChargeTableTests(unittest.TestCase):
    def test_the_shared_table(self):
        # one rule in the worker and the front-end: every case of the shared table, a first look and a pixel call
        mw = worker()
        cases = json.load(open(os.path.join(HERE, "charge_cases.json")))["cases"]
        self.assertGreaterEqual(len(cases), 19)
        for c in cases:
            got = mw.charge_of(c)
            self.assertEqual((got["look"], got["pixel"]), (c["look"], c["pixel"]), c["name"])

    def test_the_largest_pixel_charge_covers_every_case(self):
        mw = worker()
        cases = json.load(open(os.path.join(HERE, "charge_cases.json")))["cases"]
        self.assertGreaterEqual(mw.LARGEST_PIXEL_CHARGE, max(c["pixel"] for c in cases))


class ChargeFieldsTests(unittest.TestCase):
    """The rule's inputs, read from a real file's header (no decode)."""

    def fields(self, raw):
        return worker().charge_fields(raw)

    def test_png_modes(self):
        f = self.fields(saved(noise(40, 30), "PNG"))
        self.assertEqual((f["format"], f["width"], f["height"], f["bpp"], f["interlaced"]), ("PNG", 40, 30, 4, False))
        self.assertEqual(self.fields(saved(noise(40, 30).convert("P"), "PNG"))["bpp"], 1)
        self.assertEqual(self.fields(saved(noise(40, 30, "L"), "PNG"))["bpp"], 1)
        grey16 = Image.fromarray(np.full((30, 40), 40000, dtype=np.uint16))
        self.assertEqual(self.fields(saved(grey16, "PNG"))["bpp"], 4, "a 16-bit grey PNG is counted at 4 B a pixel")

    def test_png_interlaced(self):
        raw = saved(noise(40, 30), "PNG")
        # an Adam7 PNG: the IHDR's interlace byte set (Pillow writes none: the header byte is what the rule reads)
        ihdr_at = raw.index(b"IHDR")
        data = bytearray(raw)
        data[ihdr_at + 4 + 12] = 1
        import zlib
        data[ihdr_at + 17:ihdr_at + 21] = struct.pack(">I", zlib.crc32(bytes(data[ihdr_at:ihdr_at + 17])) & 0xFFFFFFFF)
        self.assertTrue(self.fields(bytes(data))["interlaced"])

    def test_jpeg_progressive_and_components(self):
        base = self.fields(saved(noise(64, 48), "JPEG"))
        self.assertEqual((base["format"], base["progressive"], base["components"]), ("JPEG", False, 3))
        prog = self.fields(saved(noise(64, 48), "JPEG", progressive=True))
        self.assertTrue(prog["progressive"])
        self.assertEqual(self.fields(saved(noise(64, 48, "CMYK"), "JPEG"))["components"], 4)
        self.assertEqual(self.fields(saved(noise(64, 48, "L"), "JPEG"))["components"], 1)

    def test_webp_animated_and_gif(self):
        frames = [noise(32, 32, seed=i) for i in range(2)]
        b = io.BytesIO()
        frames[0].save(b, format="WEBP", save_all=True, append_images=frames[1:], duration=100)
        self.assertTrue(self.fields(b.getvalue())["animated"])
        self.assertFalse(self.fields(saved(noise(32, 32), "WEBP"))["animated"])
        g = self.fields(saved(noise(32, 32).convert("P"), "GIF"))
        self.assertEqual((g["format"], g["width"]), ("GIF", 32))

    def test_file_bytes(self):
        raw = saved(noise(40, 30), "PNG")
        self.assertEqual(self.fields(raw)["file_bytes"], len(raw))


class LeaseTests(unittest.TestCase):
    def test_a_call_over_its_lease_is_answered_at_once(self):
        # the lease's W is smaller than the call's charge: answered at once with over_lease and the charge, no decode, no wait
        mw = worker("--decodes", "1")
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        t0 = time.monotonic()
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need - 1}, "charge": need}, raw)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual((h.get("ok"), h.get("code"), h.get("charge")), (False, "over_lease", need), h)

    def held_reply(self, mw, kind="image"):
        """The worker's first reply of `kind` stops in its send until `gate` is set, its call keeping its
        charge. `entered` is set when it stops."""
        gate, entered = threading.Event(), threading.Event()
        real = mw.send_frame

        def held(s, hdr, data=b""):
            if hdr.get("ok") and kind in hdr and not entered.is_set():
                entered.set()
                gate.wait(10)
            return real(s, hdr, data)
        mw.send_frame = held
        self.addCleanup(gate.set)
        return gate, entered

    def test_a_call_arriving_while_the_leases_previous_call_sends_its_reply_waits_for_its_charge(self):
        # the next call fits once the first has given back its charge, so it waits for that, never over_lease
        mw = worker()
        gate, entered = self.held_reply(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        call = {"plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": need}
        first = []
        t = threading.Thread(target=lambda: first.append(frame_call(srv.port, {"req": 1, **call}, raw, timeout=20)))
        t.start()
        self.assertTrue(entered.wait(10), "the first call never reached its reply")
        self.assertEqual(mw.lease_charged(1), need, "the first call holds its charge while its reply is sent")
        threading.Timer(0.3, gate.set).start()
        h, _ = frame_call(srv.port, {"req": 2, **call}, raw, timeout=20)
        t.join(10)
        self.assertTrue(h.get("ok"), "the second call was answered %r" % (h,))
        self.assertTrue(first and first[0][0].get("ok"), first)
        t0 = time.monotonic()
        while mw.lease_charged(1) and time.monotonic() - t0 < 2:
            time.sleep(0.01)
        self.assertEqual(mw.lease_charged(1), 0, "both charges are given back")

    def test_the_containers_limit_waits_for_a_sending_call_too(self):
        # the same for the container's limit
        mw = worker("--idle-mib", "16")
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        mw.memory_max = lambda: (16 << 20) + need + 10  # room for one call
        gate, entered = self.held_reply(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        first = []
        t = threading.Thread(target=lambda: first.append(frame_call(
            srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": 10 * need}, "charge": need}, raw, timeout=20)))
        t.start()
        self.assertTrue(entered.wait(10), "the first call never reached its reply")
        threading.Timer(0.3, gate.set).start()
        h, _ = frame_call(srv.port, {"req": 2, "plan": {"raw": len(raw)}, "lease": {"id": 2, "w": 10 * need}, "charge": need}, raw, timeout=20)
        t.join(10)
        self.assertTrue(h.get("ok"), "the second call was answered %r" % (h,))

    def test_a_call_that_does_not_fit_even_when_the_sending_calls_give_back_is_answered_at_once(self):
        # control: a call too big even for what the sending calls give back is answered over_lease at once
        mw = worker()
        gate, entered = self.held_reply(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        t = threading.Thread(target=lambda: frame_call(
            srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": need}, raw, timeout=20))
        t.start()
        self.assertTrue(entered.wait(10), "the first call never reached its reply")
        t0 = time.monotonic()
        h, _ = frame_call(srv.port, {"req": 2, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": 2 * need}, raw, timeout=20)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual((h.get("code"), h.get("charge")), ("over_lease", 2 * need), h)
        gate.set()
        t.join(10)

    def test_a_call_over_the_lease_while_another_runs_is_answered_at_once(self):
        # control: a call whose work is still being done is waited for by nobody: over_lease at once
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        self.assertTrue(mw.lease_take(1, need, need), "a call of lease 1 in flight, doing its work")
        t0 = time.monotonic()
        h, _ = frame_call(srv.port, {"req": 2, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": need}, raw, timeout=20)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual((h.get("code"), h.get("charge")), ("over_lease", need), h)
        mw.lease_give(1, need)

    def test_the_wait_for_a_sending_call_is_bounded(self):
        # a reply that never ends holds its charge: the waiting call is answered over_lease after the bound
        mw = worker()
        mw.LEASE_GIVE_WAIT_S = 0.4
        gate, entered = self.held_reply(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        call = {"plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": need}
        t = threading.Thread(target=lambda: frame_call(srv.port, {"req": 1, **call}, raw, timeout=20))
        t.start()
        self.assertTrue(entered.wait(10), "the first call never reached its reply")
        t0 = time.monotonic()
        h, _ = frame_call(srv.port, {"req": 2, **call}, raw, timeout=20)
        waited = time.monotonic() - t0
        self.assertEqual(h.get("code"), "over_lease", h)
        self.assertGreaterEqual(waited, 0.3, "it did not wait for the sending call")
        self.assertLess(waited, 3)
        gate.set()
        t.join(10)

    def test_a_call_within_its_lease_runs(self):
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": need}, "charge": need}, raw)
        self.assertTrue(h.get("ok"), h)
        # the charge goes back in the call's `finally`, just after its answer is sent: read it once that has run
        t0 = time.monotonic()
        while mw.lease_charged(1) and time.monotonic() - t0 < 2:
            time.sleep(0.01)
        self.assertEqual(mw.lease_charged(1), 0, "the call's charge is given back when it ends")

    def test_a_claim_below_the_workers_own_charge_is_over_lease(self):
        # the front-end's charge (Rust) is checked against the worker's own (Python) once the header is read: a lower claim is a
        # charge bug, answered over_lease with the worker's charge, never decoded on the lower claim
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": 10 * need}, "charge": need - 1}, raw)
        self.assertEqual((h.get("code"), h.get("charge")), ("over_lease", need), h)

    def test_the_containers_limit_bounds_every_lease(self):
        # memory.max - idle - what is charged: a call past it is answered over_lease at once, whatever its lease says
        mw = worker("--idle-mib", "16")
        mw.memory_max = lambda: (16 << 20) + 1000  # a container limit just over the idle line
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(90, 70, "PNG")
        need = mw.charge_of(mw.charge_fields(raw))["look"]
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": 10 * need}, "charge": need}, raw)
        self.assertEqual(h.get("code"), "over_lease", h)

    def test_lease_control_calls_are_answered_at_once(self):
        mw = worker("--decodes", "1")
        srv = Served(mw)
        self.addCleanup(srv.close)
        t0 = time.monotonic()
        h, _ = frame_call(srv.port, {"lease": 7, "w": 123456})
        self.assertTrue(h.get("ok"), h)
        self.assertEqual(mw.lease_w(7), 123456)
        h, _ = frame_call(srv.port, {"lease": 7, "end": True})
        self.assertTrue(h.get("ok"), h)
        self.assertIsNone(mw.lease_w(7))
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_leases_the_front_end_no_longer_holds_are_dropped(self):
        # The front-end sends its open leases ({"leases": [ids]}, every 30 s); a record the list left out
        # twice running, with nothing charged, is dropped; one in the list, or one with a call in flight, stays
        mw = worker("--decodes", "1")
        srv = Served(mw)
        self.addCleanup(srv.close)
        for lid in (5, 6, 7):
            frame_call(srv.port, {"lease": lid, "w": 1000})
        self.assertTrue(mw.lease_take(7, 1000, 10), "a call of lease 7 in flight")
        h, _ = frame_call(srv.port, {"leases": [5]})
        self.assertTrue(h.get("ok"), h)
        self.assertEqual((mw.lease_w(5), mw.lease_w(6), mw.lease_w(7)), (1000, 1000, 1000), "one list missing it is not enough")
        h, _ = frame_call(srv.port, {"leases": [5]})
        self.assertTrue(h.get("ok"), h)
        self.assertEqual((mw.lease_w(5), mw.lease_w(6), mw.lease_w(7)), (1000, None, 1000), "dropped after two; kept while charged")
        mw.lease_give(7, 10)

    def test_two_pixel_calls_of_one_lease_on_one_worker_fit_one_pixel_charge(self):
        # A pixel call is charged when it takes its lane slot; one request holds one slot of the pixel lane, so a lease sized for
        # one pixel call takes two pixel calls of its request on one worker, one after the other, never over_lease
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raws = [encoded(64, 64, "PNG", seed=1), encoded(64, 64, "PNG", seed=2)]
        need = max(mw.charge_of(mw.charge_fields(r))["pixel"] for r in raws)
        out = [None, None]

        def one(i):
            out[i] = frame_call(srv.port, {"req": 5, "pixels": {"raw": len(raws[i])}, "lease": {"id": 5, "w": need}, "charge": need},
                                raws[i])
        ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(20)
        self.assertTrue(all(o and o[0].get("ok") for o in out), out)


class FetchTests(unittest.TestCase):
    def test_a_fetch_call_brings_the_urls_bytes_back_undecoded(self):
        # the URL path: the bytes are fetched first (32 MiB charge, no decode), then checked as raw bytes once their header is known
        mw = worker()
        mw._public = lambda host, kind="image": host
        body = b"not an image at all"

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        hs = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=hs.serve_forever, daemon=True).start()
        self.addCleanup(hs.shutdown)
        srv = Served(mw)
        self.addCleanup(srv.close)
        url = "http://127.0.0.1:%d/a.png" % hs.server_address[1]
        h, data = frame_call(srv.port, {"req": 1, "fetch": {"url": url}, "lease": {"id": 1, "w": mw.FETCH_CHARGE},
                                        "charge": mw.FETCH_CHARGE})
        self.assertTrue(h.get("ok"), h)
        self.assertEqual(data, body, "the bytes as they came, not decoded (a fetch is no check)")


class StartIdTests(unittest.TestCase):
    def test_the_ping_carries_the_workers_start_id(self):
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        a, _ = frame_call(srv.port, {"ping": 1})
        b, _ = frame_call(srv.port, {"ping": 1})
        self.assertTrue(a.get("start") and a.get("start") == b.get("start"), (a, b))
        self.assertNotEqual(worker().START_ID, a["start"], "a new worker has a new start id")



class CallBoundsTests(unittest.TestCase):
    """A call's numbers are checked before the worker reads or holds anything for them: a leased call's charge and W, a raw part's
    length, a clip's frames."""

    def served(self):
        mw = worker("--decodes", "1")
        srv = Served(mw)
        self.addCleanup(srv.close)
        return mw, srv

    def test_a_leased_call_claiming_less_than_its_raw_bytes_is_refused_and_its_connection_stays_in_step(self):
        # every image charge counts the file's own bytes: a claim under the raw part's length is an under-claim, answered over_lease,
        # nothing charged, its raw part (within --max-bytes) read and thrown away, so the answer reaches the front-end and the same
        # connection takes the call it retries with
        mw, srv = self.served()
        raw = encoded(90, 70, "PNG")
        pad = raw + b"\0" * (2_000_000 - len(raw))
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
            f = s.makefile("rb")

            def call(body, data):
                j = json.dumps(body).encode()
                s.sendall(struct.pack("<I", len(j)) + j + data)
                head = f.read(4)
                if len(head) < 4:
                    return None
                (n,) = struct.unpack("<I", head)
                h = json.loads(f.read(n))
                (m,) = struct.unpack("<Q", f.read(8))
                f.read(m)
                return h

            h = call({"req": 1, "plan": {"raw": len(pad)}, "lease": {"id": 1, "w": 10 ** 9}, "charge": 1000}, pad)
            self.assertIsNotNone(h, "the connection closed with no answer")
            self.assertEqual(h.get("code"), "over_lease", h)
            self.assertEqual(mw.lease_charged(1), 0)
            try:
                h2 = call({"req": 2, "plan": {"raw": len(raw)}}, raw)
            except OSError as e:
                h2 = e
            self.assertTrue(isinstance(h2, dict) and h2.get("ok"), "the retry on the same connection: %r" % (h2,))

    def test_a_negative_charge_is_refused(self):
        mw, srv = self.served()
        raw = encoded(90, 70, "PNG")
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": 10 ** 9}, "charge": -(2 ** 40)}, raw)
        self.assertFalse(h.get("ok"), h)
        self.assertIn("whole numbers", h.get("error", ""), h)
        self.assertEqual(mw._leases["charged"], 0, "a negative charge reached the container's count")

    def test_a_negative_w_is_refused(self):
        mw, srv = self.served()
        raw = encoded(90, 70, "PNG")
        h, _ = frame_call(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "lease": {"id": 1, "w": -1}, "charge": 1000}, raw)
        self.assertFalse(h.get("ok"), h)
        self.assertNotEqual(h.get("code"), "over_lease", h)
        self.assertIn("whole numbers", h.get("error", ""), h)

    def test_a_raw_part_over_max_bytes_is_refused_at_once(self):
        # a raw length past --max-bytes is never read or thrown away (a peer could hold the thread with it): answered, connection closed
        mw, srv = self.served()
        t0 = time.monotonic()
        h = frame_call(srv.port, {"req": 1, "plan": {"raw": 9 * 10 ** 18}}, timeout=3)
        self.assertLess(time.monotonic() - t0, 3)
        self.assertIsNotNone(h, "no answer")
        self.assertFalse(h[0].get("ok"), h[0])
        self.assertIn("larger than", h[0].get("error", ""), h[0])

    def test_a_clip_asking_more_than_100_frames_is_a_parameter_error(self):
        # the frame decoder takes 1 to 100 frames a clip: more is the call's error, said before any clip is read
        mw, srv = self.served()
        h, _ = frame_call(srv.port, {"req": 1, "videos": [{"url": "data:video/mp4;base64,AAAA", "max_frames": 101}], "frame_budget": 100})
        self.assertFalse(h.get("ok"), h)
        self.assertIn("between 1 and 100", h.get("error", ""), h)


if __name__ == "__main__":
    unittest.main()
