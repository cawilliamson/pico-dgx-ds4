"""CPU tests of the media worker's PLAN and PIXELS calls and DeepSeek's limits; no model, no GPU, no network, no torch.

    python3 -m unittest discover -s tools/vision -p test_media_worker_pull.py -v

plan_per_format: PLAN reads a PNG by verify(), a JPEG by a draft at 1/8 of each side, anything else by a full load; a truncated
JPEG and a broken PNG are refused at PLAN (before the request goes to the engine), with their grid, rows, hash and size otherwise.
side_rule: 8,192 pixels a side taken, 8,193 refused from the header with nothing decoded; 4,096 for a request of 15 or more images.
pixels_reopen: PIXELS reopens the bytes and answers the same padded image as the whole-request path, the hash PLAN said.
url_bytes: PLAN of an http(s) record answers the fetched bytes; of an inline one, none.
decodes: --decodes PLAN calls decode at once (3 by default), --pixel-decodes PIXELS calls (2 by default).
reachability: a URL whose host this worker cannot connect to is code "unreachable" (asked of another worker); once connected, final.
"""
import base64
import io
import json
import os
import socket
import struct
import sys
import threading
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("VISION_REF", os.path.join(HERE, "..", "..", "ref"))


def worker(*extra):
    """The worker as production imports it, with its flags (a real config directory: the reference's inference/config.json)."""
    sys.modules.pop("media_worker", None)
    argv, sys.argv = sys.argv, ["media_worker.py", "--model", REF, *extra]
    sys.path.insert(0, HERE)
    try:
        import media_worker
    finally:
        sys.argv = argv
        sys.path.remove(HERE)
    return media_worker


def encoded(w, h, fmt, seed=1):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, format=fmt)
    return b.getvalue()


def flat_png(w, h):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(b, format="PNG")
    return b.getvalue()


def record(raw):
    return {"data": base64.b64encode(raw).decode()}


def call(port, body):
    """One call over the wire: its frames (JSON, bytes) until a frame that ends it (an error, a PLAN or PIXELS answer, the end frame)."""
    with socket.create_connection(("127.0.0.1", port)) as s:
        j = json.dumps(body).encode()
        s.sendall(struct.pack("<I", len(j)) + j)
        out = []
        f = s.makefile("rb")
        while True:
            (n,) = struct.unpack("<I", f.read(4))
            h = json.loads(f.read(n))
            (m,) = struct.unpack("<Q", f.read(8))
            out.append((h, f.read(m)))
            if not h.get("ok") or "images" in h or "plan" in body or "pixels" in body:
                return out


class Served:
    def __init__(self, mw):
        self.srv = mw.S(("127.0.0.1", 0), mw.H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class PlanPerFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def test_each_format_planned_with_its_grid_rows_hash_and_size(self):
        for fmt in ("PNG", "JPEG", "WEBP", "GIF"):
            raw = encoded(300, 200, fmt)
            hdr, data = self.mw.plan_call({"plan": record(raw)})
            rows, grid = self.mw.grid_of(300, 200)
            self.assertEqual((hdr["width"], hdr["height"], hdr["rows"], tuple(hdr["grid"]), hdr["bytes"]), (300, 200, rows, grid, len(raw)), fmt)
            self.assertEqual(hdr["hash"], self.mw.digest_of(raw), fmt)
            self.assertEqual(data, b"", "an inline record: no bytes back (" + fmt + ")")

    def test_the_plan_says_the_whole_sha256_and_the_detail(self):
        import hashlib

        raw = encoded(300, 200, "PNG")
        hdr, _ = self.mw.plan_call({"plan": record(raw)})
        self.assertEqual(hdr["sha"], hashlib.sha256(raw).hexdigest(), "the image's bytes' SHA-256, whole: the engine's key for what it stores")
        self.assertEqual(hdr["low"], False)
        self.assertEqual(hdr["hash"], int.from_bytes(bytes.fromhex(hdr["sha"])[:8], "little"), "the 64-bit hash is the first 8 bytes of it")
        low = dict(record(raw), detail="low")
        hl, _ = self.mw.plan_call({"plan": low})
        self.assertEqual(hl["sha"], hashlib.sha256(raw + b"\0detail=low").hexdigest(), "at detail low the detail's mark is in it")
        self.assertEqual(hl["low"], True)
        self.assertNotEqual(hl["sha"], hdr["sha"], "low and original of the same bytes are two keys")

    def test_the_check_by_format(self):
        from PIL import GifImagePlugin, JpegImagePlugin, PngImagePlugin

        seen = []
        patched = [(PngImagePlugin.PngImageFile, "verify"), (JpegImagePlugin.JpegImageFile, "draft"), (GifImagePlugin.GifImageFile, "load"),
                   (PngImagePlugin.PngImageFile, "load"), (JpegImagePlugin.JpegImageFile, "load")]
        saved = [(cls, name, cls.__dict__.get(name)) for cls, name in patched]

        def spy(cls, name):
            real = getattr(cls, name)

            def f(self, *a, **k):
                seen.append((self.format, name))
                return real(self, *a, **k)
            return f
        for cls, name in patched:
            setattr(cls, name, spy(cls, name))
        try:
            for fmt in ("PNG", "JPEG", "GIF"):
                seen.clear()
                self.mw.plan_call({"plan": record(encoded(64, 48, fmt))})
                if fmt == "PNG":
                    self.assertIn(("PNG", "verify"), seen)
                    self.assertNotIn(("PNG", "load"), seen, "verify only: no decode of the pixels")
                elif fmt == "JPEG":
                    self.assertEqual([x for x in seen if x[0] == "JPEG"][:2], [("JPEG", "draft"), ("JPEG", "load")])
                else:
                    self.assertIn(("GIF", "load"), seen, "any other format: a full load")
        finally:
            for cls, name, real in saved:
                if real is None:
                    delattr(cls, name)
                else:
                    setattr(cls, name, real)

    def test_a_truncated_jpeg_is_refused_at_plan(self):
        plan = self.mw.plan_call  # outside the check: a worker without PLAN fails here, not inside assertRaises
        raw = encoded(640, 480, "JPEG")
        plan({"plan": record(raw)})
        with self.assertRaises((OSError, SyntaxError, ValueError)):
            plan({"plan": record(raw[: len(raw) * 2 // 3])})

    def test_a_broken_png_is_refused_at_plan(self):
        plan = self.mw.plan_call
        raw = bytearray(encoded(320, 240, "PNG"))
        plan({"plan": record(bytes(raw))})
        at = raw.find(b"IDAT") + 40
        raw[at:at + 16] = b"\x00" * 16  # the compressed data changed: its chunk's CRC no longer matches
        with self.assertRaises((OSError, SyntaxError, ValueError)):
            plan({"plan": record(bytes(raw))})
        with self.assertRaises((OSError, SyntaxError, ValueError)):
            plan({"plan": record(encoded(320, 240, "PNG")[:-100])})  # cut short

    def test_a_broken_file_is_an_error_frame_over_the_wire(self):
        srv = Served(self.mw)
        try:
            raw = encoded(640, 480, "JPEG")
            (h, b), = call(srv.port, {"plan": record(raw[:2000])})
            self.assertFalse(h["ok"])
            self.assertEqual(b, b"")
            (h, b), = call(srv.port, {"plan": record(raw)})
            self.assertTrue(h["ok"], h)
        finally:
            srv.close()


class SideRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def test_8192_taken_and_8193_refused(self):
        hdr, _ = self.mw.plan_call({"plan": record(flat_png(8192, 16))})
        self.assertEqual(hdr["width"], 8192)
        hdr, _ = self.mw.plan_call({"plan": record(flat_png(16, 8192))})
        self.assertEqual(hdr["height"], 8192)
        for w, h in ((8193, 16), (16, 8193)):
            with self.assertRaisesRegex(self.mw.MediaError, r"at most 8192 pixels a side"):
                self.mw.plan_call({"plan": record(flat_png(w, h))})
            with self.assertRaisesRegex(self.mw.MediaError, r"at most 8192 pixels a side"):
                self.mw.pixels_call({"pixels": record(flat_png(w, h))})

    def test_the_refusal_decodes_nothing(self):
        raw = flat_png(8193, 8)
        calls = []
        real = Image.Image.load
        Image.Image.load = lambda self, *a, **k: calls.append(1) or real(self, *a, **k)
        try:
            with self.assertRaises(self.mw.MediaError):
                self.mw.plan_call({"plan": record(raw)})
            with self.assertRaises(self.mw.MediaError):
                self.mw.plan(raw)
        finally:
            Image.Image.load = real
        self.assertEqual(calls, [])

    def test_4096_for_a_request_of_15_images(self):
        raw = flat_png(4097, 8)
        self.assertEqual(self.mw.side_limit(None, 14), 8192)
        self.assertEqual(self.mw.side_limit(None, 15), 4096)
        self.assertEqual(self.mw.side_limit(4096), 4096)
        self.mw.plan_call({"plan": record(raw)})  # alone: taken
        with self.assertRaisesRegex(self.mw.MediaError, r"at most 4096 pixels a side \(a request of 15 or more images\)"):
            self.mw.plan_call({"plan": record(raw), "max_side": 4096})  # the front-end says the request has 15 or more
        ok = list(self.mw.handle({"images": [record(flat_png(4097, 8))] + [record(flat_png(8, 8))] * 13}))
        self.assertEqual(len(ok), 14)
        with self.assertRaisesRegex(self.mw.MediaError, r"at most 4096"):
            list(self.mw.handle({"images": [record(flat_png(4097, 8))] + [record(flat_png(8, 8))] * 14}))

    def test_a_much_larger_image_is_refused_in_the_rules_words(self):
        raw = flat_png(20000, 20000)  # over twice PIL's limit (8192 squared): PIL refuses it at its open
        with self.assertRaisesRegex(self.mw.MediaError, r"larger than 8192 pixels a side"):
            self.mw.plan_call({"plan": record(raw)})


class PixelsReopenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def test_pixels_is_the_whole_paths_image_and_plans_hash(self):
        for fmt in ("PNG", "JPEG"):
            raw = encoded(517, 301, fmt, seed=3)
            plan, _ = self.mw.plan_call({"plan": record(raw)})
            hdr, px = self.mw.pixels_call({"pixels": record(raw)})
            want, rows, grid = self.mw.measure(raw)
            self.assertTrue(np.array_equal(px, want), fmt)
            self.assertEqual((hdr["hash"], hdr["rows"], tuple(hdr["grid"])), (plan["hash"], plan["rows"], tuple(plan["grid"])), fmt)
            self.assertEqual(px.nbytes, 588 * grid[0] * grid[1])

    def test_over_the_wire(self):
        srv = Served(self.mw)
        try:
            raw = encoded(400, 300, "PNG", seed=5)
            (h, b), = call(srv.port, {"pixels": record(raw)})
            want, rows, grid = self.mw.measure(raw)
            self.assertTrue(h["ok"], h)
            self.assertEqual(b, want.tobytes())
            self.assertEqual(h["image"]["rows"], rows)
        finally:
            srv.close()


class UrlBytesTests(unittest.TestCase):
    def test_plan_answers_the_fetched_bytes_of_a_url_record_only(self):
        mw = worker()
        raw = encoded(64, 64, "PNG")
        real = mw.fetch
        mw.fetch = lambda rec, *a, **k: raw  # a stand-in for the download (no network here)
        try:
            _, data = mw.plan_call({"plan": {"url": "https://example.invalid/a.png"}})
            self.assertEqual(data, raw)
            _, data = mw.plan_call({"plan": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}})
            self.assertEqual(data, b"")
        finally:
            mw.fetch = real
        self.assertTrue(mw.is_url({"source": {"url": "http://x/y"}}))
        self.assertFalse(mw.is_url({"source": {"url": "http://x/y", "data": "AAAA"}}))


class ReachabilityTests(unittest.TestCase):
    """A URL whose host this worker cannot connect to (refused) is answered with code "unreachable" (the front-end asks another
    worker); once the connection is made, anything (silence, HTTP 404, bytes that are no image) is final, with no such code."""

    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "1")
        cls.mw._public = lambda host, kind="image": host  # these hosts are local: the public-address rule is not what is tested

    def http_server(self, handler):
        import http.server

        srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def test_refused_is_unreachable(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nobody listens there now
        with self.assertRaises(self.mw.Unreachable):
            self.mw.plan_call({"plan": {"url": "http://127.0.0.1:%d/a.png" % port}})

    def test_silent_after_connecting_is_final(self):
        # the connection is made (the listener's backlog takes it) and nothing comes: the host was reached, so the answer is final
        # (another worker would only wait as long again)
        l = socket.socket()
        l.bind(("127.0.0.1", 0))
        l.listen(4)
        self.addCleanup(l.close)
        with self.assertRaises(self.mw.MediaError) as cm:
            self.mw.plan_call({"plan": {"url": "http://127.0.0.1:%d/a.png" % l.getsockname()[1]}})
        self.assertNotIsInstance(cm.exception, self.mw.Unreachable)

    def test_an_answer_of_the_host_is_final(self):
        import http.server

        class NotFound(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_error(404)

            def log_message(self, *a):
                pass
        port = self.http_server(NotFound)
        with self.assertRaises(Exception) as cm:
            self.mw.plan_call({"plan": {"url": "http://127.0.0.1:%d/a.png" % port}})
        self.assertNotIsInstance(cm.exception, self.mw.Unreachable)

        class NotAnImage(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "5")
                self.end_headers()
                self.wfile.write(b"hello")

            def log_message(self, *a):
                pass
        port = self.http_server(NotAnImage)
        with self.assertRaises(Exception) as cm:
            self.mw.plan_call({"plan": {"url": "http://127.0.0.1:%d/a.png" % port}})
        self.assertNotIsInstance(cm.exception, self.mw.Unreachable)

    def test_the_error_frame_says_unreachable(self):
        srv = Served(self.mw)
        try:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
            (h, _), = call(srv.port, {"plan": {"url": "http://127.0.0.1:%d/a.png" % port}})
            self.assertEqual((h["ok"], h.get("code")), (False, "unreachable"), h)
            (h, _), = call(srv.port, {"plan": record(b"not an image")})
            self.assertFalse(h["ok"])
            self.assertIsNone(h.get("code"), "a file that is no image is final")
        finally:
            srv.close()


class DecodesTests(unittest.TestCase):
    """The lanes' widths: --decodes PLAN calls decode at once (3 by default), --pixel-decodes PIXELS calls (2 by default). Two calls
    that each wait for the other finish together when their lane is two wide; in a lane one wide the second waits for the first (the
    wait times out and the first answers an error)."""

    def two_at_once(self, kind, *flags):
        mw = worker(*flags)
        barrier = threading.Barrier(2, timeout=3)
        name = "plan_call" if kind == "plan" else "pixels_call"
        real = getattr(mw, name)

        def meeting(req, *a, **k):  # pixels_call(req, gone=...)
            barrier.wait()
            return real(req, *a, **k)
        setattr(mw, name, meeting)
        srv = Served(mw)
        try:
            raw = encoded(64, 64, "PNG")
            got = []
            ts = [threading.Thread(target=lambda: got.append(call(srv.port, {kind: record(raw)})[0][0]["ok"])) for _ in range(2)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)
            return got
        finally:
            srv.close()

    def test_two_plan_decodes_by_default(self):
        self.assertEqual(self.two_at_once("plan"), [True, True])  # two calls (each its own request) of the three slots

    def test_one_plan_at_a_time_with_one(self):
        got = self.two_at_once("plan", "--decodes", "1")
        self.assertIn(False, got, "the first call's wait for a second one cannot end: one call at a time")

    def test_two_pixels_calls_by_default(self):
        self.assertEqual(self.two_at_once("pixels"), [True, True])

    def test_one_pixels_call_at_a_time_with_one(self):
        self.assertIn(False, self.two_at_once("pixels", "--pixel-decodes", "1"))


class FlagsTests(unittest.TestCase):
    def test_the_defaults(self):
        mw = worker()
        self.assertEqual((mw.a.max_images, mw.a.max_side, mw.a.decodes, mw.a.pixel_decodes), (600, 8192, 3, 2))
        self.assertFalse(hasattr(mw.a, "max_image_pixels"), "--max-image-pixels is gone: the side rule replaces it")
        self.assertEqual(Image.MAX_IMAGE_PIXELS, 8192 * 8192)


if __name__ == "__main__":
    unittest.main()
