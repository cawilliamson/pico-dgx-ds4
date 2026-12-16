"""CPU tests of the media worker: DeepSeek's limits, fairness between requests, pulled pixels, pings, downloads; no model, no GPU, no
network beyond loopback.

    python3 -m unittest test_media_worker_requests -v

lanes: a URL's download never holds a decode slot; PIXELS calls (a running prefill waits on them) have their own lane that PLAN never
takes; a call past its deadline, or whose client has gone, is dropped before its decode.
reach: only a failure to connect is "unreachable" (another worker may reach the host); once the host answered, a slow or cut body is
final; the download is DeepSeek's 60 s whole; a URL over 8,192 characters is refused.
png: PLAN inflates a PNG's image data, so a broken deflate stream with good chunk CRCs is refused at PLAN, not at PIXELS mid-read.
formats: only JPEG, PNG, GIF and WebP open; an image that decodes to another size than its header said is refused.
detail: `detail: low` downscales the image to fit 512 x 512 (area interpolation) before the usual plan, and is in the image's hash.
allow: the worker answers only the peers --allow names.
raw: a PIXELS call carries an image's bytes raw after its JSON (no base64).
"""
import base64
import http.server
import io
import json
import socket
import struct
import threading
import time
import unittest
import zlib

import numpy as np
from PIL import Image

from test_media_worker_pull import Served, call, encoded, flat_png, record, worker


def call_or_closed(port, body, raw=b""):
    """One call; its first frame (JSON, bytes), or None when the worker closed the connection without an answer."""
    with socket.create_connection(("127.0.0.1", port)) as s:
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


def http_server(test, handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    test.addCleanup(srv.shutdown)
    return srv.server_address[1]


def slow_image_server(test, body, delay):
    """A host that answers its headers at once and the body after `delay` seconds."""

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.flush()
            time.sleep(delay)
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return http_server(test, Slow)


def held_verify(mw):
    """Make PLAN's file check wait for `release` (a decode in progress for as long as a test wants); every image it checks is noted by
    its size in `seen`."""
    entered, release, seen = threading.Event(), threading.Event(), []
    real = mw.verify

    def slow(raw, limit, *a, **k):
        seen.append(len(raw))
        entered.set()
        release.wait(10)
        return real(raw, limit, *a, **k)
    mw.verify = slow
    return entered, release, seen


class LaneTests(unittest.TestCase):
    def test_a_download_holds_no_decode_slot(self):
        mw = worker("--decodes", "1")
        mw._public = lambda host, kind="image": host  # a local host: the public-address rule is not what is tested
        port = slow_image_server(self, encoded(64, 64, "PNG"), 3)
        srv = Served(mw)
        self.addCleanup(srv.close)
        got = []
        t = threading.Thread(target=lambda: got.append(call(srv.port, {"plan": {"url": "http://127.0.0.1:%d/a.png" % port}})))
        t.start()
        time.sleep(0.5)  # the download has started and waits for its body
        t0 = time.monotonic()
        (h, _), = call(srv.port, {"plan": record(encoded(100, 80, "PNG"))})
        took = time.monotonic() - t0
        t.join(20)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "an inline PLAN waited %.1f s for another call's download (--decodes 1)" % took)
        self.assertTrue(got and got[0][0][0]["ok"], got)

    def test_pixels_never_wait_behind_a_plan(self):
        mw = worker("--decodes", "1")
        entered, release, _ = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        t = threading.Thread(target=lambda: call(srv.port, {"plan": record(encoded(90, 70, "PNG"))}))
        t.start()
        self.assertTrue(entered.wait(5))
        t0 = time.monotonic()
        (h, _), = call(srv.port, {"pixels": record(encoded(64, 48, "PNG"))})
        took = time.monotonic() - t0
        release.set()
        t.join(20)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 2, "a PIXELS call waited %.1f s behind a PLAN's decode" % took)

    def test_a_call_past_its_deadline_is_dropped_before_its_decode(self):
        mw = worker("--decodes", "1")
        entered, release, seen = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        t = threading.Thread(target=lambda: call(srv.port, {"plan": record(encoded(90, 70, "PNG"))}))
        t.start()
        self.assertTrue(entered.wait(5))
        late = encoded(33, 31, "PNG", seed=7)
        got = []
        t2 = threading.Thread(target=lambda: got.append(call_or_closed(srv.port, {"plan": record(late), "timeout_ms": 300})))
        t2.start()
        time.sleep(1.0)  # its 300 ms are long gone when the slot frees
        release.set()
        t.join(20)
        t2.join(20)
        time.sleep(0.3)
        self.assertNotIn(len(late), seen, "the call past its deadline was decoded anyway")
        self.assertFalse(got and got[0] and got[0][0].get("ok"), got)

    def test_a_call_whose_client_left_is_dropped_before_its_decode(self):
        mw = worker("--decodes", "1")
        entered, release, seen = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        t = threading.Thread(target=lambda: call(srv.port, {"plan": record(encoded(90, 70, "PNG"))}))
        t.start()
        self.assertTrue(entered.wait(5))
        gone = encoded(35, 29, "PNG", seed=9)
        with socket.create_connection(("127.0.0.1", srv.port)) as s:
            j = json.dumps({"plan": record(gone)}).encode()
            s.sendall(struct.pack("<I", len(j)) + j)
            time.sleep(0.3)
        # the client has closed while its call waits for the decode slot
        release.set()
        t.join(20)
        time.sleep(0.5)
        self.assertNotIn(len(gone), seen, "the call whose client had gone was decoded anyway")

    def test_the_lanes_flags(self):
        mw = worker()
        self.assertEqual((mw.a.decodes, mw.a.pixel_decodes, mw.a.fetches, mw.a.fetch_timeout_s), (3, 2, 16, 60))


class ReachTests(unittest.TestCase):
    """Only a failure before the host answered is "unreachable" (DNS, refused, unroutable, a connect timeout): another worker may reach
    it. Once connected, anything (a slow or cut body) is final: the client's 400, never four workers downloading it in turn."""

    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "1")
        cls.mw._public = lambda host, kind="image": host

    def test_a_slow_body_is_final(self):
        class Trickle(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "1000")
                self.end_headers()
                for _ in range(20):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.25)

            def log_message(self, *a):
                pass
        port = http_server(self, Trickle)
        with self.assertRaises(self.mw.MediaError) as cm:
            self.mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})
        self.assertNotIsInstance(cm.exception, self.mw.Unreachable, "the host answered: a slow body is final")

    def test_a_body_cut_mid_way_is_final(self):
        class Cut(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "100000")
                self.end_headers()
                self.wfile.write(b"x" * 100)
                self.wfile.flush()
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # a reset, not a close
                self.connection.close()

            def log_message(self, *a):
                pass
        port = http_server(self, Cut)
        with self.assertRaises(self.mw.MediaError) as cm:
            self.mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})
        self.assertNotIsInstance(cm.exception, self.mw.Unreachable, "the host answered: a cut body is final")

    def test_a_connect_failure_is_unreachable(self):
        real = socket.create_connection

        def timed_out(*a, **k):
            raise TimeoutError("timed out")
        socket.create_connection = timed_out
        try:
            with self.assertRaises(self.mw.Unreachable):
                self.mw.fetch({"url": "http://127.0.0.1:9/a.png"})
        finally:
            socket.create_connection = real
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaises(self.mw.Unreachable):
            self.mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})

    def test_a_name_that_does_not_resolve_is_unreachable(self):
        mw = worker()
        real = socket.getaddrinfo

        def no_name(*a, **k):
            raise socket.gaierror(-2, "Name or service not known")
        socket.getaddrinfo = no_name
        try:
            with self.assertRaises(mw.Unreachable):
                mw.fetch({"url": "http://no-such-host.test/a.png"})
        finally:
            socket.getaddrinfo = real

    def test_a_url_over_8192_characters_is_refused(self):
        with self.assertRaisesRegex(self.mw.MediaError, "8192 characters"):
            self.mw.fetch({"url": "http://127.0.0.1/" + "a" * 8200})


def png_chunks(raw):
    out, at = [], 8
    while at < len(raw):
        (n,) = struct.unpack(">I", raw[at:at + 4])
        out.append((raw[at + 4:at + 8], raw[at + 8:at + 8 + n]))
        at += 12 + n
    return out


def png_of(chunks):
    """A PNG of these chunks, every CRC right."""
    out = b"\x89PNG\r\n\x1a\n"
    for kind, data in chunks:
        out += struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return out


def with_idat(raw, idat):
    chunks = [c for c in png_chunks(raw) if c[0] != b"IDAT"]
    return png_of(chunks[:-1] + [(b"IDAT", idat)] + chunks[-1:])


class PngTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def assert_whole_decode_fails(self, raw):
        with self.assertRaises(Exception, msg="the whole decode (PIXELS) must fail on it, else the test shows nothing"):
            Image.open(io.BytesIO(raw)).convert("RGB")

    def test_a_broken_deflate_stream_with_good_crcs_is_refused_at_plan(self):
        raw = encoded(320, 240, "PNG")
        idat = b"".join(d for k, d in png_chunks(raw) if k == b"IDAT")
        broken = with_idat(raw, idat[:2] + bytes(b ^ 0x5A for b in idat[2:400]) + idat[400:])
        Image.open(io.BytesIO(broken)).verify()  # every chunk and CRC good: verify() alone takes it
        self.assert_whole_decode_fails(broken)
        with self.assertRaises((OSError, SyntaxError, ValueError)):
            self.mw.plan_call({"plan": record(broken)})

    def test_a_short_deflate_stream_is_refused_at_plan(self):
        raw = encoded(320, 240, "PNG")
        data = zlib.decompress(b"".join(d for k, d in png_chunks(raw) if k == b"IDAT"))
        short = with_idat(raw, zlib.compress(data[: len(data) // 2]))  # a whole stream, half the rows
        # Pillow decodes it without an error, the missing rows blank (measured, Pillow 12.3.0): a picture that is not the file's
        Image.open(io.BytesIO(short)).convert("RGB")
        with self.assertRaises((OSError, SyntaxError, ValueError)):
            self.mw.plan_call({"plan": record(short)})

    def test_good_pngs_pass_in_every_layout(self):
        for mode in ("RGB", "RGBA", "L", "LA", "P", "1", "I;16"):
            im = Image.new(mode, (37, 23))
            b = io.BytesIO()
            im.save(b, format="PNG")
            self.mw.plan_call({"plan": record(b.getvalue())})
        # an interlaced (Adam7) PNG: Pillow does not write one, so the rows are laid out here
        w, h = 37, 23
        rows = b""
        for xs, ys, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
            pw, ph = (w - xs + dx - 1) // dx if w > xs else 0, (h - ys + dy - 1) // dy if h > ys else 0
            if pw and ph:
                rows += (b"\x00" + b"\x10\x20\x30" * pw) * ph
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 1)
        interlaced = png_of([(b"IHDR", ihdr), (b"IDAT", zlib.compress(rows)), (b"IEND", b"")])
        self.assertEqual(Image.open(io.BytesIO(interlaced)).convert("RGB").getpixel((5, 5)), (0x10, 0x20, 0x30))
        hdr, _ = self.mw.plan_call({"plan": record(interlaced)})
        self.assertEqual((hdr["width"], hdr["height"]), (37, 23))


def ico_with(png):
    """An ICO whose one entry says 256 x 256 and holds `png` (of any size)."""
    return struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 22) + png


class FormatTests(unittest.TestCase):
    def test_only_the_four_formats_open(self):
        mw = worker()
        for fmt in ("BMP", "TIFF", "PPM", "ICO"):
            raw = encoded(64, 48, fmt)
            with self.assertRaises(mw.MediaError, msg=fmt):
                mw.plan_call({"plan": record(raw)})
            with self.assertRaises(mw.MediaError, msg=fmt):
                mw.pixels_call({"pixels": record(raw)})
        for fmt in ("JPEG", "PNG", "GIF", "WEBP"):
            mw.plan_call({"plan": record(encoded(64, 48, fmt))})

    def test_an_image_that_decodes_larger_than_its_header_is_refused(self):
        # Pillow 12.3.0 opens an ICO at its embedded PNG's own size (the side rule then sees it), and the four formats report the size they
        # decode to: no file here decodes larger than its header. The check after the load is for a decoder that does: a stand-in
        # decode that gives twice the width.
        mw = worker()
        raw = flat_png(300, 200)
        real = Image.Image.convert
        Image.Image.convert = lambda self, *a, **k: real(self, *a, **k).resize((2 * self.width, self.height))
        try:
            with self.assertRaisesRegex(mw.MediaError, "header"):
                mw.pixels_call({"pixels": record(raw)})
        finally:
            Image.Image.convert = real
        raw = ico_with(flat_png(11000, 20))
        self.assertEqual(Image.open(io.BytesIO(raw)).size, (11000, 20), "Pillow opens the ICO at its PNG's size")
        with self.assertRaises(mw.MediaError):
            mw.plan_call({"plan": record(raw)})


class DetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker()

    def test_low_is_downscaled_to_fit_512_before_the_plan(self):
        mw = self.mw
        raw = encoded(2000, 1000, "PNG", seed=4)
        hi, _ = mw.plan_call({"plan": record(raw)})
        lo, _ = mw.plan_call({"plan": dict(record(raw), detail="low")})
        rows, grid = mw.grid_of(512, 256)
        self.assertEqual((lo["rows"], tuple(lo["grid"])), (rows, grid), "planned as the 512 x 256 image")
        self.assertEqual((lo["width"], lo["height"]), (2000, 1000), "the size reported is the file's (the side rule's)")
        self.assertNotEqual(lo["hash"], hi["hash"], "low and original of the same bytes are different images")
        hdr, px = mw.pixels_call({"pixels": dict(record(raw), detail="low")})
        self.assertEqual((hdr["rows"], tuple(hdr["grid"]), hdr["hash"]), (lo["rows"], tuple(lo["grid"]), lo["hash"]))
        small = Image.open(io.BytesIO(raw)).convert("RGB").resize((512, 256), Image.Resampling.BOX)
        self.assertTrue(np.array_equal(px, mw.pad(small, grid)), "the pixels are the 512 x 256 image's, padded as usual")
        for d in ("high", "original", "auto"):
            same, _ = mw.plan_call({"plan": dict(record(raw), detail=d)})
            self.assertEqual(same, dict(hi, ms=same["ms"]), d)

    def test_low_of_a_small_image_keeps_its_size_and_its_own_hash(self):
        mw = self.mw
        raw = encoded(300, 200, "JPEG")
        hi, _ = mw.plan_call({"plan": record(raw)})
        lo, _ = mw.plan_call({"plan": dict(record(raw), detail="low")})
        self.assertEqual((lo["rows"], lo["grid"]), (hi["rows"], hi["grid"]))
        self.assertNotEqual(lo["hash"], hi["hash"])

    def test_the_long_side_is_rounded_as_deepseek_recipe_rounds_it(self):
        # deepseek-recipe-image limit_image_mat: ratio = 512 / long side; each side (x * ratio).round(), at least 1
        self.assertEqual(self.mw.low_size(1000, 333), (512, 170))  # 170.496 -> 170
        self.assertEqual(self.mw.low_size(1001, 1), (512, 1))
        self.assertEqual(self.mw.low_size(500, 300), (500, 300))
        self.assertEqual(self.mw.low_size(3, 4096), (1, 512))  # 0.375 -> 0 -> at least 1


class AllowTests(unittest.TestCase):
    def test_a_peer_outside_the_list_gets_no_answer(self):
        mw = worker()
        mw.a.allow = "192.0.2.33,198.51.100.33"  # rank 0's fabric addresses, as --allow sets it
        srv = Served(mw)
        self.addCleanup(srv.close)
        self.assertIsNone(call_or_closed(srv.port, {"plan": record(encoded(64, 48, "PNG"))}), "a peer not on the list was answered")
        mw.a.allow = "192.0.2.33,127.0.0.1"
        h, _ = call_or_closed(srv.port, {"plan": record(encoded(64, 48, "PNG"))})
        self.assertTrue(h["ok"], h)

    def test_the_flag(self):
        try:
            mw = worker("--allow", "192.0.2.33,198.51.100.33")
        except SystemExit:
            self.fail("--allow is no flag of the worker")
        self.assertEqual(mw.a.allow, "192.0.2.33,198.51.100.33")
        self.assertEqual(worker().a.allow, "", "no list: any peer (the worker on loopback)")


class RawPartTests(unittest.TestCase):
    def test_pixels_take_the_bytes_raw_after_the_json(self):
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(200, 100, "JPEG", seed=6)
        h, px = call_or_closed(srv.port, {"pixels": {"raw": len(raw)}, "max_side": 8192}, raw)
        want, rows, grid = mw.measure(raw)
        self.assertTrue(h["ok"], h)
        self.assertEqual((h["image"]["hash"], h["image"]["rows"]), (mw.digest_of(raw), rows))
        self.assertEqual(px, want.tobytes())
        # with its detail, and the connection still in step for a second call
        h, _ = call_or_closed(srv.port, {"pixels": {"raw": len(raw), "detail": "low"}, "max_side": 8192}, raw)
        lo, _ = mw.plan_call({"plan": dict(record(raw), detail="low")})
        self.assertEqual(h["image"]["hash"], lo["hash"])

    def test_a_raw_part_over_32_mib_is_refused(self):
        mw = worker("--max-bytes", "1000")
        srv = Served(mw)
        self.addCleanup(srv.close)
        h, _ = call_or_closed(srv.port, {"pixels": {"raw": 1001}, "max_side": 8192}, b"\0" * 1001)
        self.assertFalse(h["ok"])
        self.assertIn("larger than 1000 bytes", h["error"])


def send_after_refusal(port, call_json, junk_pieces, piece=65536, pause=0.0, read_first=False):
    """A client that makes a refused call, keeps sending (`junk_pieces` of `piece` bytes), reads to the end.
    Returns the answer's JSON or None, and whether the connection was reset."""
    reset, answer, got = False, None, b""
    with socket.create_connection(("127.0.0.1", port)) as s:
        j = json.dumps(call_json).encode()
        s.sendall(struct.pack("<I", len(j)) + j)
        if read_first:
            s.settimeout(10)
            while len(got) < 4 or len(got) < 4 + struct.unpack("<I", got[:4])[0] + 8:
                d = s.recv(65536)
                if not d:
                    break
                got += d
            s.settimeout(None)
        try:
            for _ in range(junk_pieces):
                s.sendall(b"\0" * piece)
                if pause:
                    time.sleep(pause)
            s.shutdown(socket.SHUT_WR)
        except OSError:
            reset = True
        try:
            while True:
                d = s.recv(65536)
                if not d:
                    break
                got += d
        except OSError:
            reset = True
        if len(got) >= 4:
            (n,) = struct.unpack("<I", got[:4])
            answer = json.loads(got[4:4 + n]) if len(got) >= 4 + n else None
    return answer, reset


class RefusedCallCloseTests(unittest.TestCase):
    """A call refused before its raw part is read is answered; the connection is then closed so that the
    client still reads the answer: what it keeps sending is read and thrown away, within a bound."""

    def refused(self, *flags):
        mw = worker("--max-bytes", "1000", "--max-request-bytes", "4000", *flags)
        srv = Served(mw)
        self.addCleanup(srv.close)
        return srv

    def test_a_refused_call_is_answered_and_closed_without_a_reset(self):
        srv = self.refused()
        answer, reset = send_after_refusal(srv.port, {"pixels": {"raw": 10_000_000}, "max_side": 8192}, 40)
        self.assertIsNotNone(answer, "the answer was not read")
        self.assertFalse(answer["ok"])
        self.assertIn("larger than 1000 bytes", answer["error"])
        self.assertFalse(reset, "the connection was reset: the worker closed it with the client's bytes unread")

    def test_the_drain_stops_at_its_bytes(self):
        srv = self.refused("--linger-bytes", "300000", "--linger-s", "20")
        t0 = time.monotonic()
        answer, reset = send_after_refusal(srv.port, {"pixels": {"raw": 10_000_000}, "max_side": 8192}, 400, read_first=True)
        self.assertIsNotNone(answer)
        self.assertTrue(reset, "the worker went on reading past its bound")
        self.assertLess(time.monotonic() - t0, 10, "it waited for its seconds, not for its bytes")

    def test_the_drain_stops_at_its_seconds(self):
        srv = self.refused("--linger-bytes", "100000000", "--linger-s", "1")
        j = json.dumps({"pixels": {"raw": 10_000_000}, "max_side": 8192}).encode()
        with socket.create_connection(("127.0.0.1", srv.port)) as s:
            s.sendall(struct.pack("<I", len(j)) + j)
            time.sleep(0.3)
            s.sendall(b"\0" * 10)
            time.sleep(1.2)
            with self.assertRaises(OSError):
                for _ in range(30):
                    s.sendall(b"\0" * 10)
                    time.sleep(0.1)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- fairness between requests (one user's images never hold up another's)

def call_req(port, body, raw=b"", out=None):
    """`call_or_closed` with the time it took appended to `out`."""
    t0 = time.monotonic()
    r = call_or_closed(port, body, raw)
    if out is not None:
        out.append((body.get("req"), time.monotonic() - t0, r))
    return r


def with_req(req, kind, record_, **more):
    """A call as the front-end writes it: its request's key first, then the call."""
    return dict({"req": req, kind: record_}, **more)


class FairnessTests(unittest.TestCase):
    """One user's images never hold up another user's: a lane's free slot goes to the request that holds the fewest of its slots, a
    request never holds every decode slot, a flood of slow downloads takes only its own share of the download slots, and a body waits
    for room only behind requests that hold no more than it."""

    def test_a_flood_of_slow_downloads_leaves_another_request_its_slot(self):
        mw = worker("--fetches", "4")
        mw._public = lambda host, kind="image": host
        slow = slow_image_server(self, encoded(64, 64, "PNG"), 3)
        fast = slow_image_server(self, encoded(80, 60, "PNG", seed=2), 0)
        srv = Served(mw)
        self.addCleanup(srv.close)
        out = []
        flood = [threading.Thread(target=call_req, args=(srv.port, with_req(1, "plan", {"url": "http://127.0.0.1:%d/a%d.png" % (slow, i)}), b"", out))
                 for i in range(6)]
        for t in flood:
            t.start()
        time.sleep(0.5)  # user 1's downloads have taken what they may
        t0 = time.monotonic()
        h, _ = call_or_closed(srv.port, with_req(2, "plan", {"url": "http://127.0.0.1:%d/b.png" % fast}))
        took = time.monotonic() - t0
        for t in flood:
            t.join(30)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "user 2's download waited %.1f s behind user 1's slow ones" % took)

    def test_pixels_of_another_request_go_before_a_flooders_queue(self):
        mw = worker("--pixel-decodes", "1")  # one PIXELS decode at a time: the order is the lane's
        order, first_in, release = [], threading.Event(), threading.Event()
        real = mw.pixels_call

        def noted(req, **k):  # pixels_call(req, gone=...)
            order.append(req["pixels"]["data"])
            if len(order) == 1:
                first_in.set()
                release.wait(10)
            return real(req, **k)
        mw.pixels_call = noted
        srv = Served(mw)
        self.addCleanup(srv.close)
        a = [record(encoded(40 + i, 30, "PNG", seed=i)) for i in range(4)]
        b = record(encoded(50, 50, "PNG", seed=99))
        ts = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "pixels", a[0])))]
        ts[0].start()
        self.assertTrue(first_in.wait(5))
        for r in a[1:]:  # user 1's next pulls queue behind its first
            ts.append(threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "pixels", r))))
            ts[-1].start()
        time.sleep(0.3)
        ts.append(threading.Thread(target=call_or_closed, args=(srv.port, with_req(2, "pixels", b))))  # user 2 comes last
        ts[-1].start()
        time.sleep(0.3)
        release.set()
        for t in ts:
            t.join(20)
        self.assertEqual(len(order), 5)
        self.assertIn(b["data"], order)
        self.assertEqual(order.index(b["data"]), 1, "user 2's PIXELS waited behind user 1's queue: served %d of 5" % (order.index(b["data"]) + 1))

    def test_one_request_never_holds_every_decode_slot(self):
        mw = worker("--decodes", "2")
        entered, release, seen = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        a = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "plan", record(encoded(90 + i, 70, "PNG"))))) for i in range(2)]
        for t in a:
            t.start()
        self.assertTrue(entered.wait(5))
        time.sleep(0.3)
        self.assertEqual(len(seen), 1, "user 1 holds one of the two decode slots, not both: %d" % len(seen))
        b = encoded(33, 33, "PNG", seed=5)
        t0 = time.monotonic()
        got = []
        tb = threading.Thread(target=lambda: got.append(call_or_closed(srv.port, with_req(2, "plan", record(b)))))
        tb.start()
        time.sleep(0.5)
        self.assertIn(len(b), seen, "user 2's PLAN got the free decode slot at once")
        release.set()
        tb.join(20)
        for t in a:
            t.join(20)
        self.assertTrue(got and got[0][0]["ok"])
        self.assertLess(time.monotonic() - t0, 12)

    def test_long_calls_leave_a_decode_slot_to_short_ones(self):
        # a whole request's images (an engine of version 7) or a video holds its decode slot for its whole call: such calls hold at
        # most all but one of the slots together, so a PLAN never waits for one of them
        mw = worker("--decodes", "2")
        inside, release = threading.Semaphore(0), threading.Event()
        real = mw.handle

        def slow_handle(req):
            inside.release()
            release.wait(10)
            return real(req)
        mw.handle = slow_handle
        srv = Served(mw)
        self.addCleanup(srv.close)
        longs = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(10 + i, "images", [record(encoded(20, 20, "PNG"))])))
                 for i in range(2)]
        for t in longs:
            t.start()
        self.assertTrue(inside.acquire(timeout=5))
        time.sleep(0.3)
        self.assertFalse(inside.acquire(timeout=0.2), "the second long call waits: one slot stays for short calls")
        t0 = time.monotonic()
        h, _ = call_or_closed(srv.port, with_req(3, "plan", record(encoded(30, 30, "PNG"))))
        took = time.monotonic() - t0
        release.set()
        for t in longs:
            t.join(20)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "a PLAN waited %.1f s for whole-request calls" % took)

    def test_a_body_waits_only_behind_requests_that_hold_no_more(self):
        # the intake's room goes to the waiting body whose request holds the least of it: user 2's body is read before user 1's third
        # bodies over the intake's SMALL (64 KiB): small ones that fit go at once, whatever the ranking, so only big ones show it
        # (with 12 KB bodies the third and user 2's would race for the room freed, a flaky order)
        mw = worker("--decodes", "1")
        entered, release, seen = held_verify(mw)
        one = record(noise_png(160, seed=1))
        size = len(json.dumps(with_req(1, "plan", one)).encode())
        self.assertGreater(size, mw.Intake.SMALL)
        mw._intake = mw.Intake(2 * size + 64)  # room for two of these bodies
        srv = Served(mw)
        self.addCleanup(srv.close)
        a = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "plan", record(noise_png(160, seed=1 + i)))))
             for i in range(3)]
        for t in a:
            t.start()
            time.sleep(0.2)
        self.assertTrue(entered.wait(5))
        b = record(noise_png(150, seed=50))  # its own size: told apart in `seen`
        tb = threading.Thread(target=call_or_closed, args=(srv.port, with_req(2, "plan", b)))
        tb.start()
        time.sleep(0.3)
        release.set()
        for t in a + [tb]:
            t.join(20)
        sizes = [len(base64.b64decode(r["data"])) for r in [b]]
        self.assertEqual(len(seen), 4)
        self.assertLessEqual(seen.index(sizes[0]), 2, "user 2's body was read after user 1's third: %s" % seen)

    def test_the_fairness_flags(self):
        mw = worker()
        self.assertEqual((mw.a.fetches, mw.a.fetches_per_request), (16, 2))

    def test_a_flood_of_slow_urls_leaves_another_users_pulls_and_plans_their_time(self):
        # user 1 floods a worker with 40 PLANs of URLs that take 4 s each (more at once than a front-end ever sends one worker); user
        # 2 pulls its images (PIXELS, one after another, as a running prefill asks for them) and plans a URL of its own: its times are
        # its times alone, within 0.3 s
        mw = worker()
        mw._public = lambda host, kind="image": host
        slow = slow_image_server(self, encoded(64, 64, "PNG"), 4)
        fast = slow_image_server(self, encoded(300, 200, "JPEG", seed=8), 0)
        srv = Served(mw)
        self.addCleanup(srv.close)
        img = record(encoded(512, 512, "JPEG", seed=7))

        def user2():
            times = []
            for _ in range(5):
                t0 = time.monotonic()
                h, _ = call_or_closed(srv.port, with_req(2, "pixels", img))
                times.append(time.monotonic() - t0)
                self.assertTrue(h["ok"], h)
            t0 = time.monotonic()
            h, _ = call_or_closed(srv.port, with_req(2, "plan", {"url": "http://127.0.0.1:%d/b.jpg" % fast}))
            self.assertTrue(h["ok"], h)
            return sum(times) / len(times), time.monotonic() - t0

        alone_pixels, alone_plan = user2()
        flood = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "plan", {"url": "http://127.0.0.1:%d/a%d.png" % (slow, i)})))
                 for i in range(40)]
        for t in flood:
            t.start()
        time.sleep(0.5)
        beside_pixels, beside_plan = user2()
        for t in flood:
            t.join(120)
        self.assertLess(beside_pixels, alone_pixels + 0.3, "user 2's PIXELS: %.3f s alone, %.3f s beside the flood" % (alone_pixels, beside_pixels))
        self.assertLess(beside_plan, alone_plan + 0.3, "user 2's URL PLAN: %.3f s alone, %.3f s beside the flood" % (alone_plan, beside_plan))


class FetchMemoryTests(unittest.TestCase):
    def test_a_download_is_held_once(self):
        # a 32 MiB download is held in one buffer as it arrives, never also as its pieces joined: its peak is about its size
        import tracemalloc

        mw = worker()
        mw._public = lambda host, kind="image": host
        body = bytes(range(256)) * ((24 << 20) // 256)
        port = slow_image_server(self, body, 0)
        tracemalloc.start()
        try:
            got = mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(bytes(got), body)
        self.assertLess(peak, 1.4 * len(body), "a download held %.2f times its size" % (peak / len(body)))


class DefaultLaneTests(unittest.TestCase):
    """The shipped widths: three PLAN decodes, of which a lone request keeps two, and two PIXELS decodes, so one user's
    pull never waits behind another user's decode."""

    def test_a_lone_request_keeps_two_decodes_and_a_third_request_finds_one(self):
        mw = worker()
        entered, release, seen = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        a = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "plan", record(encoded(90 + i, 70, "PNG"))))) for i in range(3)]
        for t in a:
            t.start()
        time.sleep(0.5)
        self.assertEqual(len(seen), 2, "user 1 decodes two at once, not three: %d" % len(seen))
        b = encoded(33, 33, "PNG", seed=5)
        tb = threading.Thread(target=call_or_closed, args=(srv.port, with_req(2, "plan", record(b))))
        tb.start()
        time.sleep(0.5)
        self.assertIn(len(b), seen, "user 2 got the third slot at once")
        release.set()
        for t in a + [tb]:
            t.join(20)

    def test_another_users_pull_never_waits_behind_a_pixels_decode(self):
        mw = worker()
        first_in, release, done = threading.Event(), threading.Event(), []
        real = mw.pixels_call

        def held(req, **k):  # pixels_call(req, gone=...)
            if not first_in.is_set():
                first_in.set()
                release.wait(10)
            out = real(req, **k)
            done.append(req["pixels"]["data"])
            return out
        mw.pixels_call = held
        srv = Served(mw)
        self.addCleanup(srv.close)
        t = threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "pixels", record(encoded(64, 64, "PNG")))))
        t.start()
        self.assertTrue(first_in.wait(5))
        b = record(encoded(50, 50, "PNG", seed=4))
        t0 = time.monotonic()
        h, _ = call_or_closed(srv.port, with_req(2, "pixels", b))
        took = time.monotonic() - t0
        release.set()
        t.join(20)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "user 2's pull waited %.1f s behind user 1's decode" % took)


# ---------------------------------------------------------------- the pixel lane's shares, raw parts, pull calls

class PixelShareTests(unittest.TestCase):
    def test_one_request_holds_one_pixels_slot_of_two(self):
        # User 1's two pulls on one worker hold one PIXELS slot, so user 2's pull never waits behind user 1's decodes
        mw = worker()  # two PIXELS decodes
        a1, a2 = record(encoded(64, 64, "PNG", seed=1)), record(encoded(65, 64, "PNG", seed=2))
        entered, release = threading.Semaphore(0), threading.Event()
        real = mw.pixels_call

        def held(req, *a, **k):
            if req["pixels"].get("data") in (a1["data"], a2["data"]):
                entered.release()
                release.wait(10)
            return real(req, *a, **k)
        mw.pixels_call = held
        srv = Served(mw)
        self.addCleanup(srv.close)
        ts = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "pixels", r))) for r in (a1, a2)]
        for t in ts:
            t.start()
        self.assertTrue(entered.acquire(timeout=5))
        time.sleep(0.3)
        self.assertFalse(entered.acquire(timeout=0.2), "user 1 holds one PIXELS slot of the two, not both")
        t0 = time.monotonic()
        h, _ = call_or_closed(srv.port, with_req(2, "pixels", record(encoded(50, 50, "PNG", seed=3))))
        took = time.monotonic() - t0
        release.set()
        for t in ts:
            t.join(20)
        self.assertTrue(h["ok"], h)
        self.assertLess(took, 1.5, "user 2's pull waited %.1f s behind user 1's" % took)


def noise_png(side, seed=1):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (side, side, 3), dtype=np.uint8)).save(b, format="PNG", compress_level=1)
    return b.getvalue()


class RawPlanTests(unittest.TestCase):
    def test_a_plan_takes_an_inline_images_bytes_raw_after_the_json(self):
        # The front-end sends an inline image's bytes raw (no 43 MB JSON to parse under the GIL); the answer is the same image's
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        raw = encoded(200, 100, "JPEG", seed=6)
        h, data = call_or_closed(srv.port, {"req": 1, "plan": {"raw": len(raw)}, "max_side": 8192}, raw)
        self.assertTrue(h["ok"], h)
        self.assertEqual((h["image"]["hash"], h["image"]["bytes"], data), (mw.digest_of(raw), len(raw), b""), "inline: no bytes back")
        h, _ = call_or_closed(srv.port, {"req": 1, "plan": {"raw": len(raw), "detail": "low"}, "max_side": 8192}, raw)
        self.assertEqual(h["image"]["hash"], mw.digest_of(raw, True))

    def test_large_bodies_stall_another_users_pull_as_json_not_raw(self):
        # User 1 sends 32 MiB inline images back to back on three connections; user 2's pull of a small image, alone and beside
        # them, with user 1's images as JSON (base64 inside: parsed under the GIL) and as raw parts. Beside raw parts user 2's pull
        # is its time alone (1.5 x + 30 ms); the JSON times are printed (the evidence that the stall is the parse)
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        big = noise_png(3300)
        b64 = {"data": base64.b64encode(big).decode()}
        small = record(encoded(512, 512, "JPEG", seed=9))

        def pull_times(n=10):
            out = []
            for _ in range(n):
                t0 = time.monotonic()
                h, _ = call_or_closed(srv.port, with_req(2, "pixels", small))
                out.append(time.monotonic() - t0)
                self.assertTrue(h["ok"], h)
            return sorted(out)[n // 2]

        alone = pull_times()
        got = {}
        for mode in ("json", "raw"):
            stop, oks = threading.Event(), []

            def flood():
                while not stop.is_set():
                    if mode == "raw":
                        r = call_or_closed(srv.port, {"req": 1, "plan": {"raw": len(big)}, "max_side": 8192}, big)
                    else:
                        r = call_or_closed(srv.port, with_req(1, "plan", b64, max_side=8192))
                    oks.append(bool(r and r[0].get("ok")))
            ts = [threading.Thread(target=flood) for _ in range(3)]
            for t in ts:
                t.start()
            time.sleep(1.0)
            got[mode] = pull_times()
            stop.set()
            for t in ts:
                t.join(60)
            self.assertTrue(oks and all(oks), "user 1's %s calls were answered: %s" % (mode, oks[:5]))
        print("\nG4 user 2's pull median: alone %.3f s, beside JSON bodies %.3f s, beside raw parts %.3f s" % (alone, got["json"], got["raw"]))
        self.assertLess(got["raw"], alone * 1.5 + 0.03, "beside raw parts: %.3f s, alone %.3f s" % (got["raw"], alone))


class DroppedAfterDecodeTests(unittest.TestCase):
    def test_a_pull_whose_client_left_during_its_decode_does_no_more(self):
        # A call whose client has gone by the end of its decode is padded and answered for nobody: it stops there
        mw = worker()
        decoding, release, padded = threading.Event(), threading.Event(), []
        real_plan, real_pad = mw.plan, mw.pad

        def slow_plan(raw, *a, **k):
            decoding.set()
            release.wait(10)
            return real_plan(raw, *a, **k)

        def noted_pad(image, grid, *a, **k):
            padded.append(grid)
            return real_pad(image, grid, *a, **k)
        mw.plan, mw.pad = slow_plan, noted_pad
        srv = Served(mw)
        self.addCleanup(srv.close)
        with socket.create_connection(("127.0.0.1", srv.port)) as s:
            j = json.dumps(with_req(1, "pixels", record(encoded(80, 60, "PNG")))).encode()
            s.sendall(struct.pack("<I", len(j)) + j)
            self.assertTrue(decoding.wait(5))
        release.set()  # the client has gone: the decode ends
        time.sleep(0.5)
        self.assertEqual(padded, [], "the image was padded for a client that had gone")


class IntakeHeadTests(unittest.TestCase):
    def test_a_small_body_never_waits_behind_a_big_one(self):
        # The intake full but for a small room; user 3's big body (its request holds nothing, and it came first: the head of the
        # line) waits for room; user 2's small body is read at once, not behind it
        mw = worker()
        entered, release, seen = held_verify(mw)
        big = record(encoded(400, 400, "PNG", seed=1))
        size = len(json.dumps(with_req(1, "plan", big)).encode())
        mw._intake = mw.Intake(size + size // 2)  # one big body and a little room
        srv = Served(mw)
        self.addCleanup(srv.close)
        a = [threading.Thread(target=call_or_closed, args=(srv.port, with_req(1 + 2 * i, "plan", record(encoded(400, 400, "PNG", seed=1 + i))))) for i in range(2)]
        for t in a:
            t.start()
            time.sleep(0.3)
        self.assertTrue(entered.wait(5))
        small = encoded(20, 20, "PNG", seed=7)
        got = []
        tb = threading.Thread(target=lambda: got.append(call_or_closed(srv.port, with_req(2, "plan", record(small)))))
        tb.start()
        time.sleep(0.5)
        self.assertIn(len(small), seen, "user 2's small body was read (and planned) while user 3's big one waited for room")
        release.set()
        for t in a + [tb]:
            t.join(20)


# ---------------------------------------------------------------- pings, the listen backlog, downloads

class PingTests(unittest.TestCase):
    def test_a_ping_is_answered_at_once_whatever_the_lanes_hold(self):
        # the front asks a quiet worker whether it lives; the answer never waits behind a decode or a download
        mw = worker("--decodes", "1")
        entered, release, _ = held_verify(mw)
        srv = Served(mw)
        self.addCleanup(srv.close)
        t = threading.Thread(target=call_or_closed, args=(srv.port, with_req(1, "plan", record(encoded(90, 70, "PNG")))))
        t.start()
        self.assertTrue(entered.wait(5))
        t0 = time.monotonic()
        got = call_or_closed(srv.port, {"ping": 1})
        took = time.monotonic() - t0
        release.set()
        t.join(20)
        self.assertTrue(got and got[0].get("ok"), got)
        self.assertLess(took, 0.5, "a ping waited %.1f s behind the decode lane" % took)


class DownloadDeadlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mw = worker("--fetch-timeout-s", "2")
        cls.mw._public = lambda host, kind="image": host

    def test_a_host_that_drips_its_headers_is_cut_at_the_deadline(self):
        # one header byte every 0.5 s never trips the per-operation timeout; the whole download's deadline cuts it
        class Drip(socketserver_handler()):
            def handle(self):
                self.request.recv(65536)
                for c in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 100:
                    try:
                        self.request.sendall(bytes([c]))
                    except OSError:
                        return
                    time.sleep(0.5)
        port = tcp_server(self, Drip)
        t0 = time.monotonic()
        with self.assertRaisesRegex(self.mw.MediaError, "longer than 2 s"):
            self.mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})
        self.assertLess(time.monotonic() - t0, 4, "cut at its 2 s, not when the host stopped")

    def test_a_download_whose_client_left_stops_and_frees_its_slot(self):
        # the client of a PLAN leaves while its URL downloads; the download stops and its fetch slot is free again
        mw = worker("--fetch-timeout-s", "20")
        mw._public = lambda host, kind="image": host

        class Trickle(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "100000")
                self.end_headers()
                for _ in range(200):
                    try:
                        self.wfile.write(b"x")
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.1)

            def log_message(self, *a):
                pass
        port = http_server(self, Trickle)
        srv = Served(mw)
        self.addCleanup(srv.close)
        with socket.create_connection(("127.0.0.1", srv.port)) as s:
            j = json.dumps(with_req(1, "plan", {"url": "http://127.0.0.1:%d/a.png" % port})).encode()
            s.sendall(struct.pack("<I", len(j)) + j)
            time.sleep(1.0)
            self.assertEqual(mw._fetch.used, 1, "downloading")
        t0 = time.monotonic()
        while mw._fetch.used and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        self.assertEqual(mw._fetch.used, 0, "the download of a call whose client left still holds its slot")


class InflateBombTests(unittest.TestCase):
    def test_a_deflate_bomb_is_inflated_only_as_far_as_the_rows_need(self):
        # a 100 x 100 PNG whose image data inflates to 2 GB; PLAN reads what its rows take (30,100 bytes) and stops
        mw = worker()
        c = zlib.compressobj(1)  # level 1: the fastest to build; zeros deflate near the format's 1032:1 at any level
        zero = b"\0" * (64 << 20)
        idat = b"".join(c.compress(zero) for _ in range(32)) + c.flush()  # 2 GiB of zeros, about 2 MB deflated
        bomb = png_of([(b"IHDR", struct.pack(">IIBBBBB", 100, 100, 8, 2, 0, 0, 0)), (b"IDAT", idat), (b"IEND", b"")])
        t0 = time.monotonic()
        hdr, _ = mw.plan_call({"plan": record(bomb)})
        took = time.monotonic() - t0
        self.assertEqual((hdr["width"], hdr["height"]), (100, 100))
        self.assertLess(took, 0.5, "PLAN inflated the whole 2 GiB: %.1f s" % took)


class WorkerMinorTests(unittest.TestCase):
    def test_a_worker_on_a_fabric_address_needs_its_allow_list(self):
        # minor: a worker listening beyond loopback with no --allow would answer any peer of that network: it does not start
        try:
            worker("--host", "192.0.2.34")
        except SystemExit:
            return
        self.fail("a worker on a fabric address with no --allow started")

    def test_a_peer_that_stalls_after_its_length_is_let_go(self):
        # minor: an allowed peer that sends a length and nothing more holds no thread for ever (--max-call-s)
        mw = worker("--max-call-s", "1")
        srv = Served(mw)
        self.addCleanup(srv.close)
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
            s.sendall(struct.pack("<I", 100))  # a body of 100 bytes announced, none sent
            t0 = time.monotonic()
            try:
                closed = s.recv(1) == b""
            except socket.timeout:
                closed = False
            self.assertTrue(closed and time.monotonic() - t0 < 4, "the stalled connection was not closed")

    def test_a_redirect_to_a_url_over_8192_characters_is_refused(self):
        mw = worker()
        mw._public = lambda host, kind="image": host

        class Far(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:%d/%s" % (self.server.server_address[1], "a" * 8300))
                self.end_headers()

            def log_message(self, *a):
                pass
        port = http_server(self, Far)
        with self.assertRaises(Exception) as cm:
            mw.fetch({"url": "http://127.0.0.1:%d/a.png" % port})
        self.assertRegex(str(cm.exception), "8192 characters", "the redirect's URL was followed")

    def test_a_call_whose_json_does_not_parse_ends_its_connection(self):
        # minor: its raw part (if any) cannot be told from the next call: the connection is closed after the error frame
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
            s.sendall(struct.pack("<I", 8) + b"not json" + b"XXXX")
            f = s.makefile("rb")
            (n,) = struct.unpack("<I", f.read(4))
            h = json.loads(f.read(n))
            f.read(8)
            self.assertFalse(h["ok"])
            try:
                end = f.read(1)
            except socket.timeout:
                end = None
            self.assertEqual(end, b"", "the connection stayed open after a call it could not read")


def socketserver_handler():
    import socketserver
    return socketserver.BaseRequestHandler


def tcp_server(test, handler):
    import socketserver

    class Srv(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True
    srv = Srv(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    test.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
    return srv.server_address[1]


class EmbeddedAddressTests(unittest.TestCase):
    def test_a_nat64_or_6to4_address_of_a_private_ipv4_is_refused(self):
        # 64:ff9b::/96 and 2002::/16 pass is_global but reach the IPv4 they carry (with such routing on the Sparks)
        mw = worker()
        real = socket.getaddrinfo

        def resolve(addr):
            socket.getaddrinfo = lambda *a, **k: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (addr, 0, 0, 0))]
            try:
                return mw._public("example.com")
            finally:
                socket.getaddrinfo = real
        for private in ("64:ff9b::a00:1", "2002:a00:1::1", "64:ff9b::7f00:1"):
            with self.assertRaises(mw.MediaError, msg=private):
                resolve(private)
        self.assertEqual(resolve("64:ff9b::808:808"), "64:ff9b::808:808")  # 8.8.8.8 through NAT64: public


class BacklogTests(unittest.TestCase):
    def test_more_calls_at_once_than_the_listen_backlog_are_all_answered_at_once(self):
        # 43 calls at once once had 2 reset after 1.0 s, the kernel "Possible SYN flooding on port
        # 127.0.0.1:18971. Sending cookies": socketserver listens with a backlog of 5, so while the accept loop lags (decodes holding
        # the interpreter), connections past it are dropped (a 1 s SYN retry) or reset. Every call the front-end may have in flight
        # must be queued by the kernel and wait its turn in the worker, never be refused by the backlog.
        mw = worker()
        srv = mw.S(("127.0.0.1", 0), mw.H)  # listening, not yet accepting: the accept loop lags
        self.addCleanup(srv.server_close)
        port, n = srv.server_address[1], 40
        out = [None] * n

        def one(i):
            t0 = time.monotonic()
            try:
                got = call_or_closed(port, {"ping": 1})
                out[i] = ("ok" if got and got[0].get("ok") else "no answer", time.monotonic() - t0)
            except OSError as e:
                out[i] = (repr(e), time.monotonic() - t0)
        threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        time.sleep(0.3)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        for t in threads:
            t.join(20)
        bad = [(i, o) for i, o in enumerate(out) if o is None or o[0] != "ok"]
        slow = [(i, round(o[1], 2)) for i, o in enumerate(out) if o and o[0] == "ok" and o[1] > 0.9]
        self.assertEqual(bad, [], "calls refused or reset by the listen backlog")
        self.assertEqual(slow, [], "calls dropped by the listen backlog and retried by their SYN (1 s and more)")


class ClientGoneTests(unittest.TestCase):
    def test_a_live_peer_on_a_socket_with_a_timeout_is_not_gone_and_is_seen_at_once(self):
        # With settimeout (8b83038) CPython waits for readability before a recv even with MSG_DONTWAIT, so the
        # check blocked its whole timeout and then said "gone" (TimeoutError is an OSError): every call held its slot 90 s and was
        # dropped. A live, quiet peer is not gone, and the check costs nothing.
        mw = worker()
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        a.settimeout(5)
        t0 = time.monotonic()
        self.assertFalse(mw.client_gone(a))
        self.assertLess(time.monotonic() - t0, 0.1)
        b.sendall(b"x")  # a byte waiting (the next call's) is no leaving either
        self.assertFalse(mw.client_gone(a))
        b.close()
        a.recv(1)
        self.assertTrue(mw.client_gone(a))

    def test_an_inline_plan_on_a_served_worker_is_answered_at_once(self):
        mw = worker()
        srv = Served(mw)
        self.addCleanup(srv.close)
        t0 = time.monotonic()
        got = call_or_closed(srv.port, with_req(1, "plan", record(encoded(90, 70, "PNG"))))
        self.assertTrue(got and got[0].get("ok"), got)
        self.assertLess(time.monotonic() - t0, 3)


def self_signed_localhost(d):
    """A self-signed certificate and key for 127.0.0.1, made with openssl."""
    import os
    import subprocess
    cert, key = os.path.join(d, "c.pem"), os.path.join(d, "k.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-days", "1",
                    "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", key, "-out", cert],
                   check=True, capture_output=True)
    return cert, key


class HttpsDeadlineTests(unittest.TestCase):
    def test_an_https_host_that_drips_its_headers_is_cut_at_the_deadline(self):
        # Wrap_socket detaches the socket the Watch registered (its fd becomes -1, the shutdown fails EBADF and is
        # swallowed), so an https host dripping its headers was never cut
        import socketserver
        import ssl
        import tempfile
        d = tempfile.mkdtemp()
        cert, key = self_signed_localhost(d)
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(cert, key)
        mw = worker("--fetch-timeout-s", "2")
        mw._public = lambda host, kind="image": host

        class Drip(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    t = server_ctx.wrap_socket(self.request, server_side=True)
                    t.recv(65536)
                    for c in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 100:
                        t.sendall(bytes([c]))
                        time.sleep(0.5)
                except OSError:
                    return
        port = tcp_server(self, Drip)
        real = ssl._create_default_https_context
        client_ctx = ssl.create_default_context(cafile=cert)
        ssl._create_default_https_context = lambda: client_ctx
        self.addCleanup(setattr, ssl, "_create_default_https_context", real)
        t0 = time.monotonic()
        with self.assertRaisesRegex(mw.MediaError, "longer than 2 s"):
            mw.fetch({"url": "https://127.0.0.1:%d/a.png" % port})
        self.assertLess(time.monotonic() - t0, 4, "an https download cut at its 2 s, not when the host stopped")


class RedirectBodyTests(unittest.TestCase):
    def test_a_redirect_with_a_huge_body_is_not_read(self):
        # Urllib's http_error_302 reads the redirect's whole body (fp.read()) before it follows: a 302 with gigabytes
        # behind it was read into memory. Its body is never read now: the connection closes when the redirect is taken.
        mw = worker()
        mw._public = lambda host, kind="image": host
        image = encoded(64, 64, "PNG")
        sent = []

        class Two(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/img.png":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(image)))
                    self.end_headers()
                    self.wfile.write(image)
                    return
                self.send_response(302)
                self.send_header("Location", "/img.png")
                self.send_header("Content-Length", str(256 << 20))
                self.end_headers()
                n, piece = 0, b"\0" * (1 << 20)
                try:
                    while n < (256 << 20):
                        self.wfile.write(piece)
                        n += len(piece)
                except OSError:
                    pass
                sent.append(n)

            def log_message(self, *a):
                pass
        port = http_server(self, Two)
        raw = mw.fetch({"url": "http://127.0.0.1:%d/big" % port})
        self.assertEqual(bytes(raw), image)
        t0 = time.monotonic()
        while not sent and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        self.assertTrue(sent and sent[0] < (32 << 20), "the redirect's body was read: %s bytes sent" % sent)


class PausedReplyTests(unittest.TestCase):
    def test_an_unread_url_reply_holds_no_decode_slot_and_frees_its_fetch_slot_at_its_bound(self):
        # the front-end waits for room before it sends a URL PLAN, and reads the reply at
        # once; a reply its client does not read (a stalled or frozen front-end) holds no decode slot, and its fetch slot only until
        # the send's bound (--max-call-s for the whole send), never for good
        mw = worker("--decodes", "1", "--max-call-s", "2")
        mw._public = lambda host, kind="image": host
        big = noise_png(1800)  # about 9.7 MB: more than the sockets' buffers hold
        port = http_server(self, type("Big", (http.server.BaseHTTPRequestHandler,), {
            "do_GET": lambda self: (self.send_response(200), self.send_header("Content-Length", str(len(big))), self.end_headers(),
                                    self.wfile.write(big)),
            "log_message": lambda self, *a: None}))
        srv = Served(mw)
        self.addCleanup(srv.close)
        paused = socket.create_connection(("127.0.0.1", srv.port))
        self.addCleanup(paused.close)
        paused.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        j = json.dumps(with_req(1, "plan", {"url": "http://127.0.0.1:%d/big.png" % port})).encode()
        paused.sendall(struct.pack("<I", len(j)) + j)  # its reply is never read
        time.sleep(0.6)  # downloaded and checked; its send waits
        t0 = time.monotonic()
        got = call_or_closed(srv.port, with_req(2, "plan", record(encoded(90, 70, "PNG"))))
        self.assertTrue(got and got[0].get("ok"), got)
        self.assertLess(time.monotonic() - t0, 1.0, "another request's PLAN waited behind an unread reply")
        t0 = time.monotonic()
        while mw._fetch.used and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        self.assertEqual(mw._fetch.used, 0, "an unread reply held its fetch slot past the send's bound")


class RedirectHopTests(unittest.TestCase):
    def test_a_redirect_hops_connection_closes_when_the_redirect_is_taken(self):
        # the download watch's duplicate of a hop's socket kept that connection open (its body still
        # streaming into the worker's buffers) until the whole download ended
        mw = worker()
        mw._public = lambda host, kind="image": host
        image = encoded(64, 64, "PNG")
        closed = []

        class Two(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/img.png":
                    time.sleep(1.5)  # the next hop is slow: the first hop's connection is closed meanwhile
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(image)))
                    self.end_headers()
                    self.wfile.write(image)
                    return
                self.send_response(302)
                self.send_header("Location", "/img.png")
                self.send_header("Content-Length", str(256 << 20))
                self.end_headers()
                t0 = time.monotonic()
                try:
                    while True:
                        self.wfile.write(b"\0" * (1 << 16))
                except OSError:
                    closed.append(time.monotonic() - t0)

            def log_message(self, *a):
                pass
        port = http_server(self, Two)
        raw = mw.fetch({"url": "http://127.0.0.1:%d/big" % port})
        self.assertEqual(bytes(raw), image)
        self.assertTrue(closed and closed[0] < 1.0, "the first hop's connection stayed open while the next hop ran: %s" % closed)


class DnsDeadlineTests(unittest.TestCase):
    def test_a_name_that_takes_long_to_resolve_is_cut_at_the_deadline(self):
        # the name's lookup is inside the download's 60 s too
        mw = worker("--fetch-timeout-s", "1")
        real = socket.getaddrinfo

        def slow(*a, **k):
            time.sleep(5)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 80))]  # never reached in time (and not public)
        socket.getaddrinfo = slow
        self.addCleanup(setattr, socket, "getaddrinfo", real)
        t0 = time.monotonic()
        with self.assertRaisesRegex(mw.MediaError, "longer than 1 s"):
            mw.fetch({"url": "http://slow-name.example/a.png"})
        self.assertLess(time.monotonic() - t0, 2.5, "the lookup ran past the download's deadline")
        # the lookup left running is counted (a hostile name server shows in the log and here)
        self.assertEqual(mw.abandoned_lookups(), 1)
        t0 = time.monotonic()
        while mw.abandoned_lookups() and time.monotonic() - t0 < 8:
            time.sleep(0.1)
        self.assertEqual(mw.abandoned_lookups(), 0, "the count goes down when the lookup ends")


class CallSocketTests(unittest.TestCase):
    def test_a_call_socket_gives_up_on_a_vanished_peer_at_the_calls_bound(self):
        # TCP_USER_TIMEOUT on every call socket (--max-call-s): unacknowledged data to a peer that
        # vanished ends the connection then, not after the kernel's ~15 min of retries
        mw = worker("--max-call-s", "7")
        a, b = socket.socket(), socket.socket()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        mw.tune_call_socket(a)
        self.assertEqual(a.getsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_USER_TIMEOUT", 18)), 7000)
