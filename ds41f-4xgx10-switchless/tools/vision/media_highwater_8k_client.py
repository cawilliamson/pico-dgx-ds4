"""The client of media_highwater_8k.sh: every lane of one media worker full at once, with DeepSeek's largest images, as the front-ends
of several users would fill it.

    python3 media_highwater_8k_client.py --port 18971 --dl-port 18972 --decodes 3 --pixel-decodes 2 --fetches 16 --per-request 2 \
        --intake-mib 160 [--small]

What runs at once (each call names its own request first, {"req": N, ...}, so the worker's per-request shares let every lane fill):
- the PIXELS lane: --pixel-decodes PIXELS calls of 8,192 x 8,192 images (a PNG and a JPEG in turn);
- the PLAN lane: --decodes less one whole-request calls ({"images": [an 8,192 x 8,192 PNG]}: a full decode and its padding, the long
  calls' share), and one PLAN of an 8,192 x 8,192 WebP (a full load) in the last slot;
- the downloads: --fetches PLANs of URLs (--per-request of them a request) served here, each a 32 MiB PNG of noise (DeepSeek's largest
  file); they are downloaded at once and held while their decodes wait behind the 8K decodes;
- the intake: PLANs of 7.7 MB noise PNGs inline, sent raw as the front-end sends them, as many as --intake-mib holds and one more
  (which waits): the intake within one body of its limit.
Every call is sent as the front-end of this tree sends it: an inline image's bytes raw after its JSON for PLAN and PIXELS, a whole
request's images (version 7) as base64 inside its JSON.
The images are made here: smooth gradients with a little texture for the 8K ones (each file under 32 MiB while its decode is as large as
any 8,192 x 8,192 image's: the decoded size depends on the pixels and the mode, not on the file), in the largest decoded modes: the
PNG and the WebP RGBA, the JPEG CMYK (4 bytes a pixel each, before their RGB copy); random bytes for the 32 MiB PNG. Each call's
start and end (epoch seconds) are recorded. --small makes
every image small (a check of this script, not a measurement). Prints one JSON line: {"result": "ok"|"fail", ...} with each call's
answer and time; "ok" only when every call was answered with its image.
"""
import argparse
import base64
import http.server
import io
import json
import socket
import struct
import sys
import threading
import time

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)  # the measured worker's (never the serving worker's 18951)
p.add_argument("--dl-port", type=int, required=True)
p.add_argument("--decodes", type=int, default=3)
p.add_argument("--pixel-decodes", type=int, default=2)
p.add_argument("--fetches", type=int, default=16)
p.add_argument("--per-request", type=int, default=2)
p.add_argument("--intake-mib", type=int, default=160)
p.add_argument("--small", action="store_true")
a = p.parse_args()

SIDE = 512 if a.small else 8192
NOISE = 600 if a.small else 3300  # 3,300 x 3,300 RGB of noise: a PNG of about 32.7 MB, under DeepSeek's 32 MiB


def gradient(side, fmt, mode="RGB"):
    y = np.linspace(0, 255, side, dtype=np.float32)
    rows = []
    for at in range(0, side, 1024):  # in bands: the client's own memory stays small
        h = min(1024, side - at)
        g = (y[at:at + h, None] * 0.6 + y[None, :] * 0.4)
        tex = ((np.arange(h)[:, None] + at) * 7 + np.arange(side)[None, :] * 13) % 9
        band = np.clip(g + tex, 0, 255).astype(np.uint8)
        rows.append(np.stack([band, band[:, ::-1], (band // 2 + 64)], axis=2))
    im = Image.fromarray(np.concatenate(rows, axis=0))
    if mode == "RGBA":  # 4 bytes a pixel decoded: the largest a PNG or WebP of this size decodes to before its RGB copy
        im.putalpha(Image.fromarray(np.full((side, side), 200, dtype=np.uint8)))
    elif mode == "CMYK":  # 4 bytes a pixel decoded: the largest a JPEG decodes to
        im = im.convert("CMYK")
    b = io.BytesIO()
    im.save(b, format=fmt, **({"quality": 90} if fmt in ("JPEG", "WEBP") else {"compress_level": 6}))
    return b.getvalue()


def noise(side):
    im = Image.fromarray(np.random.default_rng(1).integers(0, 256, (side, side, 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, format="PNG", compress_level=1)
    return b.getvalue()


png, jpeg, webp, big = gradient(SIDE, "PNG", "RGBA"), gradient(SIDE, "JPEG", "CMYK"), gradient(SIDE, "WEBP", "RGBA"), noise(NOISE)
for name, f in (("png", png), ("jpeg", jpeg), ("webp", webp), ("noise", big)):
    assert len(f) <= 32 << 20, (name, len(f))  # DeepSeek's 32 MiB: every file is one the worker takes
out = {"result": "ok", "files": {"png": len(png), "jpeg": len(jpeg), "webp": len(webp), "noise_png": len(big)}, "calls": {}}
lock = threading.Lock()


class Files(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(big)))
        self.end_headers()
        self.wfile.write(big)

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", a.dl_port), Files)
threading.Thread(target=server.serve_forever, daemon=True).start()


def call(name, body, raw=b""):
    t0 = time.time()
    start = round(t0, 2)
    try:
        with socket.create_connection((a.host, a.port), timeout=900) as s:
            j = json.dumps(body, separators=(",", ":")).encode()
            s.sendall(struct.pack("<I", len(j)) + j)
            if raw:
                s.sendall(raw)  # an inline image's bytes after the JSON, as the front-end sends them
            f = s.makefile("rb")
            frames, ok = 0, True
            while True:
                head = f.read(4)
                if len(head) < 4:
                    ok = False
                    break
                (n,) = struct.unpack("<I", head)
                h = json.loads(f.read(n))
                (m,) = struct.unpack("<Q", f.read(8))
                got = 0
                while got < m:
                    got += len(f.read(min(1 << 20, m - got)))
                frames += 1
                ok = ok and bool(h.get("ok"))
                if not h.get("ok") or "images" in h or "plan" in body or "pixels" in body:
                    break
            res = {"ok": ok, "frames": frames, "error": h.get("error") if frames else "closed", "s": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001  (a worker killed mid-call: the connection ends)
        res = {"ok": False, "error": repr(e), "s": round(time.time() - t0, 1)}
    res.update(start=start, end=round(time.time(), 2))
    with lock:
        out["calls"][name] = res
        if not res["ok"]:
            out["result"] = "fail"


def rec(b):
    return {"data": base64.b64encode(b).decode()}


# Each call as the front-end of this tree sends it: an inline image's bytes raw after the JSON ({"raw": n}) for PLAN and PIXELS; a
# whole request's images (an engine of version 7) inside its JSON, as base64.
first, then = [], []
for i in range(a.pixel_decodes):  # the PIXELS lane
    b = png if i % 2 == 0 else jpeg
    first.append(("pixels-%d" % i, {"req": 100 + i, "pixels": {"raw": len(b)}, "max_side": 8192}, b))
for i in range(max(1, a.decodes - 1)):  # the PLAN lane's long calls
    first.append(("images-%d" % i, {"req": 200 + i, "images": [rec(png)], "max_rows": 40000}, b""))
first.append(("plan-webp", {"req": 300, "plan": {"raw": len(webp)}, "max_side": 8192}, webp))  # its last slot
for i in range(a.fetches):  # the downloads, --per-request of them a request
    then.append(("download-%d" % i, {"req": 400 + i // a.per_request, "plan": {"url": "http://127.0.0.1:%d/n%d.png" % (a.dl_port, i)}, "max_side": 8192}, b""))
# the intake filled to within one body of its limit: inline images of about 7.7 MB (raw parts take their room at the intake), as many
# as it holds and one more, which waits
fill = noise(400 if a.small else 1600)
n_fill = (a.intake_mib << 20) // len(fill) + 1
for i in range(n_fill):
    then.append(("inline-%d" % i, {"req": 500 + i, "plan": {"raw": len(fill)}, "max_side": 8192}, fill))
out["bodies"] = {"inline_raw_bytes": len(fill), "inline_calls": n_fill}

# the front-end's liveness probe under the full lanes: a ping every 0.25 s from the first call to the last answer;
# each must be answered (the front-end takes a worker that does not answer one in 2 s for hung), and its times are recorded
pings, pinging = [], threading.Event()


def pinger():
    while not pinging.is_set():
        t0 = time.time()
        try:
            with socket.create_connection((a.host, a.port), timeout=5) as s:
                s.sendall(struct.pack("<I", 10) + b'{"ping":1}')
                f = s.makefile("rb")
                (n,) = struct.unpack("<I", f.read(4))
                ok = bool(json.loads(f.read(n)).get("ok"))
                f.read(8)
        except Exception:  # noqa: BLE001
            ok = False
        pings.append((ok, time.time() - t0))
        pinging.wait(0.25)


pt = threading.Thread(target=pinger, daemon=True)
pt.start()
ts = []
for name, b, raw in first:
    ts.append(threading.Thread(target=call, args=(name, b, raw)))
    ts[-1].start()
time.sleep(1.0)  # the decode lanes are busy with the 8K decodes before the rest arrives
for name, b, raw in then:
    if name == "inline-0":
        time.sleep(3.0)  # the downloads are in and fetched before the inline bodies fill the intake
    ts.append(threading.Thread(target=call, args=(name, b, raw)))
    ts[-1].start()
for t in ts:
    t.join()
pinging.set()
pt.join(10)
times = sorted(t for _, t in pings)
out["pings"] = {"n": len(pings), "failed": sum(1 for ok, _ in pings if not ok), "max_s": round(times[-1], 3) if times else None,
                "p50_s": round(times[len(times) // 2], 3) if times else None, "p99_s": round(times[int(len(times) * 0.99)], 3) if times else None}
if not pings or out["pings"]["failed"] or out["pings"]["max_s"] > 2.0:
    out["result"] = "fail"  # a ping unanswered, or slower than the front-end's 2 s wait for one: a live worker taken for hung
server.shutdown()
print(json.dumps(out))
sys.exit(0 if out["result"] == "ok" else 1)
