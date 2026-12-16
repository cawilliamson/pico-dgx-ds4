"""The charge's proof (media_worker.py charge_of): the worker's own first look (verify) and pixel read
(measure) of the largest images of every format, each in a fresh process: the peak RSS above the idle
process against charge_of()'s bound. The idle process is measured before the file is read, so the file's
own bytes count, as in a worker. A row marked OVER is a worker the kernel kills at its container's limit;
exit 1 then. Runs in the worker's image, nothing installed:
  docker run --rm -i --network none --memory 6g --memory-swap 6g \\
      -v SNAPSHOT/inference/config.json:/model/inference/config.json:ro \\
      --entrypoint python3 pico-media:TAG - [SIDE ...] < charge_peak.py
or from a checkout with Pillow and numpy: MODEL=<repo>/ref APP=<repo>/tools/vision python3 charge_peak.py

Rows by SIDE (default 8192): a gradient of every format, an interlaced PNG, an animated WebP of three
frames, and once a lossless WebP of noise (a file of about 30 MiB) and the same animated.
"""
import io, struct, subprocess, sys, zlib
CH = r'''
import os, sys, io
what = sys.argv[1]
sys.argv = ["media_worker.py"] + (["--model", os.environ["MODEL"]] if os.environ.get("MODEL") else [])
sys.path.insert(0, os.environ.get("APP", "/app"))
import media_worker as m
def hwm(): return int([l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1]) * 1024
import PIL.Image as I, numpy
I.new("RGB", (64, 64)).resize((32, 32))
b = hwm()                      # the idle process: nothing of the image is held yet
raw = sys.stdin.buffer.read()  # the worker's own copy of the file is part of the call, and so is what Pillow copies from it
f = m.charge_fields(raw)
try:
    m.verify(raw, m.a.max_side) if what == "look" else m.measure(raw)
    e = ""
except Exception as x: e = " raised " + repr(x)[:120]
p, c = hwm() - b, m.charge_of(f)[what]
print("%s %-5s file %5.1f MiB  peak %5.0f MiB  charge %5.0f MiB  %5.2f bytes/px%s" % ("OVER" if p > c else "ok  ", what, len(raw) / 2**20, p / 2**20, c / 2**20, p / (f["width"] * f["height"]), e))
'''
from PIL import Image
import numpy


def enc(im, fmt, **k):
    o = io.BytesIO()
    im.save(o, fmt, **k)
    return o.getvalue()


def adam7(rgba):
    a = numpy.asarray(rgba.convert("RGBA"))
    h, w = a.shape[:2]
    scan = bytearray()
    for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
        p = a[y0::dy, x0::dx]
        if p.size:
            rows = p.reshape(p.shape[0], -1)
            for r in rows:
                scan += b"\0" + r.tobytes()
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 1)) + chunk(b"IDAT", zlib.compress(bytes(scan), 1)) + chunk(b"IEND", b"")


def measure(side_label, name, raw):
    bad = False
    for what in ("look", "pixel"):
        r = subprocess.run([sys.executable, "-c", CH, what], input=raw, capture_output=True)
        bad = bad or not r.stdout.startswith(b"ok")
        print("%5s %-26s" % (side_label, name), r.stdout.decode().strip() or "ERR " + r.stderr.decode()[-300:].replace("\n", " "), flush=True)
    return bad


bad = False
S = [int(x) for x in (sys.argv[1:] or ["8192"])]
for side in S:
    g = Image.linear_gradient("L").resize((side, side))
    rgb = Image.merge("RGB", (g, g.rotate(90), g.rotate(180)))
    frames = [rgb.resize((min(side, 3000),) * 2).point(lambda v, k=k: (v + 40 * k) % 256) for k in range(3)]
    cases = [("WEBP lossy", lambda: enc(rgb, "WEBP", quality=80, method=0)), ("WEBP alpha", lambda: enc(rgb.copy().convert("RGBA"), "WEBP", lossless=True, method=0)),
             ("WEBP animated, 3 frames", lambda: enc(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=100, lossless=True, method=0)),
             ("GIF", lambda: enc(rgb.quantize(64, dither=0), "GIF")), ("PNG RGB", lambda: enc(rgb, "PNG", compress_level=1)), ("PNG RGBA", lambda: enc(rgb.convert("RGBA"), "PNG", compress_level=1)),
             ("PNG RGBA interlaced", lambda: adam7(rgb)),
             ("JPEG baseline", lambda: enc(rgb, "JPEG", quality=85)), ("JPEG progressive", lambda: enc(rgb, "JPEG", quality=85, progressive=True)), ("JPEG CMYK prog", lambda: enc(rgb.convert("CMYK"), "JPEG", quality=85, progressive=True))]
    for name, mk in cases:
        bad = measure(side, name, mk()) or bad

# noise does not compress: a lossless WebP of it is a file of about 30 MiB (the legal limit is 32)
noise = Image.fromarray(numpy.random.default_rng(1).integers(0, 256, (3300, 3300, 3), dtype=numpy.uint8))
bad = measure(3300, "WEBP noise, large file", enc(noise, "WEBP", lossless=True, method=0)) or bad
frames = [Image.fromarray(numpy.random.default_rng(k).integers(0, 256, (1850, 1850, 3), dtype=numpy.uint8)) for k in range(3)]
bad = measure(1850, "WEBP animated, large file", enc(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=100, lossless=True, method=0)) or bad
sys.exit(1 if bad else 0)
