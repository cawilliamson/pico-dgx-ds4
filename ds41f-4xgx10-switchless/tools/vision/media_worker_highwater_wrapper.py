"""Starts the media worker for the high-water runs: its public-address rule replaced (a worker that fetches from 127.0.0.1), and with
HW_HOLD=1 every lane held full at once. The worker's own code has no switch for any of it: this file imports the worker as the image
has it (from /app, where media_highwater_8k.sh mounts the tree's), replaces what it names here, and serves exactly as the worker's
main does. It is mounted into the media container for a measurement, never built into the image.

    python3 media_worker_highwater_wrapper.py --host 127.0.0.1 --port 18971 --max-side 8192 ...   (the worker's own arguments)

HW_HOLD=1 (media_highwater_8k.sh): each decode of an image of at least HW_MIN_SIDE pixels a side waits at its peak (the decoded image
and its converted copy both alive: Image.convert returned; a WebP PLAN's full load: check_decoded with the loaded image alive) until
all lanes are full at once: HW_HEAVY such decodes waiting (the PLAN lane's --decodes and the PIXELS lane's --pixel-decodes), HW_FETCHES
downloads finished and held (their decodes wait for a slot), and a body waiting at the intake (it is full). Then it logs one line
"ALLFULL {json}" (the time, each lane's occupancy, every held decode's mode, size and bytes, the downloads' and the intake's bytes),
holds all of it HW_HOLD_S seconds (2) so the cgroup sampler sees it, and lets everything go. A run that does not reach it within
HW_WAIT_S (240) logs "NOTFULL {json}" and lets go: the run fails.
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, "/app")
import media_worker as mw  # noqa: E402  (parses sys.argv as the worker does)

mw._public = lambda host, kind="image": None

if os.environ.get("HW_HOLD") == "1":
    from PIL import Image

    HEAVY = int(os.environ.get("HW_HEAVY", "5"))
    FETCHES = int(os.environ.get("HW_FETCHES", "16"))
    BIG = int(os.environ.get("HW_MIN_SIDE", "4096"))
    HOLD_S = float(os.environ.get("HW_HOLD_S", "2"))
    WAIT_S = float(os.environ.get("HW_WAIT_S", "240"))
    cv = threading.Condition()
    st = {"held": [], "fetched": 0, "fetched_bytes": 0, "until": None, "first": None}
    BANDS = {"1": 1, "L": 1, "P": 1, "RGB": 3, "YCbCr": 3, "RGBA": 4, "CMYK": 4, "I": 4, "F": 4}

    def nbytes(im):
        return im.width * im.height * BANDS.get(im.mode, 4)

    def snapshot():
        lane = lambda l: {"used": l.used, "waiting": len(l.waiting), "slots": l.slots}  # noqa: E731
        return {"t": round(time.time(), 2), "decode_lane": dict(lane(mw._decode), long=mw._decode.long_used),
                "pixel_lane": lane(mw._pixel), "fetch_lane": lane(mw._fetch),
                "intake": {"held_mib": round(mw._intake.held / 2**20, 1), "waiting": len(mw._intake.waiting), "limit_mib": mw._intake.limit >> 20},
                "downloads_held": st["fetched"], "downloads_mib": round(st["fetched_bytes"] / 2**20, 1),
                "decodes": st["held"], "decodes_mib": round(sum(d["mib"] for d in st["held"]), 1)}

    def full():
        return len(st["held"]) >= HEAVY and st["fetched"] >= FETCHES and len(mw._intake.waiting) > 0

    def hold(kind, images):
        """Wait here, the decode's images alive, until every lane is full, then HOLD_S more."""
        with cv:
            if st["until"] is not None and time.time() >= st["until"]:
                return  # the hold is over: later decodes run as they come
            st["first"] = st["first"] or time.time()
            st["held"].append({"kind": kind, "thread": threading.current_thread().name,
                               "images": [{"mode": im.mode, "size": list(im.size)} for im in images],
                               "mib": round(sum(nbytes(im) for im in images) / 2**20, 1)})
            cv.notify_all()
            while True:
                now = time.time()
                if st["until"] is None:
                    if full():
                        st["until"] = now + HOLD_S
                        mw.log("ALLFULL " + json.dumps(snapshot()))
                        cv.notify_all()
                    elif now - st["first"] > WAIT_S:
                        st["until"] = now
                        mw.log("NOTFULL " + json.dumps(snapshot()))
                        cv.notify_all()
                if st["until"] is not None and now >= st["until"]:
                    return
                cv.wait(0.05)

    real_convert = Image.Image.convert

    def convert(self, *a, **k):
        out = real_convert(self, *a, **k)
        if max(self.size) >= BIG:
            hold("decode " + self.mode + "->" + out.mode, [self, out])  # the decoded image and its copy, both alive
        return out
    Image.Image.convert = convert

    real_check = mw.check_decoded

    def check_decoded(image, width, height):
        if max(image.size) >= BIG and getattr(image, "format", None) is not None:  # PLAN's full load (a WebP or GIF): the file's image
            hold("load " + image.mode, [image])
        return real_check(image, width, height)
    mw.check_decoded = check_decoded

    real_fetch = mw.fetch

    def fetch(record, *a, **k):
        out = real_fetch(record, *a, **k)
        if k.get("into") is None and mw.is_url(record):
            with cv:
                st["fetched"] += 1
                st["fetched_bytes"] += len(out)
                cv.notify_all()
        return out
    mw.fetch = fetch

    def watch():  # the last download or body may come after the decodes are held: look again while they wait
        while True:
            time.sleep(0.05)
            with cv:
                cv.notify_all()
    threading.Thread(target=watch, daemon=True).start()

if os.environ.get("HW_PIXELS_DELAY_S"):
    # the acceptance rule's slow-image arm (images_vs_text_ab.py): every PIXELS answer HW_PIXELS_DELAY_S late, as from a slow worker
    import time as _time

    _delay = float(os.environ["HW_PIXELS_DELAY_S"])
    _real_pixels = mw.pixels_call

    def _late_pixels(req, *a, **k):
        _time.sleep(_delay)
        return _real_pixels(req, *a, **k)
    mw.pixels_call = _late_pixels

if __name__ == "__main__":
    srv = mw.S((mw.a.host, mw.a.port), mw.H)
    mw.log(f"listening on {mw.a.host}:{mw.a.port} (mmap threshold {getattr(mw, 'MMAP_THRESHOLD', 0) >> 20} MiB, public-address rule "
           f"replaced{', every lane held full once' if os.environ.get('HW_HOLD') == '1' else ''})")
    srv.serve_forever()
