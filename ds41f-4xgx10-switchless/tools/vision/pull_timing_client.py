"""A 600-image request beside other users (the acceptance rule): user A sends 600 images in one chat request while user B
sends small image requests and user C text requests, one after another; B's and C's times beside A are compared with their times
alone. Run by pull_timing_600.sh against the mock engine, or against any front-end (a GPU engine) with --url and --key-file.

    python3 pull_timing_client.py --url http://127.0.0.1:18990 [--key-file F] [--model M] [--runs 5] [--images 600]

Every image is its own (no two alike), so no conversation reuses another's. Prints one JSON line: the times alone and beside A (each
run's seconds, the medians), A's own time and status, the images sent in all (each image of every request is pulled once: the
workers' PIXELS calls are counted against it by the script), and the verdict: B's and C's medians beside A within 25 % + 50 ms of
alone, every request answered 200, and the runs beside A all inside A's own time.
"""
import argparse
import base64
import io
import json
import statistics
import sys
import threading
import time
import urllib.request

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--key-file")
p.add_argument("--model", default="m")
p.add_argument("--runs", type=int, default=5)
p.add_argument("--images", type=int, default=600)
a = p.parse_args()
key = open(a.key_file).read().strip() if a.key_file else None
seed = [0]


def jpeg(w, h):
    seed[0] += 1
    rng = np.random.default_rng(seed[0])
    im = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def chat(text, images, max_tokens=20, limit=600):
    content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": u}} for u in images]
    body = json.dumps({"model": a.model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content if images else text}]}).encode()
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=body, headers={"content-type": "application/json"})
    if key:
        req.add_header("authorization", "Bearer " + key)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=limit) as r:
            r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    return status, time.monotonic() - t0


sent = {"images": 0}


def user_b():
    imgs = [jpeg(512, 512) for _ in range(3)]
    sent["images"] += len(imgs)
    return chat("what are these", imgs)


def user_c():
    return chat("tell me about the sea in one line", [])


def runs():
    out = {"b": [], "c": [], "status": []}
    for _ in range(a.runs):
        s, t = user_b()
        out["b"].append(round(t, 3))
        out["status"].append(s)
        s, t = user_c()
        out["c"].append(round(t, 3))
        out["status"].append(s)
    return out


alone = runs()
big = [jpeg(320, 240) for _ in range(a.images)]
sent["images"] += len(big)
res_a = {}


def user_a():
    t0 = time.monotonic()
    s, t = chat("describe all of them", big, limit=1800)
    res_a.update(status=s, s=round(t, 2), start=t0, end=time.monotonic())


ta = threading.Thread(target=user_a)
ta.start()
time.sleep(2.0)  # A's images are being planned and pulled
t_beside = time.monotonic()
beside = runs()
t_beside_end = time.monotonic()
ta.join()
med = lambda x: statistics.median(x)  # noqa: E731
ok_b = med(beside["b"]) <= med(alone["b"]) * 1.25 + 0.05
ok_c = med(beside["c"]) <= med(alone["c"]) * 1.25 + 0.05
inside = res_a.get("end", 0) >= t_beside_end
statuses = alone["status"] + beside["status"] + [res_a.get("status")]
verdict = "PASS" if ok_b and ok_c and inside and all(s == 200 for s in statuses) else "FAIL"
print(json.dumps({
    "verdict": verdict,
    "alone": {"b": alone["b"], "c": alone["c"], "b_median": med(alone["b"]), "c_median": med(alone["c"])},
    "beside_a": {"b": beside["b"], "c": beside["c"], "b_median": med(beside["b"]), "c_median": med(beside["c"])},
    "a": {"images": a.images, "status": res_a.get("status"), "s": res_a.get("s"), "beside_runs_inside_a": inside},
    "statuses_ok": all(s == 200 for s in statuses),
    "images_sent": sent["images"],
}))
sys.exit(0 if verdict == "PASS" else 1)
