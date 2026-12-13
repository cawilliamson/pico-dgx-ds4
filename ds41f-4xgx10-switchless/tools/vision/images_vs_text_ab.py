"""The acceptance rule's end-to-end A/B: does an image request affect other users more than a text
request of the same prompt length? Through a front-end of this tree, its four media workers and the real engine.

    python3 images_vs_text_ab.py --url http://127.0.0.1:PORT [--key-file F] [--model M] [--pairs 4] [--images 14] [--prefill 16000]

Users beside the background request: 4 text decoders (streaming, steady before it starts) and 2 text prefills (prompts of --prefill
tokens, started with it). The background request, by arm:
  A: a text prompt of N tokens;
  B: an image request of N tokens: --images distinct 8192 x 8192 JPEGs inline (DeepSeek's largest side for fewer than 15 images; as
     many as fit DeepSeek's 48 MiB body), which the workers decode at full load (each worker's PIXELS lane busy), plus a line of text.
     The variant with each image 1 s late: the workers run under media_worker_highwater_wrapper.py with HW_PIXELS_DELAY_S=1.
N is the image request's own prompt tokens (its usage, read once); A's text is calibrated to it within 2 %. Every prompt starts with
a salt of its own, so nothing is served from a prompt cache. Each arm is run once to warm, then the pairs A B A B ... are measured.

Measured, in the background request's window (its start to its end): the decoders' tokens a second (all four together), the gaps
between their tokens (p50, p99 over all four), and the prefills' time to first token. A run counts only if all four decoders ran
through the window (--decode-tokens long enough). Printed: one JSON line with every run's
numbers, each arm's medians, the noise (the spread of the A runs) and the verdict: B within the noise of A (at least 5 %) on the
rate, the gaps' p50 and p99 and the time to first token.
"""
import argparse
import base64
import io
import json
import random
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
p.add_argument("--pairs", type=int, default=4)
p.add_argument("--images", type=int, default=14)
p.add_argument("--prefill", type=int, default=16000, help="tokens of each of the two prefills beside the background")
p.add_argument("--decode-tokens", type=int, default=3000)
a = p.parse_args()
key = open(a.key_file).read().strip() if a.key_file else None
rng = random.Random(12)
WORDS = ("river stone lantern harbor meadow copper violet thunder pocket marble orchard signal compass winter garden velvet "
         "anchor timber falcon whisper canyon ember silver ladder kettle saddle prism echo tundra quiver beacon ribbon").split()


def salt():
    return "run %08x. " % rng.getrandbits(32)


def words(n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def request(body, stream):
    data = json.dumps(dict(body, model=a.model, stream=stream)).encode()
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=data, headers={"content-type": "application/json"})
    if key:
        req.add_header("authorization", "Bearer " + key)
    return urllib.request.urlopen(req, timeout=1800)


def usage_of(content):
    """The prompt tokens of a message, by a request of one token."""
    with request({"messages": [{"role": "user", "content": content}], "max_tokens": 1}, False) as r:
        return json.loads(r.read())["usage"]["prompt_tokens"]


def stream_times(content, max_tokens, out, stop=None):
    """Streams a reply; appends each delta's arrival time to `out` (a list), until the reply ends or `stop` is set."""
    try:
        with request({"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}, True) as r:
            for line in r:
                if stop is not None and stop.is_set():
                    return
                if line.startswith(b"data: {"):
                    out.append(time.monotonic())
    except Exception as e:  # noqa: BLE001  (a stream closed by `stop`, or the server's error: recorded)
        out.append(("error", repr(e)))


def jpeg8k(seed):
    side = 8192
    y = np.linspace(0, 255, side, dtype=np.float32)
    rows = []
    for at in range(0, side, 1024):
        h = min(1024, side - at)
        g = y[at:at + h, None] * 0.6 + y[None, :] * 0.4
        tex = ((np.arange(h)[:, None] + at) * (7 + seed) + np.arange(side)[None, :] * 13) % 11
        band = np.clip(g + tex, 0, 255).astype(np.uint8)
        rows.append(np.stack([band, band[:, ::-1], (band // 2 + 32 + seed) % 256], axis=2))
    b = io.BytesIO()
    Image.fromarray(np.concatenate(rows, axis=0)).save(b, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


images = [jpeg8k(i) for i in range(a.images)]
while len(images) > 1 and sum(len(u) for u in images) >= 46 << 20:  # the image request fits DeepSeek's 48 MiB body
    images.pop()


def image_content():
    return [{"type": "text", "text": salt() + "Describe each picture in one word."}] + [{"type": "image_url", "image_url": {"url": u}} for u in images]


N = usage_of(image_content())
# a text of N tokens: calibrated from one probe, then checked
probe = 2000
per = usage_of(salt() + words(probe)) / probe
n_words = int(N / per)
for _ in range(3):
    got = usage_of(salt() + words(n_words))
    if abs(got - N) <= 0.02 * N:
        break
    n_words = int(n_words * N / got)
TEXT_WORDS = n_words
prefill_words = int(a.prefill / per)


def background(arm):
    if arm == "A":
        return salt() + words(TEXT_WORDS)
    return image_content()


def run(arm):
    stop = threading.Event()
    dec = [[] for _ in range(4)]
    ts = [threading.Thread(target=stream_times, args=(salt() + "Write a very long story about " + words(6) + ".", a.decode_tokens, d, stop), daemon=True)
          for d in dec]
    for t in ts:
        t.start()
    t_wait = time.monotonic()
    while min(len(d) for d in dec) < 50:  # every decoder steady
        if time.monotonic() - t_wait > 300:
            raise SystemExit("the decoders did not start within 300 s: %s" % [d[-1:] for d in dec])
        time.sleep(0.1)
    pre = [[] for _ in range(2)]
    pre_t0 = time.monotonic()
    pts = [threading.Thread(target=stream_times, args=(salt() + words(prefill_words), 8, q)) for q in pre]
    bg = []
    t0 = time.monotonic()
    for t in pts:
        t.start()
    stream_times(background(arm), 8, bg)
    t1 = time.monotonic()
    for t in pts:
        t.join(1800)
    stop.set()
    for t in ts:
        t.join(30)
    times = [x for d in dec for x in d if isinstance(x, float) and t0 <= x <= t1]
    # a decoder that ended before the window did would count as a slower one: the run counts only if all four ran through it
    through = all(any(isinstance(x, float) and x >= t1 - 1.0 for x in d) for d in dec)
    gaps = sorted(y - x for d in dec for x, y in zip([v for v in d if isinstance(v, float)], [v for v in d if isinstance(v, float)][1:]) if t0 <= y <= t1)
    errors = [x for d in dec + pre + [bg] for x in d if not isinstance(x, float)]
    pct = lambda q: gaps[min(len(gaps) - 1, int(q * len(gaps)))] if gaps else None  # noqa: E731
    ttft = [q[0] - pre_t0 for q in pre if q and isinstance(q[0], float)]
    return {"arm": arm, "window_s": round(t1 - t0, 2), "decode_tok_s": round(len(times) / (t1 - t0), 2) if t1 > t0 else None,
            "gap_p50_ms": round(1e3 * pct(0.5), 1) if gaps else None, "gap_p99_ms": round(1e3 * pct(0.99), 1) if gaps else None,
            "prefill_ttft_s": round(statistics.mean(ttft), 2) if ttft else None, "decoders_ran_through": through, "errors": errors[:3]}


warm = [run("A"), run("B")]
runs = []
for _ in range(a.pairs):
    runs += [run("A"), run("B")]
keys = ("decode_tok_s", "gap_p50_ms", "gap_p99_ms", "prefill_ttft_s")
med = {arm: {k: statistics.median([r[k] for r in runs if r["arm"] == arm and r[k] is not None]) for k in keys} for arm in "AB"}
noise = {}
for k in keys:
    xs = [r[k] for r in runs if r["arm"] == "A" and r[k] is not None]
    noise[k] = max(0.05, (max(xs) - min(xs)) / med["A"][k]) if xs and med["A"][k] else 0.05
worse = {"decode_tok_s": lambda a_, b_: (a_ - b_) / a_}  # a lower rate is worse; for the others a higher number is worse
diff = {k: (worse[k](med["A"][k], med["B"][k]) if k in worse else (med["B"][k] - med["A"][k]) / med["A"][k]) for k in keys}
ok = all(diff[k] <= noise[k] for k in keys) and not any(r["errors"] for r in runs) and all(r["decoders_ran_through"] for r in runs)
print(json.dumps({"verdict": "PASS" if ok else "FAIL", "N_tokens": N, "text_words": TEXT_WORDS, "images": len(images),
                  "medians": med, "B_worse_by": {k: round(v, 3) for k, v in diff.items()}, "noise": {k: round(v, 3) for k, v in noise.items()},
                  "runs": runs, "warm": warm}))
sys.exit(0 if ok else 1)
