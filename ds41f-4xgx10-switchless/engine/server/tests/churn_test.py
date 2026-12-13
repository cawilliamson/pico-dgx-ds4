#!/usr/bin/env python3
"""An agent-like load against a serving engine, through dsfront's OpenAI endpoint: N clients, each one conversation,
turn after turn with no gap: a prompt of about --prompt-tokens tokens of which all but the turn's new part was sent before (so the
engine reuses it), --new-tokens new, a reply of at most --reply tokens, max_tokens --max-tokens (the room a run asks for its bookmarks
depends on it). Measures, per reply, the gaps between streamed chunks. Stdlib only. The engine's side of the test is read from its
journal by the caller (the lines are listed at the end of this file's output).

  churn_test.py --base http://127.0.0.1:8000 --key-file ~/dsgb10/api-key [--clients 6] [--minutes 10] [--prompt-tokens 16000]
                [--new-tokens 2000] [--reply 400] [--max-tokens 32000] [--model deepseek-v4.1-flash]

Prints: requests, replies' tokens, time to first chunk (p50, p99), the gaps between chunks (p50, p99, max, how many over 250 ms), and
the longest gap of each client. Exit 0 always: the pass or fail is the caller's, from these and the journal.
"""
import argparse
import http.client
import json
import random
import threading
import time
import urllib.parse

WORDS = ("store number line window bookmark prompt reply token chunk group tenant cache copy pause step run rank spark ring lease "
         "image quarter piece slot session request engine decode prefill ledger journal measure record result median spread").split()


def text(rng, tokens):
    return " ".join(rng.choice(WORDS) for _ in range(int(tokens * 0.9)))  # about 0.9 words a token for these words


def client(k, a, key, out, stop_at):
    rng = random.Random(1000 + k)
    u = urllib.parse.urlparse(a.base)
    msgs = [{"role": "system", "content": f"Client {k}. Answer in plain prose."},
            {"role": "user", "content": text(rng, a.prompt_tokens - a.new_tokens)}]
    while time.time() < stop_at:
        msgs.append({"role": "user", "content": text(rng, a.new_tokens) + f"\nWrite about {a.reply} tokens about the words above."})
        body = json.dumps({"model": a.model, "messages": msgs, "stream": True, "max_tokens": a.max_tokens})
        t0 = time.time()
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        r = conn.getresponse()
        if r.status != 200:
            out["errors"].append((k, r.status, r.read(200).decode("utf-8", "replace")))
            conn.close()
            time.sleep(1)
            msgs.pop()
            continue
        last, first, gaps, reply, n = None, None, [], [], 0
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            now = time.time()
            try:
                d = json.loads(line[5:])["choices"][0].get("delta", {})
            except (ValueError, KeyError, IndexError):
                continue
            piece = d.get("content") or d.get("reasoning") or ""
            if not piece:
                continue
            if first is None:
                first = now - t0
            elif last is not None:
                gaps.append(now - last)
            last = now
            n += 1
            reply.append(d.get("content") or "")
            if n >= a.reply * 2:  # enough: the conversation moves on (the engine ends the request when the connection closes)
                break
        conn.close()
        with out["lock"]:
            out["first"].append(first if first is not None else -1)
            out["gaps"].extend(gaps)
            out["longest"][k] = max(out["longest"].get(k, 0), max(gaps, default=0))
            out["requests"] += 1
            out["chunks"] += n
        msgs.append({"role": "assistant", "content": "".join(reply)[: a.reply * 6]})
        if len(msgs) > 40:  # keep the prompt near its size: the oldest turns after the prefix go
            del msgs[2:4]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] if v else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--key-file", required=True)
    p.add_argument("--clients", type=int, default=6)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--prompt-tokens", type=int, default=16000)
    p.add_argument("--new-tokens", type=int, default=2000)
    p.add_argument("--reply", type=int, default=400)
    p.add_argument("--max-tokens", type=int, default=32000)
    p.add_argument("--model", default="deepseek-v4.1-flash")
    a = p.parse_args()
    key = open(a.key_file).readline().split()[0]
    out = {"lock": threading.Lock(), "first": [], "gaps": [], "longest": {}, "requests": 0, "chunks": 0, "errors": []}
    stop_at = time.time() + a.minutes * 60
    th = [threading.Thread(target=client, args=(k, a, key, out, stop_at), daemon=True) for k in range(a.clients)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    g = out["gaps"]
    print(f"churn: {a.clients} clients, {(time.time() - t0) / 60:.1f} min, {out['requests']} requests, {out['chunks']} chunks, {len(out['errors'])} errors")
    print(f"first chunk: p50 {q(out['first'], 0.5):.2f} s, p99 {q(out['first'], 0.99):.2f} s")
    print(f"gaps between chunks: p50 {1e3 * q(g, 0.5):.0f} ms, p99 {1e3 * q(g, 0.99):.0f} ms, max {1e3 * max(g, default=0):.0f} ms, over 250 ms: {sum(x > 0.25 for x in g)} of {len(g)}")
    print("longest gap by client (ms): " + " ".join(f"{1e3 * out['longest'].get(k, 0):.0f}" for k in range(a.clients)))
    for e in out["errors"][:5]:
        print("error:", e)
    print("journal lines to count for the same minutes (rank 0): 'the run was paused for a tenant\\'s change', 'prefill rows' changes, "
          "'gives its' (lines detached, by reason), 'SSD copies in pauses', 'split rides in the run' (must be none), the held-kind line's 'stored without'")


if __name__ == "__main__":
    main()
