#!/usr/bin/env python3
"""A request's image rows are store numbers (docs/vision.md; model/img_rows.h): taken once at the request's first go, read
by every later go (a resume sends no row), given back when the request ends however it ends. Through rank 0's socket
(serve_test.py's client), with synthetic rows: the engine only needs bf16 [rows][5120] and spans of image ids.

Subcommands (each exits 0 on pass, 1 on a failure, 2 when the run did not reach the path it tests):

  replies  --save REF.json | --ref REF.json
      Image requests of several shapes (one image; four images; a 1,100-row image in a 20K prompt; a second image turn on the
      same session straight after the first), greedy with top-2 logprobs. Run once on a build with --save, once on
      the build to compare with --ref: every token id and every logprob must be equal (the rows are the same bytes, read from the store).
  leak     [--nodes n1,n2,n3,n4] [--rows-spans 36]
      A request of 36 x 1,100 = 39,600 rows: STATS image_numbers rises to ceil(rows/819) = 49 while it prefills and is 0 after
      it ends; pool_free is back to its value before; with --nodes, no rank's MemAvailable (/proc/meminfo over ssh) has fallen by
      more than --spread GiB (a leak is less memory after; a rise is printed as information). On the served engine (--v9) the
      request's lent groups (image staging, the encoder's work areas) stay lent for the engine's linger (30 s, Caps.linger_ms) for
      the next image request and come back after it: the after-readings wait until pool_free is back, up to --settle-s seconds, so
      they are taken with nothing lent, as the before-readings are. The test's own request payload
      is freed before the nodes are read. The workers are judged by MemAvailable; the box the client runs on (rank 0's Spark, 'local') by the
      engine's own terms (its cgroup's memory.current, rank 0's VmRSS, the engine's GPU memory: each within --engine-tol-mib, 256, of
      its value before) and the store's (image_numbers 0, pool_free back); its MemAvailable, /proc/meminfo's terms and the client's
      VmRSS are printed as information only.
  cancel
      The same request ended three ways while it prefills: a CANCEL; a client that closes its socket; a RELEASE of its session.
      After each, image_numbers is 0 (a client that left is found at the next prefill piece: --wait seconds).
  resume   [--log ENGINE.log]
      More sessions than slots (start with --slots 2): an image request (700 rows) decodes in turns beside two text decoders and
      loses its line; its reply must equal the same request alone. With --log (the engine started with --setenv
      DSGB10_LOG_DETAIL=1: a go's image line is a detail line) the run proves it reached a resume, a later go of the image request,
      and exits 2 when it did not. Rows sent as rows: the resume holds the rows and sends none ("held"). The served engine (--v9):
      a pulling request's rows go back at its read's end, so its resume takes them again and pulls its images anew ("taken, to be
      encoded here" or "to be taken image by image").
  pair
      Two image requests at once on different sessions beside a text decoder: each reply equals its alone run, image_numbers is
      the sum of both while both run and 0 after.
  ttft     [--ref TTFT.json | --save TTFT.json]
      The first-token time of one 382-row image prompt (8K tokens), 5 repeats: median and spread, to compare against the
      installed build's (not slower beyond the 5 % floor).

  move     [--pixels] (I1 and I1b; the relocation fault build, served settings +
           DSGB10_ALLOC_TOP=1 DSGB10_MOVE_CHECK=1 DSGB10_STORE_CHECK=1 DSGB10_LOAN_GATE=1; and the null control, with --null)
      A flight's image rows move while the request is read. Engram back to 2032 MiB first. One request: a 60,000-token prompt (longer than the
      32,768 rows the server reads in one piece, so the loop turns between chunks) with SIX image spans of 1,100 rows, one every 2,000 positions
      from 48,000 (each rank reads only its quarter of a chunk, so every rank's share holds moved rows; with --pixels: six 768 x 768 images, 55 x 55
      patches, 382 rows each, synthetic pixel bytes, encoded by the engine just before their chunk), 64 new tokens, greedy with top-2 log-probabilities. The test sends CONFIG engram 4096 at the first PROGRESS frame and polls STATS.
        --save REF.json   the same request with no change: the reference (I-ref / Ib-ref)
        --ref REF.json    the run: premises (else exit 2, void): the cache landed while the last PROGRESS position was below 48,000, and rank
                          0's move line has R >= 33 numbers of image rows (6 x 2 for pixels); pass (no 1.5 s line: a command waits for the chunk
                          in flight, the premise is the landing's proof): `0 differ` once for each moving take on every rank, the four store-check digests equal, ids and raw bits equal the reference's, STATS image_numbers 0 after
        --null            start 2 (DSGB10_MOVE_FAULT=rank:2,first:img): exits 0 when it SAW the fault twice over: rank 2 prints D differ = R and the
                          other ranks 0, and the reply's bits differ from the reference's; non-zero when not seen, void or crashed (a reply that does not differ: the chunk did not read the rows at
                          their new numbers or the test cannot see it: void, exit 2)
        --logs R0 R1 R2 R3  the four ranks' logs (the lines are counted from the run's start)
      image_store_test.py --socket S --tokens T.npy move --logs rank0.log rank1.log rank2.log rank3.log --save I-ref.json
      image_store_test.py --socket S --tokens T.npy move --logs rank0.log rank1.log rank2.log rank3.log --ref I-ref.json [--pixels] [--null]

Engine settings (engine-test.sh takes them as one string; as image_link_test.py and resume_test.py).
--v9: the served engine (leases and the helper as served). The requests are protocol 9 with pixels: each span is one image whose rows are
as near the span's as an image may be (at most 1,024: a 1,100-row span is a 1,024-row image), the same text around them, each staging its
lease's final size before its SUBMIT (pixel_client.enable_leases); the counts follow the images' own rows.
  replies / leak / cancel / pair / ttft:  engine-test.sh BIN "--slots 4 --big-slots 0 --disk-gib 0 --disk-tag imgs" image_store_test.py --v9 ...
  resume:  engine-test.sh BIN "--slots 2 --big-slots 0 --disk-gib 0 --disk-tag imgs" image_store_test.py --v9 resume --log ~/dsgb10/logs/...
  (the store as served: the start's floor counts one largest image request and lease, which the old --pool-tokens no longer hold)
  move:  --v9 move --pixels.
Without --v9 the requests send rows as rows (FLAG_IMAGES, version 4), which an engine that lends refuses on every connection; they run on a
FAULT build (DSGB10_TEST_FAULTS) without leases and without the helper, images allowed in that untested mode:
  R="--no-leases --memlimit-socket off --setenv DSGB10_IMAGES_ANY_MODE=1"
  engine-test.sh FAULT_BIN "--slots 4 --big-slots 0 --pool-tokens 1507328 --disk-gib 0 $R --disk-tag imgs" image_store_test.py CASE ...
  move without --pixels (rows moved while read) has the rows route only.

  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy replies --save ref-installed.json     (one build)
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy replies --ref ref-installed.json     (the build to compare)
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy leak --nodes HOST1,HOST2,HOST3,HOST4
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy cancel
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy resume --log ENGINE.log
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy pair
  python3 engine/server/tests/image_store_test.py --socket S --tokens T.npy ttft --save ttft-s3.json
"""
import argparse
import json
import os
import re
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import CANCEL, DONE, PROGRESS, SUBMIT, TOKENS, F_KEEP, F_LOGPROBS, REASONS, Engine, load_npy_i32  # noqa: E402
from stats_test import NAMES, STATS, STATS_REQ, stats  # noqa: E402
from pixel_client import PullEngine, enable_leases, pixel_submit, rows_of  # noqa: E402


class Conn(Engine):
    """One front-end connection. The engine serves one at a time: a second connection replaces the first and cancels its
    requests, so STATS is asked on this one, and the request frames that arrive before its answer are kept, in order, for
    the next frame() calls."""

    def __init__(self, path):
        self.q = deque()  # before Engine's handshake, which reads its first frame through frame()
        super().__init__(path)

    def frame(self):
        return self.q.popleft() if self.q else super().frame()

    def numbers(self):
        """image_numbers now, from a fresh STATS (the engine publishes at most twice a second)"""
        time.sleep(0.6)
        self.send(STATS_REQ, struct.pack('<II', 0, 0))
        while True:
            t, p = super().frame()
            if t == STATS:
                n = struct.unpack('<II', p[:8])[1]
                return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n]))).get('image_numbers')
            self.q.append((t, p))

    def done_seen(self, rid):
        return any(t == DONE and struct.unpack('<Q', p[:8])[0] == rid for t, p in self.q)

class Conn9(PullEngine):
    """A protocol-9 connection, as the served engine takes images: whole-frame pixel requests (kFlagPixels), each staging its lease's
    final size first (pixel_client.enable_leases), STATS asked on it as Conn asks (the frames before its answer kept for frame())."""

    def __init__(self, path):
        self.q = deque()
        super().__init__(path, 9)
        enable_leases(self)

    def frame(self):
        return self.q.popleft() if self.q else PullEngine.frame(self)

    def numbers(self):
        time.sleep(0.6)
        self.send(STATS_REQ, struct.pack('<II', 0, 0))
        while True:
            t, p = PullEngine.frame(self)
            if t == STATS:
                n = struct.unpack('<II', p[:8])[1]
                return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n]))).get('image_numbers')
            self.q.append((t, p))

    def done_seen(self, rid):
        return any(t == DONE and struct.unpack('<Q', p[:8])[0] == rid for t, p in self.q)


def connect(path, v9):
    """The test's connection: protocol 9 with pixels and leases (--v9: the served engine), else rows sent as rows (an engine that lends
    nothing: a fault build started with --no-leases, see the header)"""
    return Conn9(path) if v9 else Conn(path)


def grid_for(rows):
    """An image's patches (h, w) whose rows are exactly `rows` (rows_of: ceil(h/3) * (ceil(w/3) + 1) + 2), the squarest such, at most
    1,024 rows and 9,216 patches (the engine's limits for one image); the most rows under that when none is exact"""
    rows = min(rows, 1024)
    while rows > 3:
        best = None
        for a in range(1, rows):
            if (rows - 2) % a:
                continue
            b = (rows - 2) // a - 1
            if b < 1 or 9 * a * b > 9216:
                continue
            c = (abs(a - b), 3 * a, 3 * b)
            best = c if best is None or c < best else best
        if best:
            return best[1], best[2]
        rows -= 1
    return 3, 3


def pixel_bytes(h, w, seed):
    import random
    return random.Random(seed).randbytes(588 * h * w)


F_IMAGES = 8
IMAGE_ID = 129264
DIM = 5120
PER_NUMBER = 819  # rows in one store number: each rank holds its quarter of a row (2 MiB of a number's first array / 2,560 B; img_rows.h)
S0 = 0x696d6773746f0000  # 'imgsto'
fails = 0


class NotReached(Exception):
    pass


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def reference_flaw(name, ids, reason, want):
    """A reference a later run is compared against must hold the reply asked for: `want` tokens (None: some) and the reason length or stop.
    Returns what is wrong with it, or ''."""
    if reason not in ('length', 'stop'):
        return '%s ended with reason %s' % (name, reason)
    if not ids or (want is not None and len(ids) != want):
        return '%s has %d tokens, %s asked for' % (name, len(ids), want if want is not None else 'some')
    return ''


def need(cond, what):
    print('  %s: %s' % ('ok' if cond else 'NOT REACHED', what))
    sys.stdout.flush()
    if not cond:
        raise NotReached(what)


def numbers_for(rows):
    return (rows + PER_NUMBER - 1) // PER_NUMBER


def rows_bytes(n, seed):
    """n rows of bf16 [5120]: a pattern per seed, each row a shifted slice of it (distinct rows, built fast)."""
    import random
    rnd = random.Random(seed)
    one = bytearray()
    for _ in range(DIM + 4096):  # bf16 = the top half of a float32 in [-0.5, 0.5]
        v = struct.unpack('<I', struct.pack('<f', rnd.uniform(-0.5, 0.5)))[0] >> 16
        one += struct.pack('<H', v)
    base = bytes(one)
    return b''.join(base[2 * ((r * 7) % 4096):2 * ((r * 7) % 4096) + 2 * DIM] for r in range(n))


def image_submit(e, session, text, spans, seed, max_new=24, keep=True, base=0, tail=64):
    """text: token ids; spans: [(position, rows)] in the prompt where image ids go. The prompt is text[0:p0] + ids + text...
    On a protocol-9 connection each span is one image of pixels whose rows are as near the span's as an image may be (grid_for: at most
    1,024), the same text around them; e.last_rows is the request's rows either way."""
    if isinstance(e, Conn9):
        gaps, plen, ti, images = [], 0, 0, []
        for k, (p_at, rows) in enumerate(spans):
            take = p_at - plen  # the text before the span, as the rows form lays it out
            gaps.append(text[ti:ti + take])
            ti += take
            plen += take + rows
            h, w = grid_for(rows)
            images.append((h, w, pixel_bytes(h, w, seed * 1000 + k)))
        e.last_rows = sum(rows_of(h, w) for h, w, _ in images)
        rid, top = pixel_submit(e, session, [], images, max_new=max_new, top=2, gaps=gaps, tail=text[ti:ti + tail], keep=keep)
        return rid, top, sum(len(g) for g in gaps) + e.last_rows + len(text[ti:ti + tail])
    prompt, pos, ti = [], 0, 0
    sp = []
    for (p_at, rows) in spans:
        take = p_at - len(prompt)
        prompt += text[ti:ti + take]
        ti += take
        sp.append((len(prompt), rows))
        prompt += [IMAGE_ID] * rows
    prompt += text[ti:ti + tail]
    rid = e.next_id
    e.next_id += 1
    flags = (F_KEEP if keep else 0) | F_LOGPROBS | F_IMAGES
    hdr = struct.pack('<QQQQffIIIIIIII', rid, session, base, 0, 0.0, 1.0, 0, max_new, flags, 2, 0, 1, len(prompt), 0)
    body = hdr + struct.pack('<I', 1) + struct.pack('<%dI' % len(prompt), *prompt)
    body += struct.pack('<I', len(sp)) + b''.join(struct.pack('<IIQ', s, r, 0) for s, r in sp)
    total = sum(r for _, r in sp)
    e.last_rows = total
    body += rows_bytes(total, seed)
    e.send(SUBMIT, body)
    return rid, 2, len(prompt)


def layout(T, off, n_images, rows, gap=1500):
    """Text ids and spans for n_images images of `rows` rows with `gap` text tokens before and between them."""
    text = T[off:off + gap * (n_images + 2) + 64]
    return text, [(gap * (i + 1) + rows * i, rows) for i in range(n_images)]


def collect(e, req, on_frame=None):
    rid, n_top, _ = req
    out = {'ids': [], 'lp': [], 'top': [], 'progress': 0}
    while True:
        t, p = e.frame()
        if on_frame:
            on_frame(t)
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if r != rid:
                continue
            out['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
            off = 16 + 4 * n
            if fl & 1:
                out['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                off += 4 * n
            if fl & 2:
                pairs = struct.unpack('<' + 'If' * (n * n_top), p[off:off + 8 * n * n_top])
                for i in range(n):
                    out['top'].append(list(zip(pairs[2 * n_top * i::2][:n_top], pairs[2 * n_top * i + 1::2][:n_top])))
        elif t == PROGRESS:
            out['progress'] += 1
        elif t == DONE:
            (r, reason, pt, cached, comp, q_us, p_us, d_us, el, _) = struct.unpack('<QIIIIQQQII', p[:56])
            if r != rid:
                continue
            out.update(reason=REASONS[reason], prompt=pt, prefill_us=p_us, error=p[len(p) - el:].decode())
            return out


def run_image(e, session, text, spans, seed, **kw):
    return collect(e, image_submit(e, session, text, spans, seed, **kw))


def image_numbers(e):
    return e.numbers()


def mem_available(nodes):
    v = []
    for n in nodes:
        # 'local': this box's own /proc/meminfo (rank 0's Spark cannot ssh to itself)
        r = subprocess.run(['grep', 'MemAvailable', '/proc/meminfo'] if n == 'local' else
                           ['ssh', '-o', 'BatchMode=yes', n, 'grep MemAvailable /proc/meminfo'], capture_output=True, text=True, timeout=30)
        v.append(int(r.stdout.split()[1]) / 1048576.0)
    return v


def own_rss_gib():
    """this process's resident memory (VmRSS): the test runs on rank 0's Spark, so what it holds is in that Spark's MemAvailable"""
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1048576.0
    return 0.0


def gpu_apps():
    """{pid: (MiB used, cgroup)} of every compute app nvidia-smi lists on this box. On a GB10 the device's memory is the host's:
    it is in MemAvailable, and in no container's or cgroup's own counter"""
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
    out = {}
    for line in r.stdout.splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) != 2 or not f[0].isdigit() or not f[1].isdigit():
            continue
        try:
            with open('/proc/%s/cgroup' % f[0]) as c:
                cg = c.read().strip()
        except OSError:
            cg = ''
        out[int(f[0])] = (int(f[1]), cg)
    return out


def gpu_split(apps):
    """(engine MiB, other MiB): the engine's processes are those in the pico-engine cgroup; every other compute app is the image
    encoder's container (its caching allocator keeps what it took to encode a request)"""
    eng = sum(m for m, cg in apps.values() if 'pico-engine' in cg)
    return eng, sum(m for m, cg in apps.values() if 'pico-engine' not in cg)


def let_go():
    """gives back what the test's own request payload took (a request's rows are hundreds of MiB): the collector runs and the
    allocator returns its free pages to the system, so the reading that follows is of the engine and the system"""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


def leak_ok(node, x, y, spread, own_growth):
    """a node's MemAvailable went from x to y GiB: a leak is a fall, so only a fall beyond the spread fails, once the part of it this
    process's own resident growth explains on the node it runs on ('local') is taken out. A rise is not a leak"""
    return (x - y) - (own_growth if node == 'local' else 0.0) <= spread


def wait_pool_back(e, want, seconds):
    """STATS until pool_free is `want` again, at most `seconds`: (the last STATS, the seconds it took). The served engine keeps a
    request's lent groups for its linger after the request ends; rows sent as rows lend nothing, and the first reading is back"""
    t0 = time.time()
    while True:
        s = stats(e)[2]
        if s['pool_free'] == want or time.time() - t0 >= seconds:
            return s, time.time() - t0
        time.sleep(1.0)


def need_s3(e):
    s = stats(e)[2]
    need('image_numbers' in s, 'the engine reports image_numbers: it is the S3 build')
    need(s['image_numbers'] == 0, 'no image rows are held at the start')
    return s


# ---- replies --------------------------------------------------------------------------------------------------------------

def t_replies(a, e, T):
    cases = {}
    text, spans = layout(T, 1000, 1, 382, 3000)
    cases['one image'] = run_image(e, S0 + 1, text, spans, 1, keep=False)
    text, spans = layout(T, 9000, 4, 300, 800)
    cases['four images'] = run_image(e, S0 + 2, text, spans, 2, keep=False)
    text, spans = layout(T, 20000, 1, 1100, 9000)
    cases['1,100 rows in 20K'] = run_image(e, S0 + 3, text, spans, 3, keep=False)
    text, spans = layout(T, 40000, 1, 500, 2000)  # two turns on one session, back to back
    cases['session turn 1'] = run_image(e, S0 + 4, text, spans, 4, keep=True)
    text2 = text + T[50000:50400]
    cases['session turn 2'] = run_image(e, S0 + 4, text2, spans, 4, keep=True)
    for k, o in cases.items():
        print('  %-20s %s, %d tokens, prefill %.0f ms %s' % (k, o['reason'], len(o['ids']), o['prefill_us'] / 1e3, o['error']))
        need(not o['error'], '%s ran without an error' % k)
    if a.save:
        for k, o in cases.items():
            why = reference_flaw(k, o['ids'], o['reason'], None)
            if why:
                print('NOT SAVED: ' + why)
                sys.exit(2)
        json.dump({k: {'ids': o['ids'], 'lp': o['lp'], 'top': o['top']} for k, o in cases.items()}, open(a.save, 'w'))
        print('  saved %s: run the same on the S3 build with --ref' % a.save)
        return
    ref = json.load(open(a.ref))
    for k, o in cases.items():
        r = ref[k]
        same = o['ids'] == r['ids'] and [round(x, 9) for x in o['lp']] == [round(x, 9) for x in r['lp']]
        check(same, '%s: ids and logprobs equal the installed build\'s (%d tokens)' % (k, len(r['ids'])))


# ---- leak -----------------------------------------------------------------------------------------------------------------

def big(e, T, session, n_spans=36, seed=9, max_new=8):
    text, spans = layout(T, 2000, n_spans, 1100, 1200)
    req = image_submit(e, session, text, spans, seed, max_new=max_new, keep=False)
    return req, e.last_rows


MEMINFO_TERMS = ('MemAvailable', 'MemFree', 'Cached', 'Shmem', 'AnonPages', 'Slab', 'SUnreclaim', 'Mlocked', 'Unevictable',
                 'HugePages_Total', 'HugePages_Free')


def local_snapshot():
    """this box's terms: the engine's own (its cgroup's memory.current, its processes' VmRSS, its GPU memory: the compute apps in
    the pico-engine cgroup), the image encoder container's GPU memory (the other compute apps), /proc/meminfo's terms (kB, the
    huge page counts as numbers) and the client's own VmRSS"""
    apps = gpu_apps()
    eng_pids = [p for p, (m, cg) in apps.items() if 'pico-engine' in cg]
    gpu_eng, gpu_enc = gpu_split(apps)
    cg_mib = rss_mib = None
    for p in eng_pids:
        try:
            with open('/proc/%d/cgroup' % p) as f:
                path = f.read().strip().split('::')[-1]
            with open('/sys/fs/cgroup%s/memory.current' % path) as f:
                cg_mib = int(f.read()) / 1048576.0
            with open('/proc/%d/status' % p) as f:
                rss_mib = sum(int(l.split()[1]) for l in f if l.startswith('VmRSS:')) / 1024.0 + (rss_mib or 0)
        except OSError:
            pass
    mi = {}
    with open('/proc/meminfo') as f:
        for line in f:
            k, v = line.split(':')
            if k in MEMINFO_TERMS:
                mi[k] = int(v.split()[0])
    return dict(cgroup=cg_mib, vmrss=rss_mib, gpu_engine=gpu_eng, gpu_encoder=gpu_enc, meminfo=mi, client=own_rss_gib() * 1024.0)


def engine_terms_ok(s0, s1, tol_mib):
    """the engine's own terms on the test's host did not grow past the tolerance: [(name, before, after, ok)]. A term that could
    not be read (None) is not a pass"""
    out = []
    for k, name in (('cgroup', 'the engine cgroup memory.current'), ('vmrss', 'rank 0 VmRSS'), ('gpu_engine', 'the engine GPU memory')):
        x, y = s0[k], s1[k]
        out.append((name, x, y, x is not None and y is not None and y - x <= tol_mib))
    return out


def t_leak(a, e, T):
    nodes = a.nodes.split(',') if a.nodes else []
    workers = [n for n in nodes if n != 'local']
    s0 = need_s3(e)
    m0 = mem_available(nodes) if nodes else []
    p0 = local_snapshot() if 'local' in nodes else None
    req, rows = big(e, T, S0 + 10, a.rows_spans)
    want = numbers_for(rows)
    peak = 0
    while not e.done_seen(req[0]):  # STATS on the request's own connection while it runs
        peak = max(peak, e.numbers() or 0)
    o = collect(e, req)
    print('  request: %s, %d tokens, prefill %.1f s, %d rows' % (o['reason'], len(o['ids']), o['prefill_us'] / 1e6, rows))
    need(not o['error'], 'the request ran')
    check(peak == want, 'while it ran the ranks held %d image numbers (ceil(%d / %d) = %d)' % (peak, rows, PER_NUMBER, want))
    time.sleep(1.5)
    s1 = stats(e)[2]
    check(s1['image_numbers'] == 0, 'after it ended image_numbers is %d' % s1['image_numbers'])
    if s1['pool_free'] != s0['pool_free']:
        print('  information: pool_free %d at the request\'s end (was %d): the lent groups linger; waiting for them, at most %d s' %
              (s1['pool_free'], s0['pool_free'], a.settle_s))
        s1, took = wait_pool_back(e, s0['pool_free'], a.settle_s)
        print('  information: %.0f s after the end pool_free is %d' % (took + 1.5, s1['pool_free']))
    check(s1['pool_free'] == s0['pool_free'], 'pool_free is back: %d (was %d)' % (s1['pool_free'], s0['pool_free']))
    if nodes:
        del req, o  # the client's own payload is freed before anything is read
        let_go()
        m1 = mem_available(nodes)
        if p0 is not None:
            # the box the client runs on (a 405 MB payload is built there) is judged by the engine's own terms, never by its
            # MemAvailable: the client, and the image encoder container's allocator, are in that number
            p1 = local_snapshot()
            for name, x, y, ok in engine_terms_ok(p0, p1, a.engine_tol_mib):
                check(ok, '%s %s -> %s MiB (tolerance +%d MiB)' % (name, '%.0f' % x if x is not None else 'unread', '%.0f' % y if y is not None else 'unread', a.engine_tol_mib))
            print('  information, not a verdict on this box (the client runs on it):')
            print('    image encoder container GPU memory %d -> %d MiB; the client\'s own VmRSS %.0f -> %.0f MiB' %
                  (p0['gpu_encoder'], p1['gpu_encoder'], p0['client'], p1['client']))
            print('    MemAvailable %.2f -> %.2f GiB' % (m0[nodes.index('local')], m1[nodes.index('local')]))
            for k in MEMINFO_TERMS[1:]:
                print('    %-16s %d -> %d %s' % (k, p0['meminfo'].get(k, 0), p1['meminfo'].get(k, 0), '' if k.startswith('Huge') else 'kB'))
        for n, x, y in zip(nodes, m0, m1):
            if n != 'local':
                check(leak_ok(n, x, y, a.spread, 0.0), '%s MemAvailable %.2f -> %.2f GiB (a fall beyond %.2f fails)' % (n, x, y, a.spread))
                if y - x > a.spread:
                    print('  information: %s MemAvailable rose %.2f GiB (not a leak)' % (n, y - x))


# ---- cancel ---------------------------------------------------------------------------------------------------------------

def wait_numbers(e, want, seconds):
    end = time.time() + seconds
    n = e.numbers()
    while n != want and time.time() < end:
        n = e.numbers()
    return n


def t_cancel(a, e, T):
    """each request runs long enough (2,000 tokens) that its end comes from the cancel, not from its length"""
    need_s3(e)
    # a CANCEL
    req, rows = big(e, T, S0 + 20, max_new=2000)
    need(wait_numbers(e, numbers_for(rows), 60) == numbers_for(rows), 'the request holds its %d numbers' % numbers_for(rows))
    e.send(CANCEL, struct.pack('<Q', req[0]))
    o = collect(e, req)
    check(o['reason'] == 'cancelled', 'ended: %s' % o['reason'])
    check(wait_numbers(e, 0, a.wait) == 0, 'after a CANCEL: image_numbers 0')
    # a client that left: the front-end connection closes, and the engine ends the requests it carried
    req2, rows = big(e, T, S0 + 21, max_new=2000)
    need(wait_numbers(e, numbers_for(rows), 60) == numbers_for(rows), 'the second request holds its numbers')
    e.s.close()
    e = connect(a.socket, isinstance(e, Conn9))
    check(wait_numbers(e, 0, a.wait) == 0, 'after the client closed its connection: image_numbers 0')
    # a RELEASE of its session while it runs (applied at its end)
    req3, rows = big(e, T, S0 + 22, max_new=200)
    need(wait_numbers(e, numbers_for(rows), 60) == numbers_for(rows), 'the third request holds its numbers')
    e.release(S0 + 22)
    o = collect(e, req3)
    check(not o['error'], 'a RELEASE while it runs: the request still ends: %s' % o['reason'])
    check(wait_numbers(e, 0, a.wait) == 0, 'after a RELEASE of its session: image_numbers 0')


# ---- resume ---------------------------------------------------------------------------------------------------------------

def t_resume(a, e, T):
    need_s3(e)
    log_off = os.path.getsize(a.log) if a.log else 0
    text, spans = layout(T, 3000, 1, 700, 12000)
    alone = run_image(e, S0 + 30, text, spans, 5, max_new=a.new, keep=False)
    need(not alone['error'], 'the request alone ran (%d tokens)' % len(alone['ids']))
    req = image_submit(e, S0 + 31, text, spans, 5, max_new=a.new, keep=False)
    dec = [e.submit(S0 + 32 + i, T[60000 + 20000 * i:60000 + 20000 * i + 12000], max_new=a.new, keep=False, stop=()) for i in range(2)]
    ids = {req[0]: 'image'}
    ids.update({d[0]: 'text%d' % i for i, d in enumerate(dec)})
    out = {'image': {'ids': [], 'lp': [], 'top': []}}
    done = set()
    while len(done) < 3:
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            if ids[r] == 'image':
                out['image']['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                off = 16 + 4 * n
                if fl & 1:
                    out['image']['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
        elif t == DONE:
            done.add(struct.unpack('<Q', p[:8])[0])
    check(out['image']['ids'] == alone['ids'], 'the image request beside two decoders equals its alone run (%d tokens)' % len(alone['ids']))
    check(out['image']['lp'] == alone['lp'], 'and so do its logprobs')
    time.sleep(1.5)
    check(image_numbers(e) == 0, 'all ended: image_numbers 0')
    if a.log:
        with open(a.log, 'rb') as f:
            f.seek(log_off)
            txt = f.read().decode(errors='replace')
        # the image request's goes (serve.cpp images(): a detail line), its first and every later one
        goes = re.findall(r'serve: req %d images: \d+ spans(?: \([^)]*\))?, \d+ rows, (.+?) in [\d.]+ ms' % req[0], txt)
        print('  log: %d go(es) of the image request (req %d): %s; %d "resumes" line(s)' %
              (len(goes), req[0], '; '.join(goes) or 'none', len(re.findall(r'serve: req %d resumes ' % req[0], txt))))
        need(len(goes) >= 1, 'rank 0 logged the image request\'s first go: the log is read (the engine runs with --setenv DSGB10_LOG_DETAIL=1)')
        if isinstance(e, Conn9):
            # a pulling request's rows go back at its read's end (release_read_images): its resume takes and pulls them anew
            again = [g for g in goes[1:] if g.startswith('taken, to be encoded') or g.startswith('to be taken image by image')]
            what = 'took its rows again and pulled its images anew'
        else:
            again = [g for g in goes[1:] if g == 'held']
            what = 'held the rows and sent none'
        need(len(again) >= 1, 'rank 0 logged %d later go(es) of the image request that %s (a resume)' % (len(again), what))


# ---- pair -----------------------------------------------------------------------------------------------------------------

def t_pair(a, e, T):
    need_s3(e)
    tx, sx = layout(T, 5000, 1, 600, 6000)
    ty, sy = layout(T, 30000, 1, 900, 3000)
    ax = run_image(e, S0 + 40, tx, sx, 6, keep=False)
    ay = run_image(e, S0 + 41, ty, sy, 7, keep=False)
    peak = 0
    dec = e.submit(S0 + 42, T[70000:72000], max_new=200, keep=False, stop=())
    rx = image_submit(e, S0 + 43, tx, sx, 6, keep=False)
    rows_x = e.last_rows
    ry = image_submit(e, S0 + 44, ty, sy, 7, keep=False)
    rows_y = e.last_rows
    res, pending = {}, {rx[0]: 'x', ry[0]: 'y', dec[0]: 'd'}
    outs = {'x': {'ids': [], 'lp': []}, 'y': {'ids': [], 'lp': []}, 'd': {'ids': [], 'lp': []}}
    while pending:
        if not e.q:  # nothing kept: ask STATS on this connection (request frames that come first are kept)
            peak = max(peak, e.numbers() or 0)
        t, p = e.frame()
        if t == TOKENS:
            r, n, fl = struct.unpack('<QII', p[:16])
            k = pending.get(r)
            if k:
                outs[k]['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                if fl & 1:
                    outs[k]['lp'] += struct.unpack('<%df' % n, p[16 + 4 * n:16 + 8 * n])
        elif t == DONE:
            pending.pop(struct.unpack('<Q', p[:8])[0], None)
    check(outs['x']['ids'] == ax['ids'] and outs['x']['lp'] == ax['lp'], 'x together equals x alone')
    check(outs['y']['ids'] == ay['ids'] and outs['y']['lp'] == ay['lp'], 'y together equals y alone')
    want = numbers_for(rows_x) + numbers_for(rows_y)
    check(peak >= want - numbers_for(max(rows_x, rows_y)) and peak <= want, 'image_numbers peaked at %d (both together: %d)' % (peak, want))
    time.sleep(1.5)
    check(image_numbers(e) == 0, 'all ended: image_numbers 0')


# ---- ttft -----------------------------------------------------------------------------------------------------------------

def t_ttft(a, e, T):
    ts = []
    for i in range(5):
        text, spans = layout(T, 7000 + 9000 * i, 1, 382, 3500)
        o = run_image(e, S0 + 50 + i, text, spans, 10 + i, max_new=2, keep=False)
        ts.append(o['prefill_us'] / 1e3)
    med = statistics.median(ts)
    print('  prefill (first token) ms: %s; median %.1f, spread %.1f' % (' '.join('%.0f' % t for t in ts), med, max(ts) - min(ts)))
    if a.save:
        json.dump({'ms': ts}, open(a.save, 'w'))
    if a.ref:
        r = statistics.median(json.load(open(a.ref))['ms'])
        check(med <= r * 1.05, 'median %.1f ms against the reference %.1f ms (floor 5 %%)' % (med, r))


def stats_q(e):
    """a fresh STATS as {name: value}, the request frames that arrive before it kept for frame() (Conn.numbers' way, all fields)"""
    time.sleep(0.6)
    e.send(STATS_REQ, struct.pack('<II', 0, 0))
    while True:
        t, p = Engine.frame(e)
        if t == STATS:
            n = struct.unpack('<II', p[:8])[1]
            return dict(zip(NAMES, struct.unpack('<%dQ' % n, p[8:8 + 8 * n])))
        e.q.append((t, p))


def t_move(a, e, T):
    """I1 / I1b. Six image spans every 2,000 positions from 48,000 (each rank reads only its quarter of a chunk, so the rows must be spread
    over every rank's share); the cache grows to 4096 MiB at the first PROGRESS frame, which must be a landing before position 48,000."""
    from move_lib import bits_equal, check_counts, checks, digests_equal, moves, release_all, send_config, wait_logs, line_count
    since = [line_count(p) for p in a.logs]
    send_config(e, engram_mib=2032)
    t_end = time.time() + 30
    while time.time() < t_end:
        s = stats_q(e)
        if s['engram_pending_mib'] == 0 and abs(s['engram_cache_bytes'] / 1048576.0 - 2032) <= 1:
            break
    need(abs(s['engram_cache_bytes'] / 1048576.0 - 2032) <= 1, 'the Engram cache is at 2032 MiB before the request')
    since = [line_count(p) for p in a.logs]
    session = S0 + 700 + (3 if a.pixels else 1)
    first_at, step, n_img = 48000, 2000, 6
    if a.pixels:
        from pixel_client import pixel_submit
        img = bytes((i * 31 + 7) & 255 for i in range(588 * 55 * 55))
        gaps = [[int(x) for x in T[(i * 9000) % 50000:(i * 9000) % 50000 + (first_at if i == 0 else step - 382)]] for i in range(n_img)]
        req = pixel_submit(e, session, [], [(55, 55, img)] * n_img, max_new=64, top=2, gaps=gaps,
                           tail=[int(x) for x in T[60000:60064]])
        min_r = 2 * n_img
    else:
        text = [int(x) for x in T[:62000]]
        req = image_submit(e, session, text, [(first_at + step * i, 1100) for i in range(n_img)], 21, max_new=64, keep=False, tail=900)
        min_r = 33
    rid, n_top = req[0], 2
    out = {'ids': [], 'lp': [], 'top': []}
    sent_at, last_pos, landed_s, pos_at_land, done = None, 0, None, None, None
    try:
        while done is None:
            t, p = e.frame()
            if t == PROGRESS:
                r, computed, total = struct.unpack('<QII', p[:16])
                last_pos = computed
                if r == rid and sent_at is None and (a.ref or a.null):
                    send_config(e, engram_mib=4096)
                    sent_at = time.time()
                    while landed_s is None and time.time() - sent_at < 30:
                        s = stats_q(e)
                        if s['engram_pending_mib'] == 0 and abs(s['engram_cache_bytes'] / 1048576.0 - 4096) <= 1:
                            landed_s = time.time() - sent_at
                            pos_at_land = max([last_pos] + [struct.unpack('<QII', q[:16])[1] for tt, q in e.q if tt == PROGRESS])
            elif t == TOKENS:
                r, n, fl = struct.unpack('<QII', p[:16])
                if r != rid:
                    continue
                out['ids'] += struct.unpack('<%dI' % n, p[16:16 + 4 * n])
                off = 16 + 4 * n
                if fl & 1:
                    out['lp'] += struct.unpack('<%df' % n, p[off:off + 4 * n])
                    off += 4 * n
                if fl & 2:
                    pairs = struct.unpack('<' + 'If' * (n * n_top), p[off:off + 8 * n * n_top])
                    for i in range(n):
                        out['top'].append([list(x) for x in zip(pairs[2 * n_top * i::2][:n_top], pairs[2 * n_top * i + 1::2][:n_top])])
            elif t == DONE:
                if struct.unpack('<Q', p[:8])[0] == rid:
                    done = p
    finally:
        e.release(session)  # a row frees what it kept: the next row's sessions and rows must find the top free
    if a.save:
        why = reference_flaw('the reply', out['ids'], REASONS[struct.unpack('<QI', done[:12])[1]], 64)
        if why:
            print('NOT SAVED: ' + why)
            sys.exit(2)
        json.dump(out, open(a.save, 'w'))
        print('reference saved: %d tokens' % len(out['ids']))
        return
    ref = json.load(open(a.ref))
    need(landed_s is not None and pos_at_land is not None and pos_at_land < first_at, 'premise: the cache landed (%s s after its CONFIG) while the last PROGRESS position (%s) was below %d' % (landed_s, pos_at_land, first_at))
    wait_logs(a.logs)
    mv = [m for m in moves(a.logs[0], since[0]) if m['who'].startswith('Engram')][:1]
    need(bool(mv) and mv[0]['R'] >= min_r, 'premise: rank 0\'s move line has R >= %d image-row numbers (%s)' % (min_r, mv[0]['R'] if mv else 'no line'))
    ck = [checks(p, s) for p, s in zip(a.logs, since)]
    if a.null:
        rank2 = [c for c in ck[2] if c[2] > 0]
        others = [c for r in (0, 1, 3) for c in ck[r] if c[2] > 0]
        check(bool(rank2) and rank2[0][2] == mv[0]['R'] and not others, 'null: rank 2 prints D differ = R (%s) and the other ranks 0 (%d lines)' % (rank2[0][2] if rank2 else None, len(others)))
        need(not bits_equal(out, ref), 'null: the reply differs from the reference\'s (else the test cannot see a skipped copy)')
        return
    # no 1.5 s line: a command waits for the chunk in flight while a prompt is read alone; the landing's proof is the premise above
    ok, n, moved = check_counts(ck, [m for m in moves(a.logs[0], since[0]) if m['who'].startswith('Engram')])
    check(ok and all(x[2] == 0 for c in ck for x in c), '`0 differ` on every rank, once for each of rank 0\'s %d moving takes (counts %s)' % (moved, n))
    eq, counts = digests_equal(a.logs)
    check(eq, 'the four store-check digests are equal (%s lines)' % counts)
    check(bits_equal(out, ref), 'ids and raw bits equal the reference\'s (%d tokens)' % len(out['ids']))
    check(wait_numbers(e, 0, 20) == 0, 'image_numbers is 0 after the request')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('cmd', choices=['replies', 'leak', 'cancel', 'resume', 'pair', 'ttft', 'move'])
    ap.add_argument('--pixels', action='store_true')
    ap.add_argument('--null', action='store_true')
    ap.add_argument('--logs', nargs=4, default=[])
    ap.add_argument('--save')
    ap.add_argument('--ref')
    ap.add_argument('--nodes', default='')
    ap.add_argument('--spread', type=float, default=0.15)
    ap.add_argument('--engine-tol-mib', type=float, default=256, dest='engine_tol_mib')
    ap.add_argument('--settle-s', type=float, default=45, dest='settle_s')  # leak: the engine's 30 s linger of lent groups, and a margin
    ap.add_argument('--rows-spans', type=int, default=36, dest='rows_spans')
    ap.add_argument('--wait', type=float, default=60)
    ap.add_argument('--new', type=int, default=400)
    ap.add_argument('--log')
    ap.add_argument('--v9', action='store_true', help='protocol 9: pixels and leases, as the served engine takes images (else rows sent as rows: '
                    'a fault build started without leases, see the header)')
    a = ap.parse_args()
    T = [int(x) for x in load_npy_i32(a.tokens)]
    assert len(T) >= 100000, 'the token file is too short'
    if a.v9 and a.cmd == 'move' and not a.pixels:
        ap.error('move without --pixels sends rows as rows: the fault route (see the header); with --v9 run move --pixels')
    e = connect(a.socket, a.v9)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    if a.cmd == 'replies' and not (a.save or a.ref):
        ap.error('replies needs --save or --ref')
    try:
        {'replies': t_replies, 'leak': t_leak, 'cancel': t_cancel, 'resume': t_resume, 'pair': t_pair, 'ttft': t_ttft, 'move': t_move}[a.cmd](a, e, T)
    except NotReached as x:
        print('image_store_test %s: NOT REACHED (%s)' % (a.cmd, x))
        sys.exit(2)
    print('image_store_test %s: %s' % (a.cmd, 'FAIL' if fails else 'PASS'))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
