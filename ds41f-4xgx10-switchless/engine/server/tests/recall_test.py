#!/usr/bin/env python3
"""An image conversation's follow-up turn recalls the cached KV, through rank 0's socket (dsfront stopped).

For each image count of --counts (default 1, 10, 600): two twin conversations with the same turn 1 (text, the images pulled with a few text
ids between them, a tail; the same bits on any line, read and decoded alone), then turn 2 of each: the same prompt, turn 1's reply and a
question. The reference P's turn 2 runs from memory at once; the twin Q's turn 2 is the case. A TEXT control (text ids where the image
rows are, the same shape and token count) goes through the same steps beside it.
  memory  recall and determinism: Q's turn 2 from memory again replies as P's, bit for bit (ids and logprobs); turn 2 asks for no image (no
          kPull: nothing encoded, no image row taken), reuses its conversation (DONE cached >= --reuse of turn 1's prompt and reply), and
          with 10 images and more its read is the new text's; STATS image_numbers is 0 before it (every image row went back at turn
          1's read's end: the recall needs only the KV).
  ssd     P goes, then fillers holding more than the whole store push the twins (the oldest conversations) to the SSD tier; Q's turn 2
          is read back (STATS restore_bytes_total rises: a premise) and replies as P's from memory, bit for bit: the same KV bytes restored.
  split   the same with the split cache (STATS joins_total or returns_read_total rises: a premise).
Each case runs on the served engine and with --exact (interleaving off).
Why not "the same as a fresh read": --exact makes each read compute every position through all 40 layers (no CED encoder pass and
replay) and reads every prompt whole; it does not make a key/value row the same bits whichever path computed it. A follow-up keeps turn
1's reply rows as its decode steps wrote them, where a fresh read computes those positions in a prefill (other kernels, another order of
sums): text and images alike differ from the fresh read, with --exact as without. So the fresh read is a control only:
it must ask for every image, and with image 1's pixels changed (each byte inverted by this test's front-end) its reply must change (a
reply depends on the image rows, so equal replies mean equal rows); its agreement with the twin is printed for information.

Engine settings (engine-test.sh BIN "SETTINGS" recall_test.py ...):
  memory: the served settings (--max-ctx 4194304): "--disk-tag recall", and "--exact --disk-tag recall"
  ssd:    MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1677722 --engram-cache-mib 1 --max-image-rows 110400 --kv-split off
          --disk-gib 64 --keep-gib 0 --disk-tag recall" (512 numbers: the encoder's work area takes 192 (three groups: two areas, two images in flight) after the start
          floor is checked, and the Engram cache takes every group the pool can lend unless it is held to one (--engram-cache-mib 1), so
          the KV store holds 256 against a floor of 177: one --max-ctx conversation 42, one request of 110,400 image rows 135; a turn 1
          of 600 images about 39 of them, four such conversations with the text controls; a pool of 838,860 tokens leaves 64 and turn 2 is refused);
          again with --exact. The fillers (--fill-tokens each, each measured by what the pool holds more after it) go until
          they hold more numbers than conversations could hold when the fill began (free and unreserved, idle lines', stored ones').
  split:  MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1468007 --engram-cache-mib 1 --max-image-rows 110400 --kv-split tiered
          --disk-gib 0 --keep-gib 0 --disk-tag recall": NO disk tier, so conversations are split (the split tier, L2) rather than imaged to
          the SSD (with a disk tier the imager runs and nothing is split); the fillers stop once two conversations (the twins) are split,
          and each twin's turn 2 must join its own back (STATS joins_total)
  return: the served configuration, MAXCTX=131072 "--slots 8 --big-slots 0 --pool-tokens 1468007 --engram-cache-mib 1 --max-image-rows
          110400 --kv-split tiered --disk-gib 64 --keep-gib 0 --disk-tag recall": the imager writes each conversation's quarter images to
          the SSD and a turn 2 returns them (STATS returns_read_total); its negative control is the same case on the ssd settings (--kv-split off), where
          a turn 2 is restored whole (restores_total) and no return is read
  python3 engine/server/tests/recall_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 [--counts 1,10,600] memory|ssd|split|return
Exit: 0 pass, 1 a failure, 2 a premise not reached.
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pull_store_test as pst  # noqa: E402
from pixel_client import enable_leases, pixel_submit  # noqa: E402
from serve_test import bits, load_npy_i32  # noqa: E402
import notreached  # noqa: E402

S = 0x7265636c6c000000  # 'recll': this test's sessions


def numbers(positions):
    return -(-positions * 5 // 16384)


def one_count(a, e, T, img, n, kind, base):
    text, tail1 = list(T[7000:7100]), list(T[9000:9020])
    gaps = [list(T[300000 + 7 * i:300000 + 7 * i + 6]) for i in range(n)]
    imgs = [img] * n
    rows = pst.rows_of(img[0], img[1])
    ttext = list(T[20000:20000 + len(text) + sum(len(g) for g in gaps) + n * rows])  # the text control: same shape, text where the images are
    img1 = lambda sid, tail: pixel_submit(e, sid, text, imgs, max_new=a.new, top=1, gaps=gaps, tail=tail, pull=True)
    txt1 = lambda sid, tail: e.submit(sid, ttext + tail, max_new=a.new, n_top=1, keep=True, stop=())
    # two twin conversations of each kind, the same turn 1 (the same bits on any line, read and decoded alone): a reference P and the
    # twin Q that is recalled from memory (memory), read back from the SSD tier (ssd) or joined back from its split (split)
    P, Q, tP, tQ = base + 1, base + 2, base + 4, base + 5
    one = {}

    def turn1(sid):
        rid = e.next_id
        one[sid] = e.collect(img1(sid, tail1))
        pst.need(one[sid]['reason'] in ('stop', 'length') and one[sid]['ids'], '%d images: turn 1 ran (%s)' % (n, one[sid]['reason']))
        pst.need(sorted(set(e.pulls_of(rid))) == list(range(n)), '%d images: turn 1 asked for every image' % n)
    # the reference P: its turn 1 and at once its turn 2 from memory, before any other conversation is made (with Q and the text twins
    # made first, the store can split P under their pressure and its turn 2 reuses nothing: no memory reference)
    turn1(P)
    tail2 = tail1 + list(one[P]['ids']) + list(T[11000:11030])
    rP = e.next_id
    twoP = e.collect(img1(P, tail2))
    pst.check(e.pulls_of(rP) == [], 'memory, %d images: turn 2 from memory asked for no image (nothing encoded, no image row taken)' % n)
    turn1_len = len(text) + sum(len(g) for g in gaps) + n * rows + len(tail1) + len(one[P]['ids'])
    pst.check(twoP['cached'] >= a.reuse * turn1_len, 'memory, %d images: turn 2 reused its conversation (%d cached of %d)' % (n, twoP['cached'], turn1_len))
    e.release(P)
    one[tP] = e.collect(txt1(tP, tail1))
    ttail2 = tail1 + list(one[tP]['ids']) + list(T[11000:11030])
    ttwoP = e.collect(txt1(tP, ttail2))
    e.release(tP)
    turn1(Q)
    one[tQ] = e.collect(txt1(tQ, tail1))
    pst.check(one[P]['ids'] == one[Q]['ids'] and one[P]['lp'] == one[Q]['lp'] and one[tP]['ids'] == one[tQ]['ids'],
              '%d images: the twins\' turn 1 are the same, bit for bit (the twins start alike)' % n)
    s0 = e.stats()
    fill_ids = []  # released with the twins at the round's end (below)
    if kind == 'split':
        # fillers until the store has split conversations (the twins are the oldest: they are split first), and no further: past the
        # split tier a conversation is dropped (no disk tier). The split tier exists only without a disk tier: with one the imager
        # writes the conversations' quarter images to the SSD and no conversation is split (the served engine makes no quarter slots);
        # with --disk-gib 64 nothing is split, the fill runs to --fill-max at every count, and a join check that also took the SSD's
        # returns would pass with 0 joins
        k = 0
        while s0['conv_split'] < 2 and s0['conv_on_disk'] == 0 and k < a.fill_max_split:
            fill_ids.append(base + 100 + k)
            o = e.run(base + 100 + k, T[10000 + 3000 * (k % 100):10000 + 3000 * (k % 100) + a.fill_tokens], max_new=4, keep=True)
            pst.check(o['reason'] in ('stop', 'length'), 'filler %d ran' % (k + 1))
            k += 1
            for _ in range(5):  # the split is made in the background: a moment for it
                s0 = e.stats()
                if s0['conv_split'] >= 2:
                    break
        print('  %d images: %d fillers: %d conversations in memory, %d on lines, %d split, %d on the SSD; joins %d'
              % (n, k, s0['conv_in_memory'], s0['conv_on_lines'], s0['conv_split'], s0['conv_on_disk'], s0['joins_total']))
        pst.need(s0['conv_on_disk'] == 0, '%d images: no conversation went to an SSD tier (%d did): the split case runs with no disk tier '
                 '(--disk-gib 0 --kv-split tiered)' % (n, s0['conv_on_disk']))
        pst.need(s0['conv_split'] >= 2, '%d images: the store split the oldest conversations, the twins (%d split after %d fillers; --fill-max-split %d)'
                 % (n, s0['conv_split'], k, a.fill_max_split))
    elif kind != 'memory':
        pst.need(s0['disk_cap_bytes'] > 0, '%s: the engine has a disk tier (--disk-gib)' % kind)  # else the fill below would wait for the SSD to --fill-max
        # fillers until the twins, the oldest conversations, must have left memory: the fillers alone take more than all the numbers
        # conversations could hold when the fill began (free and unreserved, idle lines', stored conversations'), each filler measured
        # by what the pool holds more after it (STATS), not by a formula (a formula's count can stop the fill while the twins are still
        # in memory: no restore)
        room = lambda st: st['pool_free'] - st['pool_reserved'] + st['held_idle'] + st['held_with_image'] + st['held_without_image']
        target = room(s0)
        k, filled, key, last = 0, 0, 'conv_on_disk', s0  # ssd and return: the twins must be on the SSD
        per = None
        # and at least one filler a line: a conversation still on its line is reused live, never read back (fewer fillers than lines
        # leave the twins' turn 2 "reused (live)")
        while (filled <= target + 2 * (per or 1) or s0[key] < 1 or k < s0['lines']) and k < a.fill_max:
            fill_ids.append(base + 100 + k)
            o = e.run(base + 100 + k, T[10000 + 3000 * (k % 100):10000 + 3000 * (k % 100) + a.fill_tokens], max_new=4, keep=True)
            pst.check(o['reason'] in ('stop', 'length'), 'filler %d ran' % (k + 1))
            k += 1
            s0 = e.stats()
            if per is None:  # the first filler, before anything had to go: what one holds
                d = s0['pool_held'] - last['pool_held']
                per = d if d > 0 else numbers(a.fill_tokens + 4)  # something went already: the formula's count
            filled += per
        print('  %d images: %d fillers of %d numbers each (%d) against %d numbers conversations could hold at the start: %d conversations in memory, '
              '%d on lines, %d on the SSD, %d split; restores %d'
              % (n, k, per or 0, filled, target, s0['conv_in_memory'], s0['conv_on_lines'], s0['conv_on_disk'], s0['conv_split'], s0['restores_total']))
        pst.need(filled > target, '%d images: the fillers took more than conversations could hold at the start (%d > %d; --fill-max %d)' % (n, filled, target, a.fill_max))
        pst.need(k >= s0['lines'], '%d images: a filler for every line (%d fillers, %d lines): the twins left theirs' % (n, k, s0['lines']))
    pst.check(s0['image_numbers'] == 0, '%d images: no image row is held before the twin\'s turn 2 (image_numbers %d): its recall needs only the KV'
              % (n, s0['image_numbers']))
    tq0 = e.stats()
    ttwoQ = e.collect(txt1(tQ, ttail2))
    s1 = e.stats()
    rQ = e.next_id
    twoQ = e.collect(img1(Q, tail2))
    s2 = e.stats()
    # a turn 2 the engine refused ("the pool of N numbers cannot hold this request", e.g. a KV pool of 64 numbers after the encoder's
    # work area and the Engram cache) read nothing back: the store is too small for the case, not a recall
    pst.need(ttwoQ['reason'] in ('stop', 'length') and twoQ['reason'] in ('stop', 'length'),
             '%d images: both twins\' turn 2 ran (%s %r, %s %r): with a refusal the store is too small for the case' % (
                 n, ttwoQ['reason'], ttwoQ.get('error', ''), twoQ['reason'], twoQ.get('error', '')))
    if kind == 'return':
        # the served configuration (a disk tier and --kv-split tiered): the imager wrote the conversations' quarter images to the SSD and
        # each twin's turn 2 returns its own (STATS returns_read_total rises with each). A whole restore (restores_total, the ssd case's
        # path with --kv-split off) is not a return: there this case fails, its negative control
        pst.check(s1['returns_read_total'] > tq0['returns_read_total'] and s2['returns_read_total'] > s1['returns_read_total'],
                  'return, %d images: both twins\' turn 2 returned their conversations from the SSD imager (returns %d -> %d -> %d; restores %d -> %d -> %d)'
                  % (n, tq0['returns_read_total'], s1['returns_read_total'], s2['returns_read_total'], tq0['restores_total'], s1['restores_total'],
                     s2['restores_total']))
    if kind == 'ssd':
        # each twin's turn 2 read pieces back from the SSD tier: STATS restore_bytes_total rises with each. Not restores_total: it counts a
        # return whose KV lists were read (store_core.cpp unspill: lists_read), and a twin that gave only some of its chunks back reads its
        # window bookmarks alone (both twins "back from disk" while restores_total rises for only one of them)
        pst.need(s1['restore_bytes_total'] > tq0['restore_bytes_total'] and s2['restore_bytes_total'] > s1['restore_bytes_total'],
                 '%d images: both twins\' turn 2 read back from the SSD tier (restored bytes %.1f -> %.1f -> %.1f MiB; information: restores %d -> %d -> %d)'
                 % (n, tq0['restore_bytes_total'] / 1048576, s1['restore_bytes_total'] / 1048576, s2['restore_bytes_total'] / 1048576,
                    tq0['restores_total'], s1['restores_total'], s2['restores_total']))
    if kind == 'split':
        # each twin's turn 2 joins its split conversation back: STATS joins_total rises with each (a return read from an SSD tier is
        # not a join: a check that took returns_read_total too would pass with 0 joins)
        pst.check(s1['joins_total'] > tq0['joins_total'] and s2['joins_total'] > s1['joins_total'],
                  'split, %d images: both twins\' turn 2 joined their split conversations back (joins %d -> %d -> %d)'
                  % (n, tq0['joins_total'], s1['joins_total'], s2['joins_total']))
    tag = {'memory': 'memory (determinism)', 'ssd': 'ssd', 'split': 'split', 'return': 'return'}[kind]
    where = {'memory': 'from memory again', 'ssd': 'read back from the SSD tier', 'split': 'joined back from its split',
             'return': 'returned from the SSD imager'}[kind]
    pst.check(e.pulls_of(rQ) == [], '%s, %d images: the twin\'s turn 2 %s asked for no image' % (tag, n, where))
    pst.check(bits('text control: twin vs reference (%d)' % n, ttwoQ, ttwoP), 'the text control: the twin\'s turn 2 %s replies as the reference, bit for bit'
              % where)
    pst.check(bits('twin vs reference (%d)' % n, twoQ, twoP), '%s, %d images: the twin\'s turn 2 %s replies as the reference from memory, bit for bit '
              '(ids and logprobs)' % (tag, n, where))
    if n >= 10:
        pst.check(twoQ['prefill_us'] < 0.5 * one[Q]['prefill_us'], '%s, %d images: the twin\'s turn 2 read is the new text\'s (%.1f ms, turn 1 %.1f ms)'
                  % (tag, n, twoQ['prefill_us'] / 1e3, one[Q]['prefill_us'] / 1e3))
    # the controls: a fresh read of turn 2's whole prompt asks for every image, and with image 1 changed its reply changes. (A recalled turn 2 is
    # not compared with the fresh read: turn 1's reply rows were written by decode steps, the fresh read writes them in a prefill, other
    # kernels and another order of sums: other bits, for text as for images, with --exact as without.)
    rf = e.next_id
    fresh = e.collect(img1(base + 2 + 0x100, tail2))
    rb = e.next_id
    e.answer = lambda r, k_, b: bytes(255 - x for x in b) if (r == rb and k_ == 0) else b
    bad = e.collect(img1(base + 3 + 0x100, tail2))
    e.answer = None
    pst.check(sorted(set(e.pulls_of(rf))) == list(range(n)), 'control, %d images: the fresh read asked for every image (%d)' % (n, len(set(e.pulls_of(rf)))))
    pst.check(not (bad['ids'] == fresh['ids'] and bad['lp'] == fresh['lp']), 'control, %d images: image 1 changed, the reply changed' % n)
    bits('information: the twin vs a fresh read (%d; not exact on this engine, text alike)' % n, twoQ, fresh)
    # every conversation of this round goes, the fillers too: the next round's twins are then the oldest conversations the engine keeps,
    # the first to leave their lines and be split or imaged. With this round's fillers kept the next round's fillers took the older
    # fillers' lines and its twins stay on theirs (every twin's turn 2 "reused (live)", no join and no return; a round can run 0 fillers
    # when the previous round's split fillers count as its twins)
    for x in [Q, tQ, base + 2 + 0x100, base + 3 + 0x100] + fill_ids:
        e.release(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', required=True, help='FILE:HxW')
    ap.add_argument('--counts', default='1,10,600')
    ap.add_argument('--new', type=int, default=32)
    ap.add_argument('--reuse', type=float, default=0.95, help='turn 2 caches at least this part of turn 1\'s prompt and reply')
    ap.add_argument('--fill-tokens', type=int, default=15000)
    ap.add_argument('--fill-max', type=int, default=200)
    ap.add_argument('--fill-max-split', type=int, default=40, help='split: at most this many fillers before the twins must be split')
    ap.add_argument('--engine-log', default=notreached.default_log('recall_test'), help='rank 0\'s engine log, kept when NOT REACHED')
    ap.add_argument('--leases', action='store_true', help='protocol 9 against an engine with --leases: each image request stages its lease '
                    'first (pixel_client.enable_leases), and the encoder\'s work areas are lent at first use, so none is held at the start')
    ap.add_argument('case', choices=['memory', 'ssd', 'split', 'return'])
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    f, hw = a.image.rsplit(':', 1)
    h, w = (int(x) for x in hw.split('x'))
    img = (h, w, open(f, 'rb').read())
    e = pst.Conn(a.socket, 9 if a.leases else 8)
    if a.leases:
        enable_leases(e)
    st = e.stats()
    print('recall_test %s: interleaving %s, extend %d, %d numbers in the store' % (a.case, 'on' if st['il_on'] else 'off', st['extend'], st['pool_numbers']))
    try:
        if not a.leases:  # with --leases the work areas are lent at an image request's admission (tenant 3 holds nothing before)
            pst.encoder_ready(e)
        for i, n in enumerate(int(x) for x in a.counts.split(',')):
            one_count(a, e, T, img, n, a.case, S + i * 0x10000)
    except pst.NotReached as x:
        notreached.keep('recall_test', a.engine_log)
        print('recall_test %s: NOT REACHED (%s)' % (a.case, x))
        sys.exit(2 if pst.fails == 0 else 1)
    print('recall_test %s: %s' % (a.case, 'PASS' if pst.fails == 0 else '%d FAILED' % pst.fails))
    sys.exit(1 if pst.fails else 0)


if __name__ == '__main__':
    main()
