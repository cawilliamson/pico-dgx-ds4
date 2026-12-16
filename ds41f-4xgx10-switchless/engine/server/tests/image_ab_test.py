#!/usr/bin/env python3
"""The acceptance rule of the image path: an image request costs the other users exactly what a TEXT prompt of the same
token count costs, never more. An A/B against a running engine through rank 0's socket (dsfront stopped).

Each arm: --decoders text requests decode (the other users' TG); after a window alone (their rate alone), --prefills text prompts of
--prefill-tokens arrive (the other users' PP), and --lead-s later the subject:
  A   a TEXT prompt of --n tokens
  B   an image request of --n tokens (--k images of the --image file, text around them), its images pulled and answered at once
  B1  the same, each image answered --delay-s after its kPull (the test's own front-end; several asked at once arrive together)
  B2  the same, answered one image at a time, each --delay-s after the one before (a serial front, so a gain is not claimed only for
      fronts that answer in parallel)
  H   the same, one image (the --hung-th) never answered: the request ends at the engine's --pull-timeout-s (--timeout-s here)
Each arm runs twice, the first a warm-up; the second is the one compared (a test once to warm, then its measured run).

What is read, all on the client's own clock (the users' experience):
  dec_tps     the decoders' tokens a second while the subject is read (its submit to its first token; H: to its DONE)
  gap_p50/p99 the time between two TOKENS frames of one decoder in that window (a step each), every decoder's pooled
  lost        the decoders' tokens lost to the subject's read: their rate alone x the window, less the tokens they made in it
  pp_first    each prefill's first token after its submit, the mean (its read beside the subject)
Modes (--modes): burst, the subject --lead-s (0.5) after the prefills: a text subject joins their burst and is read whole, an image
subject never does; late, --late-s (5) after them: outside the burst, so the text subject is interleaved as the image one is; solo, no
prefills: the decoders and the subject alone. A, B, B1 and B2 run in every mode, H in burst only.
The encoder's own time (enc): STATS encode_us_total before and after the arm (rank 0's encode commands' own time: no wait for pixels and no
main-thread stall in it), and for the images encoded beside decode their in-place time by the engine's cost model (STATS
encode_equiv_us_total), printed for every arm with the time they took beside decode (information).
Pass, in the modes late and solo (where A and B are scheduled alike; burst's B, B1 and B2 are printed, not judged), B, B1 and B2 against
that mode's A: dec_tps >= A's x (1 - --tol), gap_p50 and gap_p99 <= A's x (1 + --tol) (+ 5 ms),
pp_first <= A's x (1 + --tol) (not in solo), and lost <= A's lost x (1 + --tol) + the decoders' rate alone x enc (the
encoder's own measured time is granted, no switching overhead ever is; the strict bar, A's alone, is printed as information). Both
subjects are kept. lost is against the decoders' rate alone, the mean of the rate at the arm's start and the rate in --base-after-s after
the subject and the prefills ended (their rate drifts as their replies run on). Both baselines are rates over whole decode
steps and the subject's window counts a step that straddles an edge by its part inside (a window cut by the clock moves the lost tokens
by about 20 with where its edges fall among the steps: see "windows cut at whole decode steps" below); the clock's numbers are printed
beside them, with a step's tokens and, per arm, the clock's swing on that arm's own frames (the control). What a whole-step window
still cannot remove is which steps it holds (their tokens differ): each verdict prints that resolution of lost (step_swing). H: dec_tps over its whole wait >= the rate alone x
(1 - --tol), the request ended in its error. Every number of every arm is printed.

THE CONTROL (the instrument can see a stall; its failure on the stall build and its pass on the normal one are the instrument's
validation, both to be reported): a fault build (-DDSGB10_TEST_FAULTS=ON) started with DSGB10_PULL_STALL_MS=400 makes the
engine wait 400 ms on its main thread before every encode unit of a pulling request (a wait inside a unit, the defect this test
must catch). This test run against it must FAIL (B's gap_p99 and dec_tps); run against the normal build it must PASS.

Engine settings: the served ones with the vision weights (interleaving on); --arms takes a subset. A second run on an engine with
--no-interleave checks the same rule with interleaving off. H needs the engine's --pull-timeout-s (default 120) as --timeout-s; 30 keeps
it short (start the engine with --pull-timeout-s 30).

  python3 engine/server/tests/image_ab_test.py --socket S --tokens T.npy --image noise_544.u8:39x39 [--arms A,B,B1,B2,H] [--timeout-s 30]
Exit: 0 pass, 1 a failure, 100 a premise not reached.
"""
import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pull_serve_test as pst  # noqa: E402
from pixel_client import enable_leases, pixel_submit, rows_of  # noqa: E402
from serve_test import CANCEL, load_npy_i32  # noqa: E402

S = 0x696d676162000000  # 'imgab': this test's sessions


def pct(v, p):
    if not v:
        return 0.0
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))]


def window_stats(e, ids, t0, t1):
    tok = sum(n for r in ids for t, n in e.out[r]['t_tok'] if t0 <= t < t1)
    gaps = []
    for r in ids:
        ts = [t for t, _ in e.out[r]['t_tok'] if t0 <= t < t1]
        gaps += [b - a for a, b in zip(ts, ts[1:])]
    return tok, gaps


# ---- windows cut at whole decode steps ----
# The decoders' tokens come a step at a time (13-14 tokens every ~67 ms beside a subject). A window cut by the clock counts the step in
# flight at its start whole and the one in flight at its end not at all, so its rate moves by up to one step's tokens over its length
# with where its edges fall among the steps: over the 3 s after-window that is about 4.6 tok/s, which the mean of the two baselines and
# the subject's 8.5 s turn into about 20 lost tokens. Two runs whose engine lines show the same runs, steps, tokens and step times during
# late B (10 runs, 90 / 91 steps, 1,029 / 1,032 tokens, 6,157 ms in steps on both) read late B's "lost" as 609 against 582, because the
# after-window read 204.9 against 199.3 tok/s. So: both baselines are rates over whole steps, and the subject's
# window counts a step that straddles an edge by its part inside. The clock's numbers are still printed, as information.
JOIN_S = 0.010  # the frames of one step come together; steps are tens of ms apart


def frames_of(e, ids):
    """(time, tokens) of every TOKENS frame of the decoders `ids`"""
    return [(t, n) for r in ids for t, n in e.out[r]['t_tok']]


def steps_in(frames, lo, hi):
    """The decoders' steps with a frame in [lo, hi], in order: (the time of its first frame, its tokens over all the decoders)"""
    steps = []
    for t, n in sorted(f for f in frames if lo <= f[0] <= hi):
        if steps and t - steps[-1][2] < JOIN_S:
            steps[-1][1] += n
            steps[-1][2] = t
        else:
            steps.append([t, n, t])
    return [(x[0], x[1]) for x in steps]


def whole_step_rate(steps):
    """tok/s over whole steps: the tokens of every step after the first, over the time from the first step to the last. None when there
    are fewer than two steps."""
    if len(steps) < 2 or steps[-1][0] <= steps[0][0]:
        return None
    return sum(n for _, n in steps[1:]) / (steps[-1][0] - steps[0][0])


def median_gap(steps):
    gaps = sorted(b[0] - a[0] for a, b in zip(steps, steps[1:]))
    return gaps[len(gaps) // 2] if gaps else 0.0


def window_tokens(steps, t0, t1):
    """The decoders' tokens in [t0, t1), a step that straddles an edge counted by its part inside. A step's tokens are spread over its own
    time: back to the step before it, but at most 1.5 x the median gap between steps (a pause before a step, a row piece of the subject,
    is not the step's time). `steps` reaches before t0 and past t1 (steps_in over a wider span)."""
    med = median_gap(steps)
    tok = 0.0
    for i, (t, n) in enumerate(steps):
        d = min(t - steps[i - 1][0], 1.5 * med) if i else med
        if d <= 0:
            tok += n if t0 <= t < t1 else 0
            continue
        tok += n * max(0.0, min(t, t1) - max(t - d, t0)) / d
    return tok


def step_swing(steps):
    """What is left once the window is cut at whole steps: which steps it holds. The whole-step rate with the window's first step, its
    last, or both left out: its least and its most. The steps differ in their tokens (5 to 16 with the drafts), so a window one step
    earlier or later reads another rate: this is the baseline's resolution, printed with every verdict."""
    r = [x for x in (whole_step_rate(steps), whole_step_rate(steps[1:]), whole_step_rate(steps[:-1]), whole_step_rate(steps[1:-1])) if x is not None]
    return (min(r), max(r)) if r else None


def clock_swing(frames, lo, hi, step_s, phases=16):
    """The control: the clock's rate over the same frames, for a window of (hi - lo - step_s) started at `phases` places across one step
    from lo: its least and its most. What a clock-cut window's answer depends on, shown on this arm's own data."""
    length = (hi - lo) - step_s
    if length <= 0 or step_s <= 0:
        return None
    rates = [sum(n for t, n in frames if lo + step_s * j / phases <= t < lo + step_s * j / phases + length) / length for j in range(phases)]
    return min(rates), max(rates)


def subject(a, e, T, img, kind, session):
    """The subject: A a text prompt of --n tokens, else an image request of --n tokens (--k images); B1 its images late, H one never sent"""
    if kind == 'A':
        # kept, as the image subject is (pixel_submit always sends F_KEEP) and as a chat front keeps every turn: a kept read writes its
        # window snapshots and its conversation is stored, so the two subjects pay alike (an unkept text subject writes no snapshots)
        return e.submit(session, T[200000:200000 + a.n], max_new=a.subject_new, keep=True, stop=())
    rows = rows_of(img[0], img[1])
    text = a.n - a.k * rows - 20
    pst.need(text >= 100, '--n %d holds --k %d images of %d rows' % (a.n, a.k, rows))
    gaps = [T[300000 + 200 * i:300000 + 200 * i + max(0, text // a.k - 1)] for i in range(a.k)]
    lead = T[200000:200000 + text - sum(len(g) for g in gaps)]
    if kind == 'H':
        e.hold = lambda rid, k: rid == holder.get('rid') and k == a.hung_th
    subj = pixel_submit(e, session, lead, [img] * a.k, max_new=a.subject_new, gaps=gaps, tail=T[-20:], pull=True)
    holder['rid'] = subj[0]
    if kind == 'B1':
        e.delayed.add(subj[0])
    if kind == 'B2':
        e.serial.add(subj[0])
    return subj


def arm(a, e, T, img, kind, tag, mode):
    """One arm (mode burst: the prefills, then the subject --lead-s later; late: --late-s later, outside the burst; solo: no prefills):
    returns its numbers."""
    holder['n'] = holder.get('n', 0) + 1
    base_id = S + holder['n'] * 16  # each arm's own sessions
    s_enc0 = pst.stats(e)  # before anything of the arm: no frame of it is held back by the read
    enc0, bes0, eq0 = s_enc0['encode_us_total'], s_enc0.get('encode_beside_us_total', 0), s_enc0.get('encode_equiv_us_total', 0)
    dec = [e.submit(base_id + i, T[20000 + 4000 * i:20000 + 4000 * i + a.dec_prompt], max_new=a.dec_new, keep=False, stop=())
           for i in range(a.decoders)]
    ids = [d[0] for d in dec]
    pst.gather(e, dec, until=lambda o: all(o[r]['t_first'] for r in ids), deadline_s=300)
    pst.need(all(e.out[r]['t_first'] for r in ids), '%s: the decoders decode' % kind)
    tb = time.time()
    pst.gather(e, dec, until=lambda o: time.time() - tb >= a.base_s, deadline_s=a.base_s + 5)
    tb1 = time.time()
    tok_b, gaps_b = window_stats(e, ids, tb, tb1)
    rate_alone = tok_b / (tb1 - tb)
    pf = [e.submit(base_id + 8 + i, T[100000 + a.prefill_tokens * i:100000 + a.prefill_tokens * (i + 1)], max_new=4, keep=False, stop=())
          for i in range(0 if mode == 'solo' else a.prefills)]
    t_pf = time.time()
    lead_s = a.late_s if mode == 'late' else a.lead_s if mode == 'burst' else 0.0
    pst.gather(e, dec, until=lambda o: time.time() - t_pf >= lead_s, deadline_s=lead_s + 5)
    t0 = time.time()
    subj = subject(a, e, T, img, kind, base_id + 12)
    sid = subj[0]
    deadline = a.timeout_s + 60 if kind == 'H' else 600
    pst.gather(e, [subj] + pf, until=lambda o: (o[sid]['reason'] is not None if kind == 'H' else o[sid]['t_first'] is not None)
               and all(o[p[0]]['t_first'] or o[p[0]]['reason'] for p in pf), deadline_s=deadline)
    o = e.out[sid]
    t1 = (o['t_done'] if kind == 'H' else o['t_first']) or time.time()
    tok, gaps_w = window_stats(e, ids, t0, t1)
    # the decoders alone again for --base-after-s after the subject and the prefills ended: their rate drifts as their replies run on (the
    # copy drafter's acceptance grows), so the subject's loss is against the mean of the rate at the start and this one
    pst.gather(e, [subj] + pf, deadline_s=60)
    ta = time.time()
    pst.gather(e, dec, until=lambda o: time.time() - ta >= a.base_after_s, deadline_s=a.base_after_s + 5)
    ta1 = time.time()
    tok_a, _ = window_stats(e, ids, ta, ta1)
    # by the clock (information)
    clock_start, clock_after = rate_alone, tok_a / max(1e-3, ta1 - ta)
    clock_alone = (clock_start + clock_after) / 2
    clock_lost = clock_alone * (t1 - t0) - tok
    # over whole steps (the verdict's): both baselines, and the subject's window with its edge steps counted by their part inside
    F = frames_of(e, ids)
    st_b, st_a, st_w = steps_in(F, tb, tb1), steps_in(F, ta, ta1), steps_in(F, t0 - 1.0, t1 + 1.0)
    rate_start = whole_step_rate(st_b) or clock_start
    rate_after = whole_step_rate(st_a) or clock_after
    rate_alone = (rate_start + rate_after) / 2
    tok_clock = tok
    if len(st_w) >= 2:
        tok = window_tokens(st_w, t0, t1)
    step_after = sum(n for _, n in st_a) / max(1, len(st_a))                         # one step's tokens, the decoders alone after
    in_w = [n for t, n in st_w if t0 <= t < t1]
    step_during = sum(in_w) / max(1, len(in_w))                                      # ... and beside the subject
    swing = clock_swing(F, ta, ta1, median_gap(st_a))
    sw_a, sw_b = step_swing(st_a), step_swing(st_b)
    # the lost tokens' resolution: half of each baseline's swing with one step more or less in its window, halved again by the mean of
    # the two, over the subject's window
    res_lost = ((sw_a[1] - sw_a[0] if sw_a else 0.0) + (sw_b[1] - sw_b[0] if sw_b else 0.0)) / 4 * (t1 - t0)
    for d in dec:
        e.send(CANCEL, struct.pack('<Q', d[0]))
    pst.gather(e, dec + pf + [subj], deadline_s=300)
    e.hold = None
    s_enc1 = pst.stats(e)
    enc = (s_enc1['encode_us_total'] - enc0) / 1e6  # the subject's images' encode commands in place, the engine's own time (no wait in it)
    # information: the time its images took on the encoder's own SMs beside decode. Not in the allowance: the
    # decoders did not stop for it; what it cost them shows in their lost tokens
    beside = (s_enc1.get('encode_beside_us_total', 0) - bes0) / 1e6
    # the images encoded beside decode granted at their in-place time (STATS encode_equiv_us_total: the engine's cost model, learned from
    # the in-place encodes), so the rule judges the text and the encoder's measured cost on this path too
    equiv = (s_enc1.get('encode_equiv_us_total', 0) - eq0) / 1e6
    r = {'kind': kind, 'tag': tag, 'mode': mode, 'enc_s': enc + equiv, 'enc_inplace_s': enc, 'enc_equiv_s': equiv, 'enc_beside_s': beside, 'window_s': t1 - t0, 'rate_alone': rate_alone, 'rate_start': rate_start, 'rate_after': rate_after, 'dec_tps': tok_clock / max(1e-3, t1 - t0),
         'gap_p50': pct(gaps_w, 50), 'gap_p99': pct(gaps_w, 99), 'lost': rate_alone * (t1 - t0) - tok,
         'clock_lost': clock_lost, 'clock_alone': clock_alone, 'step_after': step_after, 'step_during': step_during, 'res_lost': res_lost,
         'pp_first': sum((e.out[p[0]]['t_first'] or time.time()) - t_pf for p in pf) / max(1, len(pf)),
         'subject': o['reason'], 'error': o['error'], 'alone_p99': pct(gaps_b, 99),
         'own_ms': own_ms(o), 'own_client_ms': own_client_ms(o), 'completion_n': o.get('completion', 0)}
    # its own wait for its first token, from its SUBMIT: less the time its encoder was busy or its pixels were held back (B1/B2), what is
    # left is what the engine made it wait (images behave like text). The encoder works while later pixels are awaited, so the two
    # overlap: their union is taken at its least (excused_s), which never excuses more than the request waited for
    r['ttft'] = (o['t_first'] or time.time()) - t0
    r['pull_wait'] = pull_wait(e, sid, a.k if kind != 'A' else 0, t0)
    r['last_frac'] = last_arrivals(e, sid, a.k) / max(1, a.k) if kind != 'A' else 0.0
    r['ttft_adj'] = r['ttft'] - excused_s(0.0 if kind == 'A' else enc + beside, r['pull_wait'], r['last_frac'])
    print('  %-5s %-3s %-4s alone at the start %.1f, after %.1f tok/s; its own reply %.1f ms a token (DONE), %.1f (its tokens here)' % (
        mode, kind, tag, rate_start, rate_after, r['own_ms'], r['own_client_ms']))
    print('  %-5s %-3s %-4s whole steps: one step is %.1f tokens alone after, %.1f beside the subject; the rate after is %s with one step '
          'more or less in its window, so lost is good to +-%.0f tok; by the clock: alone at the start %.1f, after %.1f tok/s%s, lost %.0f tok '
          '(information: the clock-cut instrument)' % (
              mode, kind, tag, step_after, step_during, '%.1f to %.1f tok/s' % sw_a if sw_a else 'unknown', res_lost, clock_start, clock_after,
              ' (%.1f to %.1f with where the window falls among the steps: the control)' % swing if swing else '', clock_lost))
    print('  %-5s %-3s %-4s window %6.1f s  alone %6.1f tok/s  during %6.1f tok/s  gaps p50 %5.0f p99 %5.0f ms (alone p99 %4.0f)  lost %6.0f tok  '
          'prefills first %5.1f s  encoder %.2f s in place + %.2f s in-place equivalent (beside decode %.2f s, information)  subject %s %s' % (
                                                     mode, kind, tag, r['window_s'], rate_alone, r['dec_tps'],
                                                     1e3 * r['gap_p50'], 1e3 * r['gap_p99'], 1e3 * r['alone_p99'], r['lost'], r['pp_first'], enc, equiv, beside,
                                                     o['reason'], o['error'][:60]))
    sys.stdout.flush()
    return r


holder = {}


# The subject's own reply, ms a token after its first: the engine's DONE (decode_us: its first token to its DONE) over the tokens after the
# first; and the same from its tokens' arrival here (information). Images behave like text, the image user's own reply included.
def own_ms(o):
    return o.get('decode_us', 0) / 1e3 / max(1, o.get('completion', 0) - 1)


def own_client_ms(o):
    if not o['t_tok'] or not o['t_first']:
        return 0.0
    n = sum(k for _, k in o['t_tok'])
    return 1e3 * (o['t_tok'][-1][0] - o['t_first']) / max(1, n - 1)


def pull_wait(e, rid, k, t0):
    """The time the stand-in held request rid's pixels back, serially: each image's arrival (its answer, else its ask: answered at once)
    beyond the later of its ask and the image before it's arrival. 0 for pixels answered at once."""
    w, prev = 0.0, t0
    for i in range(k):
        ask = e.pull_t.get((rid, i))
        if ask is None:
            continue
        got = e.given_t.get((rid, i), ask)
        w += max(0.0, got - max(ask, prev))
        prev = max(prev, got)
    return w


def last_arrivals(e, rid, k, within_s=0.05):
    """How many of request rid's images arrived with its last one (within `within_s`): they can only be encoded after every pixel wait"""
    got = [e.given_t.get((rid, i), e.pull_t.get((rid, i))) for i in range(k)]
    got = [g for g in got if g is not None]
    return sum(1 for g in got if g >= max(got) - within_s) if got else 0


def excused_s(encoder_s, pixels_s, last_frac):
    """The time the subject's first token is excused: the union of its encoder busy and its pixels held back. They overlap (the encoder
    runs on the images that came while later ones are awaited) and only their totals are known (in B1/B2 their sum can exceed the
    whole wait, leaving a negative remainder, and a check on it could never fail). The union is at least the encoder's whole time, and at least the
    pixel wait plus the encode of the images that came last (`last_frac` of them: none of it can overlap a wait), the larger is taken"""
    return max(encoder_s, pixels_s + encoder_s * last_frac)


def ttft_ok(r, A, tol, slack_s=0.1):
    """the image subject's own wait for its first token (less its encoder's and its pixels' time) no longer than the text subject's"""
    return r['ttft_adj'] <= A['ttft'] * (1 + tol) + slack_s


def own_ok(r, A, tol):
    """the image subject's own reply no slower a token than the text subject's, within tol (and one millisecond for the clock)"""
    return r['own_ms'] <= A['own_ms'] * (1 + tol) + 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--image', required=True, help='FILE:HxW (noise_544.u8:39x39: 184 rows)')
    ap.add_argument('--arms', default='A,B,B1,B2,H')
    ap.add_argument('--modes', default='burst,late,solo', help='burst: the subject --lead-s after the prefills (it joins their burst); late: '
                    '--late-s after (outside it, read as the image request is); solo: no prefills')
    ap.add_argument('--late-s', type=float, default=5.0)
    ap.add_argument('--base-after-s', type=float, default=3.0, help='the decoders alone after each subject (the rate is the mean of this and the start\'s)')
    ap.add_argument('--n', type=int, default=12000, help='the subject\'s prompt tokens (A and B alike)')
    ap.add_argument('--k', type=int, default=40, help='B: its images')
    ap.add_argument('--decoders', type=int, default=4)
    ap.add_argument('--dec-prompt', type=int, default=2000)
    ap.add_argument('--dec-new', type=int, default=8000, help='the decoders\' max_new (cancelled at each arm\'s end)')
    ap.add_argument('--prefills', type=int, default=2)
    ap.add_argument('--prefill-tokens', type=int, default=20000)
    ap.add_argument('--base-s', type=float, default=8.0, help='the decoders alone, before the others arrive')
    ap.add_argument('--lead-s', type=float, default=0.5, help='the prefills arrive this long before the subject')
    ap.add_argument('--delay-s', type=float, default=1.0, help='B1: each image this late; B2: each this long after the one before')
    ap.add_argument('--hung-th', type=int, default=5, help='H: the image never answered (0-based)')
    ap.add_argument('--timeout-s', type=float, default=120.0, help='H: the engine\'s --pull-timeout-s')
    ap.add_argument('--leases', action='store_true', help='protocol 9 against an engine with --leases: each image request stages its lease first')
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--subject-new', type=int, default=4, help='the subject\'s max_new (A and B alike; its own reply is judged per token)')
    ap.add_argument('--own-tol', type=float, default=0.25, help='the image subject\'s own reply against the text\'s, per token (a few tokens: steps differ)')
    a = ap.parse_args()
    # the own-reply rule's control: an image reply ten times slower a token than the text's is caught, an equal one passes
    pst.need(not own_ok({'own_ms': 700.0}, {'own_ms': 70.0}, a.own_tol) and own_ok({'own_ms': 72.0}, {'own_ms': 70.0}, a.own_tol),
             'the own-reply rule catches a reply ten times slower and passes an equal one')
    pst.need(not ttft_ok({'ttft_adj': 60.0}, {'ttft': 2.5}, a.own_tol) and ttft_ok({'ttft_adj': 2.6}, {'ttft': 2.5}, a.own_tol),
             'the first-token rule catches a wait of a whole run (60 s against 2.5) and passes an equal one')
    # a measured B1 arm's numbers (encoder 6.7 s, pixels held 8.0 s, first token 12.7 s): the sum left -2.0 s; the union's least leaves 4.7 s, which
    # a text first token of 2.2 s fails, and a first token 10 s from the submit (2.0 s past the pixels) passes
    pst.need(12.7 - 6.7 - 8.0 < 0 and not ttft_ok({'ttft_adj': 14.0 - excused_s(6.7, 8.0, 2 / 40)}, {'ttft': 2.2}, a.own_tol) and
             ttft_ok({'ttft_adj': 10.0 - excused_s(6.7, 8.0, 2 / 40)}, {'ttft': 2.2}, a.own_tol) and excused_s(6.7, 0.0, 0.2) == 6.7,
             'the first-token rule judges a late-pixel arm: what is excused is never more than the union\'s least')
    # the windows cut at whole steps: four decoders, a step of 14 tokens every 67 ms. The clock's rate over 3 s moves by a step's tokens
    # with where the window starts (a clock-cut window); the whole-step rate and the edge-weighted count do not
    syn = [(0.067 * i + 0.0002 * d, 4 if d < 2 else 3) for i in range(200) for d in range(4)]
    clock = [sum(n for t, n in syn if 1.0 + 0.067 * j / 16 <= t < 4.0 + 0.067 * j / 16) / 3.0 for j in range(16)]
    whole = [whole_step_rate(steps_in(syn, 1.0 + 0.067 * j / 16, 4.0 + 0.067 * j / 16)) for j in range(16)]
    count = [window_tokens(steps_in(syn, 0.0, 9.0), 1.0 + 0.067 * j / 16, 4.0 + 0.067 * j / 16) for j in range(16)]
    pst.need(len(steps_in(syn, 0.0, 20.0)) == 200 and max(clock) - min(clock) >= 14 / 3.0 - 1e-6 and max(whole) - min(whole) < 1e-6 and
             abs(whole[0] - 14 / 0.067) < 1e-6 and max(count) - min(count) < 1e-6 and abs(count[0] - 3.0 * 14 / 0.067) < 1e-6,
             'windows cut at whole decode steps: the clock\'s 3 s rate swings by one step\'s tokens with the window\'s place (%.1f to %.1f '
             'tok/s here), the whole-step rate and the edge-weighted count do not (%.1f tok/s, %.1f tokens)' % (
                 min(clock), max(clock), whole[0], count[0]))
    T = load_npy_i32(a.tokens)
    f, hw = a.image.rsplit(':', 1)
    h, w = (int(x) for x in hw.split('x'))
    img = (h, w, open(f, 'rb').read())
    e = pst.Front(a.socket, 9 if a.leases else 8)
    if a.leases:  # protocol 9: every image request stages its lease first (pixel_client.enable_leases)
        enable_leases(e)
    e.kept = []
    e.delay_s = a.delay_s
    kinds = a.arms.split(',')
    modes = a.modes.split(',')
    res = {}
    try:
        st = pst.stats(e)
        print('interleaving %s, gap %d ms; subject %d tokens (%d images of %d rows in B)' % ('on' if st['il_on'] else 'off', st['il_gap_ms'], a.n, a.k,
                                                                                            rows_of(h, w)))
        for mode in modes:
            for k in ['A'] + [x for x in kinds if x != 'A' and (x != 'H' or mode == 'burst')]:
                arm(a, e, T, img, k, 'warm', mode)
                res[(mode, k)] = arm(a, e, T, img, k, 'meas', mode)
    except pst.NotReached as x:
        print('image_ab_test: NOT REACHED (%s)' % x)
        sys.exit(100)
    fails = 0
    for mode in modes:
        A = res[(mode, 'A')]
        for k in kinds:
            if k == 'A' or (mode, k) not in res:
                continue
            r = res[(mode, k)]
            if k == 'H':
                ok = r['dec_tps'] >= r['rate_alone'] * (1 - a.tol) and r['subject'] == 'error' and 'did not arrive within' in r['error']
                what = '%s H: the decoders over the hung image\'s whole wait at %.1f tok/s, alone %.1f; the request ended %s %r' % (
                    mode, r['dec_tps'], r['rate_alone'], r['subject'], r['error'][:70])
            else:
                # at most the text subject's loss and the decoders' rate over the encoder's own measured time (STATS);
                # no switching overhead granted (about 58 ms a slot). The strict one (the text's alone) is printed as information
                enc = r['enc_s']
                strict = max(0.0, A['lost']) * (1 + a.tol)
                allow = strict + r['rate_alone'] * enc
                pp_ok = mode == 'solo' or r['pp_first'] <= A['pp_first'] * (1 + a.tol)
                ok = (r['dec_tps'] >= A['dec_tps'] * (1 - a.tol) and r['gap_p50'] <= A['gap_p50'] * (1 + a.tol) + 0.005 and
                      r['gap_p99'] <= A['gap_p99'] * (1 + a.tol) + 0.005 and pp_ok and r['lost'] <= allow and r['subject'] in ('stop', 'length'))
                what = ('%s %s against A: decoders %.1f vs %.1f tok/s, gaps p50 %.0f vs %.0f ms, p99 %.0f vs %.0f ms, prefills first %.1f vs %.1f s; '
                        'tokens lost over the whole subject %.0f vs %.0f (allowed %.0f: A\'s and the encoder\'s own %.2f s at %.1f tok/s: %.2f s '
                        'in place + %.2f s the in-place equivalent of %.2f s beside decode; information: the strict bar, A\'s alone, %.0f); '
                        'windows cut at whole decode steps, one step is %.0f tokens beside the subject and %.0f alone; the resolution of lost: '
                        '+-%.0f tokens here, +-%.0f in A (a baseline window holding one step more or less); by the clock (information): '
                        'lost %.0f vs %.0f, allowed %.0f'
                        % (mode, k, r['dec_tps'], A['dec_tps'], 1e3 * r['gap_p50'], 1e3 * A['gap_p50'], 1e3 * r['gap_p99'], 1e3 * A['gap_p99'],
                           r['pp_first'], A['pp_first'], r['lost'], A['lost'], allow, enc, r['rate_alone'], r['enc_inplace_s'], r['enc_equiv_s'],
                           r['enc_beside_s'], strict, r['step_during'], r['step_after'], r['res_lost'], A['res_lost'], r['clock_lost'], A['clock_lost'],
                           max(0.0, A['clock_lost']) * (1 + a.tol) + r['clock_alone'] * enc))
            if k != 'H' and mode != 'burst' and a.k > 0:
                part = (r['lost'] - A['lost']) / a.k
                part_ms = 1e3 * part / r['rate_alone'] if r['rate_alone'] > 0 else float('nan')
                strict_line = max(0.0, A['lost']) * (1 + a.tol)
                print('INFO %s %s: the encoder\'s part an image %.2f tokens = %.1f ms of the decoders\' time (lost %.0f - %.0f over %d images, %.1f tok/s alone); '
                      'the strict line lost <= %.0f (A\'s x %.2f): %s by %.0f tokens' % (
                          mode, k, part, part_ms, r['lost'], A['lost'], a.k, r['rate_alone'], strict_line, 1 + a.tol,
                          'met' if r['lost'] <= strict_line else 'not met', abs(r['lost'] - strict_line)))
            if mode == 'burst' and k != 'H':  # A's text subject joins the burst and is read whole, the image one never does: not alike
                print('INFO %s (not judged: in a burst the text subject is read whole and the image one is not)' % what)
                continue
            print('%s %s' % ('PASS' if ok else 'FAIL', what))
            fails += not ok
            if k != 'H':  # the image user's own reply, a token after its first, against the text subject's (same max_new, same batch)
                ok2 = own_ok(r, A, a.own_tol) and r['completion_n'] >= min(2, a.subject_new)
                print('%s %s %s: its own reply %.1f vs %.1f ms a token (DONE; here %.1f vs %.1f), %d tokens' % (
                    'PASS' if ok2 else 'FAIL', mode, k, r['own_ms'], A['own_ms'], r['own_client_ms'], A['own_client_ms'], r['completion_n']))
                fails += not ok2
                ok3 = ttft_ok(r, A, a.own_tol)
                print('%s %s %s: its own wait for its first token %.2f s from its SUBMIT, %.2f s less its encoder (%.2f s) and its pixels\' '
                      '(%.2f s, %.0f %% of its images last) at their union\'s least, vs the text subject\'s %.2f s' % (
                          'PASS' if ok3 else 'FAIL', mode, k, r['ttft'], r['ttft_adj'], r['enc_inplace_s'] + r['enc_beside_s'], r['pull_wait'],
                          100 * r['last_frac'], A['ttft']))
                fails += not ok3
    print('image_ab_test: %s' % ('PASS' if fails == 0 else '%d FAILED' % fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
