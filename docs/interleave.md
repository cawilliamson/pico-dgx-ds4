# Interleaved prefill

A prompt processed whole stops every session that is decoding for as long as the processing takes: about 20 s for a
200K-token prompt processed cold, about 97 s for 1M. With interleaved prefill a long prompt is processed in pieces, and the
sessions that decode get a window between the pieces. Nobody waits longer than a set gap between tokens, the
decoders get a set share of the time, and every prompt's tokens and log-probabilities are the ones it gets processed alone.

The code: [`interleave.h`](../ds41f-4xgx10-switchless/engine/server/interleave.h) (the decisions, pure functions, tested by
`tests/interleave_test.cpp` without a GPU) and [`serve.cpp`](../ds41f-4xgx10-switchless/engine/server/serve.cpp) (`il_pass`, the reader:
`pf_begin`, `pf_piece`, `pf_end`).

## What is processed in pieces

- **Rows to compute, not prompt length.** What counts is a prompt's rows to compute (its length minus what its
  session or base gives back, the SSD tier included). A 650K-token turn of a conversation whose first 640K are cached
  computes 10K rows.
- **Beside decoding sessions, the gap decides.** A prompt (text or images) is processed whole only when its processing
  plus the run's edge (the decoders' measured silence beyond a unit, about 2.5 steps until measured) fits
  `--interleave-gap-ms` (600): by the cost line below, about 3,900 rows beside four sessions, fewer beside more. Anything
  larger is processed in pieces, so nobody decoding waits longer than the gap for any prompt.
- **Brief readers.** A text prompt that would have been processed whole with nobody decoding (at most
  `--interleave-whole-rows`) but is cut because sessions decode is a brief reader: its pieces are sized with the run's edge
  like its whole read (so it is at least two pieces, each within the gap), after each piece the decoders get the run's edge
  or the share's window, whichever is shorter, never under one step, and it joins the queue before any long prompt that
  has not begun (a 1M prompt waiting for memory never holds it up). A 26,688-row remainder beside four sessions: 9 pieces,
  first token at about 4.7 s instead of 2.5 s, the sessions' longest wait about 0.6 s instead of 2.4 s (estimated from the
  cost line; measured processed whole: 2.56 s and 2.43 s). Before this rule a text prompt of up to 32,768 rows was
  processed whole beside decoders, about 3 s of silence for them.
- **A burst is read whole.** Prompts arriving together (another request waiting to be admitted, or a brief reader already
  waiting unbegun) are processed whole by the rows rule, and brief readers waiting unbegun are then
  processed whole too: they join the batch together and the wide steps form. Only a lone prompt beside decoding sessions is
  cut. In a burst the decoders wait for each whole read, up to about 3 s for a prompt of `--interleave-whole-rows` rows, as before
  the gap rule; queued brief readers are read whole one a pass, never during a join or while the decoders are owed time, and only
  if their rows, counted again, still allow it; a resume is never read whole by a burst. (Measured: 32 texts arriving together, cut into brief readers, never passed
  39 rows a step; processed whole they reached 128.)
- **The gap's budget for a burst (on by default, `DSGB10_BURST_GAP=1`; `--setenv DSGB10_BURST_GAP=2` or `=0` are test controls; the start line says which runs).** In place of the
  burst rule, every prompt that waits beside decoding sessions shares one budget a gap: the gap less the edge of the run that follows
  and the time already spent on prompts, counted as the silence of the session longest without a token among those that can run (one
  parked on the SSD or waiting for the pool is not counted; a prompt read whole joins with its first token). A prompt that fits what is left is read whole, back to
  back with the others; one that does not is read as far as a piece fits (with `DSGB10_PIECE_FINE=1` the smallest is 128 rows), its
  last piece with its replay; when nothing more fits, the decoders run for the run's edge and the budget is whole again. The prompt with
  the fewest rows left is read first (ties: the earlier arrival), and one that 8 later prompts were read before keeps its place from
  then on (a pass is counted whenever a prompt begins before one that arrived earlier, a long prompt's too, so the fewest-first begin
  starves none); the prompts begin the same way, three at a time. A long prompt's piece or an image's unit after the budget's units in the
  same gap, or a returning conversation's join unit, waits for the decoders' run first (only when a unit of the budget, a whole admission
  or a begin ran since the decoders' last run; right after a run it reads at once). A value other than 0, 1 or 2 is named at the start, and the default runs. So the decoders' silence stays within the gap in a burst too, and short prompts come first. `=1`, the default, keeps every session in the runs. `=2`:
  while a burst is read, only the sessions that decoded before it run (a member of the burst joins them once its wait reaches
  `--wait-bound-ms`), so the decode runs stay narrow, but a member's own reply pauses after its first token for up to that bound. A prompt that only waits (for an image's pixels, the image encoder or
  memory) is not a burst: nobody is held for it. `=0`: the burst rule above.
- **The run's edge (on by default, both bits, `DSGB10_RUN_EDGE=3`; `--setenv DSGB10_RUN_EDGE=1`, `=2` or `=0` are test controls; the start line says which runs).** The decoders' silence beyond a
  unit of prompt work is the next run's first step, one row an entry (the engine's "run edge" line: 24 to 39 ms beside three decoders),
  but the gap is charged a full step, and 2.5 steps before any unit was measured. Bit 1 charges what is measured: the runs' first step or
  the measured edge, whichever is longer, plus the largest overrun of the last eight units, measured against the session longest
  silent among the sessions the next run can take (one parked, waiting for the pool or held out of the runs is not counted); before any
  unit, the first step and one step. Bit 2 makes the decoders' window between a reader's units a count of steps
  (the first step and the steps that fit the rest of the window, at least two) that the run ends by itself: a window asked in
  milliseconds is ended by the pause word, which lands two steps late, so a window of one step ran four. The run's end is labelled
  paused; with the turn rule, which the count needs, a pause and a turn's end both put the sessions back by their gap. The pause word
  still ends a run for an arrival. A run of one session is counted too: it launches no step past the count and ends with every token
  of its last step sent (a lone run's pause word drops the rest of the step that reads it and runs the queued one for its cache only).
  Runs without drafts and a run waiting for an image's pixels are not counted. Nothing is added between two decode steps. `=0`:
  neither. A value other than 0 to 3 is named at the start, and the default runs.
- **Nobody decoding: `--interleave-whole-rows` (32,768).** A prompt with at most that many rows to compute is processed
  whole; above it, it is a long prompt.
- **Nobody decoding: the same speed.** A long prompt with no session decoding is processed in pieces of 16,384 rows
  while the prefill's lent set of buffers is held (8,192 rows otherwise; see [the README](../README.md#long-prompts)), back to
  back, as fast as processed whole (measured below); a session decoding with no long prompt waiting is unaffected.
- **A queued prompt holds nothing.** Long prompts wait in a queue, first come first served, with no slot and no
  memory; the front one begins when a slot can take it. A cancel ends a queued prompt at once.
- **A second reader.** A queued prompt with at most `--interleave-push-rows` (131,072) rows to compute starts beside
  the one being processed and processes its pieces first, so a 60K prompt does not wait behind a 1M one.
  So at most two long prompts are read at once. The GPU runs one pass at a time and a pass keeps it busy, so a third reader
  would not read faster, only delay every prompt in flight, and each reader holds a line while it is read.
- **Resumes.** A paused request keeps its line (a newcomer never takes it, and the store never evicts a conversation a line
  holds), so a resume in turns goes on from its line and reads nothing again. A context is read again only when the request's
  reply crosses its window (the whole conversation, at the next factor) or it comes back from a park on the SSD (from its end
  bookmark: a few rows, unless that bookmark did not fit). Such a resume is judged as a prompt is, never as part of a burst: whole
  when the rules above allow, else in pieces like a new long prompt (a split conversation's join goes in units by its own rule).
  A crossing's rows pass 1,048,576, so with the default `--interleave-whole-rows` its resume is a long prompt; with
  `--interleave-whole-rows` at or above them it is a brief reader. `resume_test.py` checks that resumes in turns are exact, and its
  crossing row (`--lead-ctx`, engine at `--max-ctx 2097152 --interleave-whole-rows 2097152`) drives a crossing beside other
  sessions and judges that its resume was read in pieces as a brief reader (rank 0's log: `resumes in pieces: R rows`).
- **Images.** Each conversation's images (their spans and rows) are kept with its slot and switched in with it, so the
  pieces of two image prompts processed in turns each see their own images only.

## How the time is shared

The scheduler (`il::next`) chooses one thing a pass: admit an arrival, begin a reader, process a piece, or decode.

- **The piece size follows the gap.** A piece of R rows takes k x (76 ms + 0.092 ms x R) on the device (measured,
  with k a running correction from the pieces the engine times). The piece is the largest multiple of 1,024 rows
  whose time plus one decode step fits `--interleave-gap-ms` (600): 5,120 rows with one session decoding, 4,096 with
  16. The decode step is measured: the last run's step time, carried to the number of decoding sessions along the medians
  measured at 2 to 32 users (`turns::decoders_step_ms`; 143 ms at 16 decoders and 153.2 at 32 until a run is measured; 25.77 ms
  for one). `--interleave-rows N` fixes it instead. When not even 1,024 rows fit (slow decode steps: the decoders' wait beyond the
  piece past about 430 ms), no piece keeps the gap: the engine logs "no piece of a long prompt keeps the gap" when that begins and
  "pieces keep the gap again" when a piece fits with 5 % of the gap to spare (so an edge near the threshold does not repeat the line), and reads 1,024 rows, so the prompt keeps its pace and the decoders wait the piece and that
  edge. Started with `--setenv DSGB10_PIECE_FINE=1` (the start line says so), the piece is then the largest multiple of 128 rows that
  does keep the gap, and the pieces still end on every multiple of 1,024: the gap is kept and the prompt reads slower; 1,024 rows
  only when not even 128 fit.
- **The last piece carries the replay.** A prompt's last piece also runs the decoder's replay over its last 128 rows and the head, in
  the same command: about 89 ms beyond its rows (measured with nobody decoding; learned from the last pieces read beside decoders).
  Beside decoders the piece that would end the prompt is cut so that the last piece and its replay fit the gap (its rows are free:
  the last piece always ended where the prompt does). Where no last piece fits with its replay (a wait beyond the piece of about
  424 ms and more), it is cut to the least it may hold, 128 rows, so the decoders' silence grows with that wait and never jumps; it is
  left whole when the part before the cut would be under 128 rows. A prompt read in one piece is judged with the replay counted; where
  no piece fits, only a prompt too short to cut (under 256 rows) is read in one piece.
- **The window follows the share.** After a piece of T ms the decoders get T x share / (100 - share) ms of decode
  (`--interleave-share`, 40 %: 0.67 x T), at most `--interleave-burst-max-ms` (1,000). The window's end is set at its
  first step, and a decode run ends at the step that crosses it.
- **Arrivals and pieces alternate.** While a prompt is processed, a new request is admitted between two pieces, never two in
  a row, so a stream of short prompts cannot starve the long one; a short prompt waits for at most one piece and one
  window, then its own processing.
- **A CED prompt's pieces** (prefill in the Causal Encoder-Decoder mode, [ced.md](../ds41f-4xgx10-switchless/docs/ced.md)) never leave 1 to 127 rows for the last one (the window's replay needs 128 or none), and the
  first piece of a prompt that restarts off a 1,024 boundary ends on one.

## Settings

| Flag (engine) | Default | Live | |
|---|---|---|---|
| `--interleave` / `--no-interleave` | on | yes | off: every prompt processed whole; `--exact` turns it off |
| `--interleave-whole-rows N` | 32,768 | yes | with nobody decoding, processed whole up to this many rows to compute (at least `--prefill-rows`); beside decoding sessions the gap decides, and a prompt under it is a brief reader |
| `--interleave-push-rows N` | 131,072 | yes | a second reader up to this many rows to compute; 0: none |
| `--interleave-gap-ms N` | 600 | yes | the longest silence of a decoding session (at least 100) |
| `--interleave-share N` | 40 | yes | % of the time decoders get while a prompt is processed (10 to 90) |
| `--interleave-burst-max-ms N` | 1,000 | yes | one decode window at most (at least 50) |
| `--interleave-rows N` | 0 | no | a fixed piece size (0: from the gap) |

Live settings go to the engine in a `CONFIG` frame ([protocol.md](protocol.md#the-dashboards-frames)); the dashboard's ENGINE SETTINGS box sets
them (SPLIT LONG PROMPTS, TIME FOR OTHERS, MAX PAUSE FOR OTHERS, JUMP THE QUEUE UP TO, NO SPLIT UP TO; [dashboard.md](dashboard.md)). They last until the engine restarts; its flags set them again.
A value out of its flag's range is refused by the front-end and ignored by the engine.

## What the request's DONE says

`queue_us` runs from the SUBMIT to the start of the prompt's processing, so a long prompt's wait in the queue is queue
time; `prefill_us` runs from the start of its processing to its first token, its pieces and the decode windows between them.
A prompt cancelled while queued has all its time as queue time.

## Measured

Four GB10s (TP=4), `--slots 32`, the tests' synthetic token ids; each long timing against a control on the same build
with `--no-interleave` or processed alone in the same run. Each line is one test in `engine/server/tests`, run through rank
0's socket (`image_overlap.py` through the front-end).

| Case (test) | The users decoding | The long prompt | Longest silence | Exact | Processed whole (`--no-interleave`) |
|---|---|---|---|---|---|
| 200K cold while one session decodes (`overlap_test.py`) | 79.3 t/s (36 % of the 222.8 it makes alone) | first token 36.6 s (+82 %) | 0.60 s | the session's tokens and the prompt's first token equal to alone | the session stops 20.19 s; the prompt 20.2 s |
| 200K cold, three sessions decoding, a 4K prompt every second (`stream_test.py`) | 42.8, 36.6, 29.0 t/s; each 4K prompt's first token 0.97 to 1.12 s | 62.0 s (+207 % on 20.2 alone) | 0.80 s | | every session stops 20.2 s; a 4K prompt waits up to 20 s (computed) |
| About 170K tokens cold, 16 sessions decoding (seeded, warmed once, three runs): the pieces sized by the measured step, against the step by a line through two points (264 ms at 16 decoders) | +4.9 % | first token 94.2 to 85.9 s (-8.8 %) | 0.54 to 0.57 s | the prompt's reply bit-identical | |
| a 60K prompt arrives while a 300K one is processed (`push_test.py`) | | 60K: first token 11.9 s, 44 s before the 300K one | 0.62 s | first tokens equal | 60K waits behind the 300K: 57.5 s (alone 6.5 s) |
| cancels (`cancel_test.py`) | | queued: DONE 450 ms after the cancel, all its time queue time; being processed: DONE in 449 ms, its rows kept for its next turn | 0.60 s | first token equal | |
| two image prompts processed in turns while a session decodes (`image_overlap.py`, through the front-end's HTTP API) | | two prompts of about 47K and 40K tokens | | outputs and top-2 log-probabilities equal | one image set for the whole model: the image prompt sees the other's image |
| the share, changed live (`config_test.py`) | share 20 %: 47.0 t/s; share 80 %: 159.4 t/s | 35.7 s and 94.2 s | | | |
| a 40K prompt waiting behind a 100K one, the second reader off (`queue_test.py`) | | DONE: queue 20.12 s (its wait), prefill 8.62 s (its own processing) | | | |
| one prompt processed alone, nobody decoding (`bit_probe.py`, timings) | | 393K 40.27 s, 200K 20.16 s | | equal | 40.18 s, 20.13 s (+0.2 %, inside the 4-5 % noise) |
| decode with no long prompt (a bench: chat and code at one user, three users) | 80.6, 130.9, 183.6 t/s | | | | 80.7, 130.8, 183.1 t/s (the same build with `--no-interleave`) |

The cost is the long prompt's own time: it shares the device with the decoders, so at the default share it takes
about 80 % longer with one session decoding. The share setting moves time between the two. Without the exact shared steps
([`batching.md`](batching.md#exact-shared-steps)), two sessions decoding together in one batch after a long prompt differ from
their runs alone in their last bits; that is the batch path's, the same with interleave off. With them, as served, a session
has the same bits alone and in a batch.
