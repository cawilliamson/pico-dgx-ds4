# The split cache

An idle conversation's cache is written to the SSDs as each Spark's own quarter, in the background, and the memory it held is
marked free without being copied or cleared. A conversation that comes back before anyone took its memory takes it back with
no read; otherwise the four Sparks read their quarters from their own SSDs and exchange them. This page describes the pieces,
the three modes, the options, what the engine logs and what it measures. The user's view is in the
[README](../README.md#the-ssd-tier-and-crash-recovery); the tier's file, staging and writer are pico-dgx-ds4's
(pico-dgx-ds4's [engine.md](../ds41f-4xgx10-switchless/docs/engine.md#kept-sessions)); [engine.md](engine.md#the-disk-tier-piece-by-piece) says what this engine writes to it.

## Why quarters

The cache arrays are replicated on all four Sparks (tensor parallelism does not shard them), so every Spark holds every
conversation whole. A rank's quarter of a piece is every fourth entry of its cache block for the codes and every fourth run of
512 for the keys. Written to its own SSD, the four quarters together are one copy of the piece, kept on four drives; any
Spark's memory for it can be freed, and the four read in parallel to get it back. RAM still holds a conversation whole or not
at all: the four-fold saving is on the SSDs, where each Spark keeps a quarter.

## The pieces

A conversation's **piece** is a cache entry (one chunk's four slices) or a bookmark (a window bookmark's slice, or the end
bookmark's). Its image on a Spark is that Spark's quarter in the data area of a block of 786,432 B and, after it, the block's header zone, whose
first page (the head) says what the block is and carries the checksums: one block for a cache entry or a window bookmark, three (2,359,296 B;
two without the draft module's windows) for the end bookmark, whose slice runs over their data areas.

| State | Meaning |
|---|---|
| plain | the conversation holds the chunk; no image yet |
| clean | the chunk is held and its quarter image is on every Spark's SSD (at least in staging), proven on all four |
| ghost | the conversation says "on the SSD"; the chunk is free and stamped; its bytes are intact and linked to the image |
| out | "on the SSD" with no chunk linked |

- **Imaging** (plain to clean) is the write-behind, in quarters, off every request's path.
- **The mark** (clean to ghost) is the split. It is host bookkeeping: no device call, no stream, no copy. It marks every clean
  piece of a conversation that is on no line and has no request in flight. To the rest of the engine a marked conversation is
  a conversation on the SSD whose chunks are free.
- **A take** (ghost to out) is the allocator handing the chunk to someone else: plain free chunks go first, then the oldest
  ghost. The take cuts the ghost's link to its image, voids a queued image job for it and dissolves a bookmark's ghost group.
- **The return** names the same chunk again when the entry's image still names a ghost nobody took (no read, no exchange,
  no device call); otherwise it reads the quarters and exchanges them, bookmarks included.
- An image goes stale only where the conversation writes again (a cut, a drop, a cold start, a turn's write into an entry, a
  bookmark taken again), and exactly those images are cleared. Holders of a shared chunk share its image.

## Modes

`--kv-split off|tiered|max` (default `off`; `cache` is a name for `max`). Every mode writes the quarter images whenever there
is an SSD tier (`--disk-gib` above 0), at the same moments; the modes differ in marking.

| | images | marks |
|---|---|---|
| `off` | written | nothing: a conversation keeps its chunks until a take evicts them, clean |
| `tiered` | written | conversations on no line with nothing in flight |
| `max` | written | the same |

## How the imager runs

- **At a request's end.** The conversation has come to rest: the pause that end makes carries one more command that images what the
  conversation has no copy of, at most 32 units (a chunk's quarter or a window bookmark's slice is one, an end bookmark's two), and
  every Spark waits for its own image stream before the command ends. What the conversation did not need of the 32 goes to the
  conversation that has waited longest. Beside the image encoder (images queued or running on it, or a reader waiting for one or for an output slot) the copy takes the units
  the last copy beside it allowed, as the copy between two decoding runs does: halved over 2.5 ms (never under 4), doubled under 1.5 ms
  up to 32; it is never skipped, so a conversation is written when it rests, and what it leaves goes to the gap copy and the next ends.
- **Between two decoding runs.** While requests decode, the gap between two of their runs carries one such command for what earlier
  ends left: at most 32 units of the conversation that has waited longest, once a gap and at most every 250 ms, and never while a
  prompt is being read or its images encoded. A copy that took over 2.5 ms halves the next one's units (never under 4).
- **Idle:** when nothing is in flight, queued, waiting or arriving, an idle command queues up to `--kv-split-budget` blocks
  (16, at least 3: a conversation's end marker is 3 blocks, 2 without the draft module's windows), back to back. The same runs while the requests present only wait (for their images, or for memory) and nothing can be
  computed for them.
- **For a consumer that is short.** A request, a tenant or a window that lacks chunks after the free ones, the clean ones and the
  idle lines has what it lacks imaged, from the conversations at rest that waited longest, in its own pause; then it takes
  the chunks. The copy counts the chunks it makes takeable, not the pieces it images (a chunk a fork shares with its base is given only
  when both have their copy), and is repeated while the consumer is short and something was copied. The consumer's own conversation and
  its fork base are never copied for it. A tenant's take (the prefill's second row set) does the same in one pass at the start of its
  command. The room a decoding run asks for its bookmarks is copied in batches of 32 chunks, so that this pause does not come before
  every run.
- **Never during a decoding run.** No command, no exchange between the Sparks and no image kernel runs between two decode steps.
- **The streams.** Images are made on a second stream and never waited for by a decode step, a prefill chunk or an admission.
  An image command's first call makes the second stream wait for the first stream's queued
  steps, one way.
- **The budget is agreed.** It is counted in units of 786,432 B (the end bookmark's image is two units) and every Spark queues
  exactly the same images. An idle command settles up to the smallest reading of the four image streams, so nothing is marked
  early anywhere; a command at a request's end or for a short consumer waits for its own stream on every Spark and settles there.
  With requests in flight a piece that several conversations share is left clean and unmarked; an idle command marks it.

## Eviction and admission

An eviction never writes: it takes clean pieces only, last piece first (the end bookmark, then window bookmarks from the
latest, then cache entries from the latest position down), and admission counts only chunks whose images exist. A piece with
an image returns its chunk at once. A take that still finds only plain pieces (a broken count) makes the piece's image, waits
for it, counts it (`image_waits_total`, expected 0) and takes.

## A return beside decoders

A return estimated above `--kv-join-whole-ms` while sessions decode is read as units: commands of at most `--kv-join-pieces` pieces
(the SSD's lists first, then the slots), each followed by the decoders' window. A unit takes only numbers the pool gives without a
running request's line. When the pool gives too few (a unit finds no number, or the SSD's lists do not fit), the return waits for the
pool as a prompt that cannot begin does: the decoders run, and the run is ended for the return only when
its next unit has its numbers (cache at rest that has no copy yet is copied in the unit's own pause). The log says `the return of session ... waits for the pool` when it starts to wait and
`goes on after N ms of waiting for the pool` when it moves again. With nobody decoding, a return the pool does not give is read at
the request's begin, back to back.

## Options

| Option | Default | |
|---|---|---|
| `--kv-split off\|tiered\|max` | off | the mode |
| `--kv-split-after-s S` | 0 | idle age before the idle engine images a conversation |
| `--kv-split-high N` | the larger of 256 MiB and 1/16 of the store, in chunks | without the SSD tier: the spare chunks at and above which `tiered` splits nothing; with the tier it sets nothing |
| `--kv-split-low N` | half of high | without the SSD tier: the spare chunks under which split conversations are given back first; with the tier it sets nothing |
| `--kv-split-budget N` | 16 | blocks an idle image command queues (at least 3, the end marker's; a lower value is raised and the start says so) |
| `--kv-split-pass-ms N` | 50 | the longest one pass of split commands runs with requests in flight at full pressure (down to a fifth of it as the pressure falls; 250 ms with none in flight) |
| `--kv-join-pieces N` | 64 | pieces one return command brings back |
| `--kv-join-whole-ms N` | 250 | a return estimated at most this long (or with nobody decoding) goes back to back; above it, in units |
| `--disk-gib G` | 32 | the tier's size at most; 0 turns the tier and the imager off |
| `--ssd-flush-s S` | 30 | while nothing runs and the store's images changed, the conversations on idle lines are saved to the store at most this often, and so written to the SSD |


## What it logs and reports

- At the start: `serve: kv split MODE: ...` with the units a request's end images, the idle command's size, and whether pieces
  are marked free where they lie or evicted clean; the split's buffers are one of the lines outside the store.
- Once a minute when any was made: `serve: SSD copies in pauses: N at requests' ends (U units, mean X ms, longest Y ms); M for
  consumers that were short (...)`. A consumer's copy also prints its own line.
- STATS (and so the dashboard's tooltips): `ghost_numbers`, `split_pieces_total` (pieces marked), `revives_total` (ghosts taken
  back with no read), `returns_read_total` (returns that read the SSDs), `conv_split`, `split_deferred_total`,
  `clean_numbers`, `image_pending`, `image_waits_total`, `split_reader_waits_total`, and the copies made in pauses:
  `rest_copies_total`, `rest_copy_units_total`, `rest_copy_us_total`, `rest_copy_max_us` (at requests' ends and between decoding runs) and the
  same four `take_...` for consumers that were short (`split_rides_total` stays 0: nothing rides a run).
- The dashboard: CONVERSATIONS counts the conversations whose whole cache has a copy on the SSDs, in memory or not; CONTEXT CACHE's tooltip says how many GiB of
  free chunks still hold a ghost's bytes; the CACHE chart and CACHE HITS tile split prompt tokens into memory and SSD, and
  the CACHE chart's hover box says how many pieces were taken back from memory with no read.

## Formats

The file's first block is its header's, which no image uses: two copies of one page, copy A at the start of the block and copy B in the middle of it,
each with a generation, a check, the sizes the file's blocks were written with, the file set and three version numbers (`engine/model/cache_versions.h`:
the cache format, the model's results, the image encoder), each counting from a save number. A new file has both, written A, synced, B, synced, before
anything else; a start reads both and takes the good one with the higher generation, so one torn copy is passed over. A file with no good copy, other
sizes, another rank's or another file set on one of the four, or another cache format or model-results number, is not reused: all four ranks make new files.
Another image-encoder number keeps the file and drops the conversations that hold images and the stored image results; the header is then written with the new number, counting from the next save number. What was saved before it stays in the file, and no later start gives it back either (a conversation with images whose newest block is below that save, a stored result written below it); text conversations stay.

Every block ends with a zone of 14 pages of 4 KiB: the head (what the block is, its save number and the checksums; one page, written whole or not at all),
a page kept zero, and twelve pages for what the block carries besides its data. A list-3 piece's twelve pages hold its token ids. The first block of a window
marker or of the end marker holds a record there: the conversation's id, its positions, the table of its pieces (list, piece, block and save number: a pointer
is exact) and the images of its older window markers, and on rank 0 the server's part (owner, epoch, images, restart points). The record is the same bytes on
every rank but that part.

A start reads page 1 of every block (4 KiB each, 32 reads at once: 2.2 s for 699,050 blocks on a full drive). The four ranks take the largest save number and
the largest handle in any valid head of any rank's file, and the counters start one above them. A marker is whole when its zone's sum holds, its record reads,
every further block of its image continues it, and every piece and older window marker the table names is there as named (and, on rank 0, every list-3 piece
carries its ids and the record carries the server's part). Rank 0 offers each conversation's newest whole markers in calls of at most 64 KiB, every rank says
which it holds whole, and each conversation takes its newest marker that all four hold. A conversation is built from its record: its pieces are on the SSD
and are read back when a request uses it, each against its head's checksums. One line per rank says what was found: `state: the conversations the file's
blocks give back (rank N): ...`.

## Measured

On four GB10 with `--kv-split tiered`, on a test build of the split cache: a conversation of 64 pieces came back from the SSDs
in 28.7 to 29.4 ms, about 0.46 ms a piece (the SSD quarters read, exchanged and checked, in one command), resuming at its last
position. A conversation evicted and read back is bit-equal at its restart point.

## Tests

`engine/model/tests/store_core_test.cpp` (the core: imaging, settling, marking, the cut on take and on write, the return, each
rule with a control that fails without it), `engine/server/tests/split_pace_test.cpp`, `join_wait_test.cpp` (a return into a short pool beside decoders), `mem_watch_test.cpp`,
`split_return_selftest.py` and `split_wait_selftest.py` (source checks that the request paths reach no ride, mark or join),
`split_test.py` (GPU cases: the imager, the return, the wait, the reader), `quarter_test.cu` (a quarter made on a second
stream beside a busy one is byte-equal to the as-built image), `disk_test.py`, `fork_test.py`, `squeeze_test.py`.
