# Changes in this repository

This repository builds on [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead), from its
commit `7c123ad`, which builds on [dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu. This file lists what this repository
adds to it. pico-dgx-ds4's own change list is [`CHANGES-pico.md`](CHANGES-pico.md).

The code is in `ds41f-4xgx10-switchless/`. [`docs/`](docs/README.md) explains how each change works, and the
[README](README.md) has the current speeds and how they are measured.

**The numbers here** are each change's own before and after, on four GB10 Sparks with a 2,200 MHz GPU clock, serving
DeepSeek-V4.1-Flash-1017 or 1214 (the same architecture and size). Two boots of one build differ by up to about 5 %, so smaller
differences are given as equal unless they were read from the engine's own step times. PP is Prompt Processing and TG is Token
Generation, in tokens per second (t/s). "Bit-equal" means identical outputs, log-probabilities included.

Contents: [The memory store](#the-memory-store) · [Context to 4M](#context-to-4m) ·
[The conversation cache](#the-conversation-cache) · [Prompts](#prompts) · [Weights and kernels](#weights-and-kernels) ·
[Shared steps](#shared-steps) · [Drafting](#drafting) · [Images and video](#images-and-video) ·
[The dashboard](#the-dashboard) · [Serving and operating](#serving-and-operating) · [Fixes](#fixes)

## The memory store

[`docs/store.md`](docs/store.md)

**One memory store.** All memory left after the weights and the host's share becomes one store of equal chunks on every Spark. It
holds conversation caches, restart points and image rows. Moving a conversation between a running line and the store copies
nothing, and a fork shares its base's chunks.
- Setting: `--pool-free-gib` (6.3 GiB left to the host on every Spark).
- Measured: 24.68 GiB on every Spark (9,088 chunks), 29.8 million cached positions. TG equal to fixed memory per line, bit-equal.

**Memory lent to the rest of the engine.** The store lends 178 MiB groups to the 2M and 4M windows, the Engram cache, the image
encoder and the large prompt buffers. A loan can change while requests run: chunks in the way are moved, never taken from a running
request. A loan that fails on one Spark is undone on all four.
- Measured: growing the Engram cache on a full store with seven replies running moved up to 291 chunks; every reply ended normally.

**Cache gives way, running requests do not.** Free chunks go first, then the least recently used conversations, then idle lines. A
request reserves its prompt and a stretch of output, not its whole window, and waits when there is no room.
- Setting: `--grow-ahead` (131,072 tokens).

**Parking on the SSD when memory runs out.** When every growing request has been stuck for 2 seconds, the one holding the most memory
moves to the SSD and the others go on. It continues where it stopped once there is room.
- Measured: replies parked in the middle, one of them for 270 s, are bit-equal to the same replies run alone.

**Up to 64 conversations live at once.** A line holds only its window state, 5.8 MiB on every Spark; its cache is in the store, so any
line can grow to the whole context.
- Setting: `--slots` (32; at most 64).

**Memory checked at every start.** The engine counts every other user of memory at its limit, sizes the store from the rest and prints
the account. It refuses to start when one conversation of the full window would not fit.
- Settings: `--front-mib` (840), `--media-mib` (512), `--frame-stage-mib` (400).

**The front-end keeps its memory when the engine stops.** Its limit is no longer set below what it holds, which throttled it while the
engine was down.

**The Engram cache, resized while serving.** It uses store memory, and the dashboard changes its size between runs.
- Setting: `--engram-cache-mib` (2,032; also 4,096 and 6,912).
- Measured: a resize takes 1.2 s on an idle engine. PP and TG are equal at every size, bit-equal.

**The Engram cache in display memory.** A GB10 sets aside about 2 GiB for a display. With no screen connected, the cache uses it and
costs the store one 178 MiB group.
- Setting: `--engram-vram on` (refused when a screen is connected).

**Token ids kept once, in the engine.** The front-end sends only the new part of a prompt and keeps a small table of where earlier
prompts ended, with no text and no ids. Ids past a cap are moved to files.
- Setting: front-end `--no-prefix` turns it off.
- Measured: the saved index of 97 conversations of 200K tokens is 10 KB; it was 77.6 MB.

**Bounded host memory.** The Engram token history, the heap and each front-end connection's queue have limits. The front-end's session
table takes 8.7 bytes per token; it was 22.8.

**Store rules that run without a GPU.** The store's logic is one class with host tests. Recordings from the Sparks replay against it on
any machine, and `DSGB10_STORE_CHECK=1` compares the four ranks after every command.

**Unused memory returned sooner.** A line that lets its conversation go gives back the chunks it had mapped but never written. The
dashboard and the log show what holds the store's chunks, by kind.

## Context to 4M

[`docs/engine.md`](docs/engine.md), [README](README.md#context-to-4m)

**Contexts that grow to 4M on their own.** Each request runs in the smallest window that holds it: 1M, 2M or 4M, with the matching YaRN
factor. A conversation that outgrows its window is read again once at the next size and gives the same output as a cold start.
- Settings: `--max-ctx` (4,194,304), `--extend on|off`, and ALLOW 4M CONTEXT on the dashboard.

| Cold prompt | Prompt Processing | TG after it, chat / code |
|---|---|---|
| 1M tokens | 93.7 s (10,668 t/s) | 84.3 / 155.0 t/s |
| 2.05M tokens | 217.0 s (9,447 t/s) | 84.7 / 152.2 t/s |
| 4.15M tokens | 535.2 s (7,754 t/s) | 83.5 / 147.2 t/s |

**Larger windows only when needed.** The 2M and 4M windows are made from store memory when a request first needs them and given back when
memory is short.
- Measured: a 1.57M-token request opened the 2M window in 0.43 s.

**Window sizes share decode steps.** One step holds requests of all three sizes; they used to take turns.
- Setting: `DSGB10_YARN_MIX=0` restores turns.
- Measured: one request of each size together, 82 / 77 / 75 t/s; taking turns, 44 / 45 / 44. Bit-equal.

## The conversation cache

The SSD tier and keeping conversations across a planned stop are pico-dgx-ds4's. [`docs/split.md`](docs/split.md)

**The SSD tier, piece by piece.** Each piece of a conversation is written once, in the background. Evicting a piece that is already on the
SSD needs no write.
- Settings: `--disk-gib` (512), `--keep-days` (30). Both can be changed on the dashboard.
- Measured: 117 MiB of a 60K-token conversation read back in 26 ms, bit-equal.

**A quarter on each SSD, and the split cache.** Each Spark writes its own quarter of every piece. An idle conversation's pieces are marked
free where they lie, so a conversation that returns in time costs nothing. Otherwise the four quarters are read and exchanged.
- Setting: `--kv-split off|tiered|max` (tiered).
- Measured: 64 pieces read back from the four SSDs in 29 ms.

**A full SSD tier says what it drops.** Conversations and cache entries dropped for lack of space are counted, logged at most once a
minute, and shown on the dashboard's SSD CACHE tile.

**Crash checkpoints.** An idle engine saves its idle conversations, so a crash comes back to the last checkpoint.
- Setting: `--ssd-flush-s` (30: the least time between two checkpoints).

**Conversations kept across a planned restart.** Switched on in the served settings. Conversations saved with another engine binary, other
weights or another image encoder start cold.
- Setting: `KEEP_GIB` (64).
- Measured: the next turn of a 64K-token conversation after a restart, first token in 0.23 s; 6.55 s cold.

**The front-end is told which conversations the engine drops.** The engine sends a `DROPPED` frame (protocol 9) when it evicts a
conversation while serving, so the front-end no longer tries to continue one that is gone. [`docs/protocol.md`](docs/protocol.md)

**A request sent again gets the same reply.** The last few positions of a repeated prompt take the prefill path, as they did the first
time. Based on pico-dgx-ds4's `a40eeb8` by Pico.
- Setting: `DSGB10_REUSE_EXACT=0` turns it off.
- Measured: bit-equal to the first send; the first token comes 10 to 20 ms later.

**New conversations reuse a shared beginning.** A conversation that branched off another keeps a restart point at the branch. A sub-agent with
the same system prompt and tools starts from there.
- Measured: a 40,000-token prompt sharing 13,500 tokens, beside 4 decoding users: first token in 2.6 s instead of 9.3 s.

## Prompts

[`docs/interleave.md`](docs/interleave.md), [`docs/ring.md`](docs/ring.md)

**Interleaved prefill.** A long prompt is read in pieces between the decoding users' steps. A short prompt that arrives meanwhile goes
first.
- Settings: `--interleave-gap-ms` (600: the longest a decoding user should wait), `--interleave-share` (40), `--no-interleave`. All can be
  changed on the dashboard.
- Measured: beside a cold 200K-token prompt, one user keeps 79.3 t/s with a longest pause of 0.60 s; without it the user stops for 20.2 s.

**Pieces sized to the gap.** A piece is sized from the decode step time measured at the current number of users, and a prompt's last piece
includes the decoder's replay. A lone prompt that would not fit the gap is read in at least two pieces.
- Setting: `--interleave-whole-rows` (32,768).
- Measured: 27K new tokens beside 4 sessions: the sessions' longest wait 0.66 s instead of 2.43 s.

**Prompts that arrive together share one gap.** They were read back to back, so decoding sessions waited up to 2.95 s for eight prompts of 8K
to 30K tokens. Waiting prompts now share one `--interleave-gap-ms` budget, shortest first.
- Settings: `DSGB10_BURST_GAP` (`1`; `0` is the earlier rule, `2` also holds the new replies for up to `--wait-bound-ms`) and
  `DSGB10_RUN_EDGE` (`3`; `0` is the earlier rule).
- Measured with two or three prompts of 1.4K and 7.3K tokens arriving beside 4 decoding sessions, 44 prompts a run: with `2`, 14 replies
  paused for more than a second (longest 2.24 s); with `1`, none (longest 0.59 s). TG at 4 to 32 users is equal.

**16,384 rows per prefill pass.** A second set of buffers, made from free store memory and given back first when memory is short.
- Setting: `--prefill-rows-max` (16,384; `0` turns it off).
- Measured: PP 9 to 10 % faster from 28K to 1M tokens, 7.2 % at 4.15M. Bit-equal.

**Long prompts' attention split by tokens.** On the encoder's 20 layers each Spark computes a quarter of the tokens with all heads, so the
heads' outputs need no exchange. It takes 1,081 MiB on every Spark. The design and the setting's name are bonellisystems'
(DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark, commit `dcf7804`).
- Settings: `DSGB10_PF_DP=0` turns it off; `DSGB10_PF_DP_ROWS` (1,024: the shortest pass it applies to).
- Measured: 119K tokens, 10,893 to 11,461 t/s; 464K tokens, 10,788 to 11,346. Bit-equal.

**pico-dgx-ds4's balanced reduce-scatter and prefill tuning, switched on.** `DSGB10_RING_RSBAL=1` and `DSGB10_PF_TUNE=hc,small,down`, both by
Pico (`f2bafa4`, `a40eeb8`).
- Measured: the tuning makes 16 users 4.0 % faster, the reduce-scatter a long prompt 2.3 % shorter.

**Less prompt data sent to the Sparks.** With copy drafting on, rank 0 can send a prompt from where the other Sparks' copy of the
conversation stops. Based on pico-dgx-ds4's `0580fe6` by Pico.
- Setting: `DSGB10_COPY_DELTA=1` (off by default; `2` also checks the result on every rank).

**Timing the prompt exchanges.** `DSGB10_PF_STALL=1` logs how long each prompt waits for the network. Off by default.

**The FFN's exchange under the shared expert.** In a prompt pass of 1,024 rows or more the FFN's all-gather travels on the comm stream
under the gate, the router and the shared expert. Adapted from tu95/tu95-dgx-ds4.1.
- Setting: `DSGB10_PF_OVL_FFN` (`1`; `0` turns it off; every rank).
- Measured: a 117K-token prompt 1.2 % faster. Bit-equal.

**DeepSelect.** A long prompt's indexer keeps each row's top 512 without writing the scores: blocks of positions are scored in waves
and dropped once they can no longer reach the top 512. Adapted from tu95/tu95-dgx-ds4.1.
- Setting: `DSGB10_PF_DEEPSELECT` (`1`, from scans of 98,304 positions; `0` turns it off).
- Measured: a 1.16M-token prompt 4.0 % faster. Bit-equal.

**The down kernel reads the coded scales.** A prompt pass's expert down kernel reads w2's scales from their 1-bit code.
- Setting: `DSGB10_PF_DOWN_CS` (`1`; `0` turns it off).
- Measured: PP +0.3 % on a 131K-token prompt. Bit-equal.

## Weights and kernels

All of these are bit-equal. [`docs/kernel-trims.md`](docs/kernel-trims.md), [`docs/batching.md`](docs/batching.md)

**Less memory for the weights.** Weights load straight into place (0.75 GiB more store on every Spark), the embedding table is split four
ways (0.98 GiB), and the rotary tables exist for the 1M window only (0.5 and 1 GiB for the larger ones).

**Index scan split four ways.** Each Spark scans a quarter of a conversation's index keys.
- Setting: `--pscan off|ext|all` (all).
- Measured at 1M tokens: 3 % shorter at 2 rows per step, equal at 6.

**Prefill MoE kernels.** One warp moves data while four compute, and each weight word is expanded at once.
- Measured: the up kernel 7.2 % shorter at 8,192 rows; the faster expansion adds 0.35 % to PP.

**Decode MoE kernels.** Weights are expanded and handed to the tensor cores with fewer instructions. In steps of 2 to 16 rows, blocks take
tasks from a queue, so one late block no longer delays the step. Steps of 9 to 16 rows use a down kernel with one warp per tile.
- Settings: `DSGB10_MOE_QUEUE=0`, `DSK_DOWN16=0` and `DSK_MOE_UPF=0..2` restore the earlier forms.
- Measured: the queue saves 0.35 to 1.28 ms per step at 9 to 16 rows, the down kernel about 1.1 ms.

**Weights fetched during exchanges.** Attention keys, matrix-vector weights and the draft pass's weights are requested while the previous
kernel or exchange is still running. The single-row part is based on an experiment in pico-dgx-ds4's docs by Pico.
- Settings: `DSK_AMOE=0` and `DSK_HIDE2=0` turn two of the parts off.
- Measured: decode attention 10 to 27 % shorter on one Spark; a one-user step 0.7 to 0.9 % shorter; 0.13 to 0.15 ms less at 2 and 6 rows.

**The certified head for sampled requests.** pico-dgx-ds4's certified LM head also serves requests sampled at a temperature up to 1 without
top-k, top-p or log-probabilities.
- Measured: a one-user step 0.7 % shorter; 43,041 rows checked against the full head with no difference.

**Switches for measuring.** `DSGB10_GATE_SEP=1` ends the router gate before the MoE starts in steps of 2 to 4 rows (based on pico-dgx-ds4's
`1fcae63` by Pico). `DSGB10_MIX_SPLIT=0` restores the earlier mix exchange. `DSGB10_L2PF_SKIP=LO-HI` skips the L2 prefetch in steps of those
sizes; the idea is bonellisystems' (commit `8fdcb2b`).

## Shared steps

[`docs/batching.md`](docs/batching.md)

**The same reply alone and beside others.** A step shared by several requests added values in another order than a small one, so a greedy or
seeded reply could depend on who else was decoding. Each row now computes exactly what it computes alone, at no cost in speed. Based on
pico-dgx-ds4's `0580fe6` by Pico.
- Settings: `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_WIDE_EXACT_SH=1`, `DSGB10_WIDE_EXACT_RS=1`,
  `DSK_MOE_DOWN=1` (all served; `0` turns each off), `DSGB10_DOWN_NCH` (4) and `DSK_MOE_UPF` (3).
- Measured: 16 sessions alone and together, three repeats, every log-probability equal. A 64-row step takes 145 ms; the plain kernels take
  148.5.

**Up to 32 sessions and 128 rows per step.** Every decoding user fits in one step.
- Settings: `DSGB10_WIDE` (128), `DSK_WIDE_ROWS` (build limit, 128), `DSK_DOWN128` (7). The four ranks compare them at the start.
- Measured: 32 users, 378.1 to 443.7 t/s with 96 rows, and code 6 to 8 % more with 128.

**Wide steps.** The shared expert runs beside the router, the all-reduce sends less, and the head normalises each row once. Based on
pico-dgx-ds4's `a40eeb8` and `f2bafa4` by Pico.
- Settings: `DSGB10_WIDE_SH`, `DSGB10_WIDE_AR`, `DSGB10_HEADG`.
- Measured: 16 users 6.0 % faster, 32 users 4.9 %.

**Turns with a bound.** When more requests decode than a step holds, the one waiting longest goes first and no one waits past the bound.
- Setting: `--wait-bound-ms` (2,000; `0` turns it off).
- Measured: 24 users, 322 to 357 t/s, and the longest pause 5.73 to 2.16 s.

**Measured step prices.** The choice between narrow and wide steps uses measured step times.
- Settings: `DSGB10_WIDE_S=3`, `DSGB10_WIDE_COST=15.5,3.33,57,1.1`, `--spec-cost 16.06,2.77,2.73`.
- Measured: 4 / 5 / 6 users 7.0 / 16.8 / 4.4 % faster.

**A faster, lossy mode, switched while serving.** pico-dgx-ds4's batch-aware MoE re-route (`DSGB10_OEA`) can be turned on and off with the
dashboard's SPEED PROFILE switch. Replies then depend on who shares the step. Off by default.
- Measured: code at 16 users 438.8 to 511.1 t/s, at 32 users 539.3 to 623.6.

## Drafting

The model checks every drafted token before it counts, so the output is the model's own. [`docs/batching.md`](docs/batching.md)

**Copy drafting.** When a conversation's last 8 tokens appeared earlier in it, the tokens that followed are offered as drafts. How many are
checked is learned from which were accepted. The index covers the latest 2M tokens of a conversation of any length.
- Settings: `DSGB10_COPY=1`; `DSGB10_COPY_ADAPT=0` turns the learning off.

**Long copy steps.** A request that decodes alone checks 31 or 63 copied tokens in one step while its reply repeats earlier text. Based on
pico-dgx-ds4's `0580fe6` by Pico.
- Settings: `DSGB10_COPY_ROWS` (64; `8` turns long steps off), `DSGB10_COPY_ENTER`.
- Measured: rewriting 1K, 4K and 8K-token passages takes 47, 41 and 37 % less time. Bit-equal.

**Drafting for several users.** In shared steps, pico-dgx-ds4's confidence network ranks the drafts by expected accepted tokens per
millisecond.
- Settings: `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_DRAFT1=4` (one draft pass for steps of 4 or more sessions).

**Up to 7 drafts for one user.** The draft module is trained for 5; it runs longer only after a step that accepted at least 4. Based on
pico-dgx-ds4's `a40eeb8` by Pico.
- Settings: `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4`, `DSGB10_CF_TAIL`.
- Measured: code at one user 3.7 % faster, chat equal.

**Drafts chosen with the sampler's noise.** For sampled requests without a seed. Off by default: no speed difference was measured.
- Settings: `DSGB10_GSAMPLE=1`, `DSGB10_GCOUPLE=0.8`.

**Batch draft passes read less.** A draft pass of several sessions reads the 4-bit head once for all of them, and a pass of 48 rows or
more attends in one split a row. The kernels are bonellisystems' (shan-krish/pico-dgx-ds4, `ae83a334`, `7ab9b68`).
- Settings: `DSGB10_DRAFT_HEAD4_BATCH` (160; `0` turns it off), `DSGB10_DRAFT_SPLITS` (`1`; `0` turns it off); `DSGB10_DRAFT_FP4`
  (off: 4-bit copies of the drafter's dense weights).
- Measured: TG +0.3 to +1.0 % at 16 to 32 users. Only drafts change.

## Images and video

[`docs/vision.md`](docs/vision.md), [`docs/media.md`](docs/media.md)

**The image encoder inside the engine, split four ways.** Each Spark holds a quarter of the vision tower and encodes its share of every
image between the users' steps. pico-dgx-ds4's separate encoder container is no longer started; `--vision container` still selects it.
- Setting: `--vision-weights` (made by `dsw_convert --vision`).

| With 8 users decoding | Separate encoder | Inside the engine |
|---|---|---|
| One image, first token | 0.737 s | 0.443 s |
| 32 video frames, first token | 12.56 s | 10.20 s |
| Users' longest pause during the 32 frames | 2.01 s | 0.58 s |
| Users' longest pause during one image | 0.33 s | 0.51 s |

**A faster image encoder.** Its kernels do less work per image, its exchanges overlap with compute, and beside decoding it uses the whole GPU
at a lower priority than the users' steps.
- Measured: a 1024x1024 image 148 to 102 ms; 600 images beside decoding users 105 to 63 s. Bit-equal.

**Images decoded by a media worker.** A small worker without a model or a GPU fetches and decodes images and clips. The front-end sends the
pixels to the engine, which checks them.
- Settings: front-end `--media-addr`, engine `--media-mib` (512), worker `--linger-bytes` and `--linger-s`.

**Image conversations reuse their cache.** Images are matched by content and position, so a later turn processes only its new tokens.
- Measured: the second turn answered in 0.25 s, the first in 1.40 s.

**Worker memory matched to what decoding takes.** A WebP reserves 16 bytes per pixel and twice its file size, because Pillow keeps two canvases
and two copies of the file. A one-image request reserves for one image. Two large images that do not fit together are checked in turn.

**One bad image no longer stops every media worker.** An image that crashed its worker was retried on all the others. It is now tried on one
more worker, then refused with a 400 for 10 minutes. Other images that were on the same worker are retried separately.

**Early error replies reach the client.** A 413, or a media call refused early, could be lost because the connection was reset while the client
was still sending. Both ends now read the rest first, up to 64 MiB or 5 s.

**Encoding no longer delays other requests' ends.**
- Measured: copies at a request's end that took over 20 ms, 12 of 384 before and 0 of 274 after.

## The dashboard

`/dashboard` on the front-end. [`docs/dashboard.md`](docs/dashboard.md)

**A live status page.** Decode and prefill speeds, ten tiles, charts, one row per request with its progress, and one row per Spark with
memory, temperatures, SSD wear, links and fans. Many settings can be changed from it. It has a light and a dark look, and loads nothing from
other sites.

**Tokens in, tokens out, longest pause.** TOKENS IN shows the prompt tokens and the share that was cached, TOKENS OUT the generated tokens and
the requests. LONGEST PAUSE shows the longest time between two tokens of one reply in the last 15 minutes.

**Sign-in.** Every data route needs the front-end's API key.

**COOLING AND CLOCK.** One fan profile for all Sparks, and each Spark's GPU clock limit. It needs the external tool `dgx-fan-fleet`
(`--fan-tool`).

**A warning for a degraded PCIe link.** A network link running with fewer lanes or a lower speed than it supports shows a red banner. One link
at x1 instead of x4 cost 16 users about 8 % of TG without any error.

## Serving and operating

**DeepSeek-V4.1-Flash-1214.** The served checkpoint is 1214, with mrfakename's abliteration for it, and prompts are encoded as its reference
encoder does. The 1017 model names are still accepted. The architecture is unchanged, but every per-rank file is cut again from the new
weights: [setup.md, 5.8](docs/setup.md#5-the-files-each-spark-needs), [ablit.md](docs/ablit.md).
- `setup.sh` stops at files cut from another checkpoint instead of reusing them.
- Disk space for the cut (550 GiB on rank 0, 150 GiB on the others) is required only on Sparks that need new files; an upgrade that keeps
  them needs 20 GiB.

**Anthropic's Messages API and OpenAI's Responses API.** `/v1/messages`, `/v1/messages/count_tokens` and `/v1/responses` beside
`/v1/chat/completions`. DeepSeek's deepseek-recipe (MIT) converts the requests and writes the replies' events.
[README](README.md#the-front-end)

**Parallel tool calls.** A reply can hold several tool calls, and a request can return their results in consecutive messages, on all three
routes. `parallel_tool_calls: false` and `disable_parallel_tool_use: true` limit a reply to one call.

**Tool calls streamed as they are written.** The call's name is sent as soon as it is known, then its arguments in fragments. A call that is cut
off ends with `finish_reason: length`, so clients do not run it. The design is from
[zhuacloud/pico-dgx-ds4](https://github.com/zhuacloud/pico-dgx-ds4).

**DeepSeek's sampling rules.** With thinking on, temperature is 1.0 and top_p at least 0.95; with thinking off, top_p is 1.0 and the temperature
is the request's. Values out of range are refused with a 400.
[DeepSeek's thinking mode guide](https://api-docs.deepseek.com/guides/thinking_mode), [README](README.md#the-front-end)
- Settings: `--temperature`, `--top-p` (1.0).

**Loop Repair.** When the reasoning falls into a repetition loop, the engine ends the reasoning and writes the answer instead of ending the reply.
The idea is xCreate's (Inferencer's "Thinking Detection"). [README](README.md#loop-repair)
- Setting: front-end `--loop-repair on|off` (on), also on the dashboard.
- Measured: 100 of 100 replies that had looped were answered at the first attempt; letting them go on, 35.

**Continuing a reply's reasoning.** On `/v1/chat/completions`, a last assistant message with `"prefix": true` and only `reasoning_content` is
continued, as in DeepSeek's prefix completion. `"close_reasoning": true` ends the reasoning and returns the answer.

**Runtime abliteration as a second model name.** `NAME-ablit` is served beside `NAME` from the same weights. The edit, by mrfakename, is applied
only to requests that ask for it, and both names share steps. [`docs/ablit.md`](docs/ablit.md)
- Settings: engine `--ablit FILE`; front-end `--no-ablit-alias` serves the plain name only.
- Measured: the plain name's outputs are unchanged, and the speed is the same.

**Requests that wait say why.** The log and the dashboard name what a request waits for, and for how long. No wait has a time limit.

**The served settings are the defaults.** The engine and the front-end started without settings run the measured configuration.
`deploy/pico.env.example` holds only one machine's files and addresses. `--served` gives the test modes the same settings.

**A served installation in `deploy/`.** A settings file, systemd units, and `pico-ctl.sh`, which checks free memory and sets the GPU clock limit
before a start. The front-end waits for its network addresses at boot. [`docs/setup.md`](docs/setup.md),
[`docs/operations.md`](docs/operations.md)

**A bad setting stops the start with a message.** A bad argument, setting or file, or one that differs between the Sparks, made the engine abort
and restart in a loop. It now prints the reason and exits 78, which `pico-engine.service` does not restart.

**A quiet log.** One line per request, plus errors and rare events, and one line saying who ended each reply.
- Settings: `DSGB10_LOG_DETAIL=1` for the details; the build option `DSGB10_DEV` for pico-dgx-ds4's measurement tools.

**The network setup.** The switch's configuration (RoCE with flow control on one priority) and each Spark's. [`NETWORK.md`](NETWORK.md)
- Measured: three Sparks sending to one at line rate, no drops and no retransmissions.

**Repeatable benchmarks.** `tools/bench/bench.py` sends the same prompts for the same `BENCH_SEED` and measures TG only while every user is
generating. `BENCH_LONG=1` asks for longer replies, and `BENCH_DUMP=FILE` records each reply's hash.

## Fixes

Fixes to code this repository builds on.

| Problem | Now |
|---|---|
| The engine stopped when an image request took memory during a long prompt | Both are answered |
| A short reply in a shared step was returned only when the long ones ended (12.1 s) | It ends at once (0.35 s) |
| A queued or non-streaming request ran to its end after its client had left | It ends at once |
| A prompt cancelled between pieces could give another conversation a wrong output | Look-ahead is used only by its own conversation |
| A full store dropped restart points, so agents started again from nothing | Every restart point is kept |
| Cancelling a request on a high line could pause the whole batch | It affects only its own request |
| A `NAME-ablit` request ran without the edit when it shared steps with another drafting session | It gets the edit in every step |
| Sampling without top-k and top-p picked an arbitrary token in about 0.8 % of places, because the noise could round to 1.0. Found by ofan ([PR #3](https://github.com/Picom-code/pico-dgx-ds4/pull/3), whose fix is used) and ajclark ([PR #40](https://github.com/Picom-code/pico-dgx-ds4/pull/40)) | The noise stays below 1; all other values are unchanged |
| A rank refused to start when the kernel numbered its RoCE v2 entry differently. Found by SvangenStudios ([PR #10](https://github.com/Picom-code/pico-dgx-ds4/pull/10)) | The entry is found by its address |
| A conversation could be released while a fork still needed it, and the fork read its whole prompt again. Found by sayyidfareed ([PR #29](https://github.com/Picom-code/pico-dgx-ds4/pull/29)) | It is kept until the fork's request ends |
| A repeated prompt of even length was read again from the start | It restarts 128 positions before its end |
| After a planned restart, an image conversation was reused only up to its first image | It is reused past its images |
| A turn whose conversation the engine had lost was read cold, though another conversation held most of it | It continues from the other one |
| Of two settings sent at once, the first was lost | Both are applied |
| Requests the engine can never run were answered 500, which clients retry | 400 on every route, and 503 with `Retry-After` while the engine stops ([protocol.md](docs/protocol.md#a-request-the-engine-will-not-run)) |
| A fork from an older end bookmark restored the wrong state. Found by ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | It restores that bookmark's state, bit-equal |
| An Engram read could wait forever when io_uring returned EAGAIN or EBUSY. Found by ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | Entries left in the ring are submitted again |
| In relay mode, a proxy could read a size before it had arrived. Found by Rikka-Sei ([`df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) | It waits for a check word written after the size |
| A temperature near zero gave arbitrary tokens and NaN log-probabilities. Found by Rikka-Sei ([`df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | Temperatures above 0 sample at 1e-5 or more, as in [DeepSeek's reference sampler](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py) |
| A row without a finite logit sent a meaningless token. Found by Rikka-Sei ([`df76db3`](https://github.com/Rikka-Sei/pico-dgx-ds4/commit/df76db3c0bdb51c93cb5120295f15fcea3f36690)) and ajclark ([`333faf9`](https://github.com/ajclark/pico-dgx-ds4/commit/333faf94830d6df2c3f9784c5d0f82d7ef77f087)) | The request ends with an error |
| One infinite or NaN value in image rows spoiled the rest of the conversation | The request is refused with a 400 |
