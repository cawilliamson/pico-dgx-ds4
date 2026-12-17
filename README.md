<h1 align="center">DeepSeek-V4.1-Flash-1214 on four DGX Sparks</h1>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
    <img src="assets/header-light.svg" width="100%" alt="Headline measurements: context up to 4M tokens, a KV cache of 33.8M tokens, Prompt Processing up to 11,492 t/s, Token Generation for one to 32 users. The same figures are in the Measured results table.">
  </picture>
</p>

An inference server for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on four
NVIDIA GB10 machines (DGX Spark class), tensor parallel over all four and linked by their ConnectX-7 ports. It serves OpenAI's
Chat Completions and Responses APIs and Anthropic's Messages API, with contexts up to 4M tokens, images and video, and a
dashboard for watching and tuning the engine.

It has three parts: a C++/CUDA engine that runs on every Spark, a Rust front-end (`dsfront`) on rank 0 that serves the APIs
and the dashboard, and a Python media worker on every Spark that decodes images and video. Systemd units and a setup script
deploy all three. The engine builds on [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) and
[dsgx10](https://github.com/blaesus/dsgx10) ([Credits](#credits)).

## Features

- **Three APIs on one port.** `/v1/chat/completions`, `/v1/responses` and `/v1/messages` (with `count_tokens`), so Claude
  Code and other Anthropic or Responses clients need no translating proxy. A conversation reuses its cached prefix whichever API
  it comes by.
- **One memory store.** At start the engine leaves a set amount of memory to the host (`--pool-free-gib`) and makes one store
  of equal chunks from the rest, the same size on all four Sparks. Conversations, restart points, image rows and the memory
  lent to other components all live in it. Nothing fragments, and a running request is never taken from.
- **Contexts that grow to 4M.** A request runs in the smallest window that holds it: 1M, 2M or 4M tokens. A conversation that
  outgrows its window moves to the next one, even mid-response, and is not refused for its length.
- **Images and video in the engine.** The model's vision encoder runs on all four Sparks beside the decoding users. Up to 600
  images a request, or video clips sampled into frames. Image memory is lent from the store per request.
- **A conversation cache on the SSDs.** Idle conversations are written to the SSDs in the background, a quarter on each
  Spark. A returning conversation comes back from memory, or from the four SSDs at once. The cache survives a restart, a crash and
  a new build.
- **Long prompts that do not stall other users.** A long prompt is processed in pieces between the decoding users' steps. The
  piece size follows the decoders' measured step time.
- **Every user in one step.** Up to 32 decoding sessions share a step of up to 128 rows. No request waits more than
  `--wait-bound-ms` (2,000 ms) for its next token.
- **Exact replies.** A greedy or seeded request gets the same reply bit for bit alone or beside others, sent again, read back
  from the SSDs, after a restart, or after growing into a larger window.
- **Speculative decoding.** The model's draft heads, a copy drafter for text the conversation already contains, and a learned
  network that decides how many drafts each step verifies. Every draft is verified, so output is the model's own.
- **Runtime abliteration.** A second model name with the `-ablit` suffix, served from the same weights. The abliteration edit
  is applied only to requests that ask for that name.
- **Loop Repair.** A reply whose reasoning loops is ended cleanly and answered instead of cut off.
- **Dashboard.** Live speeds, cache charts, every line, each Spark's health, live engine settings, fan profiles and GPU clock
  limit.
- **Reproducible network.** The switch and Spark configuration, with the tests that show no drops under load
  ([`NETWORK.md`](NETWORK.md)).

![The dashboard during real use: coding agents (Claude Code, and a Kilo Code turn on a 950K-token conversation found in the cache), a note-taking agent and a monitoring agent sharing the lines; the decode and prefill rates, the engine tiles, every line with its phase and progress, the decode, prefill and cache charts, node health and the live settings](assets/dashboard.gif)

## Measured results

Four Dell Pro Max GB10 systems on one switch, GPU clock limited to 2,200 MHz, DeepSeek-V4.1-Flash-1214, the served settings with
`--pool-free-gib 3`, each column after a clean boot of all four. Client: [`tools/bench/bench.py`](tools/bench/bench.py) with `BENCH_SEED`, so every run and build
sends the same prompts, each with its own prefix, so no cache helps. Each test is warmed once by itself, then the median of 3
measured runs is reported (one user: the median of 27 chat and 27 code requests). Replies are 1-2K tokens. With several users, TG
counts the tokens generated while every user is generating. PP is a cold prompt processed alone. "Copies" is 3 code prompts
repeated across users.

**Exact** is the engine as served: every reply is bit-identical alone and beside others. **Lossy** is the same binary with the
optional MoE re-route on (`DSGB10_OEA=4,12,9`, [below](#exact-replies)). It is faster, but a reply then depends on who shares
its steps. It is not recommended. One user is the same either way.

| Test | Exact | Lossy |
|---|---|---|
| One user, TG (t/s) | chat 86.5, code 150.8 | the same |
| 12 users, code, TG total | 391.6 | |
| 16 users, TG total | chat 281.2, code 438.8, copies 477.8 | 322.5, 511.1, 562.5 |
| 24 users, code, TG total | 508.7 | |
| 32 users, TG total | chat 367.3, code 539.3, copies 592.8 | 421.7, 623.6, 675.5 |
| One cold prompt, PP | 28K tokens in 2.6 s (10,953 t/s); 118K in 10.2 s (11,492); 236K in 20.5 s (11,479); 462K in 40.8 s (11,318); 776K in 70.9 s (10,940) | |
| A cold prompt of about 170K tokens beside 4 decoders | first token 38.2 s; decoders' longest silence 0.52 s; short prompts' first token 0.5 s median | |
| A cold prompt of about 785K tokens beside 4 decoders | first token 130.8 s | |
| The 170K prompt beside 16 decoders (median of 3) | first token 45.4 s; decoders' longest silence 0.48 s; short prompts' first token 0.49 s median | |
| Agent edit sessions | 128.0 t/s thinking high (66 of 72 tasks passed), 136.2 thinking off (66 of 72) | |
| Exact replies † | 17, 24 and 32 sessions alone, then together: every text equal, 0 differing positions | |

† Measured on the previous checkpoint, DeepSeek-V4.1-Flash-1017, which has the same architecture and size.

Long contexts, through the front-end, one conversation after a clean boot: a cold prompt of Python source, then the one-user chat
and code prompts above sent as follow-ups (TG: the median of 9 replies of each kind):

| Prompt | Window | PP, cold | TG after it, chat / code |
|---|---|---|---|
| 1M tokens | 1M | 93.7 s (10,668 t/s) | 84.3 / 155.0 t/s |
| 2.05M tokens | 2M | 217.0 s (9,447 t/s) | 84.7 / 152.2 t/s |
| 4.15M tokens | 4M | 535.2 s (7,754 t/s) | 83.5 / 147.2 t/s |

Capacity as served (`--pool-free-gib 3`): 32 lines, each able to grow to the whole context; a store of 10,304 chunks of 2.78 MiB
(27.99 GiB) on each Spark, holding 33.8M positions of KV cache. With the default, `--pool-free-gib 6.3`, it holds 29.8M.

The run's files and its whole table are in [`tools/bench/readme-run`](tools/bench/readme-run/SUMMARY.md).
`tools/bench/summary.py RUN/exact RUN/lossy-moe-reroute` rebuilds a run's table from its outputs, and
[`tools/bench/readme-bench.sh`](tools/bench/readme-bench.sh) takes the same measurements on your Sparks. The run-to-run spread of
these benches is 4-5 % between two boots. Results of individual features are in [How it works](#how-it-works) and the pages
under [`docs/`](docs/README.md).

## Requirements

- **Four NVIDIA GB10 systems**, ranks 0 to 3. The numbers here are from Dell Pro Max GB10 with 121 GB of memory and 4 TB of NVMe
  each. A rank uses about 90 GiB of memory; its weight file is about 71.4 GiB; the SSD tier takes what `--disk-gib` allows. Rank 0
  serves the API and reaches the other three over ssh with a key.
- **One 200G switch** forwarding RoCE v2 with priority flow control, one cable to each Spark. Each Spark uses its port as two
  rails (`mlx5_0`, `mlx5_2`). [`NETWORK.md`](NETWORK.md) has the switch configuration, addressing, flow control and tests. The
  engine also runs on a cabled ring without a switch. Set `--setenv DSGB10_RING_DIRECT=0` there: the engine switches direct mode
  on by itself when the setting is missing. `deploy/setup.sh` does it with `CABLING=ring` in `deploy/setup.conf`
  ([setup.md](docs/setup.md#2-the-network)). Its ring layout is not tested on a real ring yet; reports are welcome.
- **The checkpoint**: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) at
  revision `1589ebaad349c28fa53ee02584ff0b48c1728522` (about 510 GB, rank 0 only). The setup cuts it into per-rank files.
- **Software**: DGX OS or Ubuntu 24.04 with NVIDIA driver 580 and CUDA 13.0, g++ 13.3 (C++20), CMake 3.28 or later, a Rust
  toolchain (the setup installs one if missing), Python 3.12, and Docker for the media worker. The measured Sparks ran DGX OS 7.6,
  kernel 7.0, driver 580.178.04. The full list is in [setup, section 1](docs/setup.md#1-what-you-need).
- **Passwordless sudo** on every Spark for two commands: the GPU clock lock and the page-cache drop
  ([setup, section 7](docs/setup.md#7-sudo-the-services-and-the-ring-check)).

## Install

With the switch set up by [`NETWORK.md`](NETWORK.md), rank 0 reaching ranks 1-3 by ssh key, and sudo as above:

1. **Download the checkpoint on rank 0** (about 510 GB):

   ```bash
   python3 -m venv ~/hf-cli && ~/hf-cli/bin/pip install -U huggingface_hub     # the hf command line, in a venv of its own
   ~/hf-cli/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522
   ```

   DGX OS 7 (Ubuntu 24.04) refuses `pip install` outside a venv. The download prints the folder it saved to, by default
   `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522`.

2. **Clone this repository on rank 0 and describe your four Sparks:**

   ```bash
   git clone https://github.com/rbb-dev/deepseek-v4.1-flash-4x-dgx-spark.git && cd deepseek-v4.1-flash-4x-dgx-spark
   cp deploy/setup.conf.example deploy/setup.conf      # the checkpoint's folder, each Spark's hostname and addresses
   ```

3. **Run the setup:**

   ```bash
   deploy/setup.sh
   ```

The setup runs ten steps in order: `check network build install weights settings ring media units start`. It checks all four
Sparks; sets up and checks the rails (asking first); builds the engine and the front-end; cuts each Spark's weight file,
image-encoder quarter and Engram shards from the checkpoint and verifies them against it; sends them to the workers over RDMA on
both rails ([`deploy/fabric-xfer`](deploy/fabric-xfer/)); writes the settings; runs the engine's ring check; builds the media
worker; enables the four services (the engine and the front-end on rank 0, the media worker and the memory-limit helper on every
Spark); then starts them, restarting a media worker that already runs so it serves the new image, and checks a first answer, the
`-ablit` name and an image. The build takes every core. Each step prints what it does and how long it takes. When something is
missing it stops with a sentence naming the fix; a second run keeps the finished work. `deploy/setup.sh STEP` runs one step.
[`docs/setup.md`](docs/setup.md) explains every step and how to do it by hand.

| Run | Measured on four Sparks |
|---|---|
| First install | 22 minutes 32 seconds, 17 minutes 26 seconds of it the weights step |
| Upgrade over an installed system (the weights kept) | 5 minutes 12 seconds, the build 1 minute 45 seconds |
| Upgrade from a release on the previous checkpoint ([what to do first](docs/setup.md#5-the-files-each-spark-needs)) | the same as a first install: every Spark's files are cut again |

On an installed system setup runs only with the engine and the front-end stopped (`systemctl --user stop pico-front pico-engine`):
it replaces the binaries and restarts the services, so it refuses otherwise. It writes `~/dsgb10/pico.env` with the served settings
and keeps the previous file as `pico.env.before-setup`; put your own changes back from it after an upgrade
([operations](docs/operations.md#upgrade)). An upgrade with the engine serving is also there.

## Configuration

The served settings are the engine's defaults in `--mode serve` (`engine/server/served.h`) and the front-end's defaults
(`frontend/src/served.rs`). A start with no settings runs the measured configuration. The settings file,
`~/dsgb10/pico.env` (from [`deploy/pico.env.example`](deploy/pico.env.example)), therefore holds only what describes one
machine: file paths and addresses. Every rank gets the same `ENGINE_ARGS`.

- A setting the start names keeps its own value. `--setenv NAME=VALUE` sets an engine environment variable on every rank.
- A setting turns off with its off value: `--no-draft-head4`, `--no-draft-markov8`, `--kv-split off`, `--pscan off`,
  `--engram-vram off`, or `0` for a variable.
- Other modes (golden checks, benchmarks) take none of the serve defaults unless the start says `--served`. Then they take every
  variable, and the flags that change the step graphs (`--engram-vram`, `--engram-cache-mib`, `--pscan`, `--draft-head4`,
  `--draft-markov8`).
- Settings that must match across Sparks are checked at start; a mismatch stops the start and names each rank's value.
- In `pico.env` write full paths: systemd does not expand `~`. The engine expands a leading `~/` in `--weights` itself.

### The served engine line

The same configuration written out (the units add `--mode serve`, `--socket` and `--disk-tag service`):

```
--max-ctx 4194304 --slots 32 --big-slots 0 --pool-free-gib 6.3 \
  --engram-vram on --engram-cache-mib 2032 --disk-gib 512 --front-mib 840 --pscan all --kv-split tiered \
  --prefill-rows-max 16384 --leases --memlimit-socket ~/dsgb10/run/pico-memlimit.sock \
  --draft-head4 --draft-markov8 --ablit /home/<user>/dsgb10/ablit.bin --vision-weights /home/<user>/dsgb10/vision/vision.rank{rank}.dsw \
  --weights ~/dsgb10/weights/rank{rank}.dsw \
  --setenv DSGB10_COPY=1 --setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=4 \
  --setenv DSGB10_WIDE=128 --setenv DSGB10_WIDE_S=3 --setenv DSGB10_WIDE_COST=15.5,3.33,57,1.1 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=4 --setenv DSGB10_DOWN_NCH=4 \
  --setenv DSGB10_CF_MLP=/home/<user>/dsgb10/bin/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_BATCH_CF=1 \
  --setenv DSGB10_BATCH_TRIM=1 --setenv DSGB10_BATCH_TRIM_COST=19,2.9 --setenv DSGB10_CERT=1 --setenv DSGB10_RING_DIRECT=2 \
  --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_HEADG=2 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_WIDE_EXACT_SH=1 \
  --setenv DSGB10_WIDE_EXACT_RS=1 --setenv DSK_MOE_DOWN=1 --setenv DSK_DOWN16=1 --setenv DSK_DOWN128=7 \
  --setenv DSGB10_MOVE_CHECK=1 --setenv DSGB10_PF_DP=1
```

`--weights`, `--ablit`, `--vision-weights` and `DSGB10_CF_MLP` name files, so they have no default. Without `DSGB10_CF_MLP`
the confidence network is not loaded and `DSGB10_BATCH_CF` has nothing to read.

### Settings you are likely to change

| Setting | Served | What it does |
|---|---|---|
| `--max-ctx N` | 4194304 | The largest window. 1M, 2M and 4M open on demand. `1048576` for a 1M-only engine. |
| `--slots N` | 32 | Lines (session slots). Up to 64; served and tested at 32. With `--big-slots 0` every line can grow to the whole context. |
| `--pool-free-gib G` | 6.3 | Memory left to the host on every Spark, with every component outside the store at its cap. A larger G gives a smaller store: 3 gives 33.8M positions and leaves about 5.5 GiB available at idle; 6.3 gives 29.8M and leaves about 8.8 GiB. |
| `--front-mib N` | 840 | The front-end's memory cap. Give the engine and `dsfront serve` the same value; an engine start with `--pool-free-gib` refuses 0. |
| `--disk-gib G` | 512 | The SSD tier's size at most. Each Spark offers its free space less 32 GiB. 0: no tier. |
| `--keep-gib G` | none | Accepted and ignored: the cache file is always kept whole. |
| `--engram-vram on\|off\|require` | on | Put the Engram cache in the display reservation. The engine's user must own `/dev/dri/card0` and no screen may be connected. |
| `--engram-cache-mib N` | 2032 | The Engram row cache's size at start. Changes live from the dashboard. |
| `--prefill-rows-max N` | 16384 | Long prompts processed 16,384 rows a pass on a second set of buffers lent by the store. 0: 8,192 rows only. |
| `--ablit FILE`, `--vision-weights FILE` | files | The `-ablit` name; images and video. Leave out to serve without them. |
| `DSGB10_RING_DIRECT=2` | 2 | On one switch every rank writes to every other directly. Set it to 0 on a cabled ring. |
| `GPU_CLOCK` (`pico.env`) | 2200 | GPU clock limit in MHz, set at every start: 2400, 2200, 2000 or 1800. Never unlocked. |
| `--thinking` / `--no-thinking` (front-end) | on | Thinking for a request that does not say. The default effort is `high`. |
| `--max-tokens N` (front-end) | 1048576 | The output limit of a request that names none, and the most any request gets. |
| `--temperature T`, `--top-p P` (front-end) | 1.0, 1.0 | Sampling defaults, subject to DeepSeek's rules ([API](#api)). |

### The served defaults

Every other served default, grouped by what it does. Each turns off with its off value; settings marked "every Spark" must match.

| Area | Setting | What it does |
|---|---|---|
| Memory | `--big-slots 0` | Every line can grow to the whole context. |
| | `--media-mib 2048`, `--media-idle-mib 128` | The image process's line outside the store; with leases the media worker holds 128 MiB between requests and each request's share is lent. |
| | `--leases`, `--memlimit-socket ~/dsgb10/run/pico-memlimit.sock` | Image memory lent per request, and each Spark's `pico-memlimit` helper that moves the media worker's memory limit with it. Images need both. |
| | `DSGB10_MOVE_CHECK=1` | When the store moves chunks, each moved pair is summed on the device; a mismatch stops the rank. Costs time only inside a move. |
| Cache | `--kv-split tiered` | The split cache's mode ([SSD tier](#the-ssd-tier-and-crash-recovery)). |
| | `--pscan all` | The decode index scan split by positions over the four ranks, in every window. |
| Drafting | `--draft-head4`, `--draft-markov8` | The drafter's head as 4-bit, its Markov head as FP8. |
| | `DSGB10_COPY=1` | Copy drafting. |
| | `DSGB10_BUDGET=1` | A session may draft into the rows other sessions leave free. |
| | `DSGB10_DRAFT1=4` | Steps of 4 or more sessions draft them in one pass. |
| | `DSGB10_DRAFT_MAX=7`, `DSGB10_DRAFT_DYN=4` | A request decoding alone verifies up to 7 draft-head drafts a step; the long block runs only after a step that accepted at least 4. |
| | `DSGB10_HEAD4_C1=1` | The 4-bit draft head serves one-user drafts only; batches use the FP8 copy. |
| | `DSGB10_CF_ALPHA=1.0`, `DSGB10_BATCH_CF=1`, `DSGB10_BATCH_TRIM=1`, `DSGB10_BATCH_TRIM_COST=19,2.9` | The confidence network's threshold, and the draft count for several sessions with its step cost (19 + 2.9 ms a row). |
| | `DSGB10_COPY_ROWS=64` | A request decoding alone that repeats text may verify up to 63 copy drafts in one exact step. Every Spark. |
| Batching | `DSGB10_WIDE=128`, `DSGB10_WIDE_S=3`, `DSGB10_WIDE_COST=15.5,3.33,57,1.1` | Steps of 17 to 128 rows run through the prefill GEMMs, from 3 sessions up, when the cost model says the drafts pay for it. Every Spark. |
| | `DSGB10_WIDE_SH=1`, `DSGB10_WIDE_AR=2`, `DSGB10_HEADG=2` | Wide steps: the shared expert on a side stream, the all-reduce as reduce-scatter and all-gather (gather in bf16), the head reading rows normalised once. Same bits. Every Spark. |
| Exactness | `DSGB10_NORM_EXACT=1`, `DSGB10_WIDE_EXACT=95`, `DSGB10_WIDE_EXACT_MT=2`, `DSGB10_WIDE_EXACT_SH=1`, `DSGB10_WIDE_EXACT_RS=1`, `DSK_MOE_DOWN=1` | Every row of a shared step is computed with the arithmetic of a 1-8-row step ([Exact replies](#exact-replies)). Every Spark. |
| | `DSGB10_REUSE_EXACT=1` | A reused prompt's short remainder takes the prefill path, so a regenerate equals the first reply bit for bit. |
| | `DSGB10_CERT=1` | The certified LM head: a coarse read of the whole head, the exact head only where the winner can lie; sampled rows too. |
| Kernels | `DSK_DOWN16=1`, `DSK_DOWN128=7`, `DSGB10_DOWN_NCH=4` | Faster forms of the experts' down kernel for 9-16 rows, for 97-128 rows, and its weight-copy form. Same bits. |
| | `DSGB10_PF_DP=1` | In PP passes of 1,024 tokens or more, each Spark computes attention for its quarter of the tokens with every head, so less crosses the network. Same bits. Holds 1,081 MiB more weights a Spark, taken from the store. |
| | `DSGB10_PF_TUNE=hc,small,down` | Prefill kernel shapes per row count. |
| Ring | `DSGB10_RING_RSBAL=1` | The prefill reduce-scatter spreads each neighbour's share evenly over the card's two PCIe functions. |

Every option, including test controls, kernel variants and diagnostics, is in [`docs/options.md`](docs/options.md).

### The front-end

```
dsfront serve --listen 127.0.0.1:18890 --api-key-file KEYFILE --engine-socket /path/engine.sock --table-file TABLE \
  --tokenizer CHECKPOINT/tokenizer.json --media-addr 127.0.0.1:18951,RANK1:18951,RANK2:18951,RANK3:18951 \
  --node-stats RANK0:9760,RANK1:9760,RANK2:9760,RANK3:9760 --dashboard-host NAME --fan-tool PATH
```

| Option | What it does |
|---|---|
| `--listen ADDR:PORT` | Where it listens (127.0.0.1:18890 by default; repeat for more). `0.0.0.0` is refused. The units listen on loopback and `LAN_ADDR`, port `PORT` (8000). |
| `--api-key-file PATH` | `/v1` and the dashboard require this key. Without it requests are not authenticated. |
| `--tokenizer PATH` | The checkpoint's `tokenizer.json` (`~/dsgb10/model/tokenizer.json`, where the setup links it). |
| `--engine-socket PATH` | Rank 0's socket. |
| `--table-file PATH` | The session table, kept across restarts. `--table-save-s` (30) and `--table-days` (7) need it. |
| `--media-addr ADDR:PORT,...` | The media workers, rank 0's first. Without it image requests are refused. |
| `--node-stats ADDR:PORT,...` | Each rank's node sampler (port 9760), for the dashboard's node health table. |
| `--fan-tool PATH` | The fan and clock tool behind the dashboard's COOLING AND CLOCK box. |
| `--hold-s N` | How long a request waits while the engine restarts (900 s), then a 503 with `Retry-After: 60`. |
| `--model-name NAME` | The served name (`deepseek-v4.1-flash-1214`); `NAME-ablit` is served beside it unless `--no-ablit-alias`. |
| `--loop-repair off`, `--no-loop-guard` | Turn off Loop Repair, or the loop guard itself. |
| `--no-prefix` | Send every prompt whole (turns off [token ids kept once](#token-ids-kept-once)). |

## API

The front-end serves three APIs on one port and key, as `Authorization: Bearer KEY` or Anthropic's `x-api-key: KEY`:

| Route | API |
|---|---|
| `/v1/chat/completions` | OpenAI Chat Completions, streamed or whole: reasoning, tool calls, images, log-probabilities. |
| `/v1/responses` | OpenAI Responses, streamed or whole: reasoning items, function calls, images. Stateless: each request carries the whole conversation; `previous_response_id` is ignored. |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages, streamed or whole: thinking blocks, tool use and results, Claude Code's deferred tools and tool references, images. |
| `/v1/models` | The served name and its `-ablit` variant. |
| `/health` | `{"status": "ok"}` without the key; the full status with it. |
| `/dashboard` | The dashboard ([Dashboard](#dashboard)). |

All three are converted and rendered by DeepSeek's [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 0.2.0, which also
reads the model's reply back into each API's events; it is vendored with small fixes, each listed in its `PATCHES.md`. Sessions, prefix
reuse, stop strings, the loop guard and images are shared, so a conversation costs the same whichever API it comes by.

**Tool calls.** DeepSeek-V4.1-Flash-1214 may write several calls in one reply, to save round trips. They come back as several calls, in the
order written, on every route. A request that turns this off (`parallel_tool_calls: false` on OpenAI's APIs,
`tool_choice.disable_parallel_tool_use: true` on Anthropic's) gets the first call only.

**Model names.** `deepseek-v4.1-flash-1214-ablit`, the served name with `-ablit` added, runs the abliterated variant; any other `model`
value runs the served model. The names of the checkpoint served before, `deepseek-v4.1-flash-1017` and its `-ablit`, still answer the same way.

**Sampling.** A request that names no value gets the front-end's defaults. DeepSeek's rules for this model apply on all three
routes: with thinking on, temperature is 1.0 and top_p at least 0.95, whatever the request names; with thinking off, top_p is
1.0 and the temperature is the request's (0 is greedy). A value the mode ignores is accepted, as DeepSeek's API accepts it. A
temperature outside 0 to 2, or a top_p outside (0, 1], is refused with 400; top_p 0 is an error, not greedy. A request without
an effort gets `high`. A temperature above 0 samples at max(T, 1e-5), as DeepSeek's reference sampler does.

**Log-probabilities.** On `/v1/chat/completions`, `logprobs: true` with `top_logprobs` 0 to 20 returns each answer token's in
`choices[].logprobs.content` and each reasoning token's in `logprobs.reasoning_content`. On `/v1/responses`,
`include: ["message.output_text.logprobs"]` or `top_logprobs` above 0 returns the answer's. They are taken after temperature and
before top-k and top-p. Tool-call tokens and `</think>` have none.

**Images and video.** URLs, base64 data URLs and inline `file_data` in user, system and tool messages and in a Responses
`function_call_output`. Limits are DeepSeek's:

| Limit | Value |
|---|---|
| Images a request (video frames included) | 600 |
| Pixels a side | 8,192; 4,096 when a request has 15 or more images |
| Size | 32 MiB an image, 64 MiB of images a request, a 48 MiB JSON body (`--max-body-mb`) |
| URL | 8,192 characters, downloaded within 60 s |
| Formats | JPEG, PNG, GIF, WebP, detected by content. `detail: low` downscales to fit 512 x 512. |
| Video (`video_url`) | Sampled to up to 32 frames (`max_frames` 1 to 100), each at most 768 x 768 with its timestamp, within 60 s; 128 MiB a clip. Audio is ignored. |
| Image rows a request | `--max-image-rows` (614,400: 600 images of 1,024 rows) |

An image over a limit is refused with 400 before the engine sees it. An image in an assistant message and a `file_id` are
refused with 400. In `count_tokens` an image counts as one token.

**Errors.** A request the engine will not run is answered as a client error or a wait, never as a 500, so clients do not resend
it unchanged:

| Status | When |
|---|---|
| 400 "prompt is too long: N tokens > M maximum" (`context_length_exceeded` on the OpenAI routes) | Past the allowed context, or more than the store can hold. |
| 400 `invalid_request_error` | A value out of range, or an image the encoder cannot take. |
| 401 | No key, or the wrong key. |
| 408 | An image upload that stalls for `--body-idle-s` (30) or runs under `--body-min-kib-s` (16 KiB/s). |
| 413 | A body over `--max-body-mb`, or a request whose images need more than the largest lease (`--lease-max-mib`, 1,434). |
| 503 with `Retry-After` | The engine is stopping or restarting past `--hold-s`, has no room for a larger window, or cannot lend image memory. |

A stream's headers wait up to a second for the engine's first answer, so an immediate refusal gets its own status; a later one
ends the open stream with the route's error event. A row whose logits are all non-finite ends its request with an error, and
the conversation is not kept. A web-search server tool in a request is dropped. Details:
[`docs/protocol.md`](docs/protocol.md#a-request-the-engine-will-not-run).

### Loop Repair

DeepSeek models sometimes repeat a sentence in their reasoning ("The final answer. The final answer. ..."). The loop guard
cancels such a reply. Loop Repair, on by default, turns a loop in the reasoning into an answer:

1. The engine's job is cancelled. What was streamed stays with the client.
2. A follow-up runs on the same conversation: the prompt, the reasoning the client received, then `</think>`, sampled at top_p
   1.0 with the rest of the reply's `max_tokens`. A client's seed becomes a fixed derived seed.
3. Its output reaches the client in the same response; usage counts both parts.
4. An answer that loops, or a loop after the reasoning ended, ends the reply. One repair a reply.
5. On the next turn the looped span is cut from that turn's reasoning before the model reads it (one sentence repeated at least
   8 times and making up at least 80 % of the rest of the turn). The client's copy is not touched.

The follow-up computes only `</think>` and the answer: a text request continues the conversation the engine holds; a request
with images carries its whole prompt. Every route, streamed or whole, seeded or not, and the `-ablit` name work the same way.
`--loop-repair off`, or the LOOP REPAIR switch in the dashboard's header (kept across restarts), turns it off. The dashboard shows
the counts (`repaired`, `still_looped`, `cleaned` in `/dashboard/api/v1/status`).

Measured on a recorded 749,363-token agent conversation whose reasoning looped (10 of its first loops, 10 trials each): ending
the reasoning there answered 100 of 100 at the first attempt, each with the tool result's numbers (continuing the looped
reasoning: 35 of 100; a written bridge sentence: 52 of 100). On the next turn, with the loop left in the history, 16-17 of 100
looped again; with it cut out, 0 of 100 (a turn that never looped: 1 of 100). Served, the same conversation drawn 64 times gave
no reply without an answer (10 of 64 with Loop Repair off); the guard fired 10 times and each repaired answer carried the tool
result's numbers. Each follow-up restarted from the engine's live state and computed one or two ids (58-63 ms at 749,363
tokens).

## Operating it

The installation runs as four systemd user units: `pico-engine` (rank 0, which starts ranks 1-3 through `pico-ctl.sh`) and
`pico-front` on rank 0, and `pico-media` and `pico-memlimit` on every Spark.

| To | Command |
|---|---|
| Start | `systemctl --user start pico-media pico-engine pico-front` |
| Stop the engine | `systemctl --user stop pico-engine` (the front-end holds new requests for `HOLD_S`) |
| Restart the engine | `systemctl --user restart pico-engine` (the cache file stays: conversations return from the SSDs) |
| Status | `~/dsgb10/bin/pico-ctl.sh status`, `curl -s http://127.0.0.1:8000/health` |
| Engine log | `journalctl --user -u pico-engine -f` |

Every start sets the GPU clock, copies the engine and its files to the workers, drops the page cache on every Spark and checks
free memory before the ranks start. A planned stop writes every conversation to the SSDs and syncs the files. `pico-engine`
restarts itself with a growing delay if rank 0 dies.

[`docs/operations.md`](docs/operations.md) covers upgrade (by hand with the engine serving, or with `deploy/setup.sh` with it
stopped) and rollback (three kept copies: the engine binary, `dsfront` and `pico.env`), where every log is, and what each engine log
line means and what to do about it.

**Without systemd.** `engine/server/service.sh start|stop|status|restart` runs the engine and front-end under a supervisor,
taking engine arguments from `DSGB10_ENGINE_ARGS`, front-end arguments from `DSGB10_FRONT_ARGS` and the key file from
`DSGB10_KEY_FILE`. It starts the engine with `--mode serve --disk-tag service`, does
not start the media worker and sets no GPU clock. It lends the ring to a waiting test job after `DSGB10_YIELD_IDLE_S` (600) seconds
without a request and holds requests meanwhile (`DSGB10_HOLD_S`, 600). Its header lists every setting. Use the units or
`service.sh` on a set of Sparks, never both. `engine/server/run4.sh` is a development launcher for a ring job.

### Dashboard

Open `http://<rank 0 address>:8000/dashboard` and enter the API key once; the browser keeps it until SIGN OUT. Every data route
takes the key, compared in constant time as `/v1` is. A front-end started without a key leaves the page open. The page shows:

- The decode (TG) and prefill (PP) rates, with charts of both and a CACHE chart: the share of prompt tokens found in memory, read
  from the SSDs, and of Engram rows found, each a running rate over the last 15 minutes, with the store's fill as a level.
- Ten engine tiles: FIRST TOKEN, TOKENS IN, TOKENS OUT, CACHE HITS, CONTEXT CACHE, CONVERSATIONS, LONGEST PAUSE, MAX CONTEXT,
  SSD CACHE and ENGRAM CACHE. Each hover says since when it counts.
- LINES, one row per line with its phase, rate and progress, and WAITING with the reason when a request waits for memory.
- NODE HEALTH, one row per Spark: memory (weights, work, store), temperatures, GPU, SSD wear, both rails, fans.
- ENGINE SETTINGS, applied at once and kept until the engine restarts: the interleaved-prefill controls, SSD CACHE SIZE, FORGET
  UNUSED AFTER and ENGRAM CACHE SIZE. In the header, SPEED PROFILE (the lossy MoE re-route, applied between two steps) and ALLOW
  4M CONTEXT.
- COOLING AND CLOCK (with `--fan-tool`): one fan profile for all four Sparks and the GPU clock limit.
- A light and a dark theme. The fonts are served by `dsfront` itself.

Reference: [`docs/dashboard.md`](docs/dashboard.md).

### Fans and GPU clock

The COOLING AND CLOCK box runs an external tool, `dgx-fan-fleet` from
[rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), with fixed arguments and no shell
(`status --json`, `set --json PROFILE`, `clock set --json LIMIT`).

- **Fans.** One profile for all four Sparks: Stock (the machine's own controller), Medium, Performance (the page's default), Max,
  or a held floor of 4,500, 6,300 or 9,000 RPM that rises with heat. No profile cools less than Stock. Each Spark's fan daemon
  applies the profile. A failure of the front-end, the tool or ssh leaves every fan as it was.
- **GPU clock.** 2,400, 2,200, 2,000 or 1,800 MHz on every Spark. Never unlocked: the page, the route and the helper all refuse
  it. The limit is set through [`ds41f-4xgx10-switchless/tools/gpu-clock`](ds41f-4xgx10-switchless/tools/gpu-clock) and lasts
  until the Spark reboots. `pico-ctl.sh` sets `GPU_CLOCK` at every start; `service.sh` sets none.

Neither changes the engine's settings. Commands and profiles: [`docs/operations.md`](docs/operations.md#fans-and-the-gpu-clock).

## How it works

Terms used below: a **line** is one session slot (`--slots`), holding a conversation's per-line state on the GPU between turns.
The **store** is the memory the engine takes at start for conversations: one pool of equal **chunks** (the engine's log calls
them `numbers`). A **piece** is one chunk's contents. **PP** (Prompt Processing) is prefill and **TG** (Token Generation) is
decode, in t/s.

### The memory store

The GB10 has one memory for the CPU and the GPU, so the weights, the conversations' caches, the images, the Engram row cache,
the front-end and the kernel's page cache all compete for it. The engine makes everything that is not weights into one store:
a pool of equal chunks of 2.78 MiB, made once at start and the same size on every Spark.

- **What lives in it:** every conversation's compressed KV and index keys (a list of chunks per conversation; forks share their
  base's chunks); restart points (two chunks each, three for the last); a running request's image rows; and whole groups of 64
  chunks (178 MiB) lent to the larger context windows, the Engram row cache, the image encoder's work area and the second set of
  prefill buffers. The start prints one line for each borrower.
- **Sizing.** `--pool-free-gib G` is a reservation made once at start. On every Spark the engine reads free memory, subtracts G
  and the cap of every component outside the store (its heap, the front-end, the media worker, request frames, token ids, the
  kernel's growth), and makes the store from the rest. The Spark with the least decides, rounded down to whole groups. With every
  component at its cap a Spark keeps G free; usually it keeps more. The start prints the table and refuses, with the reason, when
  the store cannot hold one conversation of the full window together with the Engram cache and the largest window. Nothing is
  counted or kept for images: an image request takes its memory as it comes and is refused (503) when the store cannot give it. `--pool-tokens N` sizes the store by positions instead.
- **Why it does not fragment.** Every allocation is one equal chunk, so any free chunk serves any request. A conversation's list
  maps positions to chunks anywhere in the pool, so it never needs contiguous space. Chunks are created and mapped before serving
  and never on the serving path, so captured CUDA graphs keep their addresses. Waste is at most one partly filled chunk per list.
- **Deterministic on every rank.** Rank 0 decides each change and sends the operations; every rank applies them in the same
  order. Decisions read only the allocator and the store's records, never timing, so all four ranks hold identical chunks.
- **Forks by reference.** A fork shares its base's chunks below its restart point and copies only the chunk that holds it. A fork
  of a 40K-token conversation and its base together hold about 60 % of the chunks two full copies would.
- **Watched while serving.** Each Spark reads its available memory every 10 seconds, never between two steps of a decoding run;
  rank 0 logs each new low under G. Every 10 minutes rank 0 prints each rank's heap, so two lines an hour apart show where memory
  went.

Reference: [`docs/store.md`](docs/store.md) (the sizing rule and its table of caps), [`docs/engine.md`](docs/engine.md#sessions-and-the-store)
(the chunk pool's layout, lists, forks, eviction).

### Requests that wait for memory

A request is **running** while it is in flight and not paused between turns; a queued long prompt is running from its
admission. Everything else in the store is cache.

- **Nothing running is taken from.** A request that needs memory only running requests hold waits. The log says so when the wait
  begins, when its reason changes and every 30 seconds; the dashboard shows WAITING with the reason. No wait has a limit, and
  waiting never ends a request.
- **Cache gives way in one order:** free chunks; stored conversations, least recently used first (a piece already on the SSDs
  frees its chunk at once); conversations on idle or paused lines; then, for a request's growth, a copy or a window, a window no
  request needs.
- **Reservations.** A request reserves its prompt plus `--grow-ahead` positions (131,072) of output, not every token it may
  generate. An output that reaches its reservation extends it at its next run, or waits like a paused request.
- **Standstills.** When every request holding memory waits to grow and nothing can be freed for 2 seconds, the engine parks the
  waiting request whose conversation holds the most chunks on the SSD, and the others go on. The parked request comes back, oldest
  first, when no request on a line waits to grow and the store holds its whole need; its output is the same as if it had never been
  parked. A single waiting request is never parked, and without an SSD tier requests wait.
- **A client that leaves** ends its request wherever it waits.

Measured with a store too small for four conversations of about 355K tokens to grow together (second turns reusing their first,
60,000 tokens each): 7 standstills, each parking one request for 0.6 to 0.8 s; every reply complete and equal to its run alone,
bit for bit; no request ended.

### Context to 4M

DeepSeek-V4.1-Flash uses YaRN rotary scaling with a factor of 16, which covers 1,048,576 positions. Keys are rotated before they
are cached, so a cache is valid for one factor only.

- **A factor per request.** A request runs at the smallest factor whose window holds it: 16 up to 1,048,576 positions, 32 up to
  2,097,152, 64 up to 4,194,304. The factor is part of every cache match. Requests of different factors decode in the same step,
  each row rotated by its own.
- **Recompute at a boundary.** A conversation whose next prompt does not fit its window is processed again from the start at the
  next factor. An output that reaches its window pauses, the conversation is processed again at the next factor, and decoding
  continues. Both give the same result as a cold start, bit for bit. An output past 4,194,304 ends with reason `context`.
- **Windows opened on demand.** The engine starts with what factor 16 needs, so a 4M start has the same store as a 1M start. The
  2M and 4M windows' graphs and buffers (about a GiB of graphs each) are created when a request first needs them, from groups the
  store lends, and given back when something needs the room.
- **Rotary values computed in the kernels** for factors 32 and 64, which saves tables of 0.5 and 1 GiB a rank.
- **`--extend on|off`** (the dashboard's ALLOW 4M CONTEXT switch) allows or refuses growth past 1M.

A crossing costs one PP pass over the whole conversation: about 115 s from 1M into 2M and about 256 s from 2M into 4M for one
conversation of real text (measured before prompts were processed 16,384 rows a pass). At or under 1M, outputs are bit-equal to a
1M-window build, PP is equal and the TG median differs by -0.6 %, inside the bench's spread. Reference:
[`docs/engine.md`](docs/engine.md#context-past-1m-a-yarn-factor-per-request).

### The SSD tier and crash recovery

Each Spark writes its own file on its own NVMe (`O_DIRECT`), sized to the smallest Spark's free space less 32 GiB and at most
`--disk-gib`. Every piece is stored as each Spark's own quarter.

- **Written in the background.** Quarter images are written on a second CUDA stream, never during a decoding run or between a
  prompt's pieces: at a request's end, at an admission, when idle, and for a request that lacks chunks. Each has a checksum.
- **The split cache** (`--kv-split tiered`, served). A conversation on no line and with no request in flight is marked: its
  pieces that are already on the SSD become ghosts, free chunks whose bytes are still intact. A ghost nobody took comes back with
  no read. A ghost something took is read back, each Spark reading its quarter and exchanging it (64 pieces in 28.7 to 29.4 ms on
  a test build). Memory holds a conversation whole or not at all; the four-fold saving is on the SSDs. `off` writes the images but
  marks nothing; `max` marks like `tiered`.
- **Read-back.** A conversation evicted and read back is bit-equal at its restart point. Four blocks are read at once (6.6 GB/s in a
  probe on one Spark, 3.7 one at a time).
- **The file is the cache.** It stays when the engine stops. A start scans every block's header (2.2 s for a full 512 GiB file) and
  takes each conversation's newest marker that is whole in all four files. A restart, a crash and a new build
  keep the conversations. Measured: after SIGKILL of rank 0 the engine served again in 49 s with all 51; after a kill under load
  and a start as another build, a 64K-token conversation answered in 0.215 s against 6.1 s cold, bit-equal.
- **Writes.** A planned stop writes every conversation and syncs the files. After a crash what was written and synced is there:
  files are synced every `--ssd-sync-ms` (5,000), sooner past `--ssd-sync-mib` (1,024) MiB written, and while nothing runs the
  conversations on idle lines are saved at most every `--ssd-flush-s` (30 s). A turn not yet written and synced is lost; the
  conversation restarts at the latest position that was.
- **What drops conversations.** A raised version number in the file's header (cache format or model results: all; image encoder:
  those holding images), `--cache-wipe` for one start, `--keep-days` (30), and a full file, oldest first (5 % is kept free,
  `--ssd-reserve-pct`). The weights are not looked at: after another checkpoint or abliteration file, start once with
  `--cache-wipe`. The size changes live from the dashboard.

Reference: [`docs/split.md`](docs/split.md), [`docs/engine.md`](docs/engine.md#the-disk-tier-piece-by-piece).

### Images and video

```
client --image_url / base64 / file_data / video_url--> dsfront --lease (kStage)--> engine rank 0 --> ranks 1-3
dsfront <--grant (kStaged)-- engine          media worker (every Spark, container, no model, no GPU)
engine --asks each image as its Prompt Processing nears it--> dsfront --> media worker --pixels--> engine
engine: encoder beside the decoders (8 of 48 SMs, lowest priority) --> rows, a quarter in each Spark's store
```

- **The media worker** on every Spark opens images and clips and turns them into pixels. It holds no model and uses no GPU, so
  image decoders and the video demuxer stay out of the engine's process. It runs in a container
  (`tools/vision/Dockerfile.media-worker`: Python, Pillow, numpy and PyAV pinned by hash, an unprivileged user).
- **The encoder** runs inside the engine, split over the four Sparks like the rest of the model, on a green context of 8 SMs
  (`--vit-beside-sms`) at the lowest priority. The other 40 SMs keep decoding, and the main path never waits on the encoder. With
  nobody decoding, images encode on every SM. Each Spark keeps a quarter (1,280 of 5,120 columns) of every image row.
- **Memory lent per request.** Before an image request is read, the front-end states what it needs and the engine lends it from
  the store, oldest request first. The request is admitted only on memory already held, so PP never waits for memory. The lease
  is given back when the request ends, however it ends. Each Spark's `pico-memlimit` helper raises its media worker's memory limit
  after the room is lent and lowers it before the room goes back. The encoder's work area (472 MiB a Spark) is taken at the first
  image request and given back when the last one ends.
- **Asked as it is reached.** The engine asks for each image as PP nears it and never stalls on one. An image not received
  within `--pull-timeout-s` (120) ends its request with an error.
- **Image conversations.** Images are keyed by content hash and position, so a later turn with the same images processes only its
  new text. Image conversations use the SSD tier and split cache like any other.
- **Turning it on.** Start the engine with `--vision-weights`; give `dsfront serve` `--media-addr`. Images run only in the
  settings they are tested in: a start with `--vision-weights` refuses (exit 78) without `--leases` or the memory helper, with a
  `--vit-beside-sms` that leaves too few SMs for decode, with `--kv-split off` or `max`, with `--exact`, with `DSGB10_WIDE` other
  than 128, or on a build other than the default 128 rows.

Measured through the API, the served settings:

- **600 different images in one request**, each with its own 4-digit code, colour and shape, one a sentence instead: the model read
  the codes of images 1, 2, 3, 150, 300, 451, 598, 599 and 600, found the sentence's image and word, and named the colour and
  shape of images 10, 333 and 590. The first question took 34.0 s (113,493 prompt tokens); the next two, with 112,640 of those
  tokens from the cache, 2.4 s and 4.2 s.
- **Cost to other users.** Four users decoding while 40 images arrive in six patterns, each beside a text request of the same
  length: in every pattern the tokens they lost stayed within what the text request cost plus the encoder's measured time, and
  their longest pause stayed under the text request's (472 ms against 485 ms with all 40 at once).
- **The image user.** 15.9 to 18.0 ms a token against 21.3 to 29.1 ms for the text request in the same batch; first token 1.1 to
  2.1 s after the request less the encoder's time, against 2.1 to 2.2 s for text.
- **Text alone** decodes as fast as without the feature: 124.6, 147.2, 194.9 and 264.2 t/s at 1, 2, 4 and 8 users, 528.0 at 32.
- **Exact.** Four users' replies with eight images encoded beside them equal their replies alone; a 600-image request's reply
  equals the reference build's; conversations with 1, 10 and 600 images come back from the split cache bit for bit.

Reference: [`docs/vision.md`](docs/vision.md), [`docs/media.md`](docs/media.md), [`docs/protocol.md`](docs/protocol.md).

### Long prompts

**Interleaved prefill.** Processing a prompt in one piece stops every decoding session for its whole duration: about 20 s for a
cold 200K-token prompt. Instead, a long prompt is processed in pieces between the decoders' steps:

- A piece is the largest multiple of 1,024 rows whose time plus one decode step fits `--interleave-gap-ms` (600): 5,120 rows
  beside one decoder, 4,096 beside 16. The decoders' step time is measured from the last run.
- After a piece of T ms the decoders get T x share / (100 - share) ms of decoding (`--interleave-share` 40), at most
  `--interleave-burst-max-ms` (1,000).
- Long prompts wait in a first-come queue holding no line and no memory. A queued prompt of at most `--interleave-push-rows`
  (131,072) rows starts beside the one being processed, so a 60K prompt does not wait behind a 300K one. At most two long prompts
  are processed at once: one pass already keeps the GPU busy (about 11,000 tokens a second).
- With nobody decoding, a prompt of at most `--interleave-whole-rows` (32,768) rows is processed whole; longer ones run back to
  back. Beside decoders, a lone prompt whose whole pass would exceed the gap is split into at least two pieces (a remainder of
  about 27K rows beside four sessions: their longest wait 0.66 s instead of 2.43 s, its own first token 4.3 s instead of 2.6 s).
  Prompts that arrive together share one budget between the decoders' steps: one that fits what is left is processed whole, one that
  does not as far as a piece fits, the fewest rows first. So the decoders' longest wait stays within the gap in a burst too, and a newcomer's
  reply is not paused for the others' prompts.
- All settings change live from the dashboard. `--no-interleave` turns it off.

Beside 16 decoders, a prompt of about 170K tokens got its first token 8.8 % sooner with the piece size following the measured step
(94.2 to 85.9 s), the decoders generated 4.9 % faster, and their longest silence was 0.54 to 0.57 s. Through the front-end with
four sessions generating code and a short prompt every 2 s, a cold prompt of about 170K, then about 785K tokens: the short prompts'
first token 0.6 / 0.84 s median, 1.08 / 1.79 s slowest; the long prompt's own first token 53.7 / 139.9 s. A prompt processed beside
decoders has the tokens and log-probabilities of its run alone. Reference and measurements:
[`docs/interleave.md`](docs/interleave.md).

**16,384 rows a pass.** The standing prefill buffers hold 8,192 rows. With `--prefill-rows-max 16384` the engine keeps a second,
complete set for 16,384 rows (23 groups, about 4,065 MiB a Spark) in memory the store lends, taken at start. It is the last
borrower to give way: it goes back only for a request that would otherwise wait for memory (an image request's lease or work
areas included: no room is kept aside for images), and is not asked for again for 60 s,
doubling up to 15 minutes if it keeps being sent back. A failed allocation on any Spark is undone on every Spark, and the engine
does not ask again for 300 s. Outputs are bit-equal at either pass size: with the set off, on, and on with the served settings, two
cold 150,000-token prompts of 200 tokens each equal the 8,192-row record (`bit_probe.py`). Measured against the same build without
it, one run each from a clean boot:

| | Without | With |
|---|---|---|
| Cold prompt, 28K to 1M tokens | | 9 to 10 % faster (1M: 9,357 to 10,276 t/s) |
| Cold prompt, 2.05M | 8,391 t/s | 9,112 t/s (+8.6 %) |
| Cold prompt, 4.15M | 7,005 t/s | 7,509 t/s (+7.2 %) |
| TG after 1M / 2.05M | 104.7 / 103.6 t/s | 105.5 / 105.0 t/s |
| TG after 4.15M | 103.6 t/s | 95.8 t/s |
| About 785K tokens beside 4 decoders, first token | 151.1 s | 139.9 s (7.4 % sooner) |
| About 170K tokens beside 4 decoders, first token | 51.0 s | 53.7 s (5.3 % later) |

### Batching and drafting

**Every user in the step.** A step holds up to 32 sessions and up to 128 rows (one row per session plus the drafts it verifies),
so with 32 lines every decoding request rides every step. Steps of 17 to 128 rows run through the prefill GEMMs when the cost
model says the drafts pay for it. When more requests decode than a step holds, or they differ in window, the request longest
without a token goes first and a turn ends on the clock, so no request goes longer than `--wait-bound-ms` (2,000) without a
token. With every session in the step the steady-state longest gap is 0.14 s at 24 users and 0.26 s at 32. Measurements of each
step size: [`docs/batching.md`](docs/batching.md#every-session-in-the-step).

**Drafting.** The engine verifies several tokens a step when it can guess them:

- **The model's draft heads** (DeepSeek's DSpark drafter), with a learned confidence network that estimates how likely each draft
  is to be accepted and so how many a step checks. A request decoding alone checks up to 7 drafts a step; code at one user decodes
  3.7 % faster for it, chat is unchanged.
- **Copy drafting.** Coding agents repeat text the conversation already holds. In an offline count over 40 recorded coding-agent
  sessions (4.68M output tokens; not shipped), 31.1 % of output tokens sat in runs of 8 or more that a copy of the conversation
  predicts. When the last 8 tokens appeared earlier, the tokens that followed are offered as up to 7 extra drafts. How many are
  checked starts from a built-in table of acceptance rates and then follows the engine's own counts, with a quick correction per
  conversation. The matcher runs on the GPU inside the step. `--copy-mib` (512) is its memory a rank.
- **Several users at once.** Drafts are added in order of expected accepted tokens per millisecond of added step time, and the rest
  are dropped.

Every draft is verified by the model, so greedy output is bit-equal with and without drafting, and sampled output keeps the model's
distribution. Measurements: [`docs/batching.md`](docs/batching.md#copy-drafting).

### Exact replies

A greedy request, or a sampled one with a seed, gets the same reply bit for bit however it is served. A seeded draw is keyed by
the seed and the position. The checks below are greedy, with every token's log-probability compared bit for bit.

| Case | How | Check |
|---|---|---|
| Beside other requests | Every row of a shared step of up to 128 rows is computed with the arithmetic of the 1-8-row kernels (the exactness settings above). Faster forms of the shared expert, the FP8 GEMVs and the MoE down projection make the exact step as fast as the plain one. | 17, 24 and 32 sessions alone, then together: every text equal, 0 differing positions; 16 sessions, three repeats: 48 of 48. On the build with steps of 64 rows, a 64-row step took 144.84 / 145.46 ms against the plain body's 148.50 / 148.86. |
| A kernel reading too early | A GEMV launched with programmatic dependent launch could read its predecessor's scales before the dependency wait. It reads with `ld.global.ca`, and `engine/tools/sass_pdl_check.py` fails any build where a kernel reads before its wait. | Runs on every build (target `sass_pdl_check`). |
| The same request sent again | `DSGB10_REUSE_EXACT=1`. | `serve_test.py --reuse-exact`. |
| A long prompt beside decoders | Processed in pieces between steps. | Tokens and log-probabilities equal its run alone, with cancels and image prompts. |
| Outgrowing a window | Processed again at the next factor, never re-rotated. | `factor_test.py`: equal to a cold start. |
| Back from the SSDs, a restart or a crash | The cache is written and read back as computed. | Bit-equal at the restart point; `kept_test.py`; after SIGKILL of rank 0. |
| Copy drafting and the store | Drafts are verified with the same kernels; the store changes where the cache lives, not its values. | Bit-equal with and without copy drafting, and to fixed per-line slot memory. |

The exact shared steps cost nothing measurable: 16 users 357 to 358 t/s against the plain body's 351 to 362. Each setting turns
off with `0` for comparison (the same on every Spark). With the exactness settings off, sessions decoding together do not
reproduce their runs alone: on the plain batch path, synthetic text differed in the last bits (largest log-probability difference
0.0032, token ids equal), and on real text a request alone and in a batch of three agreed until token 42 of 200, where a near tie
went the other way (log-probabilities differed by up to 0.36 before that).

**The lossy MoE re-route** (`DSGB10_OEA=4,12,9`, off as served, not recommended): in a step of 9 or more rows holding two or more
requests, each row keeps its top 4 experts and takes its other 2 from those the step already reads (among its top 12). Shared steps
read fewer weights, and a reply then depends on who shares its steps. A request alone is never re-routed. The dashboard's SPEED
PROFILE switch turns it on or off while serving, between two steps. Measured on the served build: 16 users +13.2 %, copies
+17.5 %, 32 users +15.6 % ([Measured results](#measured-results);
[`docs/batching.md`](docs/batching.md#the-lossy-moe-re-route)).

### Token ids kept once

The engine keeps each conversation's token ids. The front-end keeps only a table of cut points (byte offset, id count, a
128-bit hash; no text, no ids), sends the text after the last cut it can prove, and names the engine's epoch and count for the
rest. When they do not hold (the conversation was evicted or cut, or the engine restarted), the engine answers "prefix gone" and the
front-end sends the whole prompt once.

- Ids in host memory are capped by `--ids-host-mib` (1,024). Past it, the ids of idle conversations that are on the SSDs leave memory;
  they are read back from the SSD pieces, each checked, before use.
- The front-end's session table stores a mark every 32 tokens (8.7 B a token, measured live), capped by `--front-table-mib`.
- A four-turn conversation answers the same with and without the suffix protocol, turn by turn.

### The Engram row cache

The model's two Engram tables are n-gram embedding tables, sharded across the ranks and read from each rank's NVMe. A row cache
in host memory keeps recently used rows. Its memory is lent by the store in groups, so it never takes memory from what is left to
the host, and every Spark checks after a hand-over that the memory really moved. Its size changes live from the dashboard (2,032,
4,096 or 6,912 MiB) between `--engram-cache-min-mib` and `--engram-cache-max-mib` (16,384).

**The display reservation.** The GB10's firmware sets aside about 2 GiB of system memory for a display that a headless Spark never
uses. With `--engram-vram on` the engine maps that memory through a DRM dumb buffer on `/dev/dri/card0` and places the cache's first
slots there, up to 2,032 MiB. The CPU mapping is write-combined (reads are uncached), so only memory the CPU alone touches fits:
the cache's slot array. If any rank cannot open the card, all keep the cache in ordinary memory and say why; `require` stops
instead. Measured on four Sparks: PP and TG at 24K, 1M, 2M and 4M within 0.6 % of `off`, outputs bit-equal. With 2,032 MiB the
whole cache sits in the reservation and one group (178 MiB) leaves the store for it (start line "Engram cache 0 -> 2032 MiB: 1
groups (178 MiB) left the pool"; 134 MiB resident, 100 % in huge pages). Reference:
[`docs/engine.md`](docs/engine.md#the-engram-row-cache-in-the-display-reservation).

### Weights and kernels

The weights are the checkpoint's, converted without re-quantisation, one copy of each where possible:

- Gathered weights (the attention's `wq_a`, `wq_b`, `wkv`, `wo_a` and `wo_b`, the Engram `wkv`, the router gate) load straight into
  their slot of the gathered buffer (`DSGB10_ALIAS_CHECK=1` checks each slot's checksum after the load). This gives the store 0.75 GiB a rank.
- The embedding is cut by vocabulary over the four ranks: 0.98 GiB a rank. The rank files are format version 3; the engine refuses
  another version.
- The vision weights load without the loader's staging.

In total about 1.7 GiB a Spark goes to the store instead of duplicate weights. Outputs are bit-equal and the store's digests agree
on the four ranks.

The prefill MoE up kernel uses a producer/consumer design (one warp moves data, four compute), the decode attention prefetches the
next block's keys, the decode GEMVs fetch their second weight batch before the dependency wait, the MoE kernels expand each 32-bit
e2m1 weight word at once, and the certified head covers sampled rows. Every kernel change is checked bit for bit against its
reference kernel. Each change, its measurements and the commands to reproduce them: [`docs/kernel-trims.md`](docs/kernel-trims.md).

### Runtime abliteration

A published abliteration edits two weights of each layer, `attn.wo_b` and `ffn.shared_experts.w2`, as `W' = W - s Q Q^T W`. The
engine loads the edit (`--ablit FILE`; in this repository as `tools/ablit/ablit.bin`, made by `tools/ablit/make_ablit.py`) and
applies the same edit to those weights' outputs, `y' = y - s Q (Q^T y)`, only for requests to the `-ablit` name. The weights stay
the checkpoint's; a request for the plain name gets exactly the checkpoint's output, and both run in the same batch. The speeds in
[Measured results](#measured-results) were measured with the edit loaded and the plain model requested. Reference:
[`docs/ablit.md`](docs/ablit.md).

## Not supported

- **`previous_response_id`** on `/v1/responses` is ignored: the engine stores no responses. Send the whole conversation; the
  prompt cache reads the repeated part from memory.
- **`file_id`** (a Files API reference) is refused with 400. Send the image as base64 or a URL.
- **Web-search server tools** are dropped from the request; the model answers without them.
- **Audio.** Audio output is refused; the sound of a video is ignored.

## Repository layout

| Path | Contents |
|---|---|
| `ds41f-4xgx10-switchless/engine/` | The engine (C++/CUDA): `server/`, `model/`, `kernels/`, `comm/` (the RoCE ring), `vision/`, `engram/`, `weights/`. |
| `ds41f-4xgx10-switchless/frontend/` | `dsfront` (Rust): the APIs, the dashboard, the session table. |
| `ds41f-4xgx10-switchless/tools/` | The media worker (`vision/`), the abliteration file (`ablit/`), the confidence network (`stack4/`), `gpu-clock`, bench helpers. |
| `deploy/` | `setup.sh`, the settings and fleet file examples, the systemd units, `pico-ctl.sh`, `pico-memlimit`, `fabric-xfer`. |
| `docs/` | This repository's documents ([index](docs/README.md)). |
| `network/`, `NETWORK.md` | The switch and Spark network configuration. |
| `tools/bench/` | The benchmark client and the runs behind [Measured results](#measured-results). |

The folder name `ds41f-4xgx10-switchless` is the upstream's; "switchless" is its cabled-ring configuration, and the same engine runs
on a switch with `DSGB10_RING_DIRECT=2`, as served here. Engine and front-end paths in this README are relative to that folder;
`docs/`, `deploy/`, `network/` and `tools/bench/` are at the repository root. The upstream's design records are in
`ds41f-4xgx10-switchless/docs/` and describe that engine as it stood when each was written; where they differ from this README, this
README describes this repository. [`README-pico.md`](README-pico.md) is pico-dgx-ds4's README, for its own setup.

## Tests

Engine tests are in `engine/server/tests/` (GPU tests in Python, host tests in C++), `engine/model/tests/`,
`engine/kernels/tests/`, `engine/comm/tests/` and `engine/vision/tests/`; the front-end's run with `cargo test`; the media worker's
are in `tools/vision/`. `engine/server/tests/bit_probe.py` compares two builds or settings bit for bit on the decode path.
`docs/setup.md` has the post-install checks, and [`docs/tests.md`](docs/tests.md) lists every test and what it proves.

## Credits

- **[dsgx10](https://github.com/blaesus/dsgx10) by Andy Shu** (MIT): the engine, its kernels, the RoCE ring and the drafter.
- **[pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) by Pico (Patrick Moorhead)**: multi-user serving, the 1M
  context, the wide step, the disk tier and kept sessions, the confidence network, the certified head, the balanced
  reduce-scatter (`DSGB10_RING_RSBAL`), the prefill tuning (`DSGB10_PF_TUNE`), the reuse rule (`DSGB10_REUSE_EXACT`), the lossy
  MoE re-route (`DSGB10_OEA`) and the prompt-mirror rule behind `DSGB10_COPY_DELTA`, on top of dsgx10. See
  [`README-pico.md`](README-pico.md) for both and the ideas they drew on (DeepSeek's DSpark, Carryover Drafting, certhead,
  CSV-Decode, FR-Spec, TVP).
- **Pull requests #4 to #6 to pico-dgx-ds4 by [MiaAI-Lab](https://github.com/MiaAI-Lab)** (merged upstream): thinking options
  (`reasoning_effort` validated, `thinking: {"type": ...}` read, `--thinking` for a default of on), up to 100 images in one chat
  request, and video input through timestamped frame sampling.
- **bonellisystems**: the design of the prompt attention split by tokens (`DSGB10_PF_DP`) and the idea behind the L2 prefetch
  control (`DSGB10_L2PF_SKIP`).
- **xCreate**: the idea behind Loop Repair, from the Inferencer app's "Thinking Detection", "to stop thinking loops and gracefully
  continue the response" (Inferencer 2.2.2).
- **The coding agent pi** (MIT): its system prompt, tool definitions and tool texts in the agentic edit bench; `NOTICE` lists
  this and the other third-party material.
- **DeepSeek**: DeepSeek-V4.1-Flash and its DSpark drafter; reference code and chat encoding under MIT (see [`NOTICE`](NOTICE)).
- **[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) by DeepSeek** (MIT): the request conversion, prompt rendering
  and reply events of all three APIs; vendored with its encoding crate in `frontend/vendor/`.
- **[DeepSeek-V4.1-Flash-1214-abliterated](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated)** by mrfakename
  (MIT): the published abliteration edit (`abliteration-edit.npz`) that `tools/ablit/make_ablit.py` turns into `tools/ablit/ablit.bin`.
- **[dgx-spark-fan-control](https://github.com/christopherowen/dgx-spark-fan-control)** by christopherowen: the fan driver and
  daemon that apply the dashboard's fan profiles on each Spark (outside this repository); `dgx-fan-fleet` is from
  [rbb-dev/dgx-spark-fan-control](https://github.com/rbb-dev/dgx-spark-fan-control), built on it.

## License

MIT: [`LICENSE`](LICENSE), unchanged, and [`NOTICE`](NOTICE), which lists the third-party material, including the abliteration
file.
