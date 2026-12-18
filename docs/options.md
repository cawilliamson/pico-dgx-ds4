# Options

Every option of the engine (`dsgb10_rank`), the front-end (`dsfront`), the deployment files and the build. The README's
[Configuration](../README.md#configuration) covers the served settings; this page is the full reference.
Paths are relative to `ds41f-4xgx10-switchless/` unless they start with `deploy/` or `docs/`.

## How defaults work

- **Two sets of defaults.** Every engine option has a bare default, set by the parser (`engine/server/main.cpp`, `struct Args`).
  `--mode serve` replaces some of them with the served values (`engine/server/served.h`): a serve start that names none of them
  runs the measured configuration. The tables below give both: **Served** is the value of a `--mode serve` start, **Bare** the
  value of every other mode.
- **A named setting wins.** A flag on the command line, or a variable in the start's environment or given with `--setenv`, keeps
  its own value. A served default never repeats a flag the start names.
- **Off values.** A served switch turns off with its off form: `--no-draft-head4`, `--no-draft-markov8`, `--no-leases`,
  `--memlimit-socket off`, `--kv-split off`, `--pscan off`, `--engram-vram off`, or `0` for a variable.
- **Exceptions to the served flags.** `--pool-free-gib` is not added when the start names `--pool-tokens`; `--prefill-rows-max`
  is not added when it names `--prefill-rows`; `--draft-head4` is not added beside `--draft-bf16`.
- **Test modes.** The golden checks and benchmarks take none of the served values unless the start says `--served`. Then they
  take every served variable and the flags that change the step graphs: `--engram-vram`, `--engram-cache-mib`, `--pscan`,
  `--draft-head4`, `--draft-markov8`. Rank 0's start line lists what `--served` added.
- **Bad values stop the start.** A value outside its range is refused with a line naming the option and the range; a mistyped
  value never runs as another one.
- **Settings that must match.** Every rank reads its own environment. The engine compares the settings that decide a step's rows,
  drafts and exchanges across the four ranks at start and stops, naming each rank's value, when they differ
  (`model/exact_rule.h` `kAgreeEnv`, and the copy, wide-step, sampling and ring checks). The tables mark them **every rank**.
- **File paths.** In `--weights`, `--vision-weights`, `--fleet`, `--memlimit-socket` and the fleet file's paths, a leading `~/` is
  the home directory and `{rank}` is the rank, so one argument names each rank's own file.

## Engine: serving options

### Files and the fleet

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--fleet FILE` | `fleet.conf` beside the binary | the same | The fleet file: the ring's devices and addresses, each rank's hostname, and default paths for the rank's files. |
| `--rank R` | from the hostname | the same | This box's rank, 0 to 3. Without it the rank is found by hostname in the fleet file. |
| `--weights FILE` | the fleet file's `RANK<r>_WEIGHTS` | the same | This rank's weight file (format version 3). |
| `--vision-weights FILE` | none | none | This rank's quarter of the image encoder (`dsw_convert --vision`). Without it the engine answers "this engine has no image encoder". |
| `--ablit FILE` | none | none | The runtime abliteration served under the `-ablit` name. Every rank reads the same file. |
| `--hashmap FILE`, `--shard1 FILE`, `--shard14 FILE` | from the fleet file | the same | The Engram hash map and this rank's two Engram shards. |
| `--draft-weights FILE` | none | none | The drafter's tensors from another rank file instead of `--weights`. |
| `--socket PATH` | `/tmp/dsgb10-engine.sock` (the units pass `~/dsgb10/run/engine.sock`) | the same | Rank 0's socket for the front-end. |
| `--mode MODE` | `serve` | `prefill` | `serve`, or one of the test modes below. |
| `--served` | | | A test mode takes the served settings ([How defaults work](#how-defaults-work)). |
| `--setenv NAME=VALUE` | | | Sets an environment variable on every rank before anything else. It wins over a served value. |

### Context and lines

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--max-ctx N` | 4194304 | 65536 | The largest window. 1M, 2M and 4M open on demand. |
| `--extend on\|off` | on | on | Allow growth past 1,048,576 positions. Off: longer prompts are refused and an output that reaches 1M ends with reason `context`. Live from the dashboard. |
| `--slots N` | 32 | 1 | Lines (session slots). 1 to 64. |
| `--big-slots B` | 0 | 0 | Lines `[0, B)` hold `--max-ctx`, the others `--max-ctx / 8`. 0: every line holds the whole context. |
| `--slot S` | | 0 | The slot a golden mode runs in. |
| `--window-idle-s S` | 0 | 0 | Free a 2M or 4M window after S seconds with no request of its factor. 0: only when the store needs the room. |
| `--snap-every N` | 1024 | 1024 | Positions between window bookmarks. |
| `--snap-all` | off | off | Keep every window bookmark (no thinning with distance from the end). |
| `--small-rows N` | 8 | 8 | A turn of at most N new positions runs as one decode step (0 to 8). |
| `--pscan off\|ext\|all` | all | off | The decode index scan split by positions over the four ranks: `ext` in the 2M and 4M windows, `all` in every window. A step of more than 16 rows scans whole. |

### The memory store

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--pool-free-gib G` | 6.3 | unset | Memory left to the host on every Spark at start, with every line outside the store at its cap ([store.md](store.md#the-sizing-rule)). |
| `--pool-tokens N` | unset | unset | Size the store to hold N positions instead (N x 5 / 16,384 chunks). |
| `--pool-pick smaller\|larger` | smaller | smaller | With both of the above, which store to take. |
| `--pool-slack-gib G` | 0.75 | 0.75 | The kernel's own growth, a line outside the store that nothing enforces. |
| `--front-mib N` | 840 | 0 | The front-end process's cap (rank 0). Give `dsfront serve` the same value. A `--pool-free-gib` start refuses 0. |
| `--front-now-mib N` | 0 | 0 | What the front-end holds at the read. 0: the whole cap comes off the store. |
| `--media-mib N` | 2048 | 2048 | The media worker's line outside the store when nothing lends it memory. |
| `--media-idle-mib N` | 128 | 128 | With `--leases` and the helper: the media worker's line between image requests; each request's share is lent. |
| `--encoder-mib N` | 1260 | 1260 | The encoder container's line outside the store (the container encoder only). |
| `--encoder-now-mib N` | 0 | 0 | What the encoder container holds at the read. |
| `--frame-stage-mib N` | 400 | 400 | The largest request frame. A larger frame is answered `too-large` unread. The line is twice this. |
| `--ids-host-mib N` | 1024 | 1024 | Token ids kept in memory on rank 0. Past it, the ids of idle conversations that are on the SSD leave memory; they are read back from the SSD pieces, each checked, before the conversation is used. |
| `--grow-ahead N` | 131072 | 131072 | Positions of output a request reserves past where it is (at least 64; at most its `max_tokens`). |
| `--copy-mib N` | 512 | 512 | Copy drafting's memory on every rank, counted by the store's sizing. |
| `--lend-null-mib N` | 0 | 0 | The measured spread of available memory, the tolerance of the hand-over proof when above 256 MiB (tests). |

### Images

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--leases`, `--no-leases` | on | off | Image memory lent from the store per request (protocol 9). Images need it. |
| `--memlimit-socket PATH\|off` | `~/dsgb10/run/pico-memlimit.sock` | none | This Spark's `pico-memlimit` helper, which raises the media worker's memory limit with each lease and lowers it after. Images need it. |
| `--lease-max-mib N` | 1434 | 1434 | The largest lease. A request that needs more is answered 413. |
| `--max-image-rows N` | 614400 | 614400 | The image rows of one request (600 images of 1,024 rows). |
| `--pull-timeout-s S` | 120 | 120 | A request whose asked image has not arrived for this long ends with an error. |
| `--vit-beside-sms N` | 8 | 8 | The encoder's SMs beside decode (the driver's granule is 8). 0 encodes in place, which a start with images refuses. |

A serve start with `--vision-weights` is refused (exit 78) without `--leases`, without the helper, with `--vit-beside-sms 0` or a
value that leaves decode too few SMs, with `--kv-split off` or `max`, with `--exact`, with `DSGB10_WIDE` other than 128, or on a
build other than 128 rows (`engine/server/lease.h`, `images_mode_ok` and `images_untested`).

### SSD tier, kept sessions and the split cache

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--disk-gib G` | 512 | 32 | The SSD tier's size at most. Each rank offers its free space less 32 GiB; all take the smallest. 0: no tier. A start that offers less than the existing cache files' size makes new files; the dashboard changes the size live. |
| `--disk-dir DIR` | the fleet file's `RANK<r>_SPILL` | the same | The tier's directory. |
| `--disk-tag T` | none (the units pass `service`) | none | Names the files `rank<r>.T.spill`, so runs of another tag never touch them. At most 32 of a-z, 0-9, `_`, `-`. |
| `--keep-gib G` | none | none | Accepted and ignored; a start that is given it says so. The cache file is always kept whole, and a planned stop (SIGTERM) writes every conversation to it and syncs it. |
| `--keep-days D` | 30 | 30 | Drop a conversation unused this long, while nothing runs (a start does not look at age). Live from the dashboard. |
| `--ssd-flush-s S` | 30 | 30 | While nothing runs and the store's images changed, the conversations on idle lines are saved to the store, and so written to the SSD, at most this often (at least 1 s). |
| `--ssd-sync-ms N` | 5000 | 5000 | The cache file is synced by a thread of its own every N ms when anything was written since the last sync. 0: the file is never synced by this thread (a planned stop still syncs it), and `--ssd-sync-mib` does nothing. What was written and synced survives a crash. |
| `--ssd-sync-mib N` | 1024 | 1024 | The file is also synced as soon as N MiB were written since the last sync; at most half the free-block reserve, so a small file syncs more often. 0: no bound by size. |
| `--ssd-reserve-pct P` | 5 | 5 | The tier keeps P percent (0 to 25) of its blocks free (at least 2,048 blocks, at most a quarter of the file): a take that would leave fewer first drops the least recently used conversation, so a freed block is written over only after a reserve of newer writes. Rank 0's value is every rank's. 0: none. |
| `--cache-wipe` | off | off | One start with a new, empty cache file on all four ranks (a new file set); the start says so in one line. Remove it after that start, or every start empties the cache. Needed once after another checkpoint or abliteration file: the cache does not look at them. |
| `--kv-split off\|tiered\|max` | tiered | off | `tiered` and `max` mark a conversation that is on no line and has no request in flight, so its pieces already on the SSD become free chunks with intact bytes. `off` marks nothing. `cache` is read as `max`. |
| `--kv-split-budget P` | 16 | 16 | Blocks one idle imaging command writes (at least 3: the end marker of a conversation is 3 blocks of the disk tier, 2 without the draft module's windows; a lower value is raised and the start says so). |
| `--kv-split-after-s S` | 0 | 0 | The idle age before the idle engine images a conversation. |
| `--kv-split-high N`, `--kv-split-low N` | the larger of 256 MiB and 1/16 of the store; half of it | the same | Pace the split on an engine without the SSD tier. With the tier they set nothing. |
| `--kv-split-pass-ms N` | 50 | 50 | The longest a pass of split commands runs with requests in flight, at the highest pressure; down to a fifth as pressure falls; 250 ms with nothing in flight. |
| `--kv-join-pieces J` | 64 | 64 | Pieces one return command brings back. |
| `--kv-join-whole-ms M` | 250 | 250 | A return estimated at most M ms goes back to back; a longer one interleaves with the decoders. |

### Prompts and turns

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--prefill-rows N` | 8192 | 4096 | Rows a prefill pass takes on the standing buffers. |
| `--prefill-rows-max N` | 16384 | 0 | Rows a pass takes on the second set of buffers the store lends. 0, or equal to `--prefill-rows`: no second set. Serve only. |
| `--interleave`, `--no-interleave` | on | on | Process long prompts in pieces between decode steps. Off: every prompt whole. |
| `--interleave-whole-rows N` | 32768 | 32768 | With nobody decoding, a prompt of at most N rows to compute is processed whole. |
| `--interleave-gap-ms N` | 600 | 600 | The longest a decoder waits between steps; the piece size follows from it (at least 100). |
| `--interleave-rows N` | 0 | 0 | A fixed piece size instead (0: from the gap). |
| `--interleave-share P` | 40 | 40 | The decoders' share of the time, per cent (10 to 90). |
| `--interleave-burst-max-ms N` | 1000 | 1000 | One decode window at most (at least 50). |
| `--interleave-push-rows N` | 131072 | 131072 | A queued prompt of at most N rows starts beside the one being processed. 0: none. |
| `--wait-bound-ms N` | 2000 | 2000 | The longest a request goes without a token while others decode (0: no turns; otherwise at least 100). |
| `--slice N` | unset | unset | A test control: the older turn rule, turns of N tokens. |
| `--exact` | off | off | Every prompt processed whole and in place, for bit-level checks. Not with images. |
| `--ced` | on unless `--exact` (serve does not read the flag) | off | CED prefill for turns of at least 128 new positions. |

The interleave settings change live from the dashboard.

### Drafting

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--spec`, `--no-spec` | on | off | DSpark drafts. They change the speed, never the tokens. |
| `--draft-fp8`, `--draft-bf16` | FP8 | bf16 | The drafter's head GEMV on an FP8 copy of the vocabulary head (0.75 ms less a step). |
| `--draft-head4`, `--no-draft-head4` | on | off | That head as MXFP4. Not with `--draft-bf16`. |
| `--draft-markov8`, `--no-draft-markov8` | on | off | The drafter's Markov head as FP8. |
| `--spec-drafts N` | the draft pass's rows (`DSGB10_DRAFT_MAX`) | the same | The most drafts a step verifies. |
| `--spec-cost C1,dC,Cdraft` | 16.06,2.77,2.73 | the same | The one-session gate's prices in ms: a one-row step, each further row, the draft pass. |
| `--spec-thresh T` | from `--spec-cost` | the same | A fixed survival threshold instead. |
| `--spec-gate thresh\|ratio\|marginal` | thresh | thresh | The one-session gate's rule. |
| `--spec-row-ms a,b,c,d,e,f` | 21.10 to 38.70 | the same | The ms of a step verifying 0 to 5 drafts, for the `ratio` and `marginal` gates. |
| `--head-raw` | off | off | The vocabulary head's GEMVs on the bf16 head as loaded, not its exact coding (same bits). |
| `--no-l2pf` | off | off | No L2 weight prefetch in the decode step's idle windows (same bits). |

### Engram row cache

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--engram-cache-mib N` | 2032 | 4096 | The row cache's size at start. Live from the dashboard. |
| `--engram-cache-max-mib N` | 16384 | 16384 | The most it can grow to. |
| `--engram-cache-min-mib N` | the start size | the start size | The floor it gives way down to when the store is short. |
| `--engram-vram off\|on\|require` | on | off | Put the cache's first slots in the GB10's display reservation. `on` falls back to ordinary memory with a start line; `require` stops. The engine's user must own the card and no screen may be connected. |
| `--engram-vram-card PATH` | `/dev/dri/card0` | the same | The DRM device. |
| `--engram-vram-mib N` | 2032 | 2032 | The most it asks the card for. |
| `--engram-vram-sysfs DIR` | `/sys` | `/sys` | Where the card's display outputs are read (tests point it at a fake tree). |
| `--no-engram` | off | off | Run without the Engram tables. |

### Other

| Option | Served | Bare | What it does |
|---|---|---|---|
| `--node-stats-port N` | 9760 | 9760 | The dashboard's node sampler on this rank's first link address. 0: none. |
| `--step-timeout S` | 120 | 120 | Seconds a step may take before the rank stops. |
| `--threads N` | 4 | 4 | Host threads. |
| `--ring-cap BYTES` | 4194304 | 4194304 | The ring's collective buffer a rank. |
| `--profile-from-req N` | 0 | 0 | Request N's first command opens nsys's capture range on every rank. |

nsys's graph-node trace (`--cuda-graph-trace=node`) on an engine with 8 or more users generating has ended it with a GPU memory fault
(Xid 31). It has only been seen with the profiler attached. Do not trace an engine that is serving users.

Retired flags (`--slot-gib`, `--session-gib`, `--session-margin-gib`, `--no-vmm`) stop the start with a line naming
`--pool-free-gib` and `--pool-tokens`.

## Engine: test modes

`--mode prefill|tf|generate|bench|decode|batch|spectf` run the engine against golden data or synthetic inputs. Their options:

| Option | Mode | What it does |
|---|---|---|
| `--golden DIR` | all | The golden data. |
| `--chunk N`, `--inject`, `--inject-sub`, `--per-position` | prefill | Chunk size (1 to 8 rows); each layer fed the golden input; logits at every position. |
| `--prompt N`, `--k N`, `--limit N` | tf, spectf | Prompt length, rows a step (1 to 8), end position. |
| `--gen N`, `--temp T`, `--top-p P`, `--top-k K`, `--seed S`, `--loop` | generate, decode | Tokens to generate and sampling; `--loop` runs generation through the decode loop. |
| `--ctx N`, `--ctxs a,b`, `--steps N`, `--ks a,b`, `--bench-stride S`, `--bench-groups G,...` | bench, decode | Contexts, steps and rows a step for step-time measurement. |
| `--batch LIST`, `--batch-tf`, `--batch-rows G` | batch | Sessions decoding together, optionally teacher-forced. |
| `--big`, `--ahead N`, `--onset N`, `--graph-sweep`, `--no-graphs` | several | The prefill path for long prompts; queued steps; graph controls. |
| `--layers N`, `--first L`, `--quiet` | all | A subset of layers; less output. |
| `--profile`, `--profile-at N` | decode, big prefill | nsys capture range. |
| `--wave-probe MASK`, `--wave-probe-at POS` | big prefill | Time a layer's FFN beside a second attention (outputs are not the model's). |
| `--tree-probe FILE`, `--tree-sib N`, `--seq-list FILE`, `--route-file FILE`, `--props FILE`, `--route-every N`, `--chain-every N` | spectf, generate | Experiments on draft trees and prompt-lookup drafts. |
| `--bgraph-bodies N`, `--bgraph-noif`, `--bgraph-check` | batch | Diagnostics of the batch step graph. |

## Engine: environment settings

### Served settings

| Variable | Served | Unset | What it does |
|---|---|---|---|
| `DSGB10_COPY` | 1 | off | Copy drafting. Every rank. |
| `DSGB10_BUDGET` | 1 | off | A session may draft into the rows other sessions leave free. Every rank. |
| `DSGB10_DRAFT1` | 4 | off | Batch steps of this many sessions or more draft them in one pass. Every rank. |
| `DSGB10_DRAFT_MAX` | 7 | 5 | Block rows of a one-session draft pass (5 to 7). Every rank. |
| `DSGB10_DRAFT_DYN` | 4 | off | With `DRAFT_MAX` above 5: the long block runs only after a step that accepted at least this many drafts. Every rank. |
| `DSGB10_HEAD4_C1` | 1 | off | The 4-bit draft head serves one-user drafts only; batches use the FP8 copy. Every rank. |
| `DSGB10_CF_MLP` | a file | none | The confidence network (`tools/stack4/cfmlp_cml.bin`). A start whose file is missing or of the wrong size stops. Compared by content across ranks. |
| `DSGB10_CF_ALPHA` | 1.0 | 1.0 | Scales the one-session gate's threshold. Every rank. |
| `DSGB10_BATCH_CF` | 1 | off | The confidence network's survival in batch steps. Every rank. |
| `DSGB10_BATCH_TRIM`, `DSGB10_BATCH_TRIM_COST` | 1; 19,2.9 | off; 24,2.2 | Trim batch drafts within 16 rows by expected tokens per ms, at a step cost of a + b x rows ms. |
| `DSGB10_COPY_ROWS` | 64 | 8 | A request decoding alone that repeats text may verify up to 31 (`32`) or 63 (`64`) copy drafts in one exact step. 8, 32 or 64. Every rank. |
| `DSGB10_WIDE` | 128 | off (16 rows) | Steps of 17 to N rows run through the prefill GEMMs. At most the build's row limit. Every rank. |
| `DSGB10_WIDE_S` | 3 | 6 | The fewest sessions a step needs to take the wide rows. Every rank. |
| `DSGB10_WIDE_COST` | 15.5,3.33,57,1.1 | 26,2.1,56,1.6 | The wide step's cost model in ms: a + b a row up to 16 rows, c + d a row above. |
| `DSGB10_WIDE_SH` | 1 | off | Wide steps run the shared expert on the side stream. Same bits. |
| `DSGB10_WIDE_AR` | 2 | 0 | Wide steps all-reduce as reduce-scatter + all-gather; 2 gathers the FFN's sums in bf16. Same bits. Every rank. |
| `DSGB10_HEADG` | 2 | 1 | 1: a wide step's head in one read of its weights; 2: on rows normalised once; 0: 16-row groups. Same bits. |
| `DSGB10_NORM_EXACT` | 1 | 0 | A row's RMSNorm sums in the fused kernels' order in steps of 9 rows or more. Every rank. |
| `DSGB10_WIDE_EXACT` | 95 | 0 | Bit set of the families of a wide step computed with the 1-8-row arithmetic: 1 wq_a, wkv and wq_b; 2 wo_a and wo_b; 4 the gate; 8 the MoE; 16 the Engram GEMV; 64 through the row-group kernels. Every rank. |
| `DSGB10_WIDE_EXACT_MT` | 2 | 1 | wo_b's row-group kernel: tiles of 8 weight rows a warp. Same bits. |
| `DSGB10_WIDE_EXACT_SH` | 1 | follows `DSGB10_WIDE_SH` | With bits 8 and 64: the shared expert on the side stream. Same bits. |
| `DSGB10_WIDE_EXACT_RS` | 1 | 0 | With bit 64: the exact FP8 GEMVs on an activation tile with the slice-serial kernel. `2` chooses per site and step size. Same bits. |
| `DSK_MOE_DOWN` | 1 | 0 | With bits 8 and 64: the exact MoE down projection with a tile a warp and bulk copies. Same bits. |
| `DSGB10_DOWN_NCH` | 4 | 3 | The exact down kernel's form: 1 one bulk copy a unit, 3 three, 4 three with the up kernel's operand forms. Same bits. |
| `DSK_DOWN16` | 1 | 0 | Steps of 9 to 16 rows: the experts' down kernel with one warp a tile (`3`: another form). Same bits. |
| `DSK_DOWN128` | 7 | 4 | Steps of 97 to 128 rows: warps a block of the exact down kernel. Same bits. |
| `DSGB10_REUSE_EXACT` | 1 | off | A reused prompt's remainder of at most `--small-rows` positions takes the prefill path, so a regenerate equals the first reply bit for bit. |
| `DSGB10_CERT` | 1 | off | The certified LM head. Every rank. |
| `DSGB10_PF_DP` | 1 | off | PP passes of `DSGB10_PF_DP_ROWS` tokens or more (1,024) split attention by tokens over the ranks. Same bits. Holds 1,081 MiB more weights a rank, taken from the store. |
| `DSGB10_PF_TUNE` | hc,small,down | none | Prefill kernel shapes per row count: the hyper-connection split for passes of up to 344 rows a rank, small-row passes, and the column-group down kernel from 4,096 rows. Also `rs=N` (8) and `comb=N` (32), the blocks of the exchange kernels, and `hcr=R` (32), the rows a block of the whole hyper-connection kernel. `@FILE` reads the text from a file again whenever it changes. Same bits. |
| `DSGB10_RING_DIRECT` | 2 | 0 | 1: on one switch every rank writes to every other directly; 2: also merged. Set 0 on a cabled ring: the served settings put 2 in force when it is missing. |
| `DSGB10_RING_RSBAL` | 1 | 0 | The prefill reduce-scatter spreads each neighbour's share over the card's two PCIe functions. Every rank. |
| `DSGB10_MOVE_CHECK` | 1 | off | Each pair of chunks the store moves is summed on the device; a mismatch stops the rank. Costs time only inside a move. |

### Other settings

| Variable | Default | What it does |
|---|---|---|
| `DSGB10_OEA=K0,KP,MINROWS` | off | The lossy MoE re-route (`4,12,9`): in a step of MINROWS rows or more holding two or more requests, each row keeps its top K0 experts and takes the rest from those the step already reads among its top KP. Replies then depend on who shares a step. The dashboard's SPEED PROFILE switch turns it on and off between two steps. |
| `DSGB10_WIDE_OEA=K0,KP` | `DSGB10_OEA`'s | The re-route's pair for wide steps. |
| `DSGB10_RELAX=G`, `DSGB10_RELAX_P=P`, `DSGB10_RELAX_THRESH=T` | off | Lossy relaxed accepts for greedy one-session steps (a logit gap, a probability floor, a fixed survival threshold). Either of the first two turns the copy learner off. Every rank. |
| `DSGB10_GSAMPLE=0\|1\|2`, `DSGB10_GCOUPLE=Td,...`, `DSGB10_GCOUPLE_CF=A,B` | off | Sampled requests without a seed draw through the Gumbel-max sampler, and the drafter picks drafts with the request's own noise ([batching.md](batching.md#sampled-requests-the-gumbel-path-and-coupled-drafts)). Every rank. |
| `DSGB10_COPY_ADAPT=0\|1` | on with copy drafting | The copy learner. 0: the table alone decides. With a relaxed accept it is off; naming 1 beside one stops the start. |
| `DSGB10_COPY_TABLE=FILE` | the built-in table | A copy survival table: 4 lines of 7 numbers in (0, 1]. The same path on every rank. |
| `DSGB10_COPY_MIN=N` | 8 | The shortest match copy drafting uses. |
| `DSGB10_COPY_ENTER=N` | 32 | With `DSGB10_COPY_ROWS`: the match length (8 to 72) before the first long copy step. |
| `DSGB10_COPY_DELTA=1\|2` | off | A request's prompt goes to the ranks from the first position their copy may not hold. `2` audits it against the whole prompt. Rank 0's environment is enough. |
| `DSGB10_CF_TAIL=A,B` | 1,0 | The confidence of draft rows past 5: the head's logit scaled A c + B. Every rank. |
| `DSGB10_BATCH_CAL=a1,b1,...,a5,b5` | none | A per-depth calibration of the batch draft survival. Every rank. |
| `DSGB10_WIDE_PRICE=a,b,c,d` | off | Measured prices of the 112- and 128-row bodies against 96 rows, at 24 and at 32 sessions. |
| `DSGB10_WIDE_SMIN=S` | 0 | The trim of wide-step drafts drops drafts below this survival. |
| `DSGB10_NARROW_MOE=N` | 0 | Steps of N to 16 rows through the router and the wide experts' kernels (same bits). It bypasses `DSK_DOWN16`'s kernel; the two do not stack. |
| `DSGB10_GATE_SEP=1[,LO,HI]` | off | In steps of LO to HI rows (2 to 4), an empty kernel between the router gate and the MoE. Same bits. |
| `DSGB10_PF_DP_ROWS=N` | 1024 | The fewest tokens a PP pass needs for `DSGB10_PF_DP`. |
| `DSGB10_PF_OVL_FFN=1` | served: 1 (0: off) | In a prefill pass of 1,024 rows or more the FFN's all-gather travels on the comm stream under the gate, the router and the shared expert of the rank's own rows, then the routes' under the shared expert of the other rows, in place of the main stream standing at one gather. The same bits: each row's shared expert is the same kernel's, and the MoE then runs without its shared-expert phase. Every rank (a difference is refused at the start). |
| `DSGB10_PF_DEEPSELECT=N` | served: 1 (0: off) | The indexer's top 512 of a long prompt (a scan of 98,304 compressed positions or more, about 196K tokens) without writing the scores: 1 scores the blocks of positions in waves and keeps only those that can still reach the top 512 (a row's survivors outgrow their room only for ties and blocks of equal maxima: that row is selected exactly by a kernel of its own); 2 does it from 4,096 positions (for tests). The same positions and keys for every row, bit for bit. The candidates take the score buffer, as many rows at a time as it holds. Not for layer 20 (its pool) and not with scans of more than 16,777,216 positions. The ranks need not agree (nothing they exchange changes). A value outside 0 to 2 stops the start. |
| `DSGB10_PF_DWS=N` | 4096 | The prefill down kernel with a mover warp from N rows (0: never). Not used when `DSGB10_PF_TUNE` has `down`. |
| `DSGB10_PF_DOWN_CS=1` | served: 1 (0: off) | The prefill down kernel reads the coded scales (same bits). |
| `DSGB10_DRAFT1_GEMM=0` | on | In the one-pass batch draft, wq_b, wo_a and wo_b as GEMV calls too. |
| `DSGB10_DRAFT_HEAD4_BATCH=N` | served: 160 (0: off) | With `--draft-head4`: a batch draft pass of several sessions and at most N rows (N up to 160: 5 rows a session, 32 sessions) reads the 4-bit head once, as one GEMM, in place of the FP8 copy that batches read otherwise. The FP8 copy stays loaded (`DSGB10_HEAD4_C1`, the certified head). Only drafts change, never a reply. Set on every rank for a clean measurement; a value outside 0 to 160 stops the start. |
| `DSGB10_DRAFT_FP4=BITS` | 0 | The draft model's own dense weights also as 4-bit, made at the start from its FP8 ones: a sum of 1 (shared experts), 2 (wo_b), 4 (wo_a) and 8 (wq_b), 0 to 15. A batch pass of 2 or 3 sessions reads the 4-bit copies. A pass of one session (4 bits gain nothing there), a pass of 4 sessions or more (its GEMMs exist in FP8 only) and the certified head read the FP8 weights, which stay: the start prints what the copies cost (about 55 MiB a Spark with all four). The shared experts' copy is read by the 9..16-row MoE kernels (not with `DSK_SEL16=1`). Drafts from 4-bit weights are accepted a little less often: measure before keeping it. Only drafts change, never a reply. Set on every rank for a clean measurement; a value outside 0 to 15 stops the start. |
| `DSGB10_DRAFT_SPLITS=1` | served: 1 (0: off) | A batch draft pass of 48 rows or more (10 sessions or more) runs the attention in one split a row, with no merge pass, in place of 3 splits. Only drafts change, never a reply. Set on every rank for a clean measurement. |
| `DSGB10_RING_ACK_TIMEOUT=N` | 14 | The queue pairs' acknowledgement timeout exponent (1 to 31): a try waits 4.096 µs x 2^N (14: 67 ms, about 0.47 s for all seven tries). A link down longer than that with traffic in flight stops the engine. |
| `DSGB10_RING_REPAIR=1`, `DSGB10_RING_REPAIR_S=S`, `DSGB10_RING_REPAIR_QUIET_MS=N` | off; 90; 1000 | When a queue pair fails, the four ranks rebuild every queue pair and resend instead of stopping. Needs the direct ring and the ring statistics off. Every rank. |
| `DSGB10_LOG_DETAIL=1` | off in serve | A serving engine also prints per-request detail, the per-step timeline and the spill and split lines. Every other mode prints them. |
| `DSGB10_STORE_CHECK=1` | off | Print the store's digest after each window, state and reservation command; the four ranks' lines must agree. |
| `DSGB10_NO_GATHER_ALIAS=1`, `DSGB10_ALIAS_CHECK=1` | off | Keep separate copies of gathered weights, or check every slot's checksum in place. |
| `DSGB10_VMM_POISON=1` | off | Freed chunks are filled, so a stale read shows. |
| `DSGB10_CERT_SAMPLED=0` | on | With `DSGB10_CERT=1`, sampled rows keep the full head. |
| `DSGB10_CERT_BSCALE=S` | 1 | Widen the certified head's error bound (at least 1). |
| `DSGB10_L2PF_SKIP=LO-HI[:WINDOWS]` | unset | A measuring control: the L2 weight prefetch off in steps of LO to HI rows, in the windows listed (1 the FFN's all-reduce, 2 the attention's all-gather, 3 the attention, 4 its all-reduce). Same bits. |
| `DSK_PRE2=<mask>` | 3 | Decode GEMVs that fetch their second weight batch before the dependency wait: 1 wq_a + wkv, 2 the router gate. |
| `DSK_HIDE2=<mask>` | 10 | Weight loads behind the collectives: 2 wq_b on two MMA tiles a warp at 2 to 8 rows, 8 an L2 prefetch behind the draft pass's collectives. |
| `DSK_AMOE=0` | on | At one row, the MoE down kernel and the FFN's closing all-reduce keep their 8-row launches. |
| `DSK_MOE_UPF=0..3` | 3 | How the exact MoE's up kernel gives its MMAs their operands (3: the whole-word e2m1 expansion). Same bits. |
| `DSK_SEL16=1`, `DSK_DOWN_F2=1`, `DSK_DOWN_F3=1` | off | Other forms of the expert kernels, each with the served form's bits. |
| `DSK_RS_PASS=3\|4` | 3 | Groups a pass of the slice-serial FP8 kernel walks at 7 and 8 groups. |
| `DSK_PERSIST=N` | 1 | Calls of at most N rows take the persistent GEMV kernel. |
| `DSK_CARVEOUT=N` | off | The L1 carveout preference for the decode kernels. |

### Test controls

Each runs a comparison arm on one binary; none is for serving.

| Variable | What it does |
|---|---|
| `DSGB10_YARN_MIX=0` | One YaRN factor a run, the factors taking turns. |
| `DSGB10_SESS_MAX=N` | At most N entries in a run (the comparison with 16-entry steps). |
| `DSGB10_STEP_GROUPS=1\|2` | Force the groups a run of more than 16 entries steps in. |
| `DSGB10_NO_AHEAD=1` | No step queued behind the running one. |
| `DSGB10_PIECE_ONE_STEP=1` | Size a long prompt's pieces with one step (the older rule). |
| `DSGB10_BURST_GAP=0\|1\|2` | `1` is the default. Prompts that wait beside decoding sessions share one budget a gap instead of the burst rule's whole reads: one that fits what is left is read whole, one that does not as far as a piece fits, the fewest rows first. `2` also keeps a burst's members out of the decode runs until their wait reaches `--wait-bound-ms`, which pauses their replies for up to that long. |
| `DSGB10_RUN_EDGE=0\|1\|2\|3` | `3` (both bits) is the default, `0` neither. Bit 1: a unit of prompt work is charged the decoders' measured first step, plus the largest overrun of the last eight units, instead of a full step. Bit 2: the decoders' window between a reader's units is a count of steps the run ends itself, instead of milliseconds ended by the pause word. |
| `DSGB10_REST_UNITS=N` | The budget of the copy at a request's end. |
| `DSGB10_IMAGE_SCRATCH=1` | Make a piece's image through device scratch (the older path). |
| `DSGB10_MOE_QUEUE=0` | The experts of 2 to 16-row steps by fixed shares instead of the task queue. Same bits. |
| `DSGB10_MIX_SPLIT=0` | The FFN's mixes by a collective of their own instead of posted by the projection. |
| `DSGB10_FUSED16=1` | Restore the fused prologues of 9 to 16-row steps. Same bits. |
| `DSGB10_ACCEPT_ALL=1` | A batch step's accepts in one call at the start of each draft body. Same bytes. |
| `DSGB10_R16_EXACT=N` | The 9 to 16-row families as two groups of 8 rows. |
| `DSGB10_WIDE_EXACT_GQ=0\|2\|4 (+16)` | The exact row-group MoE's groups of 16 row slots a pass; +16 reads the raw scales. |
| `DSGB10_TF_SOLO=1`, `DSGB10_TF_SESSROWS` | Teacher-forced batch-mode controls. Never set in serve. |
| `DSGB10_PF_STALL=1` | The prefill's join clock ([ring.md](ring.md)). |

### Diagnostics and dumps

`DSGB10_COMM_STATS=S` (ring statistics every S seconds while there is traffic), `DSGB10_STORE_TRACE=DIR` (a trace of every store
operation, replayable on any machine), `DSGB10_ROUTE_DUMP`, `DSGB10_FEAT_DUMP=DIR` with `DSGB10_FEAT_RANK`, `DSGB10_TF_DUMP=FILE`,
`DSGB10_CF_DBG`.

### Development builds only (`-DDSGB10_DEV=ON`)

`DSGB10_STEP_LOG=FILE` (the step log), `DSGB10_MH_DUMP` with `DSGB10_MH_RANK` (the hidden-state dump), `DSGB10_CERT_CHECK` and
`DSGB10_CERT_FORCE` (the certified head checked against the full head), `DSGB10_CERT_LOG`, `DSGB10_FORCE_NTOP`. A serving build
carries none of their code.

### Fault-injection builds only (`-DDSGB10_TEST_FAULTS=ON`)

`DSGB10_LEND_FAIL`, `DSGB10_PFLOAN_FAIL`, `DSGB10_LOAN_GATE`, `DSGB10_VIT_FAIL`, `DSGB10_VIT_FREEZE`, `DSGB10_VIT_POISON`,
`DSGB10_VIT_DUMP`, `DSGB10_VIT_MIDTEST`, `DSGB10_VIT_BUDGET_MS`, `DSGB10_IMAGE_SLOW`, `DSGB10_PULL_STALL_MS`, `DSGB10_YIELD_WAITS`,
`DSGB10_JOIN_SHORT`, `DSGB10_JOIN_SHORT_MS`, `DSGB10_ALLOC_TOP`, `DSGB10_ALLOC_OUTSIDE`, `DSGB10_VACATE_BUSY`, `DSGB10_MOVE_FAULT`,
`DSGB10_ENGRAM_BREAK`, `DSGB10_IMAGES_ANY_MODE`. Each is read only by the tests that use it. `DSGB10_LEND_FAIL=rank:R,step:B|C|back|win
[,skip:N][,tenant:T][,count:C]` fails that rank's step of tenant T's changes at its occurrences N+1 to N+C (once by default;
`engine/model/lend_fault.h`).

## Build options

| CMake option | Default | What it does |
|---|---|---|
| `DSK_WIDE_ROWS` | 128 | The widest step's rows: 64, 96 or 128. Images run only on the 128-row build. The four ranks refuse to start if their builds differ. |
| `DSGB10_DEV` | OFF | Development instruments (above). |
| `DSGB10_TEST_FAULTS` | OFF | Fault injection (above). |
| `DSGB10_NVTX` | OFF | NVTX ranges per turn, chunk, layer and part, for nsys. |

The test `fork_test.py` also builds with `-DDSGB10_POOL_NOCOW` (no copy on write), which it must fail.

## Front-end: `dsfront serve`

The served values are the defaults (`frontend/src/served.rs`).

| Option | Default | What it does |
|---|---|---|
| `--listen ADDR:PORT` | 127.0.0.1:18890 | Where it listens. Repeat for more. `0.0.0.0` and `::` are refused. |
| `--api-key-file PATH` | none | `/v1` and the dashboard require this key (the file's content, trimmed). Without it requests are not authenticated, with a warning. |
| `--engine-socket PATH` | `/tmp/dsgb10-engine.sock` | Rank 0's socket. |
| `--tokenizer PATH` | `~/dsgb10/model/tokenizer.json` | The checkpoint's `tokenizer.json`. A file that cannot be read stops the start. |
| `--model-name NAME` | `deepseek-v4.1-flash-1214` | The served name; `NAME-ablit` is served beside it. On the default name the 1017 engine's `deepseek-v4.1-flash-1017` and `-1017-ablit` still answer as they did. |
| `--no-ablit-alias` | | Serve `NAME` only. |
| `--thinking`, `--no-thinking` | thinking on | Thinking for a request that does not say. The later of the two wins. |
| `--temperature T`, `--top-p P` | 1.0, 1.0 | Sampling defaults for a request that names none (temperature 0 to 2; top_p above 0 and at most 1). DeepSeek's rules apply: thinking on, temperature 1.0 and top_p at least 0.95; thinking off, top_p 1.0. |
| `--max-tokens N` | 1048576 | Default and cap for `max_tokens`. |
| `--front-mib N` | 840 | The memory the process may hold, read every 10 s. The same number as the engine's. 0: not watched. |
| `--front-table-mib N` | 0 | The session table's cap. 0 derives it from `--front-mib` (the cap divided by 1.1, less 107 MiB); with both 0, no limit. |
| `--table-file PATH` | none | The session table, saved while serving and at a stop, read back at start (hashes and counts, never text). |
| `--table-save-s S` | 30 | How often a changed table is saved. Needs `--table-file`. |
| `--table-days N` | 7 | How long an unused session is kept. Needs `--table-file`. |
| `--hold-s N` | 900 | While the engine is down, a request waits this long, then is answered 503 with `Retry-After: 60`. |
| `--admin-socket PATH` | none | Commands from `service.sh`: status, hold, release. |
| `--no-loop-guard` | | Do not stop repetition loops. |
| `--loop-repair on\|off` | on | End a looping reasoning and let the model answer. The dashboard's switch changes it live and keeps the choice beside `--table-file`. |
| `--no-prefix` | | Every request carries its whole prompt (protocol version 4). |
| `--tokenize-threads N` | 8 | Tokenizer threads. |
| `--dump-dir DIR` | none | Write each request, prompt and ids, and the output's ids, for debugging. |
| `--media-addr ADDR:PORT,...` | none | The media workers, rank 0's first. Without it image requests are refused. |
| `--vision engine\|container` | engine | Where images are encoded; `container` with `--vision-addr` is the older container encoder. |
| `--vision-addr ADDR:PORT` | none | The container encoder. |
| `--max-image-rows N` | 40000 | Image rows of one request sent whole to an engine of protocol version 7. |
| `--max-image-rows-in-flight N` | 80000 | Those whole requests together (at least `--max-image-rows`). |
| `--max-body-mb N` | 48 | The body limit (1 to 4096). A declared length over it is answered 413 before it is read. |
| `--body-idle-s N` | 30 | With image leases, a body that sends nothing this long is answered 408. |
| `--body-min-kib-s N` | 16 | A body slower than this over `--body-idle-s` is answered 408. |
| `--node-stats ADDR:PORT,...` | none | Each rank's node sampler, for the dashboard's node health table. |
| `--dashboard-host NAME` | none | A host name the dashboard answers to, besides its own addresses and localhost. Repeat for more. |
| `--fan-tool PATH` | none | The tool behind the COOLING AND CLOCK box (`dgx-fan-fleet`). Without it the box is absent. |

`--effort` and `--encoding` are retired: given, they are ignored with a warning line, so an older settings file still starts.

Other `dsfront` commands: `admin --socket PATH WORDS` (one command to a running front-end), `mock-engine` (a stand-in engine for
tests: `--socket`, `--delay-ms` 5, `--prefill-tps` 20000, `--max-context` 1048576, `--mock-version`), `mock-node-stats --port P
--rank R`, `tokcheck`, `enccheck [--encoding E]`, `tokenize`, `tokbench`. Every command that tokenises takes `--tokenizer PATH`.

## Deployment settings

### `~/dsgb10/pico.env` (from `deploy/pico.env.example`)

| Key | Example | What it does |
|---|---|---|
| `ENGINE_ARGS` | the four file paths | The engine's arguments on every rank, after the units' `--mode serve --socket ... --disk-tag service`. |
| `MIN_AVAIL_GIB` | 100 | Free memory each Spark needs after the cache drop, or the start stops. |
| `GPU_CLOCK` | 2200 | GPU clock limit set at every start: 2400, 2200, 2000 or 1800. |
| `PORT`, `LAN_ADDR` | 8000 | The front-end listens on loopback and `LAN_ADDR`, both on `PORT`. |
| `HOLD_S` | 900 | The front-end's `--hold-s`. |
| `FRONT_ARGS` | tokenizer, node stats, media workers, fan tool | More front-end arguments. |
| `MODEL_SNAPSHOT` | `~/dsgb10/model` | The checkpoint folder; the media worker mounts its `inference/config.json`. |
| `MEDIA_IMAGE` | `pico-media:<12 hex>` | The media worker's image. `setup.sh` tags it with its files' hash. |
| `MEDIA_IDLE_MIB`, `MEDIA_DECODES`, `MEDIA_PIXEL_DECODES`, `MEDIA_FETCHES`, `MEDIA_FETCHES_PER_REQUEST`, `MEDIA_CPUS`, `MEDIA_MAX_SIDE` | 128, 3, 2, 16, 2, 1-4, 8192 | The media worker's limits (defaults in `deploy/pico-media.service`). |
| `GPU_CLOCK_TOOL`, `GPU_CLOCK_STATE` | `~/dsgb10/bin/gpu-clock`, `~/dsgb10/run/gpu-clock-state` | The clock tool and its state file. Without the tool the start helper calls `nvidia-smi -lgc` itself and records nothing. |
| `DGX_FAN_NODES`, `DGX_FAN_CLOCK_TOOL`, `DGX_FAN_CLOCK_STATE` | the other Sparks; the same tool and file | The fan tool's targets and clock settings. |

Each Spark's `~/dsgb10/media.env` holds `MEDIA_HOST` and `MEDIA_ALLOW` (where its worker listens and whom it answers).

### `engine/server/service.sh`

| Variable | Default | What it does |
|---|---|---|
| `DSGB10_ENGINE_ARGS` | none | The engine's arguments after `--mode serve --socket ...`. None runs the served configuration. |
| `DSGB10_FRONT_ARGS` | none | More front-end arguments. |
| `DSGB10_KEY_FILE` | | The API key file. |
| `DSGB10_ADDR`, `DSGB10_PORT` | 127.0.0.1, 18893 | The front-end's addresses (never 0.0.0.0) and port. |
| `DSGB10_IMAGE_RESULTS` | on | `0`: no image's rows are stored in the SSD cache or read back from it, nothing is opened or started for them and a start recovers none (rank 0's value is every rank's; a test control; docs/vision.md "Stored image results"). |
| `DSGB10_HOLD_S` | 600 | The front-end's `--hold-s`. |
| `DSGB10_YIELD_IDLE_S` | 600 | Lend the ring to a waiting test job after this long without a request. |
| `MIN_AVAIL_GIB` | 100 | As in `pico.env`. |
| `DSGB10_BIN`, `DSGB10_FRONT_BIN` | the build's binaries | Copied at start, so a later build does not change a running service. |
| `FLEET` | | The fleet file. |

The script's header lists every setting.
