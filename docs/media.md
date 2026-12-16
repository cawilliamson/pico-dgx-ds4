# Images and clips: the media worker and the engine's encoder

A chat request can carry images (`image_url` and `image` parts) and clips (`video_url`). This build reads them in a small
**media worker** that has no model and no GPU, sends their pixels to the engine in the request, and encodes them inside the
engine with the model's vision tower split over the four Sparks. [vision.md](vision.md) describes the whole path, the limits and the
measurements, and the alternative path (`--vision container`), where a separate encoder container (PyTorch) answers the rows. The user's view is in the [README](../README.md#images-and-video).

```
client --image_url / base64 / file_data / video_url--> dsfront --STAGE: the request's memory lease (protocol version 9)--> rank 0
                                                       dsfront <--STAGED granted: the store lent its memory-- rank 0
dsfront --PLAN, one call an image, under the lease, spread over the media workers (one a Spark)-->
                                                        <-- rows, hash, grid, size (the file checked) --
dsfront --final STAGE, then one request frame: prompt ids, spans, grids (flags 32 + 128) carrying the lease's id--> rank 0
rank 0 --PULL image k (the next two its read needs)--> dsfront --PIXELS call--> a media worker --padded pixels--> dsfront
dsfront --PIXELS image k--> rank 0 --> ranks 1-3
(an engine of version 7: one request frame with every image's pixels, flag 32, at most 100 images)
engine: encode (tower split over the ring) --> the image's rows written into the request's store chunks
prefill: rows injected at their span; span rows route with the image bias; Engram is dead on spans; decode is untouched
rank 0 --DONE, STAGED closed--> dsfront: the lease's memory goes back to the store; each worker's limit back to its idle line
```

## The media worker

`tools/vision/media_worker.py`: Python with Pillow, numpy and PyAV, no PyTorch, no GPU. It reads untrusted bytes, so image
parsers and the video demuxer stay out of the engine's process. It reads an image (`Image.open(...).convert("RGB")`), plans its
grid and pads it as the checkpoint's own `image_processor.py` does (the grid functions are ported from it), and answers the
image's rows, hash and grid with the padded image as bytes. The engine turns the bytes into the tower's patches through its
256-entry table, and `test_media_worker.py` holds those patches bit-equal to the reference's.

The container (`tools/vision/Dockerfile.media-worker`) is `python:3.12-slim` pinned by digest with Pillow, numpy and PyAV
pinned by version and hash, no runtime dependencies, running as an unprivileged user; its default command is
`--host 127.0.0.1 --port 18951 --max-images 600`. The script itself listens on port 18950 when given no `--port`, and the
container encoder ([vision.md](vision.md)) also uses 18950: run one at a time. The front-end's `--media-addr` example and the
container's default command use 18951. Images are served with the lease and each Spark's memory-limit helper (`--leases` and
`--memlimit-socket`, both defaults of `--mode serve`; a start with `--vision-weights` and either turned off is refused). The worker's
memory starts at its idle line (`--idle-mib` / `--media-idle-mib`, 128 MiB), the only line the engine keeps for it outside the store, and
grows only while image requests are in flight: each request's lease lends the worker W bytes, and the engine raises the container's
limit by what it lends before a call needs it, and lowers it after the request ends ([the memory lend](#the-memory-lend)).
DeepSeek's limits are never lowered to fit a smaller memory. One worker runs on every Spark: the front-end lists them in `--media-addr` and spreads a request's calls over them.

Build and run it as [setup.md](setup.md#8-the-media-worker) describes: `docker build -f Dockerfile.media-worker -t pico-media:<tag> .` in
`tools/vision`, then the `pico-media` unit (`deploy/pico-media.service`), which runs it with host networking, no GPU, a read-only root,
its memory and swap limit at `MEDIA_IDLE_MIB` (128) to start with (the memory-limit helper changes it while images are lent), its own
cgroup namespace (it reads its own `memory.max`), an OOM score of 1000 (under a system-wide shortage it goes first), `MEDIA_MAX_SIDE` (8192, a knob only), `MEDIA_CPUS` (1-4: away from the engine's pinned and busy cores),
`MEDIA_DECODES` PLAN decodes, `MEDIA_PIXEL_DECODES` PIXELS decodes and `MEDIA_FETCHES` downloads at once (`MEDIA_FETCHES_PER_REQUEST` of
them one request's), listening on `MEDIA_HOST`
(127.0.0.1; a Spark's rail A address for a worker the front-end reaches over the fabric, with `MEDIA_ALLOW` naming rank 0's fabric
addresses: any other peer's connection is closed unread), and the checkpoint's `inference/config.json` as its only mount. With every lane
full the worker can hold several GiB (idle + `--intake-mib` (160) of call bodies + `MEDIA_FETCHES` x 32 MiB of downloads +
(`MEDIA_DECODES` + `MEDIA_PIXEL_DECODES`) x one decode: 3,575 MiB measured with every lane full); that memory is lent per request,
each leased call charged to its lease. `service.sh` does not start the media worker.

Protocol (TCP): a request is `u32 len`, then JSON `{"plan": record, "max_side": N, "timeout_ms": T}`, `{"pixels": record, "max_side":
N, "timeout_ms": T}`, `{"images": [record, ...], "max_rows": N}`, `{"videos": [record, ...], "frame_budget": N}` or, under a lease, `{"fetch": record,
"timeout_ms": T}` (a URL's bytes only, no decode); a call under a lease also names it, `"lease": {"id": ..., "w": W}`, and its charge,
`"charge": C` ([the memory lend](#the-memory-lend)); a record is `{"url":
data-URL or http(s) URL}` or `{"data": base64}`, with `"detail": "low"` when the client asked for it. PLAN answers one frame `{"ok":
true, "image": {rows, hash, grid, bytes, width, height, ms}}` with, for an http(s) record, the fetched bytes (the front-end holds them
for the request's life and sends them back raw in PIXELS, the record `{"raw": n}` and n bytes after the JSON, so nothing is fetched
twice and nothing is base64'd again); it checks that the whole file decodes at the least cost its format allows (a PNG by
`Image.verify()` and an inflate of its image data, a JPEG by a draft at 1/8 of each side and a load, GIF and WebP by a full load), so a
broken file is answered 400 before the request reaches the engine. Only JPEG, PNG, GIF and WebP open (told from the content, as
DeepSeek), and a decoded image must be the size its header said. `detail: low` downscales the image to fit 512 x 512 (area
interpolation, deepseek-recipe's rounding) before the plan, and the detail is in the image's hash. PIXELS answers one image frame as
below, decoded whole from the bytes. The calls are stateless: any worker answers any call.

The lanes: a PLAN's URL is downloaded on one of `--fetches` slots (16, at most `--fetches-per-request` of them one request's), never in a
decode slot (the slot is held with its bytes until they are sent; the front-end took room for them before it sent the call and reads
them at once; a reader that stalls is cut at the call's bound, --max-call-s for the whole send and TCP_USER_TIMEOUT for a peer gone); PLAN decodes on `--decodes` slots (3); PIXELS calls have a
lane of their own, `--pixel-decodes` wide (2), which PLAN never takes, so the engine's pulls never wait behind other requests' PLANs; the
PLAN lane's bodies wait in their sender past `--intake-mib`. Every lane, and the intake, is shared fairly between requests (each call
names its request first, `{"req": N, ...}`): a free slot goes to the waiting call whose request holds the fewest of that lane, then whose
request was served least recently, then the longest waiting; one request never holds every decode slot, and the calls that hold one for
long (a whole request's images, a video) hold all but one together. One request's images never hold up another request's: a flood of
slow URLs takes its own share of the downloads, and with two PIXELS decodes another request's pull never waits behind one request's
decode.

**A stated limit: fairness is per request, not per user.** The lanes are keyed by the request the front-end names; the front-end has no
user identity (the gateway's traffic shares one engine key), so a user with k requests in parallel holds k shares of every lane: eight
parallel requests of URL images take all 16 download slots (2 each), and two take two of the three decode slots between them. Another
user's call then waits its fair turn behind them (fewest held first, so never behind a whole flood), but no per-user share is kept. When
the gateway passes a user header, the front-end can key the lanes by it instead. Every call has a deadline, the `timeout_ms` the front-end gives it (at most `--max-call-s`, 90): past it, or with its
client gone, the call is dropped before its decode, and no socket operation of its connection waits longer than `--max-call-s`. A URL's
download takes at most DeepSeek's 60 s (`--fetch-timeout-s`), whole: a watch shuts its sockets at the 60 s (or the call's deadline, or
once its client has gone) whatever it is doing, connecting, TLS, the status line, the headers, the body or a redirect, so a host that
drips its headers a byte at a time holds the slot no longer; the name's lookup is inside that time too, and a redirect's earlier
connection ends when the redirect is taken. A URL, and every redirect's, is at most 8,192 characters.
`{"ping": 1}` is answered `{"ok": true}` at once by the connection's own thread, before any lane or the intake: the front-end's way to
tell a busy worker (its long calls run on) from a hung one. A call whose JSON does not parse, or that fails before its raw part is read,
is answered with its error and its connection closed: the write side is shut (the client reads the answer, then the end), what the client
still sends is read and thrown away, at most `--linger-bytes` and for `--linger-s`, and only then is the socket closed, since a socket
closed with input unread is reset, and a client whose stack drops an answer it has not read when it sees a reset never reads it. A URL whose host the worker cannot connect to (its name does not resolve there, the connection is refused or
unroutable, the connect times out) is answered with `"code": "unreachable"`, and the front-end asks the next worker; once connected,
any failure (an HTTP error, a slow or cut body, a body over 32 MiB, bytes that are no image) is final, and when no worker reaches the
host the client gets the last worker's answer (400). The response of an images call is a run
of frames, each `u32 len, JSON, u64 len, bytes`: for images one frame per image in order (`{"ok": true, "image": {rows, hash,
grid, ms, bytes}}` and the padded `u8 [n_vit_h x 14][n_vit_w x 14][3]`), then an end frame `{"ok": true, "images": n}`; an
error frame (`{"ok": false, "error", "code"}`) ends the response at any image and the images before it are dropped, so neither
side holds a request's images twice. The worker holds each thing once: a request's body is read into one buffer, a clip goes
to a file and the frame process opens it, an image is padded and sent before the next is read, and one lock covers a request
from its length to the end of its response.

| Option | Default | |
|---|---|---|
| `--host`, `--port` | 127.0.0.1, 18950 | where it listens |
| `--model DIR` | /model | only `inference/config.json` is read |
| `--max-images N` | 600 | images (and frames) a request (DeepSeek's limit) |
| `--decodes N` | 3 | PLAN (and whole-request and video) calls decoded at once; one request holds two at most |
| `--pixel-decodes N` | 2 | PIXELS calls decoded at once, a lane PLAN never takes |
| `--fetches N` | 16 | URL downloads at once, outside the decode lanes |
| `--fetches-per-request N` | 2 | the most of them one request holds |
| `--intake-mib N` | 160 | the PLAN lane's call bodies held at once (at least one `--max-request-bytes`) |
| `--max-call-s S` | 90 | the most a call's deadline may be (the front-end's `timeout_ms` is used when lower) |
| `--fetch-timeout-s S` | 60 | one URL's whole download (DeepSeek's) |
| `--allow LIST` | (any, loopback only) | the peers answered, comma separated: rank 0's fabric addresses on a worker that listens on the fabric; a worker whose `--host` is not loopback does not start without it |
| `--max-rows N` | 40,000 | rows (image tokens) of all a request's images; `dsfront` sends its own cap and the lower applies |
| `--max-bytes N` | 32 MiB | one fetched image |
| `--max-request-bytes N` | 72 MiB | one request frame; a larger one is read and thrown away in pieces and answered with an error |
| `--linger-bytes N`, `--linger-s S` | 64 MiB, 5 | what a client may still send to a connection the worker closes after an answer, read and thrown away, and for how long, before the socket is closed |
| `--max-side N` | 8,192 | the longest side, read from the header before anything is decoded; a call's `max_side` lowers it (4,096 for a request of 15 or more images: DeepSeek's rule; an images call counts its own) |
| `--max-video-bytes N` | 128 MiB | one clip |
| `--video-timeout-s S` | 60 | the frame process's time |

Public http(s) addresses only (no fetch into the local network); nested media protocols are disabled. Clips are sampled to
up to 32 frames (`max_frames` 1 to 100 in the part), uniformly from the start through the end, each frame at most 768x768
with its timestamp and the clip's duration, in a separate process. A request's clips give at most 100 frames; frames and stills
share the limit of 600 per request (100 with an engine of version 7, so 80 images leave a clip 20 frames) and the engine's row cap. Audio is ignored.

## The front-end

`dsfront serve --media-addr HOST:PORT[,HOST:PORT...]` (`--vision engine` is the default): with an engine of protocol version 9 that
leases (its `CAPS` name a largest lease) each image request runs under its memory lease ([the memory lend](#the-memory-lend)); with one
of version 8 or 9 each image is PLANned on the least busy worker and the engine pulls its pixels as it reaches it ([protocol.md](protocol.md#a-request-whose-images-are-pulled));
a worker that cannot be connected to, or answers nothing to anyone for 10 s and then no ping, is hung: the call goes to the next worker
and the hung one is skipped and tried last for 10 s (its first call after that is a probe); one that answers others, or the ping, is alive
and its call waits its whole time, never sent again (a 60 s download, a clip); an answer is final. A worker whose connection ended before
it answered (it died, or closed the connection) is not a slow one: it gets no call until it answers a ping (sent every 0.5 s), and the call
goes to one other worker at most, the calls a worker's end cut one at a time (so an image that only shared a worker with a bad one is served). When that one ends too, the image is what ends workers: the request is answered 400 naming it ("cannot
read image 2: it ended two media workers while they read it, so it is refused for 10 minutes"), and the image (by its content: the SHA-256
of its text or of the bytes that were fetched) is refused with the same answer, without a call, for 10 minutes; the list keeps 1,024
images, the refusal that runs out first leaving when it is full. A call that ran out of time, a worker that hung, and an error a worker
answered are none of this. While every worker is up, each request
has at most two calls in flight on each worker, sent where it has the fewest (with workers down the up ones take the rest, bounded by
their own per-request lane shares), and a request's frames of
pixels go to the engine behind every waiting control frame (a text request's SUBMIT never queues behind pulled images). DeepSeek's
limits apply: 600 images a request (the engine's CAPS when lower), 8,192 pixels a side (4,096 at 15 images or more), 32 MiB an image and
64 MiB of images a request, a URL of at most 8,192 characters downloaded within 60 s, a body of at most 48 MiB, the engine's own image
rows (its `CAPS`); there is no row cap and no cap of rows in flight of the front-end's own on this path, and the engine's admission
decides when a request runs. While no engine is connected (a restart) a request takes the configured way (pulled, up to 600 images)
and waits at the gate like any request; once it passes, the engine's own version decides. Inline images are checked before the request's stream opens (their count, bytes, and sides from their
headers), so those refusals are the protocol's 400, never an error event in a 200. `detail: low` goes to the worker with its image; an
inline `file` block (`file_data`, a data URL) is an image like `image_url`; a `file_id` (the Files API, not served here) is answered 400
("file_id is not supported. Pass the image as a base64 data url instead.") on all three APIs; an Anthropic `base64` source needs its
`media_type` (`image/jpeg`, `image/png`, `image/gif` or `image/webp`); images go in user, system and tool messages, and an image in an
assistant message is answered 400 ("Image in assistant message is not supported"); Responses images in `function_call_output` and
`custom_tool_call_output` items are images too (`apply_patch` is the one custom tool Responses takes); usage counts an image's tokens
with the text's. Once rendered, the request keeps its images once (the records the workers read; recipe's conversation lets its copy go). With an engine of version 7 each request's pixels go in its frame, at most 100 images
and video frames, under `--max-image-rows` and the 400 MiB frame stage, and those whole requests hold their rows in flight under
`--max-image-rows-in-flight` (80,000: two full requests; one that does not fit waits for room, first come first served, and gives
its place up if its client leaves). Without
`--media-addr` and without `--vision`, image requests are refused; `--vision engine` given without `--media-addr` is an error. A
request that cannot run is answered 400 (DeepSeek's limits, a file that does not decode) or 413 (a whole request's pixels past the frame
stage, a body over its limit, a request whose images need more memory than the engine's largest lease) and never reaches the engine; one
whose lease the engine cannot lend now (the workers' limits could not be set) is answered 503. Such an answer (and any other sent before
the request's body was read) is followed by a lingering close: the front-end shuts its write side, reads what the client still sends and
throws it away, at most 64 MiB and for 5 s, and only then closes the socket; a socket closed with input unread is reset, and a client whose
stack drops an answer it has not read when it sees a reset never reads it. `--vision container --vision-addr HOST:PORT` is the alternative path, against a text-only engine (started without
`--vision-weights`): an engine with the vision weights refuses rows-form images. The encoder's kind is part of every image's
hash, so a session made under one encoder is never continued under the other.

| Option | Default | |
|---|---|---|
| `--max-image-rows N` | 40,000 | rows of all one request's images sent whole (an engine of version 7, or the container); not the engine's `--max-image-rows` |
| `--max-image-rows-in-flight N` | 80,000 | rows the requests in flight on the whole paths may hold together; past it a request waits for room (a pulled request is never counted) |
| `--max-body-mb N` | 48 | the JSON body (DeepSeek's 48 MiB) |

## The memory lend

On an engine that leases (protocol version 9, `--leases`), nothing is reserved for images while none is in flight. Each image request
borrows memory from the engine's store (its tenant 2, [store.md](store.md)) for itself alone, as a lease of three sizes
([protocol.md](protocol.md#a-request-under-a-memory-lease)): F, what dsfront holds for it on rank 0's Spark; E, rank 0's frames of its
pixels; W, what its calls may hold at once on each media worker. The lease is held to the request's end, then given back; the store's
groups go back at once (`linger_ms` is 0: nothing lingers for a next request).

- **When a request leases.** A body is scanned for image parts (an `image_url`, `input_image` or `video_url` key, or a `type` of an image
  or a clip) before it is parsed; a text request never takes a lease, and a data URL inside text is no image part. A body larger than
  the engine's window as text (its context x 6 bytes) is staged before it is read, at 4 x its length (a chunked upload once it passes
  that size, at 4 x `--max-body-mb`); any other body is read first and staged only when its scan finds an image part. The request waits
  for its grant before anything is read or sent; its client sees no error while it waits.
- **What it charges.** Every media worker call under the lease names it and its charge, an upper bound from the image's header by
  format (`frontend/src/charge.rs`; the worker's `charge_of` is the same rule, both held to `tools/vision/charge_cases.json`): a first
  look (PLAN) and a pixel call (PIXELS) of a PNG, JPEG (progressive or baseline), GIF or WebP, a fetch-only call (34 MiB) and a clip
  (234 MiB). The sides a header claims are checked against DeepSeek's before anything is charged for them. Each request has at most two
  calls in flight on each worker, so before a first look goes W grows to the sum of the two largest first looks the request has read
  the headers of so far (one look when it has one image): a large still WebP beside a small image asks for the two looks' sum, never
  twice its own. When that sum, with F and E, passes the engine's largest lease, W is what the lease has room for instead (the largest
  look at the least: one that does not fit alone is refused), and a first look that does not fit beside those in flight waits for them,
  so two large WebPs are served one after the other where they were refused. A WebP is charged 16 bytes a pixel and its file twice
  (Pillow's WebP plugin holds a second copy of it). F grows by 32 MiB for a URL image's download, then to what came. Asks made at once by one request's calls are computed
  and sent under one lock.
- **The final size**, right before the `SUBMIT`: F its records, its URL images' bytes and two pixel answers on their way, E the engine's
  pull window, W the two largest pixel charges (the engine pulls two images at once). A clip's call grows W to a clip's charge and F to
  its answer's size.
- **The worker** charges every call against its lease's W and its container's limit less its idle line, before it decodes anything; a
  call that does not fit is answered `over_lease` at once with its charge. The one wait: a call that would fit once the calls that are
  only sending their answers have given their charges back (the front-end sends its next call on the answer it has read, a moment before
  the worker's thread ends the call before it) waits for them, at most 5 s and never past its own deadline. A first look's claim is
  checked against the worker's own rule once the header is read. Before the `SUBMIT` the front-end grows W to that charge and sends the
  call again; after it the request ends with an error. The front-end calls an `over_lease` answer "a charge bug" only when the worker's
  charge is more than the call's claim; an answer that names the claim itself says the lease was full for the call just then. A lease's
  end is sent to every worker its calls reached (`{"lease": id, "end": true}`), and every 30 s each worker gets the leases open on the
  front-end (`{"leases": [ids]}`): it drops a record two lists running left out with nothing charged.
- **dsfront's own memory** for an image request is what F counts: the body's copies, the records, the downloads and two pixel answers
  on their way. Blocks of 1 MiB or more are their own
  mappings, given back to the system when freed; after an image request's lease ends, `malloc_trim` gives the free pages of every arena
  back (at most once every 2 s, off the request threads; a text request never calls it).
- **Refusals.** A lease past the engine's largest (`--lease-max-mib`, 1,434 MiB) is never asked for: the client gets 413. A lease the
  engine cannot lend now (the media workers' limits could not be set) is refused and the client gets 503. A refused lease has ended;
  nothing is submitted for it.
- **Both sides agree on the open leases**: every 5 s the front-end sends its list and the engine answers with its own; a lease either side
  left out of two lists running ends ([protocol.md](protocol.md#a-request-under-a-memory-lease)), so a lost frame never keeps memory lent.

## The memory-limit helper

`deploy/pico-memlimit/pico_memlimit.py`, run on every Spark as the user unit `deploy/pico-memlimit.service`, is the only process that
changes the media worker's container memory limit (through the Docker Engine API, on the container's fixed name) and, on rank 0's Spark,
dsfront's `MemoryHigh` (through `systemctl --user set-property --runtime`, never `MemoryMax`: the kernel slows and reclaims dsfront, it
never kills it). Each engine rank asks its own Spark's helper over a unix socket (`--memlimit-socket`, 0600) with exactly one line:
`set worker <bytes>`, `set front <bytes>` or `read`, answered with one line, `ok ...` or `err <reason>`. Values outside the config's
ranges, a worker limit below what the container holds (its cgroup's anon + shmem), and any other line are refused; every request has a
2 s timeout, so a hung dockerd holds nothing else. The engine raises a limit only after the store's groups it lends have left the
store, and lowers it before they come back; a grant waits until every rank's limit covers it. Its config (`deploy/pico-memlimit.json.example`; rank 0's with dsfront's range: `deploy/pico-memlimit.rank0.json.example`) names
the container, the unit and their ranges: the worker from its idle line (128 MiB) up, dsfront from its base (840 MiB) to 840 MiB + 2 x
the largest lease. Elsewhere a `set front` is answered `err no front here`. Its user is in the docker group, as the media worker's is.
At its start each engine rank brings its worker's limit to the idle line (waiting up to 30 s) before the store is sized.

## The request frame (flag 32, pixels)

After the prompt ids: `u32 n` (1 to 100); `n` spans (`start`, `rows`, `u64 hash`); `n` grids `u16 n_h, u16 n_w` (patches; the
array padded to 8 bytes); then each image's `588 x n_h x n_w` bytes of u8, each padded to 8 bytes. A span's rows are
`ceil(n_h / 3) x (ceil(n_w / 3) + 1) + 2`, at most 1,024; a grid is at most 9,216 patches. A frame is either pixels or rows
(`flag 8`, the container encoder's), never both; any other byte count is malformed and closes the connection. A well-formed frame the engine
will not run is answered with an error and the connection lives (a grid of 0 patches, more than 9,216 patches, rows that do not
match their grid). The layout and its checks are in `engine/server/pixels.h`.

## The engine's encoder

- **Weights.** `--vision-weights FILE` names each rank's own quarter of the tower (a quarter of every large matrix, 232.80 MiB a
  rank), cut by `dsw_convert --vision`; the ranks check that the four files are one set. They load before the store is sized
  and are counted among the lines outside the store.
- **The tower.** 32 blocks run split four ways over the ring, 131 in-place gathers an image: a bf16 tensor-core GEMM with fp32
  accumulation and one rounding, dense attention with an fp32 online softmax, 2-D rotary, rmsnorm, swiglu and gelu
  (`engine/vision`). Each rank writes the image's span rows straight into the request's chunks, so no row crosses the fabric.
  Rank 0 copies the image's pixels through a pinned staging buffer (6 MiB) and a gather brings the image to every rank.
- **The work area** is a tenant of the store ([store.md](store.md)): device memory, 472 MiB a rank (two image areas and the 16
  output slots). It is taken at the first image request and given back right after the last (`--leases`, on in `--mode serve`;
  `--no-leases` turns it off, and a start with images is then refused); an image request waits for it as it waits for its lease.
  It is taken whole or not at all, on all four ranks together; the start prints "vision work area: ... taken at the first image
  request (--leases)".
- **Two images at once.** Each image area is one image's from its first block to its last; a third image, of this request or
  another, waits for one of them to end, never for another request's
  whole Prompt Processing pass; a text request is never held.
- **Paced beside the decoders.** An encode unit is the longest run of whole images whose time fits the interleave gap
  (`--interleave-gap-ms`, 600) less one decode step while sessions decode, at least one image; an image longer than that goes in
  ranges of blocks. With nobody decoding every image is encoded back to back. The image rows' processing is paced the same way
  ([interleave.md](interleave.md)).
- **Which images, and when.** An image is encoded before the first row piece that reaches its span, in position order. Images
  whose spans end before the first position being processed are not encoded, and a resume whose restart moved back encodes what it now
  needs. A request's rows stay in the store until it ends.
- **The vote.** At an image's last block each rank sums its span's bytes and the four sums are compared in one host all-gather; a
  difference ends the request with an error and frees its rows.

## Measured

On four Dell Pro Max GB10, through the front-end's API, eight users decoding and one image request among them, medians of five
runs; "32 frames" is 32 frames of 768 x 768 sent in one request (12,224 rows). The builds and the ranges are in
[vision.md](vision.md#measured).

| | the encoder container, the rows processed in one run | the engine's encoder, the rows processed in pieces |
|---|---|---|
| one 768 x 768 image: time to first token | 0.737 s | 0.443 s |
| one image: the users' longest pause | 0.33 s | 0.51 s (inside the 600 ms gap) |
| 32 frames: time to first token | 12.56 s | 10.20 s |
| 32 frames: the users' longest pause | 2.01 s | 0.58 s |

With the container still encoding, processing the image rows in pieces (above) brought the users' longest pause during the 32 frames
from 2.01 s to 0.59 s and made the frames' first token later, 14.98 s against 12.56 s; encoding in the engine took that back
and more.

Timed by the engine itself, from a request's arrival at rank 0's socket (no front-end, no media worker), on the build that brought
the encoder in: no encode unit held the decoding users longer than the 600 ms gap (557 to 567 ms by the engine's clock, five
runs); the decoding users' client saw them silent for at most 672 to 696 ms in the same runs (the end of a decode run adds about
0.1 s). Every image the four
ranks encoded was byte-equal to the unsplit run (ranges, two flights, cancels, a resume past the image). On one Spark with the
engine stopped, a rank's share of the 32-block tower took 12.8 ms for a small image to 141.8 ms for a large one (1,521 to 9,189
patches, `bench_vit`).

On an earlier build that encoded with the container, the second turn of an image conversation took nearly all of its prompt from
cache and started in 0.25 s (the first turn, cold: 1.40 s; through the front-end).

## Tests

`engine/vision/tests` (`vit_test`: split against unsplit in bytes on four grids, with ten deliberately wrong builds that must
differ; `vit_ring_test`, `vit_gather_test`, `bench_vit`), `engine/server/tests` (`vit_engine_test.py`: bytes, ranges, two
flights, cancel, vote, resume; `vit_sched_test.cpp`, `pixels_test.cpp`, `pixel_client.py`, `image_store_test.py`),
`tools/vision` (`test_media_worker.py`, `test_video_frames.py`, `test_video_errors.py`, `test_encoder_limits.py`; against a
running endpoint `smoke_100.py`, `smoke_video.py`, `imgtest.py`).
