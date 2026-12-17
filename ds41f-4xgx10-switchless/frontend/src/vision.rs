//! Vision (docs/vision.md): the image encoder's client. The encoder (tools/vision/vision_encoder.py, the
//! checkpoint's own ViT + aligner) turns each image record of a request into its span's rows: bf16
//! [rows][5120] for `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]`. The prompt's
//! placeholder ids are expanded into that many image ids, and the rows go to the engine with the SUBMIT
//! (protocol FLAG_IMAGES). Text requests never come here.
//!
//! With `--vision engine` (`VisionKind::Engine`) the encoder runs in the engine: the media worker (tools/vision/media_worker.py,
//! `--media-addr`) answers each image's padded u8 pixels and grid instead of rows. An engine of protocol version 8 pulls them: the
//! front-end asks the workers to PLAN each image (its grid, rows, hash and size, the file checked), sends the SUBMIT with the spans
//! and grids only (FLAG_PIXELS | FLAG_PIXELS_PULL), and answers each of the engine's PULLs with that image's PIXELS from a worker
//! (`PulledImages`). An older engine gets every image's pixels in the SUBMIT (FLAG_PIXELS; the layout is engine/server/pixels.h's):
//! `encode_pixels` is that path's `encode`. The limits are DeepSeek's (api-docs.deepseek.com/guides/vision): 600 images a request,
//! 8,192 pixels a side (4,096 when a request has 15 or more images), 32 MiB an image and 64 MiB of images a request; the image rows a
//! request may take are the engine's own (its CAPS frame). An engine of version 7 and the encoder container keep their limits: 100
//! images a request, `--max-image-rows`.
//!
//! Wire format (TCP, loopback): request u32 len + JSON {"images": [record, ...]}; reply u32 len + JSON
//! {"ok", "error", "images": [{"rows", "hash", "grid", "ms", "bytes"}]}, then u64 len + the rows.
//! The request also carries "max_rows", the cap on the rows of all its images together, so that an
//! encoder that knows it stops early; the reply's JSON is checked against the cap here before any of
//! the rows are read.

use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// `<｜deepseek_image｜>`: the placeholder the chat encoding writes, and the id of every span position.
pub const IMAGE_TOKEN_ID: u32 = 129264;
pub const IMAGE_DIM: usize = 5120;
/// The encoder's JSON reply for images is a few hundred bytes per image.
const MAX_HEADER: usize = 16 << 20;
/// DeepSeek's API limit (api-docs.deepseek.com/guides/vision): the images (video frames included) one request may carry.
pub const MAX_IMAGES: usize = 600;
/// The images a whole frame carries: an engine of protocol version 7 and the encoder container (the engine's `kMaxFrameImages`).
pub const MAX_FRAME_IMAGES: usize = 100;
/// The frames the video clips of one request may give (ours: DeepSeek takes no video).
pub const MAX_CLIP_FRAMES: usize = 100;
pub const MAX_IMAGE_ROWS: usize = 1100;
/// DeepSeek's limits on an image: its longest side, and the side of a request of `MANY_IMAGES` or more; its bytes; a request's bytes.
pub const MAX_SIDE: u64 = 8192;
pub const MAX_SIDE_MANY: u64 = 4096;
pub const MANY_IMAGES: usize = 15;
pub const MAX_IMAGE_BYTES: usize = 32 << 20;
pub const MAX_REQUEST_IMAGE_BYTES: usize = 64 << 20;

/// The longest side an image of a request of `n_images` images may have (DeepSeek's rule).
pub fn side_limit(n_images: usize) -> u64 {
    if n_images >= MANY_IMAGES {
        MAX_SIDE_MANY
    } else {
        MAX_SIDE
    }
}
/// The default cap on the rows (image tokens) of all the images of one request sent whole (--max-image-rows: an engine of protocol
/// version 7, or the encoder container). An engine of version 8 says its own (CAPS), and the front-end has no cap of its own there.
/// Memory follows rows, not the number of images: a row is 10 KiB here (bf16 x 5120) and again in the
/// engine, so 100 full-size images (994 rows each) are ~1 GB per copy. 40,000 rows is what 100 images
/// of ~380 rows, or 40 full-size ones, take.
pub const DEFAULT_MAX_IMAGE_ROWS: usize = 40_000;
/// What a whole frame has room for; --max-image-rows cannot be raised past it.
pub const MAX_TOTAL_IMAGE_ROWS: usize = MAX_FRAME_IMAGES * MAX_IMAGE_ROWS;

/// Where the images are encoded (--vision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionKind {
    /// The rollback: the encoder container (--vision-addr) answers rows; the SUBMIT carries rows (FLAG_IMAGES).
    Container,
    /// The default: the engine encodes; the media worker (--media-addr) answers padded pixels and the SUBMIT carries them (FLAG_PIXELS).
    Engine,
}

impl VisionKind {
    pub fn parse(s: &str) -> Option<VisionKind> {
        match s {
            "container" => Some(VisionKind::Container),
            "engine" => Some(VisionKind::Engine),
            _ => None,
        }
    }
}

/// Mixed into the hash of every image the engine encodes. The engine's rows and the container's differ in the last bits, so a
/// session made under one is no candidate under the other: the hash is part of what a session must match (session.rs).
/// The container's hash is sent as the encoder made it.
pub const ENGINE_ENCODER_KIND: u64 = 0x7069_7865_6c73_0001;

/// A pixel part's limits: the engine's own (pixels.h: `kMaxRows`, `vit::kMaxPatches`, `kPatchK`) and the frame stage it reads a
/// request's frame into (--frame-stage-mib, 400 MiB by default).
pub const MAX_PIXEL_ROWS: usize = 1024;
pub const MAX_PATCHES: usize = 9216;
pub const PATCH_BYTES: usize = 588;
pub const MAX_PIXEL_PART: usize = 400 << 20;

/// The images (video frames included) a request may carry on its path: with the CAPS of an engine that pulls, the engine's own number
/// up to DeepSeek's 600; without (an engine of version 7, the encoder container), the whole frame's 100.
pub fn image_limit(caps: Option<crate::protocol::Caps>) -> usize {
    caps.map_or(MAX_FRAME_IMAGES, |c| (c.max_images as usize).min(MAX_IMAGES))
}

/// An image's span rows for a grid of `n_h` x `n_w` patches: the aligner merges 3 x 3 patches; IMAGE_START and IMAGE_END and one
/// IMAGE_NEW_LINE per grid row (pixels.h `rows_of`).
pub fn rows_of_grid(n_h: u64, n_w: u64) -> u64 {
    let (lh, lw) = (n_h.div_ceil(3), n_w.div_ceil(3));
    lh * (lw + 1) + 2
}

/// A multiple of 8 at or above `n`: the padding of the pixel part's arrays and images.
pub fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

/// Whether an error of the image path is a size of ours the request may not have (answered 413): a whole request's pixel part over
/// the frame stage or the engine's largest lease, and the media worker's pixel limit of old. DeepSeek's own limits (32 MiB an image, 64 MiB of
/// images a request, the sides) are 400 invalid_request_error wherever they are found (DeepSeek names no other status for them).
pub fn is_too_large(e: &str) -> bool {
    // a request over the engine's largest lease is "Request Too Large" too (DeepSeek's 413; the engine says 413 for it)
    (e.contains("exceeds limit of") && e.contains("pixels")) || e.starts_with("at most ") && (e.contains("MiB of image pixels") || e.contains("MiB of image memory"))
}

/// The bytes of one image row held in memory (bf16 x IMAGE_DIM).
pub const IMAGE_ROW_BYTES: usize = IMAGE_DIM * 2;

/// The default for --max-image-rows-in-flight: two requests at the default whole-request cap (more wait for room).
pub const DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT: usize = 2 * DEFAULT_MAX_IMAGE_ROWS;

/// The most rows `n_images` images sent whole can take, before the encoder or worker has said what they do take: MAX_IMAGE_ROWS each,
/// and no more than the request cap (over it the request is refused anyway).
pub fn rows_estimate(n_images: usize, max_rows: usize) -> usize {
    (n_images * MAX_IMAGE_ROWS).min(max_rows.min(MAX_TOTAL_IMAGE_ROWS))
}

/// The image rows held by the requests in flight on the whole-frame paths (an engine of protocol version 7, the encoder container),
/// against --max-image-rows-in-flight (server.rs `start_images`). Those paths hold a request's rows or pixels whole in this process
/// and again in the engine's frame, so several at once multiply that. A request that does not fit WAITS for room, first come first
/// served (a fair semaphore of rows), never refused; one whose client leaves gives its place up (its wait is dropped). A pulled request
/// (version 8) is never counted here: it holds no rows or pixels whole, and the engine's admission decides when it runs.
#[derive(Debug)]
pub struct RowsInFlight {
    max: usize,
    rows: std::sync::Arc<tokio::sync::Semaphore>,
}

/// One whole request's share of the rows in flight; dropping it gives the rows back.
#[derive(Debug)]
pub struct RowsHeld {
    permit: std::sync::Mutex<tokio::sync::OwnedSemaphorePermit>,
}

impl RowsInFlight {
    pub fn new(max: usize) -> std::sync::Arc<RowsInFlight> {
        std::sync::Arc::new(RowsInFlight { max, rows: std::sync::Arc::new(tokio::sync::Semaphore::new(max)) })
    }

    pub fn max(&self) -> usize {
        self.max
    }

    pub fn in_flight(&self) -> usize {
        self.max - self.rows.available_permits()
    }

    /// `rows` (at most the whole bound) when they fit now, else None.
    pub fn try_reserve(&self, rows: usize) -> Option<RowsHeld> {
        let n = rows.min(self.max) as u32;
        self.rows.clone().try_acquire_many_owned(n).ok().map(|p| RowsHeld { permit: std::sync::Mutex::new(p) })
    }

    /// `rows` (at most the whole bound), waiting for room behind the requests that came first.
    pub async fn reserve(&self, rows: usize) -> RowsHeld {
        let n = rows.min(self.max) as u32;
        let p = self.rows.clone().acquire_many_owned(n).await.expect("the rows' semaphore is never closed");
        RowsHeld { permit: std::sync::Mutex::new(p) }
    }
}

impl RowsHeld {
    pub fn rows(&self) -> usize {
        self.permit.lock().unwrap().num_permits()
    }

    /// Hold `rows` from now on, when that is less than what is held (it never grows: growing could pass the limit).
    pub fn shrink_to(&self, rows: usize) {
        let mut p = self.permit.lock().unwrap();
        let held = p.num_permits();
        if rows < held {
            drop(p.split(held - rows));
        }
    }
}

/// What the image requests in flight hold in the front-end (their records, fetched bytes, pixel parts, PIXELS replies on their way),
/// counted: the governor reads the process's memory apart from it, so images never push another user's conversations out. There is
/// no image budget in the front-end (the memory lend): on an engine of protocol 9 each image
/// request's memory is lent by the engine's store, F of its lease; on an older one DeepSeek's limits bound each request (600 images,
/// 32 MiB an image, 64 MiB a request) and the engine's admission decides what runs.
#[derive(Debug, Default)]
pub struct ImageMemory {
    bytes: std::sync::atomic::AtomicUsize,
}

/// One request's share of the image memory (`ImageMemory::hold`): what it holds now. Its clones are the same share; when the last is
/// dropped the count goes back.
#[derive(Debug, Clone)]
pub struct ImageHeld(std::sync::Arc<HeldInner>);

#[derive(Debug)]
struct HeldInner {
    mem: std::sync::Arc<ImageMemory>,
    bytes: std::sync::atomic::AtomicUsize,
}

impl ImageMemory {
    pub fn new() -> std::sync::Arc<ImageMemory> {
        std::sync::Arc::new(ImageMemory::default())
    }

    /// The bytes the image requests in flight hold.
    pub fn image_bytes(&self) -> usize {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A request's share, holding nothing yet.
    pub fn hold(self: &std::sync::Arc<Self>) -> ImageHeld {
        ImageHeld(std::sync::Arc::new(HeldInner { mem: self.clone(), bytes: std::sync::atomic::AtomicUsize::new(0) }))
    }

    /// `bytes` held for a while (a PIXELS reply on its way to the engine): counted until the `Lent` is dropped.
    pub fn lend(self: &std::sync::Arc<Self>, bytes: usize) -> Lent {
        self.bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Lent { mem: self.clone(), bytes }
    }

    fn give_back(&self, bytes: usize) {
        self.bytes.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Bytes counted in the image memory while this is held (`ImageMemory::lend`).
#[derive(Debug)]
pub struct Lent {
    mem: std::sync::Arc<ImageMemory>,
    bytes: usize,
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.mem.give_back(self.bytes);
    }
}

impl ImageHeld {
    /// This request holds `bytes` from now on (its inline images' text at its start; nothing waits: there is no budget).
    pub async fn admit(&self, bytes: usize) {
        self.set_bytes(bytes);
    }

    /// This request holds `bytes` from now on, in place of what it held.
    pub fn set_bytes(&self, bytes: usize) {
        let before = self.0.bytes.swap(bytes, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.give_back(before);
    }

    /// `n` bytes more (a URL image's fetched bytes).
    pub fn add(&self, n: usize) {
        self.0.bytes.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        self.0.mem.bytes.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn bytes(&self) -> usize {
        self.0.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The image memory this share is of.
    pub fn memory(&self) -> &std::sync::Arc<ImageMemory> {
        &self.0.mem
    }
}

impl Drop for HeldInner {
    fn drop(&mut self) {
        self.mem.give_back(self.bytes.load(std::sync::atomic::Ordering::Relaxed));
    }
}

#[derive(Debug, Clone)]
pub struct Encoded {
    /// rows per image, in prompt order
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    /// The SUBMIT's image part, as `payload` completes it: room for the span table (u32 n and 16 bytes
    /// per image), then every image's rows, bf16 little-endian, in order. The rows are read from the
    /// encoder straight into their place here, so the front-end holds them once, not once as the reply
    /// and again as the SUBMIT's part.
    pub data: Vec<u8>,
    pub ms: f64,
    /// The part carries pixels (FLAG_PIXELS), not rows (FLAG_IMAGES).
    pub pixels: bool,
    /// The part is the spans and the grids only (FLAG_PIXELS_PULL): the engine pulls each image (`PulledImages`).
    pub pull: bool,
    /// The part ends with each image's key (FLAG_IMAGE_KEYS): the engine may keep and read back the images' rows (`pull_part`).
    pub keys: bool,
}

/// A loopback encoder RPC whose answer is its JSON header: video expansion (video.rs), which returns
/// frame records and no binary data. Image rows go through `encode`, which checks the header against
/// the row cap before it reads them.
pub(crate) async fn exchange(addr: &str, body: &Value, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
    let body = body.to_string().into_bytes();
    if body.len() > 256 << 20 {
        return Err("media request exceeds 256 MiB".into());
    }
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > 128 << 20 {
            return Err("image encoder: JSON reply too large".into());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        let n = u64::from_le_bytes(n8) as usize;
        if n > max_data {
            return Err("image encoder: reply too large".to_string());
        }
        let mut data = vec![0u8; n];
        s.read_exact(&mut data).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((h, data))
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?
}

/// Whether an error of `encode` is the request's fault (answered 400) rather than the encoder's (503).
pub fn is_request_error(e: &str) -> bool {
    e.starts_with("cannot read") || e.starts_with("at most ")
}

fn too_many_rows(max_rows: usize, total: usize) -> String {
    // video frames are images by now (video.rs): they count like any other
    format!("at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {total}")
}

/// The rows and hash of each image from the encoder's reply header, checked against the request and the
/// cap on its rows in total. Nothing of the rows themselves has been read or allocated at this point.
fn spans(h: &Value, n_records: usize, max_rows: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
        // an encoder that knows the cap stops at the image that crosses it
        if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
            return Err(e.to_string());
        }
        return Err(format!("cannot read the image: {e}"));
    }
    let imgs = h.get("images").and_then(Value::as_array).ok_or("image encoder: no images in its reply")?;
    if imgs.len() != n_records {
        return Err("image encoder: wrong number of images".into());
    }
    let mut rows = Vec::new();
    let mut hashes = Vec::new();
    for i in imgs {
        let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
        if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
            return Err("image encoder: bad span".into());
        }
        rows.push(r as u32);
        hashes.push(i.get("hash").and_then(Value::as_u64).ok_or("image encoder: an image without its hash")?);
    }
    let total: usize = rows.iter().map(|&r| r as usize).sum();
    if total > max_rows {
        return Err(too_many_rows(max_rows, total));
    }
    Ok((rows, hashes))
}

/// The images' rows from the encoder. `max_rows` caps the rows of all the images together: over it the
/// request is refused (an error that `is_request_error`) before any row is read from the encoder.
pub async fn encode(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    if records.len() > MAX_FRAME_IMAGES {
        return Err(format!("at most {MAX_FRAME_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        // serialised from the records where they are (no copy of them first), and freed once sent:
        // inline images are megabytes each, and the wait for the encoder is the long part
        let body = EncodeRequest { images: records, max_rows }.to_bytes()?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        drop(body);
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > MAX_HEADER {
            return Err("image encoder: JSON reply too large".to_string());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        // the spans, and the cap on their rows, before the rows: a refused request reads and allocates none
        let (rows, hashes) = spans(&h, records.len(), max_rows)?;
        let total: usize = rows.iter().map(|&r| r as usize).sum();
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        if u64::from_le_bytes(n8) != (total * IMAGE_DIM * 2) as u64 {
            return Err("image encoder: the rows do not match the spans".to_string());
        }
        let table = span_table_len(rows.len());
        let mut data = vec![0u8; table + total * IMAGE_DIM * 2];
        s.read_exact(&mut data[table..]).await.map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((rows, hashes, data))
    };
    let (rows, hashes, data) = tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())??;
    Ok(Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3, pixels: false, pull: false, keys: false })
}

/// One image of the media worker's reply, from its frame's JSON `{"ok": true, "image": {rows, hash, grid, bytes, ...}}`: its span rows,
/// hash and grid (n_h, n_w patches), the rows checked against the grid and the engine's limits.
fn image_frame(h: &Value) -> Result<(u32, u64, (u16, u16), usize), String> {
    let i = h.get("image").ok_or("image encoder: no image in its frame")?;
    let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
    if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
        return Err("image encoder: bad span".into());
    }
    let g = i.get("grid").and_then(Value::as_array).ok_or("image encoder: no grid")?;
    let at = |k: usize| g.get(k).and_then(Value::as_u64).filter(|&v| (1..=u16::MAX as u64).contains(&v)).ok_or("image encoder: bad grid");
    let (n_h, n_w) = (at(0)?, at(1)?);
    if n_h * n_w > MAX_PATCHES as u64 {
        return Err(format!("cannot read the image: {} patches, over the {MAX_PATCHES} the encoder takes", n_h * n_w));
    }
    if rows_of_grid(n_h, n_w) != r {
        return Err("image encoder: the grid does not match its rows".into());
    }
    if r as usize > MAX_PIXEL_ROWS {
        return Err(format!("cannot read the image: it takes {r} rows, over the {MAX_PIXEL_ROWS} an image takes"));
    }
    let hash = i.get("hash").and_then(Value::as_u64).ok_or("image encoder: an image without its hash")?;
    Ok((r as u32, hash, (n_h as u16, n_w as u16), PATCH_BYTES * n_h as usize * n_w as usize))
}

/// The images' padded pixels from the media worker, as the SUBMIT's pixel part (`encode_pixels_counted` with the frame stage's
/// cap and no count).
pub async fn encode_pixels(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    encode_pixels_counted(addr, records, timeout, max_rows, MAX_PIXEL_PART, None).await
}

/// The images' padded pixels from the media worker, as the SUBMIT's pixel part (engine/server/pixels.h): `u32 n`, n spans (the
/// table `payload` writes), n grids of `u16 n_h, u16 n_w` padded to 8 bytes, then each image's `588 x n_h x n_w` bytes padded to
/// 8. The worker answers a run of frames, each `u32 len, JSON, u64 len, bytes`: one per image in order (`{"ok": true, "image":
/// {rows, hash, grid, ms, bytes}}` and its padded u8), then the end frame `{"ok": true, "images": n}`; an error frame
/// `{"ok": false, "error", "code"}` ends the reply at any image and what came before it is dropped. Each image is read straight
/// into its place in the part, and the part's bytes are counted as the frames arrive (`held`, the front-end's image count): a request
/// is refused after the frame that takes it over `max_bytes` (at most `MAX_PIXEL_PART`, the engine's frame stage), an error
/// `is_too_large`, as it is over `max_rows` (the rows of all the images together, as for `encode`). The hashes carry
/// `ENGINE_ENCODER_KIND`.
pub async fn encode_pixels_counted(addr: &str, records: &[Value], timeout: Duration, max_rows: usize, max_bytes: usize, held: Option<&ImageHeld>) -> Result<Encoded, String> {
    if records.len() > MAX_FRAME_IMAGES {
        return Err(format!("at most {MAX_FRAME_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let max_bytes = max_bytes.min(MAX_PIXEL_PART);
    let n = records.len();
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        let body = EncodeRequest { images: records, max_rows }.to_bytes()?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| format!("image encoder: {e}"))?;
        s.write_all(&body).await.map_err(|e| format!("image encoder: {e}"))?;
        drop(body);
        let grid_at = span_table_len(n);
        let data_at = grid_at + pad8(4 * n);
        let mut data = vec![0u8; data_at];
        let (mut rows, mut hashes) = (Vec::with_capacity(n), Vec::with_capacity(n));
        loop {
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
            let header_len = u32::from_le_bytes(n4) as usize;
            if header_len > MAX_HEADER {
                return Err("image encoder: JSON reply too large".to_string());
            }
            let mut h = vec![0u8; header_len];
            s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
            let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
            if h.get("ok").and_then(Value::as_bool) != Some(true) {
                let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
                // a worker that knows the cap stops at the image that crosses it
                if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
                    return Err(e.to_string());
                }
                return Err(format!("cannot read the image: {e}"));
            }
            if let Some(total) = h.get("images").and_then(Value::as_u64) {
                if total as usize != n || rows.len() != n {
                    return Err("image encoder: wrong number of images".into());
                }
                break;
            }
            if rows.len() == n {
                return Err("image encoder: wrong number of images".into());
            }
            let (r, hash, (n_h, n_w), bytes) = image_frame(&h)?;
            rows.push(r);
            hashes.push(hash ^ ENGINE_ENCODER_KIND);
            let total_rows: usize = rows.iter().map(|&r| r as usize).sum();
            if total_rows > max_rows {
                return Err(too_many_rows(max_rows, total_rows));
            }
            let part = data.len() + pad8(bytes);
            if part > max_bytes {
                return Err(format!("at most {} MiB of image pixels per request; the images of this request take {} MiB", max_bytes >> 20, part >> 20));
            }
            let mut n8 = [0u8; 8];
            s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
            if u64::from_le_bytes(n8) != bytes as u64 {
                return Err("image encoder: the pixels do not match the grid".to_string());
            }
            let i = rows.len() - 1;
            data[grid_at + 4 * i..grid_at + 4 * i + 2].copy_from_slice(&n_h.to_le_bytes());
            data[grid_at + 4 * i + 2..grid_at + 4 * i + 4].copy_from_slice(&n_w.to_le_bytes());
            let at = data.len();
            data.reserve_exact(pad8(bytes));
            data.resize(at + pad8(bytes), 0);
            s.read_exact(&mut data[at..at + bytes]).await.map_err(|e| format!("image encoder: {e}"))?;
            if let Some(held) = held {
                held.set_bytes(data.len());
            }
        }
        Ok::<_, String>((rows, hashes, data))
    };
    let r = tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?;
    if r.is_err() {
        // what came before an error is dropped, and so is what it counted
        if let Some(held) = held {
            held.set_bytes(0);
        }
    }
    let (rows, hashes, data) = r?;
    Ok(Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3, pixels: true, pull: false, keys: false })
}

// ------------------------------------------------------------------ pulled images: an engine of protocol version 8

/// The media workers (--media-addr, comma separated: one on each Spark). Every PLAN and PIXELS call goes to the one with the fewest
/// calls in flight (the list's order among equals). A worker that does not answer (no connection, a broken one, no reply in time) is
/// skipped and the call goes to the next, and so is one whose answer says it could not connect to a URL's host (code "unreachable": a
/// name that did not resolve there, a refused or unroutable connection). Any other answer, an error included (the host's HTTP error, a
/// slow or cut download, a file that does not decode), is final: the call is never sent twice for it. When every worker failed to
/// reach the host, the last such answer is the call's (the client's URL: a 400).
///
/// A worker is down for `down_for` (10 s) when it could not be connected to, or answered nothing at all, to any call nor a ping (a hung
/// process): calls try it last meanwhile, so a Spark that is off costs one try, not one per call (each try of a
/// down Spark waits for its connect to fail, seconds behind a dropping firewall). Its first call after that time tries it in its turn
/// again: a probe; any answer of it ends its time down. A worker that answered other calls while one call ran out of time is busy, not
/// down: that call goes to the next worker, and the worker keeps its place (one user's slow images must not push every user's calls
/// off a healthy worker).
///
/// A worker that died during a call gets no more calls until it answers a ping. An image that ends two
/// workers is refused for `IMAGE_REFUSED_FOR` without a call.
///
/// Fairness between requests: each request's calls carry its key first (`Load`), and go to the up workers where that request has the
/// fewest calls in flight; while every worker is up a request has at most `CALLS_PER_WORKER` calls in flight on each worker (the
/// worker's share for one request: its downloads per request, and a decode slot), so none of its calls waits in a worker behind its
/// own. With workers down the request's `CALLS_PER_WORKER` x workers calls go to the up ones (no per-worker cap is enforced),
/// where the worker's own per-request lane shares bound them. The workers share their lanes between requests
/// (tools/vision/media_worker.py `FairLane`).
#[derive(Debug, Default)]
pub struct Workers {
    addrs: Vec<String>,
    busy: Vec<std::sync::atomic::AtomicUsize>,
    /// when each worker's time down ends (None: up)
    down_until: std::sync::Mutex<Vec<Option<Instant>>>,
    /// when each worker last answered a call (any answer of the protocol)
    answered: std::sync::Mutex<Vec<Option<Instant>>>,
    down_for: Duration,
    next_req: std::sync::atomic::AtomicU64,
    /// whose turn it is among equally idle workers: each call starts one further down the list
    turn: std::sync::atomic::AtomicUsize,
    /// a worker that answered nothing at all for this long while a call of it waits is taken for hung (`WORKER_HUNG_AFTER`)
    hung_after: Duration,
    /// workers that ended a call without an answer; no call goes to one until it answers a ping
    ended: std::sync::Arc<std::sync::Mutex<Vec<bool>>>,
    ping_every: Duration,
    refused: std::sync::Mutex<Refused>,
    refused_for: Duration,
    /// held by the one call that is tried again after a worker ended with it
    retry: tokio::sync::Mutex<()>,
}

/// Images that ended two workers, and until when each is refused (at most `MAX_REFUSED`).
#[derive(Debug, Default)]
struct Refused(std::collections::HashMap<[u8; 16], Instant>);

impl Refused {
    /// Whether `key` is refused at `now`; refusals that ran out are dropped.
    fn has(&mut self, key: &[u8; 16], now: Instant) -> bool {
        self.0.retain(|_, until| *until > now);
        self.0.contains_key(key)
    }

    /// Refuses `key` until `until`; at the bound the refusal that ends first is dropped.
    fn add(&mut self, key: [u8; 16], until: Instant, now: Instant) {
        self.0.retain(|_, u| *u > now);
        if self.0.len() >= MAX_REFUSED && !self.0.contains_key(&key) {
            if let Some(first) = self.0.iter().min_by_key(|(_, u)| **u).map(|(k, _)| *k) {
                self.0.remove(&first);
            }
        }
        self.0.insert(key, until);
    }
}

/// What identifies an image to the refused list: its record's text, or its bytes when fetched from a URL.
#[derive(Clone, Copy, Debug)]
pub enum Content<'a> {
    Text(&'a str),
    Bytes(&'a [u8]),
}

impl Content<'_> {
    /// The first 128 bits of its SHA-256, hashed 1 MiB at a time.
    async fn key(&self) -> [u8; 16] {
        use sha2::{Digest, Sha256};
        let (kind, bytes): (u8, &[u8]) = match self {
            Content::Text(t) => (0, t.as_bytes()),
            Content::Bytes(b) => (1, b),
        };
        let mut h = Sha256::new();
        h.update([kind]);
        for piece in bytes.chunks(RAW_PIECE) {
            h.update(piece);
            if bytes.len() > RAW_PIECE {
                tokio::task::yield_now().await;
            }
        }
        h.finalize()[..16].try_into().unwrap()
    }
}

/// An image in a call: its 1-based place in the request, named in errors, and what identifies it.
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    pub n: usize,
    pub content: Content<'a>,
}

fn content_of(record: &Value) -> Option<Content<'_>> {
    inline_text(record).or_else(|| record.get("url").and_then(Value::as_str)).map(Content::Text)
}

/// One request's share of the workers: its key, which its calls name first, and its calls in flight on each worker.
#[derive(Debug)]
pub struct Load {
    id: u64,
    on: Vec<std::sync::atomic::AtomicUsize>,
}

impl Load {
    /// The key its calls name first.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// The most calls one request has in flight on one worker: the worker's share for one request (media_worker.py
/// --fetches-per-request 2, and its decode slots less one).
pub const CALLS_PER_WORKER: usize = 2;

/// What one worker made of a call.
enum Reply {
    Answer(Value, Vec<u8>),
    Final(String),
    /// no connection (refused, unroutable, the connect timed out)
    NoConnect(String),
    /// connected, then no reply in time (or the worker hung)
    NoAnswer(String),
    /// connected, then the connection ended before an answer
    Ended(String),
}

/// How long a connect to a worker may take: a Spark that is off answers no SYN (seconds behind a dropping firewall).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// How long to wait for an answer after sending the call failed (a refusing worker answers, then closes).
const ANSWER_AFTER_CUT: Duration = Duration::from_secs(1);

/// How long an image that ended two media workers is refused.
pub const IMAGE_REFUSED_FOR: Duration = Duration::from_secs(600);

/// The most images in the refused list; the one that ends first goes when it is full.
const MAX_REFUSED: usize = 1024;

/// How often a worker that ended a call is pinged, until it answers.
pub const ENDED_PING_EVERY: Duration = Duration::from_millis(500);

/// How long a call waits when every worker has ended; a dead worker is restarted in seconds.
const ENDED_WAIT: Duration = Duration::from_secs(10);

/// A call in flight to worker `i`, counted while it lasts.
struct Busy<'a>(&'a std::sync::atomic::AtomicUsize);
impl Drop for Busy<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Workers {
    /// From --media-addr: one address or several, comma separated.
    pub fn new(list: Option<&str>) -> Workers {
        let addrs: Vec<String> = list.map_or(Vec::new(), |l| l.split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect());
        let busy = addrs.iter().map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        let down_until = std::sync::Mutex::new(vec![None; addrs.len()]);
        let answered = std::sync::Mutex::new(vec![None; addrs.len()]);
        let ended = std::sync::Arc::new(std::sync::Mutex::new(vec![false; addrs.len()]));
        Workers {
            addrs,
            busy,
            down_until,
            answered,
            down_for: WORKER_DOWN_FOR,
            next_req: std::sync::atomic::AtomicU64::new(1),
            turn: Default::default(),
            hung_after: WORKER_HUNG_AFTER,
            ended,
            ping_every: ENDED_PING_EVERY,
            refused: Default::default(),
            refused_for: IMAGE_REFUSED_FOR,
            retry: Default::default(),
        }
    }

    /// A new request's share: its own key, no calls in flight.
    pub fn load(&self) -> Load {
        let id = self.next_req.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Load { id, on: self.addrs.iter().map(|_| std::sync::atomic::AtomicUsize::new(0)).collect() }
    }

    /// The same workers with another time down after a call they did not answer (a test's short one).
    pub fn with_down_for(mut self, d: Duration) -> Workers {
        self.down_for = d;
        self
    }

    pub fn with_refused_for(mut self, d: Duration) -> Workers {
        self.refused_for = d;
        self
    }

    pub fn with_ping_every(mut self, d: Duration) -> Workers {
        self.ping_every = d;
        self
    }

    /// The same workers with another silence after which a worker with calls in flight is taken for hung (a test's short one).
    pub fn with_hung_after(mut self, d: Duration) -> Workers {
        self.hung_after = d;
        self
    }

    /// Resolves when worker `i` is hung: it has answered nothing at all (to any call) for `hung_after`, counted from `started` at the
    /// earliest, AND it does not answer a ping (its own lane, answered at once by a live worker whatever its lanes hold). A worker
    /// that answers other calls, or the ping, is alive: its call (a long download, a clip) is waited for, never sent again.
    async fn hung(&self, i: usize, started: Instant) {
        let every = (self.hung_after / 4).clamp(Duration::from_millis(50), Duration::from_secs(1));
        loop {
            tokio::time::sleep(every).await;
            let last = self.answered.lock().unwrap().get(i).copied().flatten().map_or(started, |t| t.max(started));
            if last.elapsed() >= self.hung_after {
                if !self.ping(i).await {
                    return;
                }
                if let Some(t) = self.answered.lock().unwrap().get_mut(i) {
                    *t = Some(Instant::now()); // alive: the next look is `hung_after` from now
                }
            }
        }
    }

    /// Whether worker `i` answers a ping in time (its liveness, apart from its calls).
    async fn ping(&self, i: usize) -> bool {
        ping_at(&self.addrs[i], self.ping_wait()).await
    }

    fn ping_wait(&self) -> Duration {
        self.hung_after.clamp(Duration::from_millis(200), Duration::from_secs(2))
    }

    fn is_ended(&self, i: usize) -> bool {
        self.ended.lock().unwrap().get(i).copied().unwrap_or(false)
    }

    fn end(&self, i: usize) {
        match self.ended.lock().unwrap().get_mut(i) {
            Some(e) if !*e => *e = true,
            _ => return,
        }
        let (addr, ended, every, wait) = (self.addrs[i].clone(), self.ended.clone(), self.ping_every, self.ping_wait());
        let Ok(rt) = tokio::runtime::Handle::try_current() else {
            self.ended.lock().unwrap()[i] = false;
            return;
        };
        rt.spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                if ping_at(&addr, wait).await {
                    if let Some(e) = ended.lock().unwrap().get_mut(i) {
                        *e = false;
                    }
                    return;
                }
            }
        });
    }

    /// Waits up to `ENDED_WAIT` or `most` until one worker answers a ping; whether one is back.
    async fn one_is_back(&self, most: Duration) -> bool {
        let t0 = Instant::now();
        while self.ended.lock().unwrap().iter().all(|e| *e) {
            if t0.elapsed() >= ENDED_WAIT.min(most) {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        true
    }

    /// The error for `image` when it ended two workers recently; an empty list costs no hashing.
    async fn refusal(&self, image: &ImageRef<'_>) -> Option<String> {
        if self.refused.lock().unwrap().0.is_empty() {
            return None;
        }
        let key = image.content.key().await;
        let refused = self.refused.lock().unwrap().has(&key, Instant::now());
        refused.then(|| self.refused_error(image.n))
    }

    /// Refuses `image` for `refused_for` and returns the request's error.
    async fn refuse(&self, image: &ImageRef<'_>) -> String {
        let key = image.content.key().await;
        let now = Instant::now();
        self.refused.lock().unwrap().add(key, now + self.refused_for, now);
        eprintln!("media worker: image {} ended two workers; it is refused for {} s", image.n, self.refused_for.as_secs());
        self.refused_error(image.n)
    }

    fn refused_error(&self, n: usize) -> String {
        let s = self.refused_for.as_secs();
        let time = if s >= 60 { format!("{} minute{}", s / 60, if s / 60 == 1 { "" } else { "s" }) } else { format!("{s} s") };
        format!("cannot read image {n}: it ended two media workers while they read it, so it is refused for {time}")
    }

    /// How long a worker that gave no answer is tried last.
    pub fn down_for(&self) -> Duration {
        self.down_for
    }

    /// Whether each worker is down now (tried last), in the list's order.
    pub fn down(&self) -> Vec<bool> {
        let now = Instant::now();
        let ended = self.ended.lock().unwrap().clone();
        self.down_until.lock().unwrap().iter().enumerate().map(|(i, d)| d.is_some_and(|t| t > now) || ended.get(i).copied().unwrap_or(false)).collect()
    }

    pub fn len(&self) -> usize {
        self.addrs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.addrs.is_empty()
    }

    /// The calls in flight to each worker, in the list's order.
    pub fn in_flight(&self) -> Vec<usize> {
        self.busy.iter().map(|b| b.load(std::sync::atomic::Ordering::Relaxed)).collect()
    }

    /// The workers in the order a call of `load`'s request tries them: up before down, then the fewest calls
    /// of this request in flight, then the fewest in flight, then in turn (so a reader that pulls one image
    /// at a time spreads its calls). Workers that ended a call and answered no ping since are left out.
    fn order(&self, load: &Load) -> Vec<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let now = Instant::now();
        let n = self.addrs.len().max(1);
        let first = self.turn.fetch_add(1, Relaxed) % n;
        let ended = self.ended.lock().unwrap().clone();
        let down = self.down_until.lock().unwrap();
        let mut o: Vec<usize> = (0..self.addrs.len()).filter(|&i| !ended.get(i).copied().unwrap_or(false)).collect();
        o.sort_by_key(|&i| (down.get(i).copied().flatten().is_some_and(|t| t > now), load.on.get(i).map_or(0, |c| c.load(Relaxed)), self.busy[i].load(Relaxed), (i + n - first) % n));
        o
    }

    /// Whether worker `i` answered any call since `since`.
    fn answered_since(&self, i: usize, since: Instant) -> bool {
        self.answered.lock().unwrap().get(i).copied().flatten().is_some_and(|t| t >= since)
    }

    /// Worker `i` gave no answer (`down`: it is tried last for `down_for`) or answered (up again).
    fn mark(&self, i: usize, down: bool) {
        if let Some(d) = self.down_until.lock().unwrap().get_mut(i) {
            *d = down.then(|| Instant::now() + self.down_for);
        }
    }

    /// One call of `load`'s request (`body` as its JSON, its request's key first, then the `raw` part after it, when there is one: an
    /// image's bytes) on the first worker of `order` that answers: the answer's JSON and bytes (at most `max_data`). A call on a worker
    /// that answers nothing at all for `hung_after` and then no ping goes to the next, not after its whole time; on a live worker
    /// it waits its whole time. Err: an answer that is no reply of the protocol, or no worker answered.
    pub async fn call<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
        self.call_with(load, body, raw, timeout, MAX_HEADER, max_data).await
    }

    /// `call` with the most JSON its answer may carry (`max_header`): a clip's answer carries its frames in its JSON (video.rs
    /// `MAX_CLIP_REPLY`); PLAN and PIXELS answers a few hundred bytes (`MAX_HEADER`).
    pub async fn call_with<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize) -> Result<(Value, Vec<u8>), String> {
        self.call_image(load, body, raw, timeout, max_header, max_data, None).await
    }

    /// As `call`, for a call that carries an image; an image that ended two workers is refused.
    pub async fn call_for<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_data: usize, image: Option<ImageRef<'_>>) -> Result<(Value, Vec<u8>), String> {
        self.call_image(load, body, raw, timeout, MAX_HEADER, max_data, image).await
    }

    /// As `call`, naming the call's image when it has one. A call a worker ended goes to one other worker at
    /// most; when that one ends too the request gets an error that names the image.
    #[allow(clippy::too_many_arguments)]
    pub async fn call_image<B: serde::Serialize>(&self, load: &Load, body: &B, raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize, image: Option<ImageRef<'_>>) -> Result<(Value, Vec<u8>), String> {
        if self.addrs.is_empty() {
            return Err("no media worker (--media-addr)".into());
        }
        if let Some(refusal) = match &image {
            Some(img) => self.refusal(img).await,
            None => None,
        } {
            return Err(refusal);
        }
        let body = serde_json::to_vec(body).map_err(|e| e.to_string())?;
        let mut last = String::new();
        let mut unreachable: Option<(Value, Vec<u8>)> = None;
        let mut ended = 0usize;
        // at most CALLS_PER_WORKER calls of a request on each worker: a call waits here, in the front-end, for a slot of an up
        // worker; with workers down the up ones keep their cap (down ones are tried only when no worker is up)
        let mut t0 = Instant::now();
        let mut _retry = None;
        'again: loop {
            let order = loop {
                if !self.one_is_back(timeout).await {
                    return Err(format!("no media worker answered: {}", if last.is_empty() { "every worker ended a call and has not answered a ping yet" } else { last.as_str() }));
                }
                let down = self.down();
                let all = self.order(load);
                let up_any = all.iter().any(|&i| !down[i]);
                let room: Vec<usize> = all.into_iter().filter(|&i| load.on[i].load(std::sync::atomic::Ordering::Relaxed) < CALLS_PER_WORKER && (!down[i] || !up_any)).collect();
                if !room.is_empty() {
                    break room;
                }
                if t0.elapsed() >= timeout {
                    return Err("no media worker had room for this request's call in its time".into());
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            };
            let mut tried = false;
            for i in order {
                if self.is_ended(i) {
                    continue;
                }
                tried = true;
                self.busy[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let busy = Busy(&self.busy[i]);
                load.on[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mine = Busy(&load.on[i]);
                let started = Instant::now();
                let reply = tokio::select! {
                    r = call_one(&self.addrs[i], &body, raw, timeout, max_header, max_data) => r,
                    _ = self.hung(i, started) => {
                        self.mark(i, true);
                        Reply::NoAnswer(format!("it answered nothing for {} s and then no ping", self.hung_after.as_secs_f64()))
                    }
                };
                match &reply {
                    Reply::NoConnect(_) => self.mark(i, true),
                    Reply::Ended(_) => self.end(i),
                    Reply::NoAnswer(_) => {
                        if !self.answered_since(i, started) {
                            self.mark(i, true);
                        }
                    }
                    _ => {
                        if let Some(t) = self.answered.lock().unwrap().get_mut(i) {
                            *t = Some(Instant::now());
                        }
                        self.mark(i, false);
                    }
                }
                match reply {
                    Reply::Answer(h, d) if h.get("code").and_then(Value::as_str) == Some("unreachable") => {
                        eprintln!("media worker {}: it could not connect to the URL's host; the call goes to the next", self.addrs[i]);
                        unreachable = Some((h, d));
                    }
                    Reply::Answer(h, d) => return Ok((h, d)),
                    Reply::Final(e) => return Err(e),
                    Reply::Ended(e) => {
                        eprintln!("media worker {}: it ended the call without an answer ({e}); it gets no call until it answers a ping", self.addrs[i]);
                        ended += 1;
                        if ended >= 2 {
                            return Err(match &image {
                                Some(img) => self.refuse(img).await,
                                None => format!("no media worker answered: {e}"),
                            });
                        }
                        last = e;
                        drop((busy, mine));
                        if !self.one_is_back(timeout).await {
                            return Err(format!("no media worker answered: {last}"));
                        }
                        _retry = Some(tokio::time::timeout(timeout, self.retry.lock()).await.map_err(|_| format!("no media worker answered: {last}"))?);
                        if let Some(img) = &image {
                            if let Some(refusal) = self.refusal(img).await {
                                return Err(refusal);
                            }
                        }
                        t0 = Instant::now();
                        continue 'again;
                    }
                    Reply::NoConnect(e) | Reply::NoAnswer(e) => {
                        let down = self.down().get(i).copied().unwrap_or(false);
                        eprintln!("media worker {}: no answer ({e}); the call goes to the next{}", self.addrs[i], if down { format!(", and it is tried last for {} s", self.down_for.as_secs_f64()) } else { " (it answers others: busy, not down)".into() });
                        last = e;
                    }
                }
            }
            if !tried && t0.elapsed() < timeout {
                continue;
            }
            return match unreachable {
                Some(a) => Ok(a),
                None => Err(format!("no media worker answered: {last}")),
            };
        }
    }
}

/// What follows a call's JSON: nothing, bytes as they are (a URL image's, fetched at PLAN), or an inline record's base64 decoded as it
/// is written (record `i` of `recs`, `n` bytes; 1 MiB of text at a time, decoded off the runtime's threads when the text is larger:
/// no copy of the image is made, and no runtime thread is held for long).
#[derive(Clone, Copy, Debug)]
pub enum RawPart<'a> {
    None,
    Bytes(&'a [u8]),
    Inline { recs: &'a std::sync::Arc<Vec<Value>>, i: usize, n: usize },
}

/// The base64 text an inline record's bytes are decoded from 1 MiB at a time.
const RAW_PIECE: usize = 1 << 20;

impl RawPart<'_> {
    /// The bytes it writes.
    pub fn len(&self) -> usize {
        match self {
            RawPart::None => 0,
            RawPart::Bytes(b) => b.len(),
            RawPart::Inline { n, .. } => *n,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    async fn write_to(&self, s: &mut TcpStream) -> std::io::Result<()> {
        match self {
            RawPart::None => Ok(()),
            RawPart::Bytes(b) => s.write_all(b).await,
            RawPart::Inline { recs, i, .. } => {
                let (i, len) = (*i, inline_text(&recs[*i]).map_or(0, str::len));
                let (mut at, mut quad) = (0usize, Quad::default());
                while at < len {
                    let end = (at + RAW_PIECE).min(len);
                    let (out, q) = if len <= RAW_PIECE {
                        decode_piece(&recs[i], at, end, quad)?
                    } else {
                        let r = std::sync::Arc::clone(*recs);
                        tokio::task::spawn_blocking(move || decode_piece(&r[i], at, end, quad))
                            .await
                            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))??
                    };
                    quad = q;
                    s.write_all(&out).await?;
                    at = end;
                }
                if quad.n != 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not base64"));
                }
                Ok(())
            }
        }
    }
}

/// The base64 text of an inline record (a data URL's after the comma, or a "data" string), whatever its form.
fn inline_text(record: &Value) -> Option<&str> {
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.split_once(',').filter(|(h, _)| h.contains(";base64")).map(|(_, b)| b),
        Some(_) => None,
        None => record.get("data").and_then(Value::as_str),
    }
}

/// The byte count of `t` when the worker would read it the same as its bytes raw: the standard alphabet, white space (line breaks)
/// anywhere and skipped (as Python's base64 does), a multiple of 4 characters without it, "=" only as the last one or two. None:
/// anything else (URL-safe letters, no padding), which goes as its record as before (the worker refuses it).
pub fn canonical_base64_len(t: &str) -> Option<usize> {
    let (mut chars, mut pad) = (0usize, 0usize);
    for &c in t.as_bytes() {
        match c {
            b' ' | b'\t' | b'\r' | b'\n' => {}
            b'=' => {
                pad += 1;
                if pad > 2 {
                    return None;
                }
            }
            _ if pad > 0 => return None,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' => chars += 1,
            _ => return None,
        }
    }
    let all = chars + pad;
    if all == 0 || all % 4 != 0 {
        return None;
    }
    Some(all / 4 * 3 - pad)
}

/// The characters of a base64 quad cut at a piece's end, carried to the next piece.
#[derive(Clone, Copy, Debug, Default)]
struct Quad {
    q: [u8; 4],
    n: usize,
}

/// The bytes of characters `at..end` of an inline record's base64 (white space skipped), the quad cut at `end` carried on.
fn decode_piece(record: &Value, at: usize, end: usize, quad: Quad) -> std::io::Result<(Vec<u8>, Quad)> {
    let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not base64");
    let t = inline_text(record).ok_or_else(bad)?.as_bytes();
    let mut out = Vec::with_capacity((end - at) / 4 * 3 + 3);
    let q = decode_base64_into(t.get(at..end).ok_or_else(bad)?, quad, &mut out).ok_or_else(bad)?;
    Ok((out, q))
}

/// Decodes base64 `chunk` onto `out`, white space skipped, starting with the carried `quad`; returns the quad cut at its end. None: a
/// character that is not base64.
fn decode_base64_into(chunk: &[u8], mut quad: Quad, out: &mut Vec<u8>) -> Option<Quad> {
    let v = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    for &c in chunk {
        if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        quad.q[quad.n] = c;
        quad.n += 1;
        if quad.n < 4 {
            continue;
        }
        quad.n = 0;
        let q = quad.q;
        let pad = q.iter().filter(|&&c| c == b'=').count();
        let n = (v(q[0])? << 18) | (v(q[1])? << 12) | (if pad >= 2 { 0 } else { v(q[2])? << 6 }) | (if pad >= 1 { 0 } else { v(q[3])? });
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Some(quad)
}

/// An inline record's raw byte count (`canonical_base64_len`; None: it goes as its record), checked off the runtime's threads when its
/// text is larger than a piece (tens of MB scanned on a runtime thread would hold it).
async fn raw_len(recs: &std::sync::Arc<Vec<Value>>, i: usize) -> Option<usize> {
    let t = inline_text(&recs[i])?;
    if t.len() <= RAW_PIECE {
        return canonical_base64_len(t);
    }
    let r = std::sync::Arc::clone(recs);
    tokio::task::spawn_blocking(move || inline_text(&r[i]).and_then(canonical_base64_len)).await.ok().flatten()
}

/// The record a call names for an image whose bytes go raw: `{"raw": n}` with the image's detail, if it has one.
fn raw_record(n: usize, record: &Value) -> Value {
    let mut r = serde_json::json!({"raw": n});
    if let Some(d) = record.get("detail") {
        r["detail"] = d.clone();
    }
    r
}

/// One call on one worker: its JSON, its raw part, then the answer's JSON and bytes (read at once: a URL image's room was taken before
/// its call was sent), all within `timeout`. A connection that ends before the answer is `Ended`; a refusal
/// the worker answered is still read when it closed before it read what was sent.
async fn call_one(addr: &str, body: &[u8], raw: RawPart<'_>, timeout: Duration, max_header: usize, max_data: usize) -> Reply {
    let t0 = Instant::now();
    let mut s = match tokio::time::timeout(CONNECT_TIMEOUT.min(timeout), TcpStream::connect(addr)).await {
        Err(_) => return Reply::NoConnect("the connect timed out".into()),
        Ok(Err(e)) => return Reply::NoConnect(format!("not reachable: {e}")),
        Ok(Ok(s)) => s,
    };
    let timeout = timeout.saturating_sub(t0.elapsed());
    let fut = async {
        let sent: Result<(), String> = async {
            s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| e.to_string())?;
            s.write_all(body).await.map_err(|e| e.to_string())?;
            raw.write_to(&mut s).await.map_err(|e| e.to_string())
        }
        .await;
        match sent {
            Ok(()) => read_reply(&mut s, max_header, max_data).await,
            // a refusing worker may close before it read all that was sent; the answer is still to be read
            Err(e) => match tokio::time::timeout(ANSWER_AFTER_CUT, read_reply(&mut s, max_header, max_data)).await {
                Ok(Ok(answer)) => Ok(answer),
                _ => Err(e),
            },
        }
    };
    match tokio::time::timeout(timeout, fut).await {
        Err(_) => Reply::NoAnswer("no reply in time".into()),
        Ok(Err(e)) => Reply::Ended(e),
        Ok(Ok(Err(e))) => Reply::Final(e),
        Ok(Ok(Ok((h, d)))) => Reply::Answer(h, d),
    }
}

/// A worker's answer: the JSON (at most `max_header` bytes) and the bytes (at most `max_data`).
/// The outer Err: the connection ended or failed; the inner Err: an answer that breaks the protocol.
async fn read_reply(s: &mut TcpStream, max_header: usize, max_data: usize) -> Result<Result<(Value, Vec<u8>), String>, String> {
    let mut n4 = [0u8; 4];
    s.read_exact(&mut n4).await.map_err(|e| e.to_string())?;
    let header_len = u32::from_le_bytes(n4) as usize;
    if header_len > max_header {
        return Ok(Err("image encoder: JSON reply too large".to_string()));
    }
    let mut h = vec![0u8; header_len];
    s.read_exact(&mut h).await.map_err(|e| e.to_string())?;
    let mut n8 = [0u8; 8];
    s.read_exact(&mut n8).await.map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(n8) as usize;
    if n > max_data {
        return Ok(Err("image encoder: reply too large".to_string()));
    }
    let mut data = vec![0u8; n];
    s.read_exact(&mut data).await.map_err(|e| e.to_string())?;
    Ok(serde_json::from_slice::<Value>(&h).map(|h| (h, data)).map_err(|e| format!("image encoder: {e}")))
}

/// Whether the worker at `addr` answers a ping within `wait`.
async fn ping_at(addr: &str, wait: Duration) -> bool {
    matches!(call_one(addr, br#"{"ping":1}"#, RawPart::None, wait, MAX_HEADER, 0).await, Reply::Answer(h, _) if h.get("ok").and_then(Value::as_bool) == Some(true))
}

/// One image as a worker planned it: its span rows, the hash of its bytes (as the worker made it), its grid in patches, its size in
/// bytes and pixels, and for an http(s) image the bytes the worker fetched (PIXELS is given them: nothing is fetched twice, so the
/// image the engine encodes is the image that was planned).
#[derive(Clone, Debug, PartialEq)]
pub struct Planned {
    pub rows: u32,
    pub hash: u64,
    pub grid: (u16, u16),
    pub bytes: usize,
    pub width: u64,
    pub height: u64,
    pub url_bytes: Option<Vec<u8>>,
    /// an inline image's raw byte count, its base64 checked once at PLAN (PIXELS sends it raw the same way); None: not inline raw
    pub raw_len: Option<usize>,
    /// protocol 9: its pixel call's charge (charge.rs, from its header); 0 with no lease
    pub pixel_charge: u64,
    /// The SHA-256 of the image's bytes (an image at detail low: of the bytes and the detail's mark), as the worker made it, and whether it is at
    /// detail low: the image's key for the engine's stored results (protocol 10). None means a worker that did not say.
    pub sha: Option<([u8; 32], bool)>,
}

/// How long a worker that gave no answer is tried last (`Workers`).
pub const WORKER_DOWN_FOR: Duration = Duration::from_secs(10);
/// How long a worker may answer nothing at all, to any call, while a call of it waits, before it is pinged: one
/// that answers the ping is alive (its call waits on), one that does not is hung (the call goes to the next worker, the worker down).
pub const WORKER_HUNG_AFTER: Duration = Duration::from_secs(10);

/// A call names itself first (its JSON's first key): the worker picks the call's lane from its body's first bytes.
#[derive(serde::Serialize)]
struct PlanCall<'a> {
    /// the request's key (`Load`): first, so the worker reads it before the body
    req: u64,
    plan: &'a Value,
    max_side: u64,
    /// the time this call is given (then another worker is asked): the worker drops the call after it
    timeout_ms: u64,
    /// protocol 9: the request's lease and this call's charge (charge.rs; the worker checks it against its own rule)
    #[serde(skip_serializing_if = "Option::is_none")]
    lease: Option<LeaseField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    charge: Option<u64>,
}

#[derive(serde::Serialize)]
struct PixelsCall<'a> {
    req: u64,
    pixels: &'a Value,
    max_side: u64,
    timeout_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    lease: Option<LeaseField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    charge: Option<u64>,
}

/// A fetch-only call (protocol 9's URL path): the URL's bytes, no decode.
#[derive(serde::Serialize)]
struct FetchCall<'a> {
    req: u64,
    fetch: &'a Value,
    timeout_ms: u64,
    lease: LeaseField,
    charge: u64,
}

/// A call's lease, as the worker reads it: the request's lease id and its W (the most its calls may hold on one worker).
#[derive(serde::Serialize, Clone, Copy)]
pub(crate) struct LeaseField {
    pub(crate) id: u64,
    pub(crate) w: u64,
}

/// The first bytes of an image's file read for its header (a JPEG's markers may come after tens of KiB of metadata).
const HEAD_BYTES: usize = 256 << 10;
/// A test's view of the inline images read past their head: each one's base64 length and whether it was decoded whole. Tests read
/// it only through `deep_reads_of`, by their own image's length, so tests running beside them cannot change what they see.
#[cfg(test)]
static DEEP_READS: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// The deep reads of the inline image whose base64 is `b64_len` characters long: whether each was a whole decode.
#[cfg(test)]
pub(crate) fn deep_reads_of(b64_len: usize) -> Vec<bool> {
    DEEP_READS.lock().unwrap().iter().filter(|&&(n, _)| n == b64_len).map(|&(_, whole)| whole).collect()
}

fn unsupported_header() -> String {
    "cannot read the image: You have uploaded an unsupported image. Please make sure your image is valid and has one of the following formats: webp, png, jpeg, and gif.".into()
}

/// A worker's over_lease answer: the charge it asked for (a charge bug when the front-end's rule and the worker's differ).
fn over_lease(h: &Value) -> Option<u64> {
    (h.get("code").and_then(Value::as_str) == Some("over_lease")).then(|| h.get("charge").and_then(Value::as_u64).unwrap_or(u64::MAX))
}

/// The log line for an over_lease first look: "a charge bug" only if the worker's charge exceeds the claim.
fn first_look_over_lease_line(claim: u64, asked: u64) -> String {
    if asked > claim {
        format!("media worker: a first look over its lease (claimed {claim}, the worker's charge {asked}): a charge bug; asked again")
    } else {
        format!("media worker: a first look found its lease full (claimed {claim}, the worker's charge {asked}); asked again")
    }
}

/// The error for an over_lease pixel call (image `k`, 1-based), worded as `first_look_over_lease_line`.
fn pixel_over_lease_error(k: u32, claim: u64, asked: u64) -> String {
    if asked > claim {
        format!("image {k}: the media worker's charge ({asked} bytes) is over the request's lease (a charge bug)")
    } else {
        format!("image {k}: the request's lease had no room for the media worker's call ({asked} bytes)")
    }
}

/// The PLAN of one image, as a request of its own.
#[cfg(test)]
async fn plan_one(workers: &Workers, record: &Value, side: u64, timeout: Duration) -> Result<Planned, String> {
    let recs = std::sync::Arc::new(vec![record.clone()]);
    plan_for(workers, &workers.load(), &recs, 0, side, timeout, None, None).await
}

/// The PLAN of one image of `load`'s request: its header checked as an image frame's (rows, grid, hash), and its size.
/// An inline image (canonical base64) goes as its bytes raw after the call's JSON (`{"raw": n}`): the worker parses a few bytes of JSON,
/// never tens of MB of base64 under its interpreter's lock; anything else goes as its record.
#[allow(clippy::too_many_arguments)]
async fn plan_for(workers: &Workers, load: &Load, recs: &std::sync::Arc<Vec<Value>>, i: usize, side: u64, timeout: Duration, grow: Option<&ImageHeld>, lease: Option<&crate::lease::Lease>) -> Result<Planned, String> {
    if let Some(l) = lease {
        return plan_leased(workers, load, recs, i, side, timeout, l, grow).await;
    }
    let record = &recs[i];
    let raw_n = raw_len(recs, i).await;
    let owned;
    let (named, raw) = match raw_n {
        Some(n) => {
            owned = raw_record(n, record);
            (&owned, RawPart::Inline { recs, i, n })
        }
        None => (record, RawPart::None),
    };
    let call = PlanCall { req: load.id, plan: named, max_side: side, timeout_ms: timeout.as_millis() as u64, lease: None, charge: None };
    let image = content_of(record).map(|content| ImageRef { n: i + 1, content });
    let (h, data) = workers.call_for(load, &call, raw, timeout, MAX_IMAGE_BYTES, image).await?;
    if let Some(g) = grow {
        g.add(data.len()); // a URL image's bytes, counted as they came (the request keeps them for its pixels)
    }
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
    }
    let (rows, hash, grid, _) = image_frame(&h)?;
    let i = &h["image"];
    let num = |k: &str| i.get(k).and_then(Value::as_u64).ok_or_else(|| format!("image encoder: no {k} in its plan"));
    let (bytes, width, height) = (num("bytes")? as usize, num("width")?, num("height")?);
    if !data.is_empty() && data.len() != bytes {
        return Err("image encoder: the fetched bytes do not match the plan".into());
    }
    Ok(Planned { rows, hash, grid, bytes, width, height, url_bytes: (!data.is_empty()).then_some(data), raw_len: raw_n, pixel_charge: 0, sha: sha_of(i) })
}

/// `plan_for` under the request's lease: an inline image's first look is charged by its header (charge.rs)
/// and W is grown to cover the two largest calls on a worker; a URL image is fetched first, then checked as
/// raw bytes. A worker's over_lease answer grows W to its charge and the call goes once more.
#[allow(clippy::too_many_arguments)]
async fn plan_leased(workers: &Workers, load: &Load, recs: &std::sync::Arc<Vec<Value>>, i: usize, side: u64, timeout: Duration, l: &crate::lease::Lease, grow: Option<&ImageHeld>) -> Result<Planned, String> {
    use crate::charge::{charge_of, fields_of};
    let record = &recs[i];
    let lease = |l: &crate::lease::Lease| Some(LeaseField { id: l.req_id, w: l.w() });
    let mut fetched: Option<Vec<u8>> = None;
    let (fields, raw_n) = if is_url_record(record) {
        l.add_f(MAX_IMAGE_BYTES as i64).await?;
        l.need_w(2 * crate::charge::FETCH).await?;
        let call = FetchCall { req: load.id, fetch: record, timeout_ms: timeout.as_millis() as u64, lease: LeaseField { id: l.req_id, w: l.w() }, charge: crate::charge::FETCH };
        let image = content_of(record).map(|content| ImageRef { n: i + 1, content });
        let (h, data) = workers.call_for(load, &call, RawPart::None, timeout, MAX_IMAGE_BYTES, image).await?;
        l.add_f(data.len() as i64 - MAX_IMAGE_BYTES as i64).await?;
        if let Some(g) = grow {
            g.add(data.len()); // a URL image's bytes, counted as they came
        }
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        // the whole download is walked for its header: a JPEG's frame header may follow a large EXIF or ICC segment
        let f = fields_of(&data, data.len() as u64).ok_or_else(unsupported_header)?;
        let n = data.len();
        fetched = Some(data);
        (f, Some(n))
    } else {
        let raw_n = raw_len(recs, i).await;
        let text = inline_text(record).ok_or_else(unsupported_header)?;
        let (size, head) = b64_size_and_head(text, HEAD_BYTES).ok_or_else(unsupported_header)?;
        let fields = match fields_of(&head, size as u64) {
            Some(f) => f,
            // no header in the first bytes (a JPEG's frame header after a large EXIF or ICC segment): the whole image is decoded,
            // at most DeepSeek's 32 MiB an image, off the runtime's threads, before it is refused
            // a JPEG whose frame header follows a large EXIF or ICC segment: its markers walked through the base64, nothing decoded
            // but their headers and nothing held (off the runtime's threads: up to 32 MiB of text scanned); any other format the
            // quick read does not know (BMP, HEIC, TIFF) is refused at once
            None if head.starts_with(&[0xff, 0xd8]) && size <= MAX_IMAGE_BYTES => {
                let recs = recs.clone();
                tokio::task::spawn_blocking(move || {
                    let text = inline_text(&recs[i])?;
                    #[cfg(test)]
                    DEEP_READS.lock().unwrap().push((text.len(), false));
                    fields_of(&jpeg_frame_b64(text)?, size as u64)
                })
                .await
                .ok()
                .flatten()
                .ok_or_else(unsupported_header)?
            }
            None => return Err(unsupported_header()),
        };
        (fields, raw_n)
    };
    // the sides the header claims are checked before anything is charged for them (a GIF header of 65,535 x 65,535 would ask
    // ~17 GB for its first look, past the largest lease); the worker checks the decoded image again
    if fields.width > side || fields.height > side {
        return Err(side_error(side, i, fields.width, fields.height));
    }
    let c = charge_of(&fields);
    let mut claim = c.look;
    // W covers the largest looks that can run at once on a worker (CALLS_PER_WORKER), as they are known
    let at_once = CALLS_PER_WORKER.min(recs.len()).max(1);
    for attempt in 0..2 {
        l.need_looks(i, claim, at_once).await?;
        let _slot = l.look_slot(claim).await;
        let owned;
        let (named, raw) = match (&fetched, raw_n) {
            (Some(b), _) => {
                owned = raw_record(b.len(), record);
                (&owned, RawPart::Bytes(b.as_slice()))
            }
            (None, Some(n)) => {
                owned = raw_record(n, record);
                (&owned, RawPart::Inline { recs, i, n })
            }
            (None, None) => (record, RawPart::None),
        };
        let call = PlanCall { req: load.id, plan: named, max_side: side, timeout_ms: timeout.as_millis() as u64, lease: lease(l), charge: Some(claim) };
        let image = match &fetched {
            Some(b) => Some(Content::Bytes(b.as_slice())),
            None => content_of(record),
        }
        .map(|content| ImageRef { n: i + 1, content });
        let (h, _) = workers.call_for(load, &call, raw, timeout, MAX_IMAGE_BYTES, image).await?;
        if let Some(asked) = over_lease(&h) {
            eprintln!("{}", first_look_over_lease_line(claim, asked));
            if attempt == 0 {
                claim = claim.max(asked);
                continue;
            }
        }
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read the image: {}", h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        let (rows, hash, grid, _) = image_frame(&h)?;
        let im = &h["image"];
        let num = |k: &str| im.get(k).and_then(Value::as_u64).ok_or_else(|| format!("image encoder: no {k} in its plan"));
        let (bytes, width, height) = (num("bytes")? as usize, num("width")?, num("height")?);
        let url_raw = fetched.is_some();
        return Ok(Planned { rows, hash, grid, bytes, width, height, url_bytes: fetched, raw_len: if url_raw { None } else { raw_n }, pixel_charge: c.pixel, sha: sha_of(im) });
    }
    Err("cannot read the image: its charge does not fit its lease (a charge bug)".into())
}

/// DeepSeek's sides limit broken by image `i` (0-based).
fn side_error(side: u64, i: usize, width: u64, height: u64) -> String {
    format!("at most {side} pixels a side{}; image {} is {width} x {height}", if side == MAX_SIDE_MANY { " for a request of 15 or more images" } else { "" }, i + 1)
}

/// The PLAN of every image of a request (records in prompt order), spread over the workers, at most `CALLS_PER_WORKER` x workers calls
/// in flight from this request (each call to the up worker where the request has the fewest: `CALLS_PER_WORKER` a worker while all
/// are up). DeepSeek's limits are checked as the answers come: 8,192 pixels a side (4,096 at 15 or more images; the worker
/// is told which and refuses first), 32 MiB an image, 64 MiB of images a request; then the rows of all the images against `max_rows`,
/// the engine's own cap (CAPS). `held` counts what the request holds for its life: its inline records' text (`record_bytes`) and its
/// URL images' bytes, reserved as admitted until each is fetched (`url_reserve`), then as fetched. The first answer that refuses the
/// request ends it: the calls still in flight are dropped.
pub async fn plan_images(workers: &std::sync::Arc<Workers>, records: &std::sync::Arc<Vec<Value>>, timeout: Duration, max_rows: u64, held: Option<&ImageHeld>) -> Result<Vec<Planned>, String> {
    plan_images_under(workers, records, timeout, max_rows, held, None).await
}

/// `plan_images`, each call under the request's lease when it has one (protocol 9).
pub async fn plan_images_under(workers: &std::sync::Arc<Workers>, records: &std::sync::Arc<Vec<Value>>, timeout: Duration, max_rows: u64, held: Option<&ImageHeld>, lease: Option<&std::sync::Arc<crate::lease::Lease>>) -> Result<Vec<Planned>, String> {
    let n = records.len();
    if n > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    let side = side_limit(n);
    if let Some(l) = lease {
        l.reaches(workers); // told the lease ended when it drops, whatever becomes of the request
    }
    let sem = std::sync::Arc::new(tokio::sync::Semaphore::new((CALLS_PER_WORKER * workers.len()).max(1)));
    let load = std::sync::Arc::new(workers.load());
    // what the request holds: its inline records' text (as admitted), set before any call; its URL images' bytes are added as each
    // reply's bytes come (`grow`, in the calls), and kept for the request's life (PIXELS sends them back)
    if let Some(h) = held {
        h.set_bytes(records.iter().map(record_bytes).sum());
    }
    let mut set = tokio::task::JoinSet::new();
    for i in 0..n {
        let (w, r, sem, load, grow, lease) = (workers.clone(), records.clone(), sem.clone(), load.clone(), held.cloned(), lease.cloned());
        set.spawn(async move {
            let _p = sem.acquire_owned().await;
            (i, plan_for(&w, &load, &r, i, side, timeout, grow.as_ref(), lease.as_deref()).await)
        });
    }
    let mut out: Vec<Option<Planned>> = vec![None; n];
    let mut total = 0usize;
    while let Some(j) = set.join_next().await {
        let (i, p) = j.map_err(|e| format!("image plan: {e}"))?;
        let p = p?;
        if p.width > side || p.height > side {
            return Err(side_error(side, i, p.width, p.height));
        }
        if p.bytes > MAX_IMAGE_BYTES {
            return Err(format!("at most {} MiB an image; image {} is {} bytes", MAX_IMAGE_BYTES >> 20, i + 1, p.bytes));
        }
        total += p.bytes;
        if total > MAX_REQUEST_IMAGE_BYTES {
            return Err(format!("at most {} MiB of images per request; the images of this request take more than that", MAX_REQUEST_IMAGE_BYTES >> 20));
        }
        out[i] = Some(p);
    }
    let out: Vec<Planned> = out.into_iter().map(|p| p.ok_or("image plan: an image without its plan")).collect::<Result<_, _>>()?;
    let rows: u64 = out.iter().map(|p| p.rows as u64).sum();
    if rows > max_rows {
        return Err(format!("at most {max_rows} image tokens per request (the engine's limit); the images and video frames of this request take {rows}"));
    }
    Ok(out)
}

/// A plan's full SHA-256 (64 hex digits, "sha") and its detail ("low"), as the worker made them
fn sha_of(image: &Value) -> Option<([u8; 32], bool)> {
    let hex = image.get("sha")?.as_str()?;
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (k, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).ok()?;
    }
    Some((out, image.get("low").and_then(Value::as_bool).unwrap_or(false)))
}

/// The SUBMIT's image part of a pulled request (FLAG_PIXELS | FLAG_PIXELS_PULL): room for the span table (`payload` writes it), then
/// the grids (u16 n_h, u16 n_w each) padded to 8 bytes; no pixels. The hashes carry `ENGINE_ENCODER_KIND`, as `encode_pixels`'s do.
/// `keys` (the connection speaks `VERSION_KEYS`) and every image has its SHA-256: each image's key follows the grids (FLAG_IMAGE_KEYS), 40 bytes:
/// the SHA-256, the detail (u32, 1 at low), a zero u32. The engine keeps the encoder's rows of an image under it, and reads them back for the same image.
pub fn pull_part(planned: &[Planned], keys: bool) -> Encoded {
    let n = planned.len();
    let keyed = keys && !planned.is_empty() && planned.iter().all(|p| p.sha.is_some());
    let grid_at = span_table_len(n);
    let mut data = vec![0u8; grid_at + pad8(4 * n) + if keyed { 40 * n } else { 0 }];
    if keyed {
        let at = grid_at + pad8(4 * n);
        for (i, p) in planned.iter().enumerate() {
            let (sha, low) = p.sha.unwrap_or_default();
            data[at + 40 * i..at + 40 * i + 32].copy_from_slice(&sha);
            data[at + 40 * i + 32..at + 40 * i + 36].copy_from_slice(&(low as u32).to_le_bytes());
        }
    }
    for (i, p) in planned.iter().enumerate() {
        data[grid_at + 4 * i..grid_at + 4 * i + 2].copy_from_slice(&p.grid.0.to_le_bytes());
        data[grid_at + 4 * i + 2..grid_at + 4 * i + 4].copy_from_slice(&p.grid.1.to_le_bytes());
    }
    Encoded {
        rows: planned.iter().map(|p| p.rows).collect(),
        hashes: planned.iter().map(|p| p.hash ^ ENGINE_ENCODER_KIND).collect(),
        data,
        ms: 0.0,
        pixels: true,
        pull: true,
        keys: keyed,
    }
}

/// Standard base64 with padding: a URL image's fetched bytes as a PIXELS call's record (`{"data": ...}`).
pub fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(v >> 18) as usize & 63] as char);
        s.push(T[(v >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(v >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[v as usize & 63] as char } else { '=' });
    }
    s
}

/// A pulled request's images, held for the request's life (its follow-ups' too): the records the client sent, each image's plan, the
/// workers. The engine's PULL for image k makes one PIXELS call (`pixels`) on the least busy worker, with the record, or with the bytes
/// PLAN fetched for an http(s) image; the answer's grid and hash must be the plan's (else the request is cancelled with the reason).
pub struct PulledImages {
    workers: std::sync::Arc<Workers>,
    /// the request's share of the workers (its PIXELS calls' key)
    load: Load,
    /// the records and each image's plan (with a URL image's fetched bytes), held to the request's end (protocol 9:
    /// the engine may read the images again until its DONE; the lease holds F, E and the work areas till then)
    held: std::sync::Arc<HeldImages>,
    side: u64,
    timeout: Duration,
    /// where a PIXELS reply is counted while it is held (None: not counted)
    mem: Option<std::sync::Arc<ImageMemory>>,
    /// protocol 9: the lease the pixel calls name (each charged by its image's header): the request's, then a Loop Repair follow-up's
    lease: std::sync::Mutex<Option<std::sync::Arc<crate::lease::Lease>>>,
}

struct HeldImages {
    records: std::sync::Arc<Vec<Value>>,
    planned: Vec<Planned>,
}

impl PulledImages {
    pub fn new(workers: std::sync::Arc<Workers>, records: std::sync::Arc<Vec<Value>>, planned: Vec<Planned>, timeout: Duration) -> PulledImages {
        let side = side_limit(planned.len());
        let load = workers.load();
        PulledImages { workers, load, held: std::sync::Arc::new(HeldImages { records, planned }), side, timeout, mem: None, lease: std::sync::Mutex::new(None) }
    }

    /// Each PIXELS reply counted in `mem` from its arrival until it is written to the engine's socket.
    pub fn with_memory(mut self, mem: std::sync::Arc<ImageMemory>) -> PulledImages {
        self.mem = Some(mem);
        self
    }

    /// Every pixel call under the request's lease (protocol 9).
    pub fn with_lease(self, lease: std::sync::Arc<crate::lease::Lease>) -> PulledImages {
        *self.lease.lock().unwrap() = Some(lease);
        self
    }

    fn lease(&self) -> Option<std::sync::Arc<crate::lease::Lease>> {
        self.lease.lock().unwrap().clone()
    }

    /// Loop Repair's follow-up runs under its own lease: its pixel calls name it.
    pub fn follow_up_runs_under(&self, lease: std::sync::Arc<crate::lease::Lease>) {
        *self.lease.lock().unwrap() = Some(lease);
    }

    /// The URL images' fetched bytes, and the most the pixel calls of the request take at once on one worker: the engine's pull
    /// window is two images, so the two largest pixel charges together (the lease's final F and W parts).
    pub fn planned_sizes(&self) -> (u64, u64) {
        let h = &self.held;
        let mut c: Vec<u64> = h.planned.iter().map(|p| p.pixel_charge).collect();
        c.sort_unstable_by(|a, b| b.cmp(a));
        (h.planned.iter().map(|p| p.url_bytes.as_ref().map_or(0, Vec::len) as u64).sum(), c.iter().take(2).fold(0u64, |a, &x| a.saturating_add(x)))
    }

    /// Image k's 588 x n_h x n_w bytes from a worker, checked against its plan. A URL image's bytes (fetched at PLAN) go raw after the
    /// call's JSON, as `{"raw": n}` with the image's detail: no base64 copy.
    pub async fn pixels(&self, k: u32) -> Result<crate::engine::PixelBytes, String> {
        let held = self.held.clone();
        let p = held.planned.get(k as usize).ok_or_else(|| format!("the engine asked for image {} of {}", k + 1, held.planned.len()))?;
        let record = &held.records[k as usize];
        let owned;
        let (named, raw) = match (&p.url_bytes, p.raw_len) {
            (Some(b), _) => {
                owned = raw_record(b.len(), record);
                (&owned, RawPart::Bytes(b.as_slice()))
            }
            (None, Some(n)) => {
                owned = raw_record(n, record);
                (&owned, RawPart::Inline { recs: &held.records, i: k as usize, n })
            }
            (None, None) => (record, RawPart::None),
        };
        let (lease, charge) = match self.lease() {
            Some(l) => {
                l.reaches(&self.workers);
                (Some(LeaseField { id: l.req_id, w: l.w() }), Some(p.pixel_charge))
            }
            None => (None, None),
        };
        let call = PixelsCall { req: self.load.id, pixels: named, max_side: self.side, timeout_ms: self.timeout.as_millis() as u64, lease, charge };
        let image = match &p.url_bytes {
            Some(b) => Some(Content::Bytes(b.as_slice())),
            None => content_of(record),
        }
        .map(|content| ImageRef { n: k as usize + 1, content });
        let (h, data) = self.workers.call_for(&self.load, &call, raw, self.timeout, PATCH_BYTES * MAX_PATCHES, image).await?;
        if let Some(asked) = over_lease(&h) {
            // after the SUBMIT the lease never grows: a charge bug ends the request at once
            return Err(pixel_over_lease_error(k + 1, p.pixel_charge, asked));
        }
        let held_mem = self.mem.as_ref().map(|m| m.lend(data.len()));
        if h.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("cannot read image {}: {}", k + 1, h.get("error").and_then(Value::as_str).unwrap_or("unknown error")));
        }
        let (rows, hash, grid, bytes) = image_frame(&h)?;
        if (rows, hash, grid) != (p.rows, p.hash, p.grid) {
            return Err(format!("image {}: the media worker's pixels are not of the image it planned (grid or hash differ)", k + 1));
        }
        if data.len() != bytes {
            return Err(format!("image {}: the media worker's pixels do not match the grid", k + 1));
        }
        Ok(crate::engine::PixelBytes { bytes: data, held: held_mem })
    }
}


/// How often the media workers get the front-end's open leases.
pub const LEASES_EVERY: Duration = Duration::from_secs(30);

/// Every worker of `workers` sent the leases open here, `{"leases": [ids]}` (a control call each, answered at once; best effort, off
/// the caller's path): a worker drops a lease record the list left out twice running, with no call of it in flight.
pub fn send_open_leases(workers: &std::sync::Arc<Workers>, ids: &[u64]) {
    let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
    let body = serde_json::json!({ "leases": ids }).to_string().into_bytes();
    for addr in workers.addrs.clone() {
        let body = body.clone();
        rt.spawn(async move {
            let _ = call_one(&addr, &body, RawPart::None, Duration::from_secs(2), MAX_HEADER, 0).await;
        });
    }
}

/// Every worker of `workers` told that lease `id` ended (a control call each, answered at once; best effort, off the caller's path).
pub fn end_lease_on(workers: &std::sync::Arc<Workers>, id: u64) {
    let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
    let body = format!(r#"{{"lease":{id},"end":true}}"#).into_bytes();
    for addr in workers.addrs.clone() {
        let body = body.clone();
        rt.spawn(async move {
            let _ = call_one(&addr, &body, RawPart::None, Duration::from_secs(2), MAX_HEADER, 0).await;
        });
    }
}

impl crate::engine::PixelSource for PulledImages {
    fn pixels(&self, k: u32) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::engine::PixelBytes, String>> + Send + '_>> {
        Box::pin(PulledImages::pixels(self, k))
    }
}

/// The bytes a record holds for its request's life: an inline image's text (a data URL or base64 data); a URL record's are its
/// fetched bytes, counted with its plan.
pub fn record_bytes(record: &Value) -> usize {
    let inline = |v: Option<&Value>| v.and_then(Value::as_str).map_or(0, str::len);
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.len(),
        _ => inline(record.get("data")),
    }
}

/// Whether a record's bytes come from an http(s) URL (fetched by its PLAN, held with the request).
fn is_url_record(record: &Value) -> bool {
    record.get("url").and_then(Value::as_str).is_some_and(|u| u.starts_with("http://") || u.starts_with("https://"))
}

/// What a request's images take from the images' budget when it is admitted: what it holds, its inline records' text. Nothing for its
/// URL images: their bytes take room as they come (`ImageHeld::grow`).
pub fn admission_bytes(records: &[Value]) -> usize {
    records.iter().map(record_bytes).sum()
}

/// An inline record's payload: its data URL's base64 text (after the comma), or its "data" text.
fn inline_payload(record: &Value) -> Option<&str> {
    match record.get("url").and_then(Value::as_str) {
        Some(u) if u.starts_with("data:") => u.split_once(',').filter(|(h, _)| h.contains(";base64")).map(|(_, b)| b),
        _ => record.get("data").and_then(Value::as_str),
    }
}

fn b64_value(c: u8) -> Option<u32> {
    Some(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    } as u32)
}

/// A base64 text's bytes one at a time (white space skipped, up to its padding), holding nothing but the bits of the character in hand.
struct B64Bytes<'a> {
    t: &'a [u8],
    i: usize,
    acc: u32,
    nbits: u32,
}

impl<'a> B64Bytes<'a> {
    fn new(t: &'a str) -> Self {
        B64Bytes { t: t.as_bytes(), i: 0, acc: 0, nbits: 0 }
    }

    /// Skips `n` bytes: the whole groups of four characters before the next white space or padding at once (found by one scan
    /// forward, never repeated: the walk is linear in the text), the rest one by one.
    fn skip_bytes(&mut self, mut n: usize) -> Option<()> {
        while n > 0 {
            if self.nbits == 0 && n >= 3 {
                let want = (n / 3) * 4;
                let run = self.t.get(self.i..)?.iter().take(want).take_while(|&&c| b64_value(c).is_some()).count();
                let groups = run / 4;
                if groups > 0 {
                    self.i += groups * 4;
                    n -= groups * 3;
                    continue;
                }
            }
            self.next()?;
            n -= 1;
        }
        Some(())
    }
}

impl Iterator for B64Bytes<'_> {
    type Item = u8;
    fn next(&mut self) -> Option<u8> {
        while self.nbits < 8 {
            let c = *self.t.get(self.i)?;
            self.i += 1;
            if c.is_ascii_whitespace() {
                continue;
            }
            self.acc = (self.acc << 6 | b64_value(c)?) & 0xffff;
            self.nbits += 6;
        }
        self.nbits -= 8;
        Some((self.acc >> self.nbits) as u8)
    }
}

/// A JPEG's start of frame found by walking its markers through its base64 text (the walk of `header_size`), returned as the 12 bytes
/// of a JPEG that holds only that header (SOI, the SOF marker, its length, precision, height, width and components), so `fields_of`
/// reads it as it reads a head. None: no JPEG, or no frame header before the scan or the end.
fn jpeg_frame_b64(text: &str) -> Option<[u8; 12]> {
    let mut b = B64Bytes::new(text);
    if (b.next()?, b.next()?) != (0xff, 0xd8) {
        return None;
    }
    loop {
        if b.next()? != 0xff {
            return None;
        }
        let mut m = b.next()?;
        while m == 0xff {
            m = b.next()?;
        }
        match m {
            0x01 | 0xd0..=0xd8 => continue,
            0xd9 | 0xda => return None,
            0xc0..=0xcf if !matches!(m, 0xc4 | 0xc8 | 0xcc) => {
                let mut f = [0xff, 0xd8, 0xff, m, 0, 0, 0, 0, 0, 0, 0, 0];
                for x in &mut f[4..] {
                    *x = b.next()?;
                }
                return Some(f);
            }
            _ => {
                let len = u16::from_be_bytes([b.next()?, b.next()?]) as usize;
                b.skip_bytes(len.checked_sub(2)?)?;
            }
        }
    }
}

/// The bytes a base64 text decodes to (its alphabet's characters up to the padding, white space skipped), and its first `head` bytes
/// decoded (fewer when the text is shorter). None: a character that is no base64 (the worker then reads it and answers).
fn b64_size_and_head(text: &str, head: usize) -> Option<(usize, Vec<u8>)> {
    let (mut chars, mut acc, mut nbits) = (0usize, 0u32, 0u32);
    let mut out = Vec::with_capacity(head.min(text.len()));
    let mut pad = 0usize;
    for &c in text.as_bytes() {
        if c == b'=' {
            pad += 1;
            if pad > 2 {
                return None;
            }
            continue;
        }
        if pad > 0 && !c.is_ascii_whitespace() {
            return None; // "=" only at the end: a payload with data after it is no base64 (its size would be under-counted)
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        let v = b64_value(c)?;
        chars += 1;
        if out.len() < head {
            acc = acc << 6 | v;
            nbits += 6;
            if nbits >= 8 {
                nbits -= 8;
                out.push((acc >> nbits) as u8);
                acc &= (1 << nbits) - 1;
            }
        }
    }
    Some((chars * 6 / 8, out))
}

/// An image's size in pixels from its file's first bytes, for the four formats DeepSeek takes (told from the content: PNG's IHDR,
/// GIF's screen, WebP's VP8 / VP8L / VP8X header, JPEG's first frame header). None: no such header in these bytes.
pub fn header_size(b: &[u8]) -> Option<(u64, u64)> {
    let be16 = |i: usize| b.get(i..i + 2).map(|x| u16::from_be_bytes([x[0], x[1]]) as u64);
    let le16 = |i: usize| b.get(i..i + 2).map(|x| u16::from_le_bytes([x[0], x[1]]) as u64);
    let le24 = |i: usize| b.get(i..i + 3).map(|x| x[0] as u64 | (x[1] as u64) << 8 | (x[2] as u64) << 16);
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.get(12..16) == Some(&b"IHDR"[..]) {
        let w = u32::from_be_bytes(b.get(16..20)?.try_into().ok()?) as u64;
        let h = u32::from_be_bytes(b.get(20..24)?.try_into().ok()?) as u64;
        return Some((w, h));
    }
    if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        return Some((le16(6)?, le16(8)?));
    }
    if b.starts_with(b"RIFF") && b.get(8..12) == Some(&b"WEBP"[..]) {
        return match b.get(12..16)? {
            b"VP8 " if b.get(23..26) == Some(&[0x9du8, 0x01, 0x2a][..]) => Some((le16(26)? & 0x3fff, le16(28)? & 0x3fff)),
            b"VP8L" if b.get(20) == Some(&0x2fu8) => {
                let v = u32::from_le_bytes(b.get(21..25)?.try_into().ok()?);
                Some(((v & 0x3fff) as u64 + 1, ((v >> 14) & 0x3fff) as u64 + 1))
            }
            b"VP8X" => Some((le24(24)? + 1, le24(27)? + 1)),
            _ => None,
        };
    }
    if b.starts_with(&[0xff, 0xd8]) {
        let mut i = 2;
        loop {
            if *b.get(i)? != 0xff {
                return None;
            }
            while *b.get(i)? == 0xff {
                i += 1;
            }
            let m = *b.get(i)?;
            i += 1;
            match m {
                0x01 | 0xd0..=0xd8 => continue,
                0xd9 | 0xda => return None,
                0xc0..=0xcf if !matches!(m, 0xc4 | 0xc8 | 0xcc) => return Some((be16(i + 5)?, be16(i + 3)?)),
                _ => i += be16(i)? as usize,
            }
        }
    }
    None
}

/// How much of an inline image is decoded to find its size: its header (a JPEG's frame header may follow a large EXIF or ICC
/// segment). An image whose size is not in it is checked by the worker.
const HEADER_BYTES: usize = 1 << 20;

/// DeepSeek's limits on what a request's inline images show before any of them is read: 32 MiB an image, 64 MiB of images a request,
/// 8,192 pixels a side (4,096 at 15 or more images) from each header. Checked before a stream opens, so a refusal is the protocol's
/// 400, not an error event in a 200. URL images are checked by their PLAN.
pub fn check_inline(records: &[Value]) -> Result<(), String> {
    let side = side_limit(records.len());
    let mut total = 0usize;
    for (i, r) in records.iter().enumerate() {
        let Some((bytes, head)) = inline_payload(r).and_then(|t| b64_size_and_head(t, HEADER_BYTES)) else { continue };
        if bytes > MAX_IMAGE_BYTES {
            return Err(format!("at most {} MiB an image; image {} is {} bytes", MAX_IMAGE_BYTES >> 20, i + 1, bytes));
        }
        total += bytes;
        if total > MAX_REQUEST_IMAGE_BYTES {
            return Err(format!("at most {} MiB of images per request; the images of this request take more than that", MAX_REQUEST_IMAGE_BYTES >> 20));
        }
        if let Some((w, h)) = header_size(&head) {
            if w > side || h > side {
                return Err(format!("at most {side} pixels a side{}; image {} is {} x {}", if side == MAX_SIDE_MANY { " for a request of 15 or more images" } else { "" }, i + 1, w, h));
            }
        }
    }
    Ok(())
}

/// The prompt's ids with each placeholder expanded into its image's span, and the spans' starts.
pub fn expand(ids: &[u32], rows: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let extra: usize = rows.iter().map(|&r| r as usize - 1).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut starts = Vec::with_capacity(rows.len());
    let mut k = 0;
    for &t in ids {
        if t == IMAGE_TOKEN_ID {
            starts.push(out.len() as u32);
            out.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(rows[k] as usize));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, starts))
}

/// The bytes of the SUBMIT's span table for n images: u32 n, then {u32 start, u32 rows, u64 hash} each.
fn span_table_len(n: usize) -> usize {
    4 + 16 * n
}

/// The prompt with each image's placeholder written once per row of its image, each a special range of its own (so that the prompt
/// encodes to the expanded ids), and where each image's run starts in the result (byte offsets). The images are the special ranges
/// that spell the placeholder; the same spelling typed in a message is plain text and is left as it is.
pub fn expand_text(prompt: &crate::tokenizer::Rendered, rows: &[u32]) -> Result<(crate::tokenizer::Rendered, Vec<usize>), String> {
    let ph = crate::encoding::IMAGE_PLACEHOLDER;
    let text = &prompt.text;
    let n = prompt.ranges.iter().filter(|r| text.get((*r).clone()) == Some(ph)).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let mut out = crate::tokenizer::Rendered { text: String::with_capacity(text.len()), ranges: Vec::with_capacity(prompt.ranges.len()) };
    let mut ats = Vec::with_capacity(n);
    let mut last = 0;
    for r in &prompt.ranges {
        out.push_plain(&text[last..r.start]);
        if &text[r.clone()] == ph {
            ats.push(out.text.len());
            for _ in 0..rows[ats.len() - 1] {
                out.push_special(ph);
            }
        } else {
            out.push_special(&text[r.clone()]);
        }
        last = r.end;
    }
    out.push_plain(&text[last..]);
    Ok((out, ats))
}

/// The starts of the image spans in expanded ids: each run of `rows[k]` image ids, in order. An error when
/// the ids hold other image ids than those spans (the engine refuses such a prompt).
pub fn span_starts(ids: &[u32], rows: &[u32]) -> Result<Vec<u32>, String> {
    let mut starts = Vec::with_capacity(rows.len());
    let mut i = 0;
    while i < ids.len() {
        if ids[i] != IMAGE_TOKEN_ID {
            i += 1;
            continue;
        }
        let Some(&r) = rows.get(starts.len()) else { return Err("the prompt has more image ids than images".into()) };
        let end = i + r as usize;
        if end > ids.len() || ids[i..end].iter().any(|&t| t != IMAGE_TOKEN_ID) {
            return Err("an image's ids are cut short".into());
        }
        starts.push(i as u32);
        i = end;
    }
    if starts.len() != rows.len() {
        return Err(format!("the prompt has {} image spans for {} images", starts.len(), rows.len()));
    }
    Ok(starts)
}

/// The SUBMIT's image part (after prompt[]): u32 n, {u32 start, u32 rows, u64 hash} per image, the rows.
/// The rows are already in place in `e.data`; this writes the table in front of them and hands the
/// buffer over, without copying the rows.
pub fn payload(starts: &[u32], e: Encoded) -> Vec<u8> {
    assert_eq!(starts.len(), e.rows.len(), "one span per image");
    let mut v = e.data;
    let table = &mut v[..span_table_len(starts.len())];
    table[..4].copy_from_slice(&(starts.len() as u32).to_le_bytes());
    for i in 0..starts.len() {
        let at = 4 + 16 * i;
        table[at..at + 4].copy_from_slice(&starts[i].to_le_bytes());
        table[at + 4..at + 8].copy_from_slice(&e.rows[i].to_le_bytes());
        table[at + 8..at + 16].copy_from_slice(&e.hashes[i].to_le_bytes());
    }
    v
}

/// The encoder's request, serialised from the image records in place.
#[derive(serde::Serialize)]
struct EncodeRequest<'a> {
    images: &'a [Value],
    max_rows: usize,
}

impl EncodeRequest<'_> {
    /// The request's JSON in a buffer of exactly its size: measured first, so that megabytes of inline
    /// images are not also held in the slack of a buffer grown by doubling.
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        struct Count(usize);
        impl std::io::Write for Count {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0 += b.len();
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut n = Count(0);
        serde_json::to_writer(&mut n, self).map_err(|e| e.to_string())?;
        let mut v = Vec::with_capacity(n.0);
        serde_json::to_writer(&mut v, self).map_err(|e| e.to_string())?;
        Ok(v)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_over_lease_answer_is_a_charge_bug_only_for_a_real_mismatch() {
        let (claim, more) = (35_670_622u64, 35_670_623u64);
        assert!(first_look_over_lease_line(claim, more).contains("a charge bug"), "a worker's charge over the claim is a charge bug");
        assert!(pixel_over_lease_error(2, claim, more).contains("a charge bug"), "the same for a pixel call");
        for asked in [claim, claim - 1] {
            let line = first_look_over_lease_line(claim, asked);
            assert!(!line.contains("charge bug"), "a worker that asks the claim itself is no charge bug: {line}");
            assert!(line.contains(&claim.to_string()) && line.contains("asked again"), "the line still names the claim and the retry: {line}");
            let e = pixel_over_lease_error(2, claim, asked);
            assert!(!e.contains("charge bug") && e.starts_with("image 2:"), "{e}");
        }
    }

    /// A request over the engine's largest lease is too large (413, DeepSeek's "Request Too Large"), a request error all the same.
    #[test]
    fn a_request_over_the_largest_lease_is_too_large() {
        let e = "at most 1434 MiB of image memory per request (the engine's largest lease); this request's images need 1500 MiB";
        assert!(is_too_large(e) && is_request_error(e), "{e}");
    }

    #[test]
    fn expands_placeholders() {
        let (ids, st) = expand(&[0, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID], &[3, 4]).unwrap();
        assert_eq!(ids.len(), 3 + 3 + 4);
        assert_eq!(st, vec![2, 6]);
        assert!(ids[2..5].iter().all(|&t| t == IMAGE_TOKEN_ID) && ids[5] == 6);
        assert!(expand(&[IMAGE_TOKEN_ID], &[3, 3]).is_err());
    }

    /// A stand-in for tools/vision/vision_encoder.py: answers one request with `reply`, then the rows
    /// of its images (zeros) when `send_rows`; otherwise it sends nothing more and keeps the connection
    /// open. Returns its address and, when it is done, the request it was sent.
    pub(crate) async fn fake_encoder(reply: Value, send_rows: bool) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            let hdr = reply.to_string().into_bytes();
            s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
            s.write_all(&hdr).await.unwrap();
            if send_rows {
                let rows: u64 = reply["images"].as_array().map_or(0, |a| a.iter().map(|i| i["rows"].as_u64().unwrap()).sum());
                let n = rows as usize * IMAGE_DIM * 2;
                s.write_all(&(n as u64).to_le_bytes()).await.unwrap();
                let _ = s.write_all(&row_bytes(n)).await;
            } else {
                // the client must answer from the header alone: nothing else ever comes
                let _ = s.read(&mut [0u8; 1]).await;
            }
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// What the stand-in encoder sends as rows: a pattern, so that a test sees where each byte lands.
    fn row_bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[tokio::test]
    async fn rows_land_in_the_submit_part_without_a_copy() {
        let rows = [3u32, 5, 4];
        let (addr, _enc) = fake_encoder(reply_with_rows(&rows), true).await;
        let e = encode(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        let n = 12 * IMAGE_DIM * 2;
        assert_eq!(e.data.len(), 4 + 16 * 3 + n, "room for the span table, then the rows");
        let (at, hashes) = (e.data.as_ptr(), e.hashes.clone());
        let part = payload(&[7, 20, 40], e);
        assert_eq!(part.as_ptr(), at, "the same buffer: the rows are not copied");
        // the layout the engine reads (docs/protocol.md): u32 n, {u32 start, u32 rows, u64 hash} each, the rows
        let mut want = 3u32.to_le_bytes().to_vec();
        for (i, (start, r)) in [7u32, 20, 40].iter().zip(rows).enumerate() {
            want.extend_from_slice(&start.to_le_bytes());
            want.extend_from_slice(&r.to_le_bytes());
            want.extend_from_slice(&hashes[i].to_le_bytes());
        }
        want.extend_from_slice(&row_bytes(n));
        assert!(part == want, "span table and rows as before");
        // and the request the encoder gets is the same JSON as before, plus the cap
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let recs = vec![json!({"url": "data:image/png;base64,QUJD", "detail": "high"})];
        encode(&addr, &recs, T, 123).await.unwrap();
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": 123}));
        let bytes = EncodeRequest { images: &recs, max_rows: 123 }.to_bytes().unwrap();
        assert_eq!(bytes, json!({"images": recs, "max_rows": 123}).to_string().into_bytes());
        assert_eq!(bytes.capacity(), bytes.len(), "sized once");
    }

    pub(crate) fn reply_with_rows(rows: &[u32]) -> Value {
        json!({"ok": true, "images": rows.iter().enumerate().map(|(i, r)| json!({"rows": r, "hash": i})).collect::<Vec<_>>()})
    }

    fn records(n: usize) -> Vec<Value> {
        vec![json!({"url": "data:image/png;base64,AAAA"}); n]
    }

    const T: Duration = Duration::from_secs(20);

    #[tokio::test]
    async fn hundred_small_images_pass() {
        // 100 images of 383 rows (768 x 768) are 38,300 rows: under the default cap
        let rows = vec![383u32; 100];
        assert!(rows.iter().sum::<u32>() as usize <= DEFAULT_MAX_IMAGE_ROWS);
        let (h, _) = spans(&reply_with_rows(&rows), 100, DEFAULT_MAX_IMAGE_ROWS).unwrap();
        assert_eq!(h, rows);
        // and end to end with the stand-in encoder (short spans, so the test moves 3 MB rather than 392)
        let (addr, enc) = fake_encoder(reply_with_rows(&[3; 100]), true).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.rows.len(), e.data.len()), (100, 4 + 16 * 100 + 300 * IMAGE_DIM * 2));
        let sent = enc.await.unwrap();
        assert_eq!(sent["max_rows"], DEFAULT_MAX_IMAGE_ROWS, "the encoder is told the cap");
        assert_eq!(sent["images"].as_array().unwrap().len(), 100);
    }

    #[tokio::test]
    async fn rows_over_the_cap_are_refused_before_any_row_is_read() {
        // 41 full-size images (994 rows each) are 40,754 rows: over the default cap of 40,000
        let (addr, _enc) = fake_encoder(reply_with_rows(&[994; 41]), false).await;
        let t0 = Instant::now();
        let e = encode(&addr, &records(41), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 40000 image tokens per request (--max-image-rows); the images and video frames of this request take 40754");
        assert!(is_request_error(&e), "answered 400, not 503");
        assert!(t0.elapsed() < Duration::from_secs(5), "refused from the reply's header, without waiting for rows");
        // 40 of them are exactly 39,760: allowed
        assert!(spans(&reply_with_rows(&[994; 40]), 40, DEFAULT_MAX_IMAGE_ROWS).is_ok());
    }

    #[test]
    fn an_image_without_its_hash_is_refused() {
        // with no hash every image would compare as one (hash 0) in the front-end's and the engine's reuse checks
        let no_hash = json!({"ok": true, "images": [{"rows": 3}]});
        assert_eq!(spans(&no_hash, 1, DEFAULT_MAX_IMAGE_ROWS).unwrap_err(), "image encoder: an image without its hash");
        let frame = json!({"image": {"rows": rows_of_grid(1, 1), "grid": [1, 1]}});
        assert_eq!(image_frame(&frame).unwrap_err(), "image encoder: an image without its hash");
        let with_hash = json!({"image": {"rows": rows_of_grid(1, 1), "grid": [1, 1], "hash": 7}});
        assert_eq!(image_frame(&with_hash).unwrap().1, 7);
    }

    #[tokio::test]
    async fn the_cap_is_a_setting() {
        // exactly at the cap passes, one row over does not
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 12).is_ok());
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 11).unwrap_err().starts_with("at most 11 image tokens"));
        // raised, 100 full-size images fit; the engine's frame limit is the ceiling whatever is asked
        assert!(spans(&reply_with_rows(&[994; 100]), 100, MAX_TOTAL_IMAGE_ROWS).is_ok());
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        encode(&addr, &records(1), T, usize::MAX).await.unwrap();
        assert_eq!(enc.await.unwrap()["max_rows"], MAX_TOTAL_IMAGE_ROWS);
        assert!(MAX_TOTAL_IMAGE_ROWS * IMAGE_DIM * 2 + (8 << 20) <= crate::protocol::MAX_FRAME);
    }

    #[tokio::test]
    async fn errors_are_sorted_into_the_requests_and_the_encoders() {
        // an encoder that knows the cap stops early and says so: the request's fault
        let stop = json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 41 of 100 images already take 40754"});
        let (addr, _enc) = fake_encoder(stop, false).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
        // an unreadable image: the request's fault, as before
        let (addr, _enc) = fake_encoder(json!({"ok": false, "error": "cannot identify image file"}), false).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "cannot read the image: cannot identify image file");
        assert!(is_request_error(&e));
        // more than 100 images never reaches the encoder
        let e = encode("127.0.0.1:1", &records(101), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 100 images per request");
        // a broken or absent encoder is not the request's fault
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3, 3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(!is_request_error(&e), "{e}");
        let (addr, _enc) = fake_encoder(reply_with_rows(&[2000]), true).await;
        assert!(!is_request_error(&encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err()));
        // no encoder at the address: a refused connection here; a system that answers a closed port by taking the connection and
        // ending it gives the encoder's read or write error instead. Either way the encoder's fault, named as the encoder's.
        let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().to_string();
        let e = encode(&gone, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!((e.starts_with("the image encoder is not reachable") || e.starts_with("image encoder: ")) && !is_request_error(&e), "{e}");
        // an encoder that takes the connection and drops it at once: the same, on every system
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dropper = l.local_addr().unwrap().to_string();
        let _accepts = tokio::spawn(async move {
            while let Ok((c, _)) = l.accept().await {
                drop(c);
            }
        });
        let e = encode(&dropper, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("image encoder: ") && !is_request_error(&e), "{e}");
    }

    #[test]
    fn expands_text_and_finds_spans() {
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let mut p = crate::tokenizer::Rendered::plain("a");
        p.push_special(ph);
        p.push_plain(&format!("b{ph}c")); // typed in a message: text, not an image
        p.push_special(ph);
        let (t, at) = expand_text(&p, &[3, 4]).unwrap();
        assert_eq!(t.text, format!("a{}b{ph}c{}", ph.repeat(3), ph.repeat(4)));
        let b = 1 + 3 * ph.len() + 1 + ph.len() + 1;
        assert_eq!(at, vec![1, b]);
        let n = ph.len();
        let want: Vec<_> = (0..3).map(|k| 1 + k * n..1 + (k + 1) * n).chain((0..4).map(|k| b + k * n..b + (k + 1) * n)).collect();
        assert_eq!(t.ranges, want, "one range a row; the typed spelling is none");
        assert!(expand_text(&p, &[3, 3, 3]).is_err(), "the typed spelling is no image");
        assert!(expand_text(&crate::tokenizer::Rendered::plain(ph), &[3]).is_err());
        let ids = [0, 5, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7];
        assert_eq!(span_starts(&ids, &[3, 4]).unwrap(), vec![2, 6]);
        assert!(span_starts(&ids, &[3, 3]).is_err());
        assert!(span_starts(&ids, &[3]).is_err());
        assert!(span_starts(&ids, &[4, 4]).is_err());
    }

    // ------------------------------------------------------------------ pixels (--vision engine)

    /// What a stand-in media worker answers for an image: its padded pixels are `fill` bytes, 588 x n_h x n_w of them.
    #[derive(Clone, Copy)]
    pub(crate) struct Img {
        pub n_h: u16,
        pub n_w: u16,
        pub fill: u8,
        pub hash: u64,
    }

    /// The frames the media worker answers for `imgs`: one per image, `({"ok": true, "image": {rows, hash, grid, ms, bytes}}, its
    /// padded pixels)`, then the end frame `({"ok": true, "images": n}, no bytes)`.
    pub(crate) fn media_frames(imgs: &[Img]) -> Vec<(Value, Vec<u8>)> {
        let mut v: Vec<(Value, Vec<u8>)> = imgs
            .iter()
            .map(|i| {
                let (lh, lw) = ((i.n_h as u64).div_ceil(3), (i.n_w as u64).div_ceil(3));
                let bytes = 588 * i.n_h as usize * i.n_w as usize;
                (json!({"ok": true, "image": {"rows": rows_of_grid(i.n_h as u64, i.n_w as u64), "hash": i.hash, "grid": [i.n_h, i.n_w, lh, lw], "ms": 1.0, "bytes": bytes}}), vec![i.fill; bytes])
            })
            .collect();
        v.push((json!({"ok": true, "images": imgs.len()}), Vec::new()));
        v
    }

    /// A stand-in for tools/vision/media_worker.py: answers one request with `frames`, each as `u32 len, JSON, u64 len, bytes`. After
    /// the frame at index `pause.0` it waits for `pause.1` to be notified (a test looks at the reader meanwhile). After the last frame
    /// it keeps the connection open until the reader goes. Returns its address and the request it was sent.
    pub(crate) async fn fake_media_frames(frames: Vec<(Value, Vec<u8>)>, pause: Option<(usize, std::sync::Arc<tokio::sync::Notify>)>) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            for (i, (j, data)) in frames.into_iter().enumerate() {
                let hdr = j.to_string().into_bytes();
                if s.write_all(&(hdr.len() as u32).to_le_bytes()).await.is_err() || s.write_all(&hdr).await.is_err() {
                    break;
                }
                if s.write_all(&(data.len() as u64).to_le_bytes()).await.is_err() || s.write_all(&data).await.is_err() {
                    break;
                }
                if let Some((at, n)) = &pause {
                    if *at == i {
                        n.notified().await;
                    }
                }
            }
            let _ = s.read(&mut [0u8; 1]).await;
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// The pixel part as engine/server/tests/pixels_test.cpp's `frame()` lays it out after the prompt, for images in `spans`
    /// order: u32 n, {start, rows, hash} each, the grids (u16 n_h, u16 n_w) padded to 8, each image's bytes padded to 8.
    fn pixel_part(starts: &[u32], imgs: &[Img], salt: u64) -> Vec<u8> {
        let mut p = (imgs.len() as u32).to_le_bytes().to_vec();
        for (s, i) in starts.iter().zip(imgs) {
            p.extend((*s).to_le_bytes());
            p.extend((rows_of_grid(i.n_h as u64, i.n_w as u64) as u32).to_le_bytes());
            p.extend((i.hash ^ salt).to_le_bytes());
        }
        let mut g = Vec::new();
        for i in imgs {
            g.extend(i.n_h.to_le_bytes());
            g.extend(i.n_w.to_le_bytes());
        }
        g.resize(pad8(g.len()), 0);
        p.extend(g);
        for i in imgs {
            let mut px = vec![i.fill; 588 * i.n_h as usize * i.n_w as usize];
            px.resize(pad8(px.len()), 0);
            p.extend(px);
        }
        p
    }

    /// The images of pixels_test's `three` (grids 3 x 3, 39 x 39, 5 x 7; starts 10, 20, 400; hash 0x1111 x i; fill i).
    pub(crate) fn three() -> Vec<Img> {
        vec![Img { n_h: 3, n_w: 3, fill: 1, hash: 0x1111 }, Img { n_h: 39, n_w: 39, fill: 2, hash: 0x2222 }, Img { n_h: 5, n_w: 7, fill: 3, hash: 0x3333 }]
    }

    #[test]
    fn the_grid_rule_is_the_engines() {
        // pixels_test: rows_of({3,3}) == 4, {39,39} == 184, {5,7} == 10, {93,93} == 31 x 32 + 2
        assert_eq!([rows_of_grid(3, 3), rows_of_grid(39, 39), rows_of_grid(5, 7), rows_of_grid(93, 93)], [4, 184, 10, 31 * 32 + 2]);
        // 588 x 35 = 20,580 pads by 4; 588 x 9 pads by 4; 588 x 2 by none (pixels_test)
        assert_eq!([pad8(588 * 35) - 588 * 35, pad8(588 * 9) - 588 * 9, pad8(588 * 2) - 588 * 2], [4, 4, 0]);
    }

    #[tokio::test]
    async fn a_pixel_part_is_the_frame_pixels_test_reads() {
        let imgs = three();
        let (addr, enc) = fake_media_frames(media_frames(&imgs), None).await;
        let recs = vec![json!({"type": "image", "url": "data:image/png;base64,AAAA"}); 3];
        let e = encode_pixels(&addr, &recs, T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert!(e.pixels, "the part says it carries pixels");
        assert_eq!(e.rows, vec![4, 184, 10]);
        let part = payload(&[10, 20, 400], e);
        assert!(part == pixel_part(&[10, 20, 400], &imgs, ENGINE_ENCODER_KIND), "the part equals pixels_test's well-formed layout, byte for byte");
        // the offsets pixels_test checks: grids at 4 + 16 n, the first image at the padded grids' end, the last ends the part
        let data_at = 4 + 16 * 3 + 16;
        assert_eq!(part[data_at], 1);
        assert_eq!(part[data_at + pad8(588 * 9)], 2);
        assert_eq!(part[data_at + pad8(588 * 9) + pad8(588 * 39 * 39)], 3);
        assert_eq!(data_at + pad8(588 * 9) + pad8(588 * 39 * 39) + pad8(588 * 35), part.len());
        // and the worker is asked what the container is asked: the records and the rows cap
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": DEFAULT_MAX_IMAGE_ROWS}));
    }

    #[tokio::test]
    async fn the_encoders_kind_is_in_the_hash() {
        let imgs = vec![Img { n_h: 3, n_w: 3, fill: 9, hash: 0xabcd }];
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels(&addr, &[json!({"url": "x"})], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!(e.hashes, vec![0xabcd ^ ENGINE_ENCODER_KIND]);
        assert_ne!(e.hashes[0], 0xabcd, "the same image under the container's encoder has another hash");
        // the container's hash is sent as the encoder made it
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.hashes[0], e.pixels), (0, false));
    }

    #[tokio::test]
    async fn a_grid_that_is_not_its_rows_is_the_workers_fault() {
        let imgs = three();
        let mut frames = media_frames(&imgs);
        frames[1].0["image"]["grid"] = json!([39, 40, 13, 14]);
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "image encoder: the grid does not match its rows");
        assert!(!is_request_error(&e) && !is_too_large(&e), "a 503, not the request's fault");
        // pixels that are not the grid's bytes
        let mut frames = media_frames(&imgs);
        frames[2].1.truncate(10);
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.contains("do not match the grid") && !is_request_error(&e), "{e}");
        // an end frame that counts other than the images sent
        let mut frames = media_frames(&imgs);
        frames[3].0 = json!({"ok": true, "images": 2});
        let (addr, _enc) = fake_media_frames(frames, None).await;
        assert_eq!(encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err(), "image encoder: wrong number of images");
    }

    #[tokio::test]
    async fn an_image_over_the_engines_rows_is_refused_before_its_pixels() {
        // 96 x 96 patches make 1,058 rows: under the span cap of 1,100 and over the 1,024 the engine takes
        let imgs = vec![Img { n_h: 96, n_w: 96, fill: 0, hash: 1 }];
        assert_eq!(rows_of_grid(96, 96), 1058);
        let mut frames = media_frames(&imgs);
        frames[0].1.clear(); // no pixels follow: the frame's JSON alone is refused
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: it takes 1058 rows") && is_request_error(&e) && !is_too_large(&e), "{e}");
    }

    /// An error frame after two image frames: the reply ends there, what came before is dropped (nothing returned, nothing counted),
    /// and the error is the one a worker that answered the error alone would have given.
    #[tokio::test]
    async fn an_error_frame_after_two_images_drops_both() {
        let imgs = three();
        let said = "cannot identify image file";
        let mut frames = media_frames(&imgs[..2]);
        frames.truncate(2);
        frames.push((json!({"ok": false, "error": said}), Vec::new()));
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let b = ImageMemory::new();
        let held = b.hold();
        let e = encode_pixels_counted(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, MAX_PIXEL_PART, Some(&held)).await.unwrap_err();
        assert_eq!(e, format!("cannot read the image: {said}"));
        assert!(is_request_error(&e) && !is_too_large(&e));
        assert_eq!(b.image_bytes(), 0, "what the two images counted is given back");
        // the worker's own cap: it stops at the image that crosses it, whatever came before
        let mut frames = media_frames(&imgs[..2]);
        frames.truncate(2);
        frames.push((json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 3 of 3 images already take 40754"}), Vec::new()));
        let (addr, _enc) = fake_media_frames(frames, None).await;
        let e = encode_pixels(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
    }

    /// A 32 MiB JPEG of APP segments of 64 KiB, its frame header at the end: its bytes and the offset of each segment's end.
    fn deep_jpeg_32m() -> (Vec<u8>, Vec<usize>) {
        let mut j = vec![0xff, 0xd8];
        let mut ends = Vec::new();
        while j.len() < (32 << 20) - (1 << 17) {
            j.extend_from_slice(&[0xff, 0xe2, 0xff, 0xff]);
            j.extend(std::iter::repeat_n(7u8, 0xfffd));
            ends.push(j.len());
        }
        j.extend_from_slice(&[0xff, 0xc0, 0, 17, 8, 0x02, 0xee, 0x03, 0xe8, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        (j, ends)
    }

    /// The walk on its own thread, at most `limit`: its time, or None when it did not end in it (the thread is left to finish).
    fn walk_within(t: String, limit: Duration) -> Option<Duration> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let f = jpeg_frame_b64(&t);
            let _ = tx.send((t0.elapsed(), f));
        });
        let (took, f) = rx.recv_timeout(limit).ok()?;
        assert_eq!(f.map(|f| header_size(&f)), Some(Some((1000, 750))), "the frame header found");
        Some(took)
    }

    /// The walk is linear in the text whatever white space it holds: a 32 MiB JPEG with one line break near the end of every
    /// 64 KiB segment (crafted: a walk that rescans each segment up to its break is quadratic, seconds a segment), and the same
    /// image as MIME writes it, a break every 76 characters. The 5 s limit tells linear from quadratic in any build (the quadratic
    /// walk takes seconds a segment); a release build also holds each walk under 1 s (debug builds and parallel tests vary).
    #[test]
    fn a_jpeg_walk_through_base64_is_linear_whatever_its_white_space() {
        let (j, ends) = deep_jpeg_32m();
        let t = base64(&j);
        let mut crafted = String::with_capacity(t.len() + ends.len());
        let mut from = 0;
        for &e in &ends {
            let at = ((e - 40) / 3) * 4 + 2; // inside a group, 40 bytes before the segment's end
            crafted.push_str(&t[from..at]);
            crafted.push('\n');
            from = at;
        }
        crafted.push_str(&t[from..]);
        let took = walk_within(crafted, Duration::from_secs(5)).expect("a break inside each segment: the walk did not end in 5 s");
        assert!(cfg!(debug_assertions) || took < Duration::from_secs(1), "a break inside each segment: {took:?}");
        let mime: String = t.as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        let took = walk_within(mime, Duration::from_secs(5)).expect("MIME lines: the walk did not end in 5 s");
        assert!(cfg!(debug_assertions) || took < Duration::from_secs(1), "MIME lines: {took:?}");
    }

    /// The JPEG walk through base64 finds what the walk over bytes finds, with line breaks anywhere, and nothing for a BMP.
    #[test]
    fn a_jpeg_frame_is_found_through_its_base64() {
        let mut j = vec![0xff, 0xd8];
        for _ in 0..5 {
            j.extend_from_slice(&[0xff, 0xe2, 0xff, 0xff]);
            j.extend(std::iter::repeat_n(7u8, 0xfffd));
        }
        j.extend_from_slice(&[0xff, 0xc2, 0, 17, 8, 0x02, 0xee, 0x03, 0xe8, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        j.extend(std::iter::repeat_n(0u8, 999));
        let t = base64(&j);
        let f = jpeg_frame_b64(&t).expect("found");
        assert_eq!(header_size(&f), Some((1000, 750)));
        assert_eq!(crate::charge::fields_of(&f, j.len() as u64), crate::charge::fields_of(&j, j.len() as u64), "the same fields as from the bytes");
        let broken: String = t.as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        assert_eq!(jpeg_frame_b64(&broken), Some(f), "line breaks anywhere");
        let mut bmp = b"BM".to_vec();
        bmp.resize(4096, 0);
        assert_eq!(jpeg_frame_b64(&base64(&bmp)), None);
        assert_eq!(jpeg_frame_b64(&base64(&j[..j.len() / 2])), None, "cut before its frame header");
    }

    /// The pixels are counted as the frames arrive; a request is refused after the frame that crosses it.
    #[tokio::test]
    async fn the_image_memory_is_counted_as_frames_arrive() {
        let imgs = vec![Img { n_h: 39, n_w: 39, fill: 1, hash: 1 }; 3]; // 894,348 bytes each
        let one = pad8(588 * 39 * 39);
        let head = 4 + 16 * 3 + pad8(12);
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), Some((1, gate.clone()))).await;
        let b = ImageMemory::new();
        let held = std::sync::Arc::new(b.hold());
        let (h2, a2) = (held.clone(), addr.clone());
        let task = tokio::spawn(async move { encode_pixels_counted(&a2, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, 400 << 20, Some(&*h2)).await });
        let t0 = Instant::now();
        while b.image_bytes() != head + 2 * one {
            assert!(t0.elapsed() < Duration::from_secs(10), "after two frames the part counts two images, saw {}", b.image_bytes());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!task.is_finished(), "the third frame has not been sent");
        gate.notify_one();
        let e = task.await.unwrap().unwrap();
        assert_eq!(e.data.len(), head + 3 * one);
        assert_eq!(b.image_bytes(), head + 3 * one);
        // a limit of 2 MiB: the first two images (1.7 MiB with the table) pass, the frame that crosses it is refused
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels_counted(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS, 2 << 20, None).await.unwrap_err();
        assert!(e.starts_with("at most 2 MiB of image pixels per request") && is_too_large(&e), "{e}");
        // and one of 1 MiB is crossed by the second frame, not the first
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..1]), None).await;
        assert!(encode_pixels_counted(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS, 1 << 20, None).await.is_ok());
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..2]), None).await;
        assert!(encode_pixels_counted(&addr, &records(2), T, DEFAULT_MAX_IMAGE_ROWS, 1 << 20, None).await.unwrap_err().contains("MiB of image pixels"));
        drop(held);
    }

    #[tokio::test]
    async fn a_part_over_the_frame_stage_is_refused_at_the_frame_that_crosses_it() {
        // 93 x 93 patches: 994 rows, 5,085,616 bytes padded; 82 fit the 400 MiB the engine stages a frame in, the 83rd does not
        let part = |n: usize| 4 + 16 * n + pad8(4 * n) + n * pad8(588 * 93 * 93);
        assert!(part(82) <= MAX_PIXEL_PART && part(83) > MAX_PIXEL_PART);
        // the same rule at a cap small enough to send: 4 of them are under 24 MiB, the 5th crosses it
        let imgs = vec![Img { n_h: 93, n_w: 93, fill: 0, hash: 1 }; 10];
        let (addr, _enc) = fake_media_frames(media_frames(&imgs), None).await;
        let e = encode_pixels_counted(&addr, &records(10), T, MAX_TOTAL_IMAGE_ROWS, 24 << 20, None).await.unwrap_err();
        assert!(e.starts_with("at most 24 MiB of image pixels per request") && is_too_large(&e), "{e}");
        // a cap above the stage is the stage
        let (addr, _enc) = fake_media_frames(media_frames(&imgs[..1]), None).await;
        assert!(encode_pixels_counted(&addr, &records(1), T, MAX_TOTAL_IMAGE_ROWS, usize::MAX, None).await.is_ok());
    }

    #[tokio::test]
    async fn the_workers_pixel_limit_is_too_large_not_a_bad_request() {
        let said = "Image size (41000000 pixels) exceeds limit of 40000000 pixels, could be decompression bomb DOS attack.";
        let (addr, _enc) = fake_media_frames(vec![(json!({"ok": false, "error": said}), Vec::new())], None).await;
        let e = encode_pixels(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, format!("cannot read the image: {said}"));
        assert!(is_too_large(&e) && is_request_error(&e));
        assert!(!is_too_large("cannot read the image: cannot identify image file"));
        assert_eq!(encode_pixels("127.0.0.1:1", &records(101), T, 1).await.unwrap_err(), "at most 100 images per request");
    }

    #[test]
    fn the_image_memory_counts_what_each_request_holds() {
        let b = ImageMemory::new();
        let held = b.hold();
        assert_eq!(b.image_bytes(), 0, "a request holds nothing until its images are read");
        held.set_bytes(5_000_000);
        let other = b.hold();
        other.set_bytes(40);
        assert_eq!(b.image_bytes(), 5_000_040);
        held.set_bytes(3_000_000);
        assert_eq!(b.image_bytes(), 3_000_040, "a request holds what it holds now");
        drop(held);
        assert_eq!(b.image_bytes(), 40);
        drop(other);
        assert_eq!(b.image_bytes(), 0);
    }

    // ---------------------------------------------------------------- PLAN and PIXELS (an engine of protocol version 8)

    /// An image the stand-in PLAN/PIXELS worker knows by its record: `{"url": "data:image/png;base64,P<w>x<h>x<bytes>x<tag>"}` (an
    /// http(s) URL of the same form is "fetched": its bytes come back with the plan). Its grid is the reference's for a small image
    /// (39 x 39 patches, 184 rows) unless the tag says otherwise; tag 400 is a broken file.
    fn pimg(w: u64, h: u64, bytes: u64, tag: u64) -> Value {
        json!({"url": format!("data:image/png;base64,P{w}x{h}x{bytes}x{tag}")})
    }
    fn purl(w: u64, h: u64, bytes: u64, tag: u64) -> Value {
        json!({"url": format!("https://example.invalid/P{w}x{h}x{bytes}x{tag}")})
    }
    fn parse_pimg(rec: &Value) -> Option<(u64, u64, u64, u64, bool)> {
        let u = rec.get("url").and_then(Value::as_str)?;
        let http = u.starts_with("https://");
        let t = u.rsplit_once('P')?.1;
        let v: Vec<u64> = t.split('x').map(|x| x.parse().unwrap()).collect();
        Some((v[0], v[1], v[2], v[3], http))
    }

    /// A stand-in worker for PLAN and PIXELS calls, any number of connections; every call it was sent is kept. `dead`: it closes every
    /// connection without an answer (a worker that does not answer). PIXELS of `{"data": ...}` (a URL image's bytes sent back) answers
    /// the grid and hash of the image the bytes say (their text is the record's own).
    pub(crate) async fn fake_worker(dead: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        fake_worker_reach(dead, true).await
    }

    /// `fake_worker`; `reach` false: a worker that cannot reach any http(s) host (its PLAN of a URL image answers code "unreachable").
    pub(crate) async fn fake_worker_reach(dead: bool, reach: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        fake_worker_full(dead, reach, std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)), true).await
    }

    /// `fake_worker_reach` with a ping switch (no ping is answered while `pings` is false) and, when `ends`,
    /// images that end the worker: tag 666 on its PLAN and PIXELS call, tag 667 on its PIXELS call only.
    pub(crate) async fn fake_worker_full(dead: bool, reach: bool, pings: std::sync::Arc<std::sync::atomic::AtomicBool>, ends: bool) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sent2 = sent.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = l.accept().await else { return };
                let (sent, pings) = (sent2.clone(), pings.clone());
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    s.read_exact(&mut body).await.unwrap();
                    let mut req: Value = serde_json::from_slice(&body).unwrap();
                    // a PLAN or PIXELS call's raw part: {"raw": n} in its record, n bytes after the JSON (kept as "_raw", base64, in what was
                    // sent)
                    if let Some(n) = req.get("pixels").or_else(|| req.get("plan")).and_then(|r| r.get("raw")).and_then(Value::as_u64) {
                        let mut raw = vec![0u8; n as usize];
                        s.read_exact(&mut raw).await.unwrap();
                        req["_raw"] = json!(base64(&raw));
                    }
                    sent.lock().unwrap().push(req.clone());
                    if dead {
                        return;
                    }
                    let tag = req.get("plan").or_else(|| req.get("pixels")).and_then(parse_pimg).map(|p| p.3);
                    if ends && (tag == Some(666) || (tag == Some(667) && req.get("pixels").is_some())) {
                        return;
                    }
                    if req.get("ping").is_some() {
                        if !pings.load(std::sync::atomic::Ordering::SeqCst) {
                            return;
                        }
                        // a ping: answered at once, whatever the worker's calls do
                        let h = json!({"ok": true}).to_string().into_bytes();
                        let mut out = (h.len() as u32).to_le_bytes().to_vec();
                        out.extend(h);
                        out.extend(0u64.to_le_bytes());
                        let _ = s.write_all(&out).await;
                        return;
                    }
                    if req.get("plan").and_then(parse_pimg).is_some_and(|p| p.3 == 900) {
                        tokio::time::sleep(Duration::from_secs(3)).await; // tag 900: a slow image (its worker busy, not dead)
                    }
                    let url_call = req.get("plan").and_then(|r| r.get("url")).and_then(Value::as_str).is_some_and(|u| u.starts_with("https://"));
                    let (hdr, data) = if !reach && url_call {
                        (json!({"ok": false, "code": "unreachable", "error": "image url's host could not be reached: [Errno -2] Name or service not known"}), Vec::new())
                    } else {
                        answer_of(&req)
                    };
                    let h = hdr.to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                });
            }
        });
        (addr, sent)
    }

    async fn fake_hung_counting() -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sent2 = sent.clone();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((mut s, _)) = l.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_ok() {
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    if s.read_exact(&mut body).await.is_ok() {
                        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                            sent2.lock().unwrap().push(v);
                        }
                    }
                }
                held.push(s);
            }
        });
        (addr, sent)
    }

    /// A worker that takes every call and never answers (a hung process): the connections stay open.
    async fn fake_hung() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((s, _)) = l.accept().await {
                held.push(s);
            }
        });
        addr
    }

    /// A stand-in worker that answers the first ping and then nothing at all (its calls and later pings get no answer): a worker that
    /// hangs after it was seen alive.
    async fn fake_hangs_after_one_ping() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let pings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((mut s, _)) = l.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_err() {
                    continue;
                }
                let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                if s.read_exact(&mut body).await.is_err() {
                    continue;
                }
                let ping = serde_json::from_slice::<Value>(&body).ok().is_some_and(|v| v.get("ping").is_some());
                if ping && pings.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    let h = json!({"ok": true}).to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                }
                held.push(s);
            }
        });
        addr
    }

    /// A worker that answered a ping and then stops answering pings is hung: down, whatever it answered before.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_fails_a_ping_after_a_good_one_is_down() {
        let h = fake_hangs_after_one_ping().await;
        let w = std::sync::Arc::new(Workers::new(Some(&h)).with_hung_after(Duration::from_millis(300)));
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_secs(5)).await.is_err());
        assert_eq!(w.down(), vec![true], "a worker whose ping failed is down, though an earlier ping was answered");
    }

    /// A stand-in PLAN/PIXELS worker that answers each call after `ms` milliseconds; it counts the most calls it had in flight at once.
    async fn fake_worker_slow(ms: u64) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (now, most) = (std::sync::Arc::new(AtomicUsize::new(0)), std::sync::Arc::new(AtomicUsize::new(0)));
        let most2 = most.clone();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                let (now, most) = (now.clone(), most2.clone());
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    s.read_exact(&mut body).await.unwrap();
                    let mut req: Value = serde_json::from_slice(&body).unwrap();
                    if let Some(n) = req.get("pixels").or_else(|| req.get("plan")).and_then(|r| r.get("raw")).and_then(Value::as_u64) {
                        let mut raw = vec![0u8; n as usize];
                        s.read_exact(&mut raw).await.unwrap();
                        req["_raw"] = json!(base64(&raw));
                    }
                    let n = now.fetch_add(1, SeqCst) + 1;
                    most.fetch_max(n, SeqCst);
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                    now.fetch_sub(1, SeqCst);
                    let (hdr, data) = answer_of(&req);
                    let h = hdr.to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                });
            }
        });
        (addr, most)
    }

    fn answer_of(req: &Value) -> (Value, Vec<u8>) {
        let (rec, plan) = match (req.get("plan"), req.get("pixels")) {
            (Some(r), _) => (r.clone(), true),
            (_, Some(r)) => (r.clone(), false),
            _ => return (json!({"ok": false, "error": "no call"}), Vec::new()),
        };
        // a URL image's bytes sent back (base64 in the record, or raw after the JSON): their text is the URL's own; an inline image's
        // bytes sent raw: its data URL again
        let rec = match rec.get("data").and_then(Value::as_str).or_else(|| req.get("_raw").and_then(Value::as_str)) {
            Some(d) => match String::from_utf8(b64d(d)).ok().filter(|t| parse_pimg(&json!({"url": t})).is_some()) {
                Some(t) => json!({"url": t}),
                None => json!({"url": format!("data:image/png;base64,{d}")}),
            },
            None => rec,
        };
        let Some((w, h, bytes, tag, http)) = parse_pimg(&rec) else { return (json!({"ok": false, "error": "cannot identify image file"}), Vec::new()) };
        if tag == 400 {
            return (json!({"ok": false, "error": "image file is truncated"}), Vec::new());
        }
        let side = req["max_side"].as_u64().unwrap_or(8192);
        if w > side || h > side {
            return (json!({"ok": false, "error": format!("the image is {w} x {h} pixels; at most {side} pixels a side")}), Vec::new());
        }
        // 401: PIXELS answers another grid than PLAN; 1024: the largest span (42 x 216 patches: 14 x 73 + 2 = 1,024 rows)
        let (nh, nw) = if tag == 401 && !plan { (36u64, 39u64) } else if tag == 1024 { (42, 216) } else { (39u64, 39u64) };
        let rows = rows_of_grid(nh, nw);
        let hash = 0x5000 + tag + if tag == 402 && !plan { 1 } else { 0 }; // 402: PIXELS answers another hash
        if plan {
            let data = if http { rec["url"].as_str().unwrap().as_bytes().to_vec() } else { Vec::new() };
            // the bytes a plan reports are the file's (`bytes` in the record); a fetched URL's are what came, here the URL's own text
            let b = if http { data.len() as u64 } else { bytes };
            (json!({"ok": true, "image": {"rows": rows, "hash": hash, "sha": format!("{hash:064x}"), "grid": [nh, nw, nh.div_ceil(3), nw.div_ceil(3)], "bytes": b, "width": w, "height": h, "ms": 1.0}}), data)
        } else {
            let px = vec![tag as u8; PATCH_BYTES * (nh * nw) as usize];
            (json!({"ok": true, "image": {"rows": rows, "hash": hash, "grid": [nh, nw, nh.div_ceil(3), nw.div_ceil(3)], "bytes": bytes, "ms": 1.0}}), px)
        }
    }

    fn b64d(s: &str) -> Vec<u8> {
        let v = |c: u8| match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            _ => 63,
        } as u32;
        let b: Vec<u8> = s.bytes().filter(|&c| c != b'=').collect();
        let mut out = Vec::new();
        for c in b.chunks(4) {
            let n = c.iter().enumerate().fold(0u32, |a, (i, &x)| a | v(x) << (18 - 6 * i));
            out.push((n >> 16) as u8);
            if c.len() > 2 {
                out.push((n >> 8) as u8);
            }
            if c.len() > 3 {
                out.push(n as u8);
            }
        }
        out
    }

    fn workers(addrs: &[&str]) -> std::sync::Arc<Workers> {
        std::sync::Arc::new(Workers::new(Some(&addrs.join(","))))
    }

    const PT: Duration = Duration::from_secs(10);

    #[test]
    fn base64_is_the_standard_one() {
        for (b, s) in [(&b""[..], ""), (b"f", "Zg=="), (b"fo", "Zm8="), (b"foo", "Zm9v"), (b"foobar", "Zm9vYmFy")] {
            assert_eq!(base64(b), s);
            assert_eq!(b64d(s), b);
        }
    }

    /// DeepSeek's limits at PLAN: 600 images taken and 601 refused; 8,192 pixels a side taken and 8,193 refused; 4,096 for a request of
    /// 15 images (the worker is told, and the front-end checks the answer too); 32 MiB an image and 64 MiB a request; no row cap of ours
    /// (600 images of 1,024 rows pass under the engine's 614,400), the engine's own cap refused over.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn deepseeks_limits_at_plan() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = |v: Vec<Value>| std::sync::Arc::new(v);
        let ok = plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 600]), PT, 614_400, None).await.unwrap();
        assert_eq!(ok.len(), 600, "600 images: DeepSeek's limit");
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 601]), PT, 614_400, None).await.unwrap_err().starts_with("at most 600 images"));
        assert_eq!(MAX_IMAGES, 600);
        // the sides, alone (the 8,192 rule)
        assert!(plan_images(&w, &recs(vec![pimg(8192, 100, 1000, 1)]), PT, 614_400, None).await.is_ok(), "8,192 a side is taken");
        let e = plan_images(&w, &recs(vec![pimg(8193, 100, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("at most 8192 pixels a side") && is_request_error(&e) && !is_too_large(&e), "{e}");
        let e = plan_images(&w, &recs(vec![pimg(100, 8193, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("at most 8192 pixels a side"), "{e}");
        // 15 images: 4,096 a side; 14: 8,192
        let mut v = vec![pimg(544, 544, 1000, 1); 14];
        v.push(pimg(4097, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v.clone()), PT, 614_400, None).await.unwrap_err().contains("at most 4096 pixels a side"));
        v.pop();
        v.push(pimg(4096, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v.clone()), PT, 614_400, None).await.is_ok());
        let mut v = vec![pimg(544, 544, 1000, 1); 13];
        v.push(pimg(8000, 100, 1000, 1));
        assert!(plan_images(&w, &recs(v), PT, 614_400, None).await.is_ok(), "14 images: 8,192 a side");
        assert!(sent.lock().unwrap().iter().any(|r| r["max_side"] == 4096) && sent.lock().unwrap().iter().any(|r| r["max_side"] == 8192), "the worker is told the side");
        // a worker that did not check: the front-end refuses from the plan's size
        assert_eq!(side_limit(15), 4096);
        // bytes: 32 MiB an image, 64 MiB a request
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1)]), PT, 614_400, None).await.is_ok());
        let e = plan_images(&w, &recs(vec![pimg(544, 544, (32 << 20) + 1, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("at most 32 MiB an image") && is_request_error(&e) && !is_too_large(&e), "a 400, as everywhere: {e}");
        assert!(plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1); 2]), PT, 614_400, None).await.is_ok(), "64 MiB exactly");
        let e = plan_images(&w, &recs(vec![pimg(544, 544, 32 << 20, 1), pimg(544, 544, 32 << 20, 2), pimg(544, 544, 1, 3)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("at most 64 MiB of images per request") && is_request_error(&e) && !is_too_large(&e), "a 400: {e}");
        // rows: no cap of ours; the engine's. 600 images of the largest span are 614,400 rows, the engine's default: taken
        let big = plan_images(&w, &recs(vec![pimg(3024, 588, 1000, 1024); 600]), PT, 614_400, None).await.unwrap();
        assert_eq!(big.iter().map(|p| p.rows as u64).sum::<u64>(), 614_400, "600 x 1,024 rows: no row cap of ours refuses them");
        let rows: u64 = ok.iter().map(|p| p.rows as u64).sum();
        assert_eq!(rows, 600 * 184);
        let e = plan_images(&w, &recs(vec![pimg(544, 544, 1000, 1); 600]), PT, rows - 1, None).await.unwrap_err();
        assert!(e.starts_with(&format!("at most {} image tokens per request (the engine's limit)", rows - 1)) && is_request_error(&e), "{e}");
    }

    /// A file the worker cannot read is refused at PLAN (400): the request never reaches the engine.
    #[tokio::test]
    async fn a_broken_file_is_refused_at_plan() {
        let (a, _) = fake_worker(false).await;
        let e = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image file is truncated") && is_request_error(&e), "{e}");
    }

    /// PLAN and PIXELS spread over the workers (the least busy first); a worker that does not answer is skipped and the call goes
    /// to the next; an answer, an error included, is final.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_spread_over_the_workers_and_a_dead_one_is_skipped() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        let p = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 40]), PT, 614_400, None).await.unwrap();
        let (na, nb) = (sa.lock().unwrap().len(), sb.lock().unwrap().len());
        assert_eq!(na + nb, 40);
        assert!(na > 0 && nb > 0, "both workers took calls: {na} and {nb}");
        assert_eq!(w.in_flight(), vec![0, 0], "every call counted out");
        // a dead worker first in the list: every call still answered, by the other
        let (d, sd) = fake_worker(true).await;
        let w = workers(&[&d, &a]);
        let n0 = sa.lock().unwrap().len();
        let p2 = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 6]), PT, 614_400, None).await.unwrap();
        assert_eq!(p2.len(), 6);
        assert!(!sd.lock().unwrap().is_empty(), "the dead one was tried");
        assert_eq!(sa.lock().unwrap().len() - n0, 6, "the live one answered every call");
        // an address nobody listens on is skipped too
        let w = workers(&["127.0.0.1:1", &a]);
        assert_eq!(plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await.unwrap().len(), 1);
        // no worker answers: not the request's fault (503)
        let e = plan_images(&workers(&["127.0.0.1:1"]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("no media worker answered") && !is_request_error(&e), "{e}");
        // an error answer is final: the broken file is asked once, not of every worker
        let (c, sc) = fake_worker(false).await;
        let n0 = sc.lock().unwrap().len();
        let w = workers(&[&c, &a]);
        let na0 = sa.lock().unwrap().len();
        assert!(plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.is_err());
        assert_eq!(sc.lock().unwrap().len() - n0 + sa.lock().unwrap().len() - na0, 1, "one call: the answer was final");
        // PIXELS take the same way: a dead worker first, the image still comes
        let src = PulledImages::new(workers(&[&d, &a]), std::sync::Arc::new(vec![pimg(544, 544, 1000, 9)]), vec![Planned { hash: 0x5009, ..p[0].clone() }], PT);
        assert_eq!(src.pixels(0).await.unwrap()[0], 9);
    }

    /// A worker that cannot reach a URL's host (code "unreachable") is no answer: the call goes to the next worker, which fetches it.
    /// When no worker reaches the host the last such answer is the call's: the client's 400. A host's own answer stays final.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_cannot_reach_the_host_passes_the_call_on() {
        let (far, sf) = fake_worker_reach(false, false).await;
        let (near, sn) = fake_worker(false).await;
        let recs = std::sync::Arc::new(vec![purl(600, 400, 0, 8)]);
        let p = plan_images(&workers(&[&far, &near]), &recs, PT, 614_400, None).await.unwrap();
        assert!(p[0].url_bytes.is_some(), "the second worker fetched it");
        assert_eq!((sf.lock().unwrap().len(), sn.lock().unwrap().len()), (1, 1), "asked of the first, then of the second");
        let (far2, _) = fake_worker_reach(false, false).await;
        let e = plan_images(&workers(&[&far, &far2]), &recs, PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read the image: image url's host could not be reached") && is_request_error(&e), "{e}");
        // a final answer of the host (a file that does not decode) is not passed on
        let n0 = sn.lock().unwrap().len();
        let (b, sb) = fake_worker(false).await;
        assert!(plan_images(&workers(&[&b, &near]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.is_err());
        assert_eq!(sb.lock().unwrap().len() + sn.lock().unwrap().len() - n0, 1, "one call: final");
    }

    /// The part a pulled request sends: the spans' room, the grids padded to 8, no pixels; the hashes as the whole path's.
    #[tokio::test]
    async fn the_pulled_part_is_spans_and_grids_only() {
        let (a, _) = fake_worker(false).await;
        let p = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2), pimg(544, 544, 1000, 3)]), PT, 614_400, None).await.unwrap();
        let e = pull_part(&p, false);
        assert!(e.pixels && e.pull);
        assert_eq!(e.data.len(), 4 + 16 * 3 + 16, "the span table's room, three grids padded to 16, nothing more");
        assert_eq!(&e.data[52..64], &[39, 0, 39, 0, 39, 0, 39, 0, 39, 0, 39, 0]);
        assert_eq!(e.hashes, vec![(0x5001) ^ ENGINE_ENCODER_KIND, (0x5002) ^ ENGINE_ENCODER_KIND, (0x5003) ^ ENGINE_ENCODER_KIND]);
        let part = payload(&[10, 300, 600], e);
        assert_eq!(u32::from_le_bytes(part[..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(part[4 + 16..4 + 20].try_into().unwrap()), 300);
    }

    /// Protocol 10: each image's key follows the grids; without that version, or when a worker supplied no SHA-256, no key is sent (protocol 9's part).
    #[tokio::test]
    async fn the_pulled_part_names_each_image_by_key_when_the_engine_takes_them() {
        let (a, _) = fake_worker(false).await;
        let p = plan_images(&workers(&[&a]), &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2), pimg(544, 544, 1000, 3)]), PT, 614_400, None).await.unwrap();
        assert!(p.iter().all(|x| x.sha.is_some()), "the worker's plan says each image's SHA-256");
        let plain = pull_part(&p, false);
        assert!(!plain.keys && plain.data.len() == 4 + 16 * 3 + 16, "no version 10: no keys");
        let e = pull_part(&p, true);
        assert!(e.keys && e.pull && e.pixels);
        assert_eq!(e.data.len(), 4 + 16 * 3 + 16 + 40 * 3, "the keys, 40 bytes an image, after the grids");
        let at = 4 + 16 * 3 + 16;
        for (i, tag) in [0x5001u64, 0x5002, 0x5003].iter().enumerate() {
            let k = &e.data[at + 40 * i..at + 40 * (i + 1)];
            assert_eq!(&k[..30], &[0u8; 30][..]);
            assert_eq!(&k[30..32], &(*tag as u16).to_be_bytes(), "the SHA-256 whole, as the worker said it");
            assert_eq!(&k[32..40], &[0u8; 8], "original detail, reserved zero");
        }
        let mut q = p.clone();
        q[1].sha = None;
        assert!(!pull_part(&q, true).keys, "one image without its SHA-256: no keys for the request");
        q = p.clone();
        q[2].sha = q[2].sha.map(|(h, _)| (h, true));
        let low = pull_part(&q, true);
        assert_eq!(u32::from_le_bytes(low.data[at + 80 + 32..at + 80 + 36].try_into().unwrap()), 1, "an image at detail low says so");
    }

    /// PIXELS: each image from a worker, checked against its plan (grid and hash); a URL image's bytes are the ones PLAN fetched, sent
    /// back as the record (no second fetch); a worker whose pixels are of another grid or hash is refused.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pixels_are_the_planned_images() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 7), purl(600, 400, 0, 8), pimg(544, 544, 1000, 401), pimg(544, 544, 1000, 402)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        assert!(p[0].url_bytes.is_none() && p[1].url_bytes.as_deref() == Some(&b"https://example.invalid/P600x400x0x8"[..]), "a URL image's bytes come back with its plan");
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let b0 = src.pixels(0).await.unwrap();
        assert_eq!((b0.len(), b0[0]), (588 * 39 * 39, 7));
        let n0 = sent.lock().unwrap().len();
        let b1 = src.pixels(1).await.unwrap();
        assert_eq!(b1[0], 8);
        let call = sent.lock().unwrap()[n0].clone();
        assert!(call["_raw"].is_string() && call["pixels"].get("url").is_none(), "the fetched bytes go back, not the URL: {call}");
        assert!(src.pixels(2).await.unwrap_err().contains("not of the image it planned"), "another grid");
        assert!(src.pixels(3).await.unwrap_err().contains("not of the image it planned"), "another hash");
        assert!(src.pixels(4).await.unwrap_err().contains("asked for image 5 of 4"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_gave_no_answer_is_tried_last_while_it_is_down() {
        let (d, sd) = fake_hung_counting().await;
        let (a, sa) = fake_worker(false).await;
        let one = || std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]);
        let quiet = Duration::from_millis(300);
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_hung_after(quiet));
        for _ in 0..5 {
            plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        }
        assert_eq!(sa.lock().unwrap().len(), 5);
        let nd = calls_of(&sd, "plan", None);
        assert_eq!(nd, 1, "tried first once, then last while it is down: {nd} calls reached it");
        assert_eq!(Workers::new(Some("127.0.0.1:1")).down_for(), Duration::from_secs(10));
        // after its time down, its next call tries it first again
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_down_for(Duration::from_millis(300)).with_hung_after(quiet));
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        let n = calls_of(&sd, "plan", None);
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), n, "down: not tried first");
        tokio::time::sleep(Duration::from_millis(400)).await;
        plan_images(&w, &one(), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), n + 1, "its first call after its time down is a probe");
    }

    fn calls_of(s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>, kind: &str, tag: Option<u64>) -> usize {
        s.lock().unwrap().iter().filter(|c| c.get(kind).is_some_and(|r| tag.is_none_or(|t| parse_pimg(r).is_some_and(|p| p.3 == t)))).count()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_image_that_ends_a_worker_goes_to_one_other_worker_only() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 666)]);
        let e = plan_images(&w, &recs, PT, 614_400, None).await.unwrap_err();
        assert!(e.starts_with("cannot read image 2") && e.contains("ended two media workers"), "{e}");
        assert!(is_request_error(&e), "the image's fault, not the workers': {e}");
        let reached: usize = sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum();
        assert_eq!(reached, 2, "the image reached {reached} workers: one, and one other");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_image_that_ended_two_workers_is_refused_again_without_a_call() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let bad = std::sync::Arc::new(vec![pimg(544, 544, 1000, 666)]);
        let first = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum::<usize>();
        assert_eq!(asked(&sent), 2);
        let again = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        assert_eq!(again, first, "the same error");
        assert_eq!(asked(&sent), 2, "no call for a refused image");
        let t0 = Instant::now();
        let ok = loop {
            match plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]), PT, 614_400, None).await {
                Ok(p) => break p,
                Err(e) => assert!(t0.elapsed() < Duration::from_secs(5), "never served again: {e}"),
            }
        };
        assert_eq!(ok.len(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_worker_that_ended_gets_no_call_until_it_answers_a_ping() {
        let pings = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (d, sd) = fake_worker_full(false, true, pings.clone(), true).await;
        let (a, _) = fake_worker_full(false, true, std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)), false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{d},{a}"))).with_down_for(Duration::from_millis(200)));
        let one = |tag| std::sync::Arc::new(vec![pimg(544, 544, 1000, tag)]);
        plan_images(&w, &one(666), PT, 614_400, None).await.unwrap();
        assert_eq!(calls_of(&sd, "plan", None), 1);
        tokio::time::sleep(Duration::from_millis(400)).await;
        for _ in 0..4 {
            plan_images(&w, &one(1), PT, 614_400, None).await.unwrap();
        }
        assert_eq!(calls_of(&sd, "plan", None), 1, "a worker that ended and answers no ping was sent a call");
        assert_eq!(w.down()[0], true, "it counts as down");
        pings.store(true, std::sync::atomic::Ordering::SeqCst);
        let t0 = Instant::now();
        while calls_of(&sd, "plan", None) < 2 {
            assert!(t0.elapsed() < Duration::from_secs(5), "never given a call again");
            plan_images(&w, &one(1), PT, 614_400, None).await.unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// A stand-in worker that dies as a process does: the PLAN of tag 666 ends it with every call in flight.
    async fn fake_worker_that_dies_whole() -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (die, _) = tokio::sync::broadcast::channel::<()>(8);
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                let (die, mut dead) = (die.clone(), die.subscribe());
                tokio::spawn(async move {
                    let serve = async {
                        let mut n4 = [0u8; 4];
                        s.read_exact(&mut n4).await.ok()?;
                        let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                        s.read_exact(&mut body).await.ok()?;
                        let req: Value = serde_json::from_slice(&body).ok()?;
                        let mut raw = vec![0u8; req.get("plan").and_then(|r| r.get("raw")).and_then(Value::as_u64).unwrap_or(0) as usize];
                        s.read_exact(&mut raw).await.ok()?;
                        let (h, d) = if req.get("ping").is_some() {
                            (json!({"ok": true}), Vec::new())
                        } else {
                            match req.get("plan").and_then(parse_pimg).map(|p| p.3) {
                                Some(666) => {
                                    tokio::time::sleep(Duration::from_millis(50)).await;
                                    let _ = die.send(());
                                    return None;
                                }
                                Some(950..=959) => tokio::time::sleep(Duration::from_millis(400)).await,
                                _ => {}
                            }
                            answer_of(&req)
                        };
                        let h = h.to_string().into_bytes();
                        let mut out = (h.len() as u32).to_le_bytes().to_vec();
                        out.extend(h);
                        out.extend((d.len() as u64).to_le_bytes());
                        out.extend(d);
                        s.write_all(&out).await.ok()
                    };
                    tokio::select! { _ = serve => {}, _ = dead.recv() => {} }
                });
            }
        });
        addr
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_image_beside_the_one_that_ends_workers_is_served_not_refused() {
        let (a, b) = (fake_worker_that_dies_whole().await, fake_worker_that_dies_whole().await);
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{a},{b}"))).with_ping_every(Duration::from_millis(50)));
        let one = |tag| std::sync::Arc::new(vec![pimg(544, 544, 1000, tag)]);
        let good: Vec<_> = (951..=954)
            .map(|tag| {
                let (w, r) = (w.clone(), one(tag));
                tokio::spawn(async move { plan_images(&w, &r, PT, 614_400, None).await.map(|p| p.len()) })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(w.in_flight(), vec![2, 2], "the premise: the bad image comes while both workers read others' images");
        let e = plan_images(&w, &one(666), PT, 614_400, None).await.unwrap_err();
        assert!(e.contains("ended two media workers"), "{e}");
        for (g, tag) in good.into_iter().zip(951..) {
            assert_eq!(g.await.unwrap(), Ok(1), "image {tag} only shared a worker with the bad one");
        }
        assert_eq!(w.refused.lock().unwrap().0.len(), 1, "the bad image alone is refused");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pixel_call_that_ends_two_workers_names_the_image() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = workers(&addrs.iter().map(String::as_str).collect::<Vec<_>>());
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 667)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let e = src.pixels(1).await.unwrap_err();
        assert!(e.starts_with("cannot read image 2") && e.contains("ended two media workers"), "{e}");
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "pixels", Some(667))).sum::<usize>();
        assert_eq!(asked(&sent), 2, "one worker and one other");
        assert_eq!(src.pixels(1).await.unwrap_err(), e, "the same error again");
        assert_eq!(asked(&sent), 2, "no call for a refused image");
        assert!(src.pixels(0).await.is_ok(), "the other image of the request is served");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_timeout_and_an_answered_refusal_are_not_poison_signs() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        // tag 900 takes 3 s, the call gets 0.6 s
        let slow = std::sync::Arc::new(vec![pimg(544, 544, 1000, 900)]);
        let e = plan_images(&w, &slow, Duration::from_millis(600), 614_400, None).await.unwrap_err();
        assert!(!e.contains("ended"), "{e}");
        let reached = |s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>| calls_of(s, "plan", Some(900));
        let n = reached(&sa) + reached(&sb);
        assert_eq!(plan_images(&w, &slow, PT, 614_400, None).await.unwrap().len(), 1);
        assert!(reached(&sa) + reached(&sb) > n, "the image was refused without a call");
        let n0 = calls_of(&sa, "plan", Some(400)) + calls_of(&sb, "plan", Some(400));
        for _ in 0..3 {
            let e = plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 400)]), PT, 614_400, None).await.unwrap_err();
            assert!(e.starts_with("cannot read the image:") && !e.contains("ended"), "{e}");
        }
        assert_eq!(calls_of(&sa, "plan", Some(400)) + calls_of(&sb, "plan", Some(400)) - n0, 3, "each asked once: nothing was refused for it");
    }

    #[test]
    fn the_refused_list_is_bounded_and_forgets_what_ran_out() {
        let key = |k: u32| {
            let mut b = [0u8; 16];
            b[..4].copy_from_slice(&k.to_le_bytes());
            b
        };
        let (mut r, now) = (Refused::default(), Instant::now());
        for k in 0..(MAX_REFUSED + 50) as u32 {
            r.add(key(k), now + Duration::from_secs(600 + k as u64), now);
        }
        assert_eq!(r.0.len(), MAX_REFUSED);
        assert!(!r.has(&key(0), now), "the one that ran out first went");
        assert!(r.has(&key(MAX_REFUSED as u32 + 49), now), "the newest stays");
        assert!(!r.has(&key(MAX_REFUSED as u32 + 49), now + Duration::from_secs(10_000)), "past its time it is not refused");
        assert!(r.0.is_empty(), "what ran out is dropped");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refused_image_is_taken_again_after_its_time() {
        let mut addrs = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..4 {
            let (a, s) = fake_worker(false).await;
            addrs.push(a);
            sent.push(s);
        }
        let w = std::sync::Arc::new(Workers::new(Some(&addrs.join(","))).with_refused_for(Duration::from_millis(600)).with_ping_every(Duration::from_millis(50)));
        let bad = std::sync::Arc::new(vec![pimg(544, 544, 1000, 666)]);
        let asked = |sent: &[std::sync::Arc<std::sync::Mutex<Vec<Value>>>]| sent.iter().map(|s| calls_of(s, "plan", Some(666))).sum::<usize>();
        let first = plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err();
        assert!(first.contains("refused for 0 s"), "{first}");
        assert_eq!(plan_images(&w, &bad, PT, 614_400, None).await.unwrap_err(), first);
        assert_eq!(asked(&sent), 2);
        tokio::time::sleep(Duration::from_millis(800)).await;
        let _ = plan_images(&w, &bad, PT, 614_400, None).await;
        assert!(asked(&sent) > 2, "after its time the image went to the workers again ({} calls)", asked(&sent));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refusal_the_worker_answered_before_it_read_the_bytes_is_the_answer() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refuser = l.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = l.accept().await {
                tokio::spawn(async move {
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                    if s.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    let h = json!({"ok": false, "error": "image larger than 33554432 bytes"}).to_string().into_bytes();
                    let mut out = (h.len() as u32).to_le_bytes().to_vec();
                    out.extend(h);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                    // closes with the raw part unread, once the answer has arrived
                    tokio::time::sleep(Duration::from_millis(200)).await;
                });
            }
        });
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&refuser, &b]);
        // a 12 MiB inline image: its bytes go raw after the JSON, more than a socket buffer holds
        let big = json!({"url": format!("data:image/png;base64,{}", "A".repeat(12 << 20))});
        let e = plan_images(&w, &std::sync::Arc::new(vec![big]), PT, 614_400, None).await.unwrap_err();
        assert_eq!(e, "cannot read the image: image larger than 33554432 bytes");
        assert_eq!(calls_of(&sb, "plan", None), 0, "the refusal was answered: no other worker was asked");
        assert_eq!(w.down(), vec![false, false], "a worker that answered is not ended");
    }

    /// PIXELS of a URL image: the bytes PLAN fetched go raw after the call's JSON (`{"raw": n}` in its record), never as a base64 copy.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pixels_send_a_url_images_bytes_raw_after_the_json() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![purl(600, 400, 0, 8)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT);
        let n0 = sent.lock().unwrap().len();
        assert_eq!(src.pixels(0).await.unwrap()[0], 8);
        let call = sent.lock().unwrap()[n0].clone();
        let url = b"https://example.invalid/P600x400x0x8";
        assert_eq!(call["pixels"]["raw"], json!(url.len()), "the bytes' count in the record: {call}");
        assert!(call["pixels"].get("data").is_none(), "no base64 copy of the bytes: {call}");
        assert_eq!(call["_raw"], json!(base64(url)), "the bytes themselves after the JSON");
    }

    /// What a pulled request holds is counted (the front-end's image count): its inline records' text, its URL images' fetched bytes, and each
    /// PIXELS reply while it is held on its way to the engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pulled_request_counts_what_it_holds() {
        let (a, _) = fake_worker(false).await;
        let w = workers(&[&a]);
        let inline = pimg(544, 544, 1000, 1);
        let text = inline["url"].as_str().unwrap().len();
        let fetched = b"https://example.invalid/P600x400x0x8".len();
        let recs = std::sync::Arc::new(vec![inline, purl(600, 400, 0, 8)]);
        let mem = ImageMemory::new();
        let held = mem.hold();
        let p = plan_images(&w, &recs, PT, 614_400, Some(&held)).await.unwrap();
        assert_eq!(held.bytes(), text + fetched, "the inline record's text and the URL image's fetched bytes");
        let src = PulledImages::new(w.clone(), recs.clone(), p, PT).with_memory(mem.clone());
        let b = src.pixels(0).await.unwrap();
        assert_eq!(mem.image_bytes(), text + fetched + b.len(), "a PIXELS reply counts while it is held");
        drop(b);
        assert_eq!(mem.image_bytes(), text + fetched);
    }

    /// Each call tells the worker the time it is given (then the front-end asks another worker): the worker drops it after that.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_carry_the_time_the_front_end_gives_them() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1)]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, Duration::from_secs(7)).pixels(0).await.unwrap();
        let s = sent.lock().unwrap().clone();
        assert_eq!(s[0]["timeout_ms"], json!(PT.as_millis() as u64), "PLAN: {}", s[0]);
        assert_eq!(s[1]["timeout_ms"], json!(7000), "PIXELS: {}", s[1]);
    }

    /// The images a request may carry: the whole frame's 100 without the engine's CAPS; with them, the engine's own number, never past
    /// DeepSeek's 600.
    #[test]
    fn the_image_limit_is_the_engines_caps_up_to_deepseeks() {
        use crate::protocol::Caps;
        assert_eq!(image_limit(None), MAX_FRAME_IMAGES);
        assert_eq!(image_limit(Some(Caps { max_images: 600, max_image_rows: 614_400, ..Caps::default() })), 600);
        assert_eq!(image_limit(Some(Caps { max_images: 300, max_image_rows: 614_400, ..Caps::default() })), 300, "the engine's own lower limit");
        assert_eq!(image_limit(Some(Caps { max_images: 1000, max_image_rows: 614_400, ..Caps::default() })), 600, "never past DeepSeek's");
    }

    /// An inline image's size in pixels from its first bytes, for each of the four formats; its byte count from its base64 text.
    #[test]
    fn inline_images_are_measured_from_their_bytes() {
        let png = |w: u32, h: u32| {
            let mut v = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
            v.extend(w.to_be_bytes());
            v.extend(h.to_be_bytes());
            v.extend([8, 2, 0, 0, 0]);
            v
        };
        assert_eq!(header_size(&png(8193, 10)), Some((8193, 10)));
        let mut gif = b"GIF89a".to_vec();
        gif.extend(300u16.to_le_bytes());
        gif.extend(200u16.to_le_bytes());
        assert_eq!(header_size(&gif), Some((300, 200)));
        let riff = |kind: &[u8], body: &[u8]| [&b"RIFF\0\0\0\0WEBP"[..], kind, &[0u8; 4][..], body].concat();
        let mut x = vec![0u8; 4]; // VP8X: flags and reserved, then the canvas's width and height less one, 24 bits each
        x.extend(&4999u32.to_le_bytes()[..3]);
        x.extend(&2u32.to_le_bytes()[..3]);
        assert_eq!(header_size(&riff(b"VP8X", &x)), Some((5000, 3)));
        let l = (4099u32 - 1) | (17 - 1) << 14; // VP8L: 0x2f, then 14 bits each of the width and height less one
        assert_eq!(header_size(&riff(b"VP8L", &[&[0x2fu8][..], &l.to_le_bytes()[..]].concat())), Some((4099, 17)));
        let lossy = [&[0u8, 0, 0, 0x9d, 0x01, 0x2a][..], &640u16.to_le_bytes()[..], &(480u16 | 0x4000).to_le_bytes()[..]].concat(); // a scale in the top bits
        assert_eq!(header_size(&riff(b"VP8 ", &lossy)), Some((640, 480)));
        // a JPEG: its APP0 segment skipped, then the frame header (precision, height, width)
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe0, 0, 16];
        jpeg.extend([0u8; 14]);
        jpeg.extend([0xff, 0xc2, 0, 17, 8]);
        jpeg.extend(4097u16.to_be_bytes());
        jpeg.extend(33u16.to_be_bytes());
        assert_eq!(header_size(&jpeg), Some((33, 4097)));
        assert_eq!(header_size(&jpeg[..20]), None, "the frame header not in these bytes");
        assert_eq!(header_size(b"BM\0\0"), None, "no other format");
        assert_eq!(b64_size_and_head("Zm9vYmFy", 3), Some((6, b"foo".to_vec())));
        assert_eq!(b64_size_and_head("Zm8=", 10), Some((2, b"fo".to_vec())));
        assert_eq!(b64_size_and_head("Zm9v\nYmFy", 10), Some((6, b"foobar".to_vec())), "white space skipped");
        assert_eq!(b64_size_and_head("Zm9v!", 10), None);
        // the checks: the side from the header (4,096 at 15 or more images), the bytes from the text
        let url = |b: &[u8]| json!({"type": "image", "url": format!("data:image/png;base64,{}", base64(b))});
        assert!(check_inline(&[url(&png(8192, 10))]).is_ok());
        let e = check_inline(&[url(&png(8193, 10))]).unwrap_err();
        assert_eq!(e, "at most 8192 pixels a side; image 1 is 8193 x 10");
        assert!(is_request_error(&e) && !is_too_large(&e));
        let mut fifteen = vec![url(&png(10, 10)); 14];
        fifteen.push(url(&png(10, 4097)));
        assert!(check_inline(&fifteen).unwrap_err().starts_with("at most 4096 pixels a side for a request of 15 or more images; image 15"));
        assert!(check_inline(&[json!({"type": "image", "url": "https://example.com/a.png"})]).is_ok(), "a URL image is its PLAN's to check");
        assert_eq!(record_bytes(&url(&png(1, 1))), url(&png(1, 1))["url"].as_str().unwrap().len());
        assert_eq!(record_bytes(&json!({"type": "image", "url": "https://example.com/a.png"})), 0);
    }

    /// Every call names its request first (`{"req": N, "plan" | "pixels": ...}`): the worker shares its lanes fairly between requests,
    /// and reads the key before the body. A request's calls share one key; another request has another.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_name_their_request_first() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1), pimg(544, 544, 1000, 2)]);
        let p1 = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs.clone(), p1, PT);
        src.pixels(0).await.unwrap();
        src.pixels(1).await.unwrap();
        let s = sent.lock().unwrap().clone();
        for c in &s {
            assert_eq!(c.as_object().unwrap().keys().next().map(String::as_str), Some("req"), "{c}");
        }
        let req = |i: usize| s[i]["req"].as_u64().unwrap();
        assert_eq!(req(0), req(1), "one request's PLANs share its key");
        assert_ne!(req(0), req(2), "another request's have another");
        assert_eq!(req(2), req(3));
        assert_eq!(req(4), req(5), "a request's PIXELS share one key");
    }

    /// One request's calls are spread over the workers, at most two in flight on each (the worker's share for one request): none of
    /// them waits in a worker behind the same request's own calls, and the other requests find the rest of each worker.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn one_requests_calls_spread_evenly_over_the_workers() {
        let (a, ma) = fake_worker_slow(200).await;
        let (b, mb) = fake_worker_slow(200).await;
        let w = workers(&[&a, &b]);
        plan_images(&w, &std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 12]), PT, 614_400, None).await.unwrap();
        let (ma, mb) = (ma.load(std::sync::atomic::Ordering::SeqCst), mb.load(std::sync::atomic::Ordering::SeqCst));
        assert!(ma <= 2 && mb <= 2, "at most two calls of one request in flight on a worker: {ma} and {mb}");
        assert!(ma >= 1 && mb >= 1, "both workers used");
    }

    /// Calls among equally idle workers take turns (a reader that pulls one image at a time spreads its PIXELS over every worker,
    /// rather than sending each to the first of the list).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn calls_among_idle_workers_take_turns() {
        let (a, sa) = fake_worker(false).await;
        let (b, sb) = fake_worker(false).await;
        let w = workers(&[&a, &b]);
        let recs = std::sync::Arc::new(vec![pimg(544, 544, 1000, 1); 4]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        let src = PulledImages::new(w.clone(), recs, p, PT);
        for k in 0..4 {
            src.pixels(k).await.unwrap();
        }
        let pixels = |s: &std::sync::Arc<std::sync::Mutex<Vec<Value>>>| s.lock().unwrap().iter().filter(|c| c.get("pixels").is_some()).count();
        assert_eq!((pixels(&sa), pixels(&sb)), (2, 2), "four pulls one at a time: two on each worker");
    }

    /// A worker that answers other calls while one call of it runs out of time is busy, not down: the call goes to the next worker
    /// and the busy one keeps its place (a flood of slow images must not push everyone's calls off a healthy worker). One that
    /// answered nothing in a call's whole time (a hung process) is down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_busy_worker_is_not_down_and_a_hung_one_is() {
        let (a, _) = fake_worker(false).await;
        let w = workers(&[&a]);
        let w2 = w.clone();
        let slow = tokio::spawn(async move { plan_one(&w2, &pimg(544, 544, 1000, 900), 8192, Duration::from_millis(800)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        plan_one(&w, &pimg(544, 544, 1000, 1), 8192, PT).await.unwrap();
        assert!(slow.await.unwrap().is_err(), "the slow call had no reply in its time");
        assert_eq!(w.down(), vec![false], "a worker that answered another call meanwhile is busy, not down");
        let h = fake_hung().await;
        let w = workers(&[&h]);
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_millis(300)).await.is_err());
        assert_eq!(w.down(), vec![true], "a worker that answered nothing in the call's time is down");
        let w = workers(&["127.0.0.1:1"]);
        assert!(plan_one(&w, &pimg(544, 544, 1000, 1), 8192, PT).await.is_err());
        assert_eq!(w.down(), vec![true], "no connection: down");
    }

    /// An inline image goes to PLAN and PIXELS as its bytes raw after the call's JSON (`{"raw": n}`), never as base64 inside a
    /// JSON the worker must parse whole (tens of MB under its interpreter's lock, stalling its other calls).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_inline_image_goes_to_plan_and_pixels_raw() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let bytes = b"P544x544x1000x5";
        let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{}", base64(bytes))})]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, PT).pixels(0).await.unwrap();
        let s = sent.lock().unwrap().clone();
        assert_eq!(s.len(), 2);
        for c in &s {
            let r = c.get("plan").or_else(|| c.get("pixels")).unwrap();
            assert_eq!(r["raw"], json!(bytes.len()), "{c}");
            assert!(r.get("url").is_none() && r.get("data").is_none(), "no base64 in the JSON: {c}");
            assert_eq!(c["_raw"], json!(base64(bytes)));
        }
    }

    /// Base64 wrapped in lines (MIME's 76 characters, CR LF) is an image like any: it goes raw too,
    /// not as tens of MB of JSON the worker parses under its interpreter's lock (Python's base64 drops the white space alike).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_line_wrapped_inline_image_goes_raw() {
        let (a, sent) = fake_worker(false).await;
        let w = workers(&[&a]);
        let bytes = b"P544x544x1000x5";
        let wrapped: String = base64(bytes).as_bytes().chunks(8).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\r\n");
        let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{wrapped}")})]);
        let p = plan_images(&w, &recs, PT, 614_400, None).await.unwrap();
        PulledImages::new(w.clone(), recs, p, PT).pixels(0).await.unwrap();
        for c in sent.lock().unwrap().iter() {
            let r = c.get("plan").or_else(|| c.get("pixels")).unwrap();
            assert_eq!(r["raw"], json!(bytes.len()), "{c}");
            assert_eq!(c["_raw"], json!(base64(bytes)));
        }
    }

    /// A big inline image's base64 is checked and decoded off the runtime's threads: on a
    /// one-thread runtime a 1 ms ticker beside a 24 MB PLAN never waits long (scans and decodes on the runtime thread would hold it
    /// for their whole pass).
    #[test]
    fn a_big_inline_plan_leaves_the_runtime_free() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            rt.block_on(async move {
                let (a, _) = fake_worker(false).await;
                tx.send(a).unwrap();
                std::future::pending::<()>().await
            })
        });
        let a = rx.recv().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let worst = rt.block_on(async move {
            let w = workers(&[&a]);
            let big = base64(&vec![7u8; 18 << 20]);
            let recs = std::sync::Arc::new(vec![json!({"type": "image", "url": format!("data:image/png;base64,{big}")})]);
            drop(big);
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let d2 = done.clone();
            let ticker = tokio::spawn(async move {
                let mut worst = Duration::ZERO;
                while !d2.load(std::sync::atomic::Ordering::SeqCst) {
                    let t = Instant::now();
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    worst = worst.max(t.elapsed());
                }
                worst
            });
            tokio::task::yield_now().await;
            let _ = plan_images(&w, &recs, PT, 614_400, None).await;
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            ticker.await.unwrap()
        });
        assert!(worst < Duration::from_millis(50), "the runtime's one thread was held {worst:?} by a PLAN's base64");
    }

    /// A worker that answers nothing at all while it has calls (a hung process) gives its calls up after a short silence: they go
    /// to the next worker then, not after their whole time (a PIXELS call's 60 s), and the worker is down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_hung_worker_gives_its_calls_up_after_a_short_silence() {
        let h = fake_hung().await;
        let (a, _) = fake_worker(false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{h},{a}"))).with_hung_after(Duration::from_millis(500)));
        let t0 = Instant::now();
        plan_one(&w, &pimg(544, 544, 1000, 1), 8192, Duration::from_secs(8)).await.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(3), "the call left the hung worker after {:?}, not its 8 s", t0.elapsed());
        assert_eq!(w.down(), vec![true, false]);
    }

    /// A worker that answers nothing else while one long call of it runs (a 30 s download, a clip) is alive if it
    /// answers a ping: the call is waited for, never sent again to another worker, and the worker is not down.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_long_call_on_a_quiet_live_worker_is_waited_for() {
        let (a, _) = fake_worker(false).await; // tag 900: answered after 3 s; pings at once
        let (b, sb) = fake_worker(false).await;
        let w = std::sync::Arc::new(Workers::new(Some(&format!("{a},{b}"))).with_hung_after(Duration::from_millis(500)));
        let p = plan_one(&w, &pimg(544, 544, 1000, 900), 8192, Duration::from_secs(10)).await.unwrap();
        assert_eq!(p.hash, 0x5000 + 900);
        assert_eq!(w.down(), vec![false, false], "a live worker with a long call is not down");
        let again = sb.lock().unwrap().iter().filter(|c| c.get("plan").is_some()).count();
        assert_eq!(again, 0, "the call was sent again to another worker");
    }

    /// A request's admission counts what it holds, its inline images' text;
    /// nothing for its URL images, whose bytes take room as they come from the workers.
    #[test]
    fn a_url_images_bytes_are_not_reserved_at_admission() {
        let url = |i: u32| json!({"type": "image", "url": format!("https://example.com/{i}.png")});
        let inline = json!({"type": "image", "url": "data:image/png;base64,AAAA"});
        assert_eq!(admission_bytes(&[url(1), url(2), url(3)]), 0);
        assert_eq!(admission_bytes(&[inline.clone(), url(1)]), record_bytes(&inline));
    }

    /// An "=" before the end is no base64 (the size would be under-counted): the worker reads such a payload.
    #[test]
    fn an_early_padding_character_is_no_base64() {
        assert_eq!(b64_size_and_head("Zm8=Zm9v", 10), None);
        assert_eq!(b64_size_and_head("Zm9vYg==", 10), Some((4, b"foob".to_vec())));
    }

    #[test]
    fn the_limits_are_deepseeks() {
        assert_eq!((MAX_IMAGES, MAX_FRAME_IMAGES, MAX_CLIP_FRAMES), (600, 100, 100));
        assert_eq!((MAX_SIDE, MAX_SIDE_MANY, MANY_IMAGES), (8192, 4096, 15));
        assert_eq!((MAX_IMAGE_BYTES, MAX_REQUEST_IMAGE_BYTES), (32 << 20, 64 << 20));
        assert_eq!((side_limit(14), side_limit(15), side_limit(600)), (8192, 4096, 4096));
        assert_eq!(MAX_TOTAL_IMAGE_ROWS, 110_000, "--max-image-rows (a whole frame's path) keeps the frame's bound");
    }

    #[test]
    fn the_vision_kinds() {
        assert_eq!(VisionKind::parse("container"), Some(VisionKind::Container));
        assert_eq!(VisionKind::parse("engine"), Some(VisionKind::Engine));
        assert_eq!(VisionKind::parse("Engine"), None);
    }
}
