//! Images with `--vision engine`: the real router against the mock engine and a stand-in media worker, with a real TCP client. What the
//! engine saw of each request is the mock's record (`mock::Seen`); what the client got is the HTTP answer. `--vision container`, the
//! control, runs through a stand-in encoder container the same way.

use super::*;
use crate::mock::{MockConfig, Seen};
use crate::protocol::{FLAG_IMAGE_KEYS, FLAG_PIXELS, FLAG_PIXELS_PULL, STAGE_FINAL, VERSION_KEYS, VERSION_LEASE, VERSION_PREFIX, VERSION_PULL, VERSION_REFUSE};
use crate::vision::{pad8, rows_of_grid, VisionKind, ENGINE_ENCODER_KIND, IMAGE_DIM, PATCH_BYTES};
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// An image the stand-in workers know by its URL: `data:image/png;base64,G<n_h>x<n_w>x<tag>`.
pub(super) fn image_url(n_h: u16, n_w: u16, tag: u32) -> String {
    format!("data:image/png;base64,G{n_h}x{n_w}x{tag}")
}

fn grid_of(url: &str) -> (u16, u16, u64) {
    // a real file (not one of the coded stand-in images: a test's big PNG): a plain image of 39 x 39 patches, tag 0
    let Some((_, g)) = url.rsplit_once("base64,G") else { return (39, 39, 0) };
    let mut p = g.split('x');
    let (h, w, t): (u16, u16, u64) = (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap());
    (h, w, t)
}

/// A stand-in worker on a local port that answers any number of requests: `pixels` is the media worker (the padded pixels, each byte
/// its image's tag, one frame per image and an end frame), otherwise the encoder container (rows of zeros). An image with tag 413
/// is refused as the media worker refuses an image over its pixel limit (an error frame). Every request it was sent is kept.
pub(super) async fn worker(pixels: bool) -> (String, Arc<Mutex<Vec<Value>>>) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let sent = Arc::new(Mutex::new(Vec::new()));
    let sent2 = sent.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            let sent = sent2.clone();
            tokio::spawn(async move {
                let mut n4 = [0u8; 4];
                s.read_exact(&mut n4).await.unwrap();
                let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                s.read_exact(&mut body).await.unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                sent.lock().unwrap().push(req.clone());
                // PLAN and PIXELS of one image (an engine of protocol version 8): the image the record's URL names (an inline image sent
                // raw after the JSON: its data URL again); tag 400 is a file that does not decode, tag 413 one over the worker's size
                // a fetch-only call (protocol 9's lend): the URL's bytes, here a 100 x 100 PNG header padded to 2,000 bytes
                if req.get("leases").is_some() || req.get("end").is_some() {
                    // a lease's control call (its end) or the open leases' list: answered at once
                    let j = json!({"ok": true}).to_string().into_bytes();
                    let mut out = (j.len() as u32).to_le_bytes().to_vec();
                    out.extend(j);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                    return;
                }
                if let Some(rec) = req.get("fetch") {
                    // the URL names the header the "download" has: a GIF claiming 65,535 x 65,535 pixels, a baseline 8,192 x 8,192
                    // JPEG, else a 100 x 100 PNG; padded to 2,000 bytes
                    let url = rec.get("url").and_then(Value::as_str).unwrap_or("");
                    let mut data = if url.contains("huge-gif") {
                        let mut g = b"GIF89a".to_vec();
                        g.extend(65535u16.to_le_bytes());
                        g.extend(65535u16.to_le_bytes());
                        g.extend([0, 0, 0]);
                        g
                    } else if url.contains("big-jpeg") {
                        jpeg_header(8192, 8192)
                    } else if url.contains("big-webp") {
                        let mut x = vec![0u8; 4];
                        x.extend(&8191u32.to_le_bytes()[..3]);
                        x.extend(&8191u32.to_le_bytes()[..3]);
                        [&b"RIFF\0\0\0\0WEBPVP8X"[..], &[10u8, 0, 0, 0][..], &x[..]].concat()
                    } else if url.contains("not-image") {
                        b"<html>not an image</html>".to_vec()
                    } else if url.contains("app-300k") {
                        jpeg_with_app(300 << 10)
                    } else if url.contains("app-2m") {
                        jpeg_with_app(2 << 20)
                    } else {
                        png_header(100, 100)
                    };
                    if url.contains("size-30m") {
                        data.resize(30 << 20, 0);
                    } else if data.len() < 2000 {
                        data.resize(2000, 0);
                    }
                    let j = json!({"ok": true, "bytes": data.len()}).to_string().into_bytes();
                    let mut out = (j.len() as u32).to_le_bytes().to_vec();
                    out.extend(j);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                    return;
                }
                if let Some(rec) = req.get("plan").or_else(|| req.get("pixels")) {
                    let raw_big = rec.get("raw").and_then(Value::as_u64).filter(|&n| n >= 16 << 20);
                    let mut big_look = false;
                    let url = match rec.get("raw").and_then(Value::as_u64) {
                        Some(n) => {
                            let mut raw = vec![0u8; n as usize];
                            s.read_exact(&mut raw).await.unwrap();
                            big_look = req.get("plan").is_some() && raw.starts_with(b"RIFF") && raw.len() >= 8 << 20;
                            format!("data:image/png;base64,{}", crate::vision::base64(&raw))
                        }
                        None => rec["url"].as_str().unwrap().to_string(),
                    };
                    if big_look {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        sent.lock().unwrap().push(json!({"look_done": true}));
                    }
                    let (h, w, t) = grid_of(&url);
                    if t == 777 && req.get("plan").is_some() {
                        tokio::time::sleep(Duration::from_secs(2)).await; // a slow image: its request stays in flight a while
                    }
                    let rows = rows_of_grid(h as u64, w as u64);
                    let (hdr, data) = match t {
                        400 => (json!({"ok": false, "error": "image file is truncated (141 bytes not processed)"}), Vec::new()),
                        413 => (json!({"ok": false, "error": "the image is 8193 x 8193 pixels; at most 8192 pixels a side"}), Vec::new()),
                        _ if req.get("plan").is_some() => (json!({"ok": true, "image": {"rows": rows, "hash": 0x9000 + t, "sha": format!("{:064x}", 0x9000 + t), "grid": [h, w, h.div_ceil(3), w.div_ceil(3)],
                            "bytes": raw_big.unwrap_or(1000), "width": 14 * w as u64, "height": 14 * h as u64, "ms": 1.0}}), Vec::new()),
                        _ => (json!({"ok": true, "image": {"rows": rows, "hash": 0x9000 + t, "grid": [h, w, h.div_ceil(3), w.div_ceil(3)], "ms": 1.0, "bytes": 1000}}),
                              vec![t as u8; PATCH_BYTES * h as usize * w as usize]),
                    };
                    let j = hdr.to_string().into_bytes();
                    let mut out = (j.len() as u32).to_le_bytes().to_vec();
                    out.extend(j);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                    let _ = s.write_all(&out).await;
                    return;
                }
                // a video (the media worker's decoder): each clip two frames, tags 7 and 8, as images the worker knows
                if let Some(v) = req.get("videos").and_then(Value::as_array) {
                    let clips: Vec<Value> = v.iter().map(|_| json!({"duration": 2.0, "frames": [
                        {"timestamp": 0.0, "url": image_url(3, 3, 7)}, {"timestamp": 1.0, "url": image_url(3, 3, 8)}]})).collect();
                    let hdr = json!({"ok": true, "videos": clips}).to_string().into_bytes();
                    let mut out: Vec<u8> = Vec::new();
                    out.extend((hdr.len() as u32).to_le_bytes());
                    out.extend(hdr);
                    out.extend(0u64.to_le_bytes());
                    let _ = s.write_all(&out).await;
                    return;
                }
                let imgs: Vec<(u16, u16, u64)> = req["images"].as_array().unwrap().iter().map(|r| grid_of(r["url"].as_str().unwrap())).collect();
                if imgs.iter().any(|i| i.2 == 777) {
                    tokio::time::sleep(Duration::from_secs(2)).await; // a slow image: its request stays in flight a while
                }
                let mut out: Vec<u8> = Vec::new();
                let mut frame = |j: Value, data: &[u8]| {
                    let hdr = j.to_string().into_bytes();
                    out.extend((hdr.len() as u32).to_le_bytes());
                    out.extend(hdr);
                    out.extend((data.len() as u64).to_le_bytes());
                    out.extend(data);
                };
                if pixels {
                    // the media worker: a frame per image, then the end frame; an image with tag 413 ends the reply with the error an
                    // image over the worker's pixel limit gets, and what came before it is dropped by the reader
                    for &(h, w, t) in &imgs {
                        if t == 413 {
                            frame(json!({"ok": false, "error": "Image size (41000000 pixels) exceeds limit of 40000000 pixels, could be decompression bomb DOS attack."}), &[]);
                            let _ = s.write_all(&out).await;
                            return;
                        }
                        frame(json!({"ok": true, "image": {"rows": rows_of_grid(h as u64, w as u64), "hash": 0x9000 + t, "grid": [h, w, h.div_ceil(3), w.div_ceil(3)],
                                                           "ms": 1.0, "bytes": 588 * h as u64 * w as u64}}), &vec![t as u8; PATCH_BYTES * h as usize * w as usize]);
                    }
                    frame(json!({"ok": true, "images": imgs.len()}), &[]);
                    let _ = s.write_all(&out).await;
                } else {
                    // the encoder container: one header, then the rows
                    let reply = json!({"ok": true, "images": imgs.iter().map(|&(h, w, t)| json!({
                        "rows": rows_of_grid(h as u64, w as u64), "hash": 0x9000 + t, "grid": [h, w, h.div_ceil(3), w.div_ceil(3)], "bytes": 588 * h as u64 * w as u64}))
                        .collect::<Vec<_>>()});
                    let hdr = reply.to_string().into_bytes();
                    s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
                    s.write_all(&hdr).await.unwrap();
                    let rows: u64 = imgs.iter().map(|&(h, w, _)| rows_of_grid(h as u64, w as u64)).sum();
                    let data = vec![0u8; rows as usize * IMAGE_DIM * 2];
                    s.write_all(&(data.len() as u64).to_le_bytes()).await.unwrap();
                    let _ = s.write_all(&data).await;
                }
            });
        }
    });
    (addr, sent)
}

/// The synthetic tokenizer: it holds the image placeholder at the id the front-end expects (129264).
pub(super) fn tokenizer() -> Arc<crate::tokenizer::Tokenizer> {
    Arc::new(crate::tokenizer::synthetic::tokenizer())
}

struct Rig {
    addr: std::net::SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    workers: Arc<Mutex<Vec<Value>>>,
    app: Arc<App>,
    path: PathBuf,
    server: tokio::task::JoinHandle<()>,
    mock: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
        self.mock.abort();
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn rig(tag: &str, kind: VisionKind) -> Rig {
    rig_mib(tag, kind, 0).await
}

/// `rig`, its third argument unused (the front-end has no image budget of its own).
async fn rig_mib(tag: &str, kind: VisionKind, front_image_mib: usize) -> Rig {
    rig_v(tag, kind, front_image_mib, VERSION_PREFIX).await
}

/// `rig_mib` with the mock engine speaking up to protocol version `version` (8: it pulls the images).
async fn rig_v(tag: &str, kind: VisionKind, front_image_mib: usize, version: u32) -> Rig {
    let _ = front_image_mib; // no image budget in the front-end any more (the memory lend)
    rig_cfg(tag, kind, version, |_| {}).await
}

/// `rig_cfg` with the mock engine taking `delay` a token (a stream's pace to watch).
async fn rig_paced(tag: &str, version: u32, delay: Duration) -> Rig {
    let tok = tokenizer();
    let path = std::env::temp_dir().join(format!("dsfront-pixels-{}-{tag}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig { socket: path.clone(), tok: tok.clone(), delay, prefill_tok_per_s: 0.0, max_context: 1 << 20, version, seen: Some(seen.clone()), lease_max: crate::mock::MOCK_LEASES };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start(path.clone());
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some());
    // the stand-in worker on a runtime of its own: its work (reading a 32 MiB raw part, re-encoding it) is no load on the runtime
    // whose pace the paced tests measure
    let (waddr, workers) = worker_on_own_runtime(true);
    let mut scfg = super::tests::cfg();
    scfg.vision = VisionKind::Engine;
    scfg.media_addr = Some(waddr);
    let app = App::new(scfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(crate::linger::LingerListener::new(l), routes).await.unwrap() });
    Rig { addr, seen, workers, app, path, server, mock }
}

/// `worker`, served by a runtime on a thread of its own (kept for the process's life).
fn worker_on_own_runtime(pixels: bool) -> (String, Arc<Mutex<Vec<Value>>>) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async move {
            tx.send(worker(pixels).await).unwrap();
            std::future::pending::<()>().await
        })
    });
    rx.recv().unwrap()
}

/// `rig_cfg` with the mock engine started only after `after`: until then the front-end has no engine (a restart, a reconnect).
async fn rig_late(tag: &str, version: u32, after: Duration, f: impl FnOnce(&mut ServerConfig)) -> Rig {
    let tok = tokenizer();
    let path = std::env::temp_dir().join(format!("dsfront-pixels-{}-{tag}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig { socket: path.clone(), tok: tok.clone(), delay: Duration::ZERO, prefill_tok_per_s: 0.0, max_context: 1 << 20, version, seen: Some(seen.clone()), lease_max: crate::mock::MOCK_LEASES };
    let mock = tokio::spawn(async move {
        tokio::time::sleep(after).await;
        crate::mock::run(cfg).await
    });
    let engine = EngineClient::start(path.clone());
    let (waddr, workers) = worker(true).await;
    let mut scfg = super::tests::cfg();
    scfg.vision = VisionKind::Engine;
    scfg.media_addr = Some(waddr);
    f(&mut scfg);
    let app = App::new(scfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(crate::linger::LingerListener::new(l), routes).await.unwrap() });
    Rig { addr, seen, workers, app, path, server, mock }
}

/// `rig_v` with the server's configuration changed by `f`.
async fn rig_cfg(tag: &str, kind: VisionKind, version: u32, f: impl FnOnce(&mut ServerConfig)) -> Rig {
    rig_cfg_max(tag, kind, version, crate::mock::MOCK_LEASES, f).await
}

/// `rig_cfg` with the mock's lease limits: the largest lease its CAPS names, and the largest it grants.
async fn rig_cfg_max(tag: &str, kind: VisionKind, version: u32, lease_max: (u64, u64), f: impl FnOnce(&mut ServerConfig)) -> Rig {
    let tok = tokenizer();
    let path = std::env::temp_dir().join(format!("dsfront-pixels-{}-{tag}.sock", std::process::id()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cfg = MockConfig {
        socket: path.clone(),
        tok: tok.clone(),
        delay: Duration::ZERO,
        prefill_tok_per_s: 0.0,
        max_context: 1 << 20,
        version,
        seen: Some(seen.clone()),
        lease_max,
    };
    let mock = tokio::spawn(crate::mock::run(cfg));
    let engine = EngineClient::start(path.clone());
    assert!(engine.wait_connected(Duration::from_secs(10)).await.is_some(), "the front-end did not connect to the mock engine");
    let (waddr, workers) = worker(kind == VisionKind::Engine).await;
    let mut scfg = super::tests::cfg();
    scfg.vision = kind;
    f(&mut scfg);
    match kind {
        VisionKind::Engine => scfg.media_addr = Some(waddr),
        VisionKind::Container => scfg.vision_addr = Some(waddr),
    }
    let app = App::new(scfg, tok, engine);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(crate::linger::LingerListener::new(l), routes).await.unwrap() });
    Rig { addr, seen, workers, app, path, server, mock }
}

/// One non-streaming chat request: the status and the JSON.
async fn chat(addr: std::net::SocketAddr, messages: Value) -> (u16, Value) {
    chat_within(addr, messages, Duration::from_secs(20)).await
}

/// `chat` with its own time limit (a request of hundreds of images beside the other tests).
async fn chat_within(addr: std::net::SocketAddr, messages: Value, limit: Duration) -> (u16, Value) {
    let body = json!({"messages": messages, "max_tokens": 300}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(body.as_bytes()).await.unwrap();
    let mut got = Vec::new();
    tokio::time::timeout(limit, s.read_to_end(&mut got)).await.expect("no answer within the limit").unwrap();
    let text = String::from_utf8_lossy(&got).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

fn user(text: &str, images: &[String]) -> Value {
    let mut parts = vec![json!({"type": "text", "text": text})];
    parts.extend(images.iter().map(|u| json!({"type": "image_url", "image_url": {"url": u}})));
    json!({"role": "user", "content": parts})
}

fn reply_of(v: &Value) -> String {
    v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
}

/// The image parts the mock saw, in order.
fn parts(r: &Rig) -> Vec<(bool, Vec<u8>)> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Images { pixels, part } = s { Some((*pixels, part.clone())) } else { None }).collect()
}

/// The spans of a part as (start, rows, hash).
fn spans(part: &[u8]) -> Vec<(u32, u32, u64)> {
    let n = u32::from_le_bytes(part[..4].try_into().unwrap()) as usize;
    part[4..4 + 16 * n]
        .chunks_exact(16)
        .map(|t| (u32::from_le_bytes(t[..4].try_into().unwrap()), u32::from_le_bytes(t[4..8].try_into().unwrap()), u64::from_le_bytes(t[8..].try_into().unwrap())))
        .collect()
}

fn submits(r: &Rig) -> Vec<u64> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Submit { session, .. } = s { Some(*session) } else { None }).collect()
}

/// `--vision engine`: the SUBMIT carries pixels in the layout pixels_test reads, from the media worker's answer, and the engine (the
/// mock) takes it. The container's rows are never asked for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_vision_engine_the_submit_carries_the_media_workers_pixels() {
    let r = rig("engine", VisionKind::Engine).await;
    let imgs = [image_url(3, 3, 1), image_url(39, 39, 2), image_url(5, 7, 3)];
    let (status, a) = chat(r.addr, json!([user("what are these", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    assert!(reply_of(&a).starts_with("Mock reply to:"), "{a}");
    let p = parts(&r);
    assert_eq!(p.len(), 1);
    let (pixels, part) = &p[0];
    assert!(pixels, "FLAG_PIXELS, not rows");
    // the layout of pixels_test's `three`: n, spans, grids padded to 8, each image padded to 8
    let sp = spans(part);
    assert_eq!(sp.iter().map(|s| s.1).collect::<Vec<_>>(), vec![4, 184, 10]);
    assert_eq!(sp.iter().map(|s| s.2).collect::<Vec<_>>(), vec![(0x9000 + 1) ^ ENGINE_ENCODER_KIND, (0x9000 + 2) ^ ENGINE_ENCODER_KIND, (0x9000 + 3) ^ ENGINE_ENCODER_KIND]);
    let grids_at = 4 + 16 * 3;
    assert_eq!(&part[grids_at..grids_at + 12], &[3, 0, 3, 0, 39, 0, 39, 0, 5, 0, 7, 0]);
    assert_eq!(&part[grids_at + 12..grids_at + 16], &[0, 0, 0, 0], "the grids' array is padded to 8");
    let at = grids_at + 16;
    assert_eq!(part.len(), at + pad8(588 * 9) + pad8(588 * 39 * 39) + pad8(588 * 35));
    assert_eq!((part[at], part[at + pad8(588 * 9)], part[at + pad8(588 * 9) + pad8(588 * 39 * 39)]), (1, 2, 3), "each image's bytes, from the worker");
    assert_eq!(part[at + 588 * 9..at + pad8(588 * 9)], [0; 4], "padding");
    assert_eq!(r.workers.lock().unwrap().len(), 1, "one request to the media worker, for all three images");
}

/// The control: `--vision container` sends the rows it always sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_vision_container_the_submit_is_todays_rows() {
    let r = rig("container", VisionKind::Container).await;
    let imgs = [image_url(3, 3, 1), image_url(5, 7, 3)];
    let (status, a) = chat(r.addr, json!([user("what are these", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    let p = parts(&r);
    assert_eq!(p.len(), 1);
    let (pixels, part) = &p[0];
    assert!(!pixels, "FLAG_IMAGES");
    assert_eq!(part.len(), 4 + 16 * 2 + (4 + 10) * IMAGE_DIM * 2, "span table, then the rows");
    assert_eq!(spans(part).iter().map(|s| s.2).collect::<Vec<_>>(), vec![0x9000 + 1, 0x9000 + 3], "the encoder's hashes as they are");
}

/// A media worker that refuses an image (over its pixel limit) after two image frames: both are dropped, 413 to the client, and
/// nothing reaches the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_over_the_workers_pixel_limit_is_413_and_never_reaches_the_engine() {
    let r = rig("big", VisionKind::Engine).await;
    let (status, a) = chat(r.addr, json!([user("look", &[image_url(3, 3, 1), image_url(5, 7, 2), image_url(3, 3, 413)])])).await;
    assert_eq!(status, 413, "{a}");
    assert!(a["error"]["message"].as_str().unwrap().contains("exceeds limit of 40000000 pixels"), "{a}");
    assert!(submits(&r).is_empty() && parts(&r).is_empty(), "the engine saw nothing: {:?}", r.seen.lock().unwrap());
    // and the front-end serves the next request
    let (status, _) = chat(r.addr, json!([user("look", &[image_url(3, 3, 1)])])).await;
    assert_eq!(status, 200);
}

/// What the image memory counts is what a request holds: under `--vision engine` its pixel part (not its rows at 10 KiB), under the
/// container its rows; a request that ends gives it back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_image_memory_counts_the_pixels_under_vision_engine() {
    let r = rig("count", VisionKind::Engine).await;
    let (status, a) = chat(r.addr, json!([user("look", &[image_url(39, 39, 1)])])).await;
    assert_eq!(status, 200, "{a}");
    assert_eq!(r.app.image_mem.image_bytes(), 0, "the request ended: nothing held");
    let held = r.app.image_mem.hold();
    held.set_bytes(588 * 39 * 39);
    assert_eq!(r.app.image_mem.image_bytes(), 588 * 39 * 39);
    assert!(r.app.image_mem.image_bytes() < 184 * crate::vision::IMAGE_ROW_BYTES, "far under the rows' count");
    drop(held);
    assert_eq!(r.app.image_mem.image_bytes(), 0);
}

/// A kept session's turn that resends five images and adds one sends all six, and the engine (the mock) sees the six
/// spans; the first five are the first turn's, byte for byte (the same images are the same hashes, so which of them the engine
/// encodes is its own rule).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_that_resends_five_images_and_adds_one_sends_all_six() {
    let r = rig("f8", VisionKind::Engine).await;
    let five: Vec<String> = (1..=5).map(|t| image_url(3 + t as u16, 3, t)).collect();
    let (s1, a) = chat(r.addr, json!([user("first five", &five)])).await;
    assert_eq!(s1, 200, "{a}");
    let mut six = five.clone();
    six.push(image_url(3, 3, 6));
    let (s2, b) = chat(
        r.addr,
        json!([user("first five", &five), {"role": "assistant", "content": reply_of(&a)}, user("and one more", &six[5..])]),
    )
    .await;
    assert_eq!(s2, 200, "{b}");
    let p = parts(&r);
    assert_eq!(p.len(), 2, "two turns, each with its image part");
    assert!(p.iter().all(|(px, _)| *px));
    let (s_a, s_b) = (spans(&p[0].1), spans(&p[1].1));
    assert_eq!((s_a.len(), s_b.len()), (5, 6), "all six images are sent");
    assert_eq!(s_a.iter().map(|s| (s.1, s.2)).collect::<Vec<_>>(), s_b[..5].iter().map(|s| (s.1, s.2)).collect::<Vec<_>>(), "the five are the first turn's images");
    assert_eq!(s_b[5].2, (0x9000 + 6) ^ ENGINE_ENCODER_KIND);
    let sub = submits(&r);
    assert_eq!(sub[0], sub[1], "the same session: the turn continues what the first made");
    // the media worker was asked for all six again: the front-end does not decide which are encoded
    let w = r.workers.lock().unwrap();
    assert_eq!(w[1]["images"].as_array().unwrap().len(), 6);
}

/// The engine starts again without its sessions (a new binary) and says so at its connect (version 9: the sessions it holds, none).
/// Two questions on the same images, the question last, asked before the restart and again after it: the second question after it
/// forks the first's session of this connection, never its own earlier twin, which shares all its bytes but which the engine no
/// longer holds and would read cold (with 600 images, the second question read 113,465 positions cold instead of forking the first).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn after_the_engine_lost_its_sessions_a_repeated_question_forks_this_runs_first() {
    let r = rig_v("held-img", VisionKind::Engine, 0, VERSION_LEASE).await;
    // real PNG headers: a leased request reads each image's header itself (the coded stand-in images are no files)
    let imgs: Vec<String> = (1..=3).map(|t| data_url("image/png", &png_with(100 + t, 100, 3000))).collect();
    let ask = |q: &str| {
        let mut p: Vec<Value> = imgs.iter().map(|u| json!({"type": "image_url", "image_url": {"url": u}})).collect();
        p.push(json!({"type": "text", "text": q}));
        json!([{"role": "user", "content": p}])
    };
    let qs = ["Which of the images above shows the most colour?", "Which of the images above is the darkest one?"];
    for q in qs {
        let (st, v) = chat(r.addr, ask(q)).await;
        assert_eq!(st, 200, "{v}");
    }
    let twins: Vec<(u64, u64)> = sessions_and_bases(&r);
    assert_eq!(twins.len(), 2);
    assert!(crate::mock::restart(&r.path), "the mock restarts");
    let t0 = std::time::Instant::now();
    while !(r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count() >= 2 && r.app.engine.info().is_some()) {
        assert!(t0.elapsed() < Duration::from_secs(10), "the front-end did not connect again");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for q in qs {
        let (st, v) = chat(r.addr, ask(q)).await;
        assert_eq!(st, 200, "{v}");
    }
    let s = sessions_and_bases(&r);
    let (b1, b2) = (s[2], s[3]);
    assert_ne!(b1.0, twins[0].0, "the first question again is not its twin, which the engine lost: {s:?}");
    assert_eq!((b2.1, b2.0 == twins[1].0), (b1.0, false), "the second forks the first's session of this connection, not its twin: {s:?}");
}

/// While the front-end waits for the engine's HELD (CAPS said it follows; the engine still loading its kept sessions), an image
/// request waits at the gate as a text request does, and opens its lease once the connection is published: never a 503 for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_image_request_sent_while_held_is_awaited_waits_and_runs() {
    let r = rig_v("held-wait-img", VisionKind::Engine, 0, VERSION_LEASE).await;
    crate::mock::control(&r.path, crate::mock::MockCtl { held_delay: Duration::from_millis(1500), ..Default::default() });
    assert!(crate::mock::restart(&r.path), "the mock restarts");
    let t0 = std::time::Instant::now();
    while r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open)).count() < 2 {
        assert!(t0.elapsed() < Duration::from_secs(10), "the front-end did not connect again");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let (st, v) = chat(r.addr, json!([user("what is in it?", &[data_url("image/png", &png_with(100, 100, 3000))])])).await;
    assert_eq!(st, 200, "an image request sent while HELD was awaited: {v}");
}

/// The SUBMITs' (session, base), in order.
fn sessions_and_bases(r: &Rig) -> Vec<(u64, u64)> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Submit { session, base, .. } = s { Some((*session, *base)) } else { None }).collect()
}

/// A video on the chat route (recipe's path): the media worker decodes it into frames before the typed parse, the frames go as
/// images, and the engine gets their pixels in order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_video_on_chat_reaches_the_engine_as_its_frames() {
    let r = rig("video", VisionKind::Engine).await;
    let msg = json!({"role": "user", "content": [{"type": "text", "text": "what happens"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]});
    let (status, a) = chat(r.addr, json!([msg])).await;
    assert_eq!(status, 200, "{a}");
    let p = parts(&r);
    assert_eq!(p.len(), 1, "one SUBMIT with images");
    assert_eq!(spans(&p[0].1).iter().map(|s| s.2).collect::<Vec<_>>(), vec![(0x9000 + 7) ^ ENGINE_ENCODER_KIND, (0x9000 + 8) ^ ENGINE_ENCODER_KIND]);
    let w = r.workers.lock().unwrap().clone();
    assert_eq!((w.len(), w[0].get("videos").is_some(), w[1].get("images").is_some()), (2, true, true), "{w:?}");
}

/// The image placeholder typed in a message is text: the engine gets one image span (the real image's rows) and the typed spelling as
/// its 22 characters, verbatim, never rewritten to `<|deepseek_image|>` before tokenising.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_typed_image_placeholder_is_text_beside_a_real_image() {
    let r = rig("typed-ph", VisionKind::Engine).await;
    let ph = crate::encoding::IMAGE_PLACEHOLDER;
    let (status, a) = chat(r.addr, json!([user(&format!("before {ph} after"), &[image_url(3, 3, 1)])])).await;
    assert_eq!(status, 200, "{a}");
    let seen = r.seen.lock().unwrap().clone();
    let ids = seen.into_iter().find_map(|s| if let Seen::Submit { ids, .. } = s { Some(ids) } else { None }).unwrap();
    let rows = spans(&parts(&r)[0].1)[0].1 as usize;
    assert_eq!(ids.iter().filter(|&&x| x == crate::vision::IMAGE_TOKEN_ID).count(), rows, "one image span");
    let tok = tokenizer();
    // the synthetic tokenizer has no merges: a character's ids are its bytes' one-byte tokens, which follow the added tokens
    let typed: Vec<u32> = ph.bytes().map(|b| crate::tokenizer::synthetic::ADDED.len() as u32 + b as u32).collect();
    assert_eq!(typed.len(), 22);
    assert!(ids.windows(22).any(|w| w == typed.as_slice()), "the typed placeholder reaches the engine as its characters");
    assert!(tok.decode(&ids).contains(&format!("before {ph} after")), "verbatim");
}

/// The PIXELS frames the mock saw: (request, image, bytes, first byte).
fn pulled(r: &Rig) -> Vec<(u64, u32, usize, u8)> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Pixels { req_id, image, len, first } = s { Some((*req_id, *image, *len, *first)) } else { None }).collect()
}

fn flags_of(r: &Rig) -> Vec<u32> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Submit { flags, .. } = s { Some(*flags) } else { None }).collect()
}

/// An engine of protocol version 8 pulls: the SUBMIT carries the spans and grids only (FLAG_PIXELS | FLAG_PIXELS_PULL, no pixels), the
/// front-end PLANs each image on the worker, and answers each of the engine's PULLs with that image's pixels from the worker. The
/// front-end read the engine's CAPS (on version 8 only).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_a_version_8_engine_the_images_are_pulled() {
    let r = rig_v("pull", VisionKind::Engine, 0, VERSION_PULL).await;
    let caps = r.app.engine.caps().expect("CAPS on version 8");
    assert_eq!((caps.max_images, caps.max_image_rows), (600, crate::mock::MOCK_MAX_IMAGE_ROWS));
    let imgs = [image_url(3, 3, 1), image_url(39, 39, 2), image_url(5, 7, 3)];
    let (status, a) = chat(r.addr, json!([user("what are these", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    assert!(reply_of(&a).starts_with("Mock reply to:"), "{a}");
    let f = flags_of(&r);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0] & (FLAG_PIXELS | FLAG_PIXELS_PULL), FLAG_PIXELS | FLAG_PIXELS_PULL, "pixels, pulled");
    let p = parts(&r);
    let part = &p[0].1;
    assert_eq!(part.len(), 4 + 16 * 3 + 16, "the spans and the grids, no pixels");
    assert_eq!(spans(part).iter().map(|s| s.2).collect::<Vec<_>>(), vec![(0x9000 + 1) ^ ENGINE_ENCODER_KIND, (0x9000 + 2) ^ ENGINE_ENCODER_KIND, (0x9000 + 3) ^ ENGINE_ENCODER_KIND]);
    let px = pulled(&r);
    assert_eq!(px.iter().map(|x| (x.1, x.2, x.3)).collect::<Vec<_>>(), vec![(0, 588 * 9, 1), (1, 588 * 39 * 39, 2), (2, 588 * 35, 3)], "each image once, its bytes");
    let w = r.workers.lock().unwrap().clone();
    assert_eq!(w.iter().filter(|c| c.get("plan").is_some()).count(), 3, "one PLAN an image");
    assert_eq!(w.iter().filter(|c| c.get("pixels").is_some()).count(), 3, "one PIXELS an image, as the engine pulled it");
    assert!(w.iter().all(|c| c.get("images").is_none()), "no whole request to the worker");
    assert_eq!(r.app.image_mem.image_bytes(), 0, "the request ended: nothing held");
}

/// Protocol 10: a pulled SUBMIT carries each image's key after the grids (FLAG_IMAGE_KEYS); an engine of version 9 gets none, as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_a_version_10_engine_each_image_is_named_by_its_key() {
    // a connection of version 9 and 10 holds a lease for its images: the front-end reads the images' real headers first
    let imgs = [data_url("image/png", &png_header(544, 544))];
    let r = rig_v("keys", VisionKind::Engine, 0, VERSION_KEYS).await;
    assert!(r.app.engine.speaks_keys(), "the connection speaks version 10");
    let (status, a) = chat(r.addr, json!([user("what is this", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    let f = flags_of(&r);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0] & (FLAG_PIXELS | FLAG_PIXELS_PULL | FLAG_IMAGE_KEYS), FLAG_PIXELS | FLAG_PIXELS_PULL | FLAG_IMAGE_KEYS, "pixels, pulled, keyed");
    let part = &parts(&r)[0].1;
    let at = 4 + 16 + 8;
    assert_eq!(part.len(), at + 40, "the span, the grid, then one 40-byte key");
    let k = &part[at..at + 40];
    assert_eq!(&k[30..32], &0x9000u16.to_be_bytes(), "the worker's SHA-256, whole (its stand-in's tag is 0)");
    assert_eq!(&k[..30], &[0u8; 30][..]);
    assert_eq!(&k[32..40], &[0u8; 8], "original detail, reserved zero");
    let r9 = rig_v("keys9", VisionKind::Engine, 0, VERSION_LEASE).await;
    assert!(!r9.app.engine.speaks_keys());
    let (status, a) = chat(r9.addr, json!([user("what is this", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    assert_eq!(flags_of(&r9)[0] & FLAG_IMAGE_KEYS, 0, "an engine of version 9 is sent no keys");
    assert_eq!(parts(&r9)[0].1.len(), 4 + 16 + 8, "its part is the one of protocol 9");
}

/// DeepSeek's 600 images a request, end to end on a version-8 engine; 601 are refused (400) before anything reaches the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn six_hundred_images_are_taken_and_601_refused() {
    let r = rig_v("600", VisionKind::Engine, 0, VERSION_PULL).await;
    let imgs: Vec<String> = (0..600).map(|i| image_url(3, 3, 10 + i % 200)).collect();
    let (status, a) = chat_within(r.addr, json!([user("all of them", &imgs)]), Duration::from_secs(180)).await;
    assert_eq!(status, 200, "{a}");
    assert_eq!(spans(&parts(&r)[0].1).len(), 600);
    assert_eq!(pulled(&r).len(), 600, "every image pulled once");
    let mut more = imgs.clone();
    more.push(image_url(3, 3, 1));
    let (status, a) = chat(r.addr, json!([user("one too many", &more)])).await;
    assert_eq!(status, 400, "{a}");
    assert!(a["error"]["message"].as_str().unwrap().contains("at most 600 images"), "{a}");
    assert_eq!(parts(&r).len(), 1, "the 601 never reached the engine");
}

/// A version-7 engine: the whole frame under its limits. 100 images go whole (FLAG_PIXELS, the pixels in the SUBMIT); 101 are
/// refused (400) before anything reaches the engine; the front-end has no CAPS.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_version_7_engine_gets_the_whole_frame_under_todays_limits() {
    let r = rig_v("v7", VisionKind::Engine, 0, VERSION_REFUSE).await;
    assert!(r.app.engine.caps().is_none(), "no CAPS below version 8");
    let imgs: Vec<String> = (0..100).map(|i| image_url(3, 3, 1 + i % 200)).collect();
    let (status, a) = chat(r.addr, json!([user("all of them", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    let f = flags_of(&r);
    assert_eq!(f[0] & (FLAG_PIXELS | FLAG_PIXELS_PULL), FLAG_PIXELS, "whole: pixels in the SUBMIT, not pulled");
    let part = &parts(&r)[0].1;
    assert_eq!(part.len(), 4 + 16 * 100 + pad8(4 * 100) + 100 * pad8(588 * 9), "every image's pixels in the frame");
    assert!(pulled(&r).is_empty());
    let mut more = imgs.clone();
    more.push(image_url(3, 3, 1));
    let (status, a) = chat(r.addr, json!([user("one too many", &more)])).await;
    assert_eq!(status, 400, "{a}");
    assert!(a["error"]["message"].as_str().unwrap().starts_with("at most 100 images and video frames per request with this engine"), "{a}");
    assert_eq!(parts(&r).len(), 1, "the 101 never reached the engine");
}

/// A file that does not decode is refused (400) at PLAN, before any SUBMIT; and the request after it goes through.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_broken_image_is_400_before_any_submit() {
    let r = rig_v("broken", VisionKind::Engine, 0, VERSION_PULL).await;
    let (status, a) = chat(r.addr, json!([user("look", &[image_url(3, 3, 1), image_url(5, 7, 400)])])).await;
    assert_eq!(status, 400, "{a}");
    assert!(a["error"]["message"].as_str().unwrap().starts_with("cannot read the image: image file is truncated"), "{a}");
    assert!(submits(&r).is_empty(), "nothing reached the engine");
    let (status, a) = chat(r.addr, json!([user("look", &[image_url(9, 9, 413)])])).await;
    assert_eq!(status, 400, "the side rule: {a}");
    assert!(a["error"]["message"].as_str().unwrap().contains("at most 8192 pixels a side"), "{a}");
    assert!(submits(&r).is_empty());
    let (status, _) = chat(r.addr, json!([user("look", &[image_url(3, 3, 1)])])).await;
    assert_eq!(status, 200);
}

/// The PLAN and PIXELS calls are spread over the workers (--media-addr lists several); a worker that does not answer is skipped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_and_pixels_spread_over_the_workers_and_a_dead_one_is_skipped() {
    let r = rig_v("spread", VisionKind::Engine, 0, VERSION_PULL).await;
    let (second, sent2) = worker(true).await;
    let dead_addr = "127.0.0.1:1"; // nobody listens there (a port taken and let go could be another test's by the time it is called)
    let mut cfg = r.app.cfg.clone();
    cfg.media_addr = Some(format!("{dead_addr},{},{second}", cfg.media_addr.clone().unwrap()));
    let app = App::new(cfg, tokenizer(), r.app.engine.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(crate::linger::LingerListener::new(l), routes).await.unwrap() });
    let imgs: Vec<String> = (0..40).map(|i| image_url(3, 3, 1 + i)).collect();
    let (status, a) = chat(addr, json!([user("spread", &imgs)])).await;
    assert_eq!(status, 200, "{a}");
    let (n1, n2) = (r.workers.lock().unwrap().len(), sent2.lock().unwrap().len());
    assert_eq!(n1 + n2, 80, "40 PLAN and 40 PIXELS calls, every one answered");
    assert!(n1 > 0 && n2 > 0, "both live workers took calls: {n1} and {n2}");
    assert_eq!(pulled(&r).len(), 40);
    server.abort();
}

/// A pulling SUBMIT that meets an engine of version 7 (rolled back between the request's PLAN and its SUBMIT) fails that request alone:
/// nothing is sent, the connection stays open and serves the next request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pulling_submit_to_a_version_7_engine_fails_alone() {
    let r = rig_v("s3", VisionKind::Engine, 0, VERSION_REFUSE).await;
    assert!(r.app.engine.caps().is_none());
    let opens = |r: &Rig| r.seen.lock().unwrap().iter().filter(|s| matches!(s, Seen::Open | Seen::Closed)).count();
    let before = opens(&r);
    let mut part = vec![0u8; 4 + 16 + 8];
    part[..4].copy_from_slice(&1u32.to_le_bytes());
    part[4 + 4..4 + 8].copy_from_slice(&4u32.to_le_bytes()); // a span of 4 rows at 0
    part[20..24].copy_from_slice(&[3, 0, 3, 0]); // a 3 x 3 grid
    let s = crate::protocol::Submit {
        req_id: 0,
        session_id: 77,
        base_session_id: 0,
        seed: 0,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        max_new_tokens: 4,
        flags: crate::protocol::FLAG_KEEP | FLAG_PIXELS | FLAG_PIXELS_PULL,
        n_top_logprobs: 0,
        prefix_hint: 0,
        stop_ids: vec![1],
        prompt: vec![crate::vision::IMAGE_TOKEN_ID; 4].into_iter().chain([5u32]).collect(),
        images: Some(part),
        prefix: None,
    };
    let meta = crate::dashboard::ReqMeta { key_label: "t".into(), ablit: false, prompt_tokens: 5, endpoint: "/v1/chat/completions", priority: "normal" };
    let e = r.app.engine.submit_with(s, meta, None).map(|_| ()).unwrap_err();
    assert!(e.contains("does not pull images"), "{e}");
    assert!(submits(&r).is_empty(), "nothing was sent");
    let (status, a) = chat(r.addr, json!([user("still there", &[image_url(3, 3, 1)])])).await;
    assert_eq!(status, 200, "the connection serves the next request: {a}");
    assert_eq!(opens(&r), before, "the same connection: none closed or opened");
}

// ------------------------------------------------------------------ DeepSeek's limits and the pulled path's parity

/// One request on `path` with `body`: the status and the body (JSON when it is JSON, else its text as a string).
async fn post(addr: std::net::SocketAddr, path: &str, body: &Value, limit: Duration) -> (u16, Value) {
    let body = body.to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
    // a front-end that answers before it has read the body (a declared length over the limit: 413; a body too slow: 408) closes
    // its side: the rest of the body is not wanted, and the answer is read all the same
    let _ = s.write_all(head.as_bytes()).await;
    let _ = s.write_all(body.as_bytes()).await;
    let mut got = Vec::new();
    let read = tokio::time::timeout(limit, s.read_to_end(&mut got)).await.expect("no answer within the limit");
    let text = String::from_utf8_lossy(&got).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let Some(status) = head.split_whitespace().nth(1).and_then(|s| s.parse::<u16>().ok()) else {
        panic!("no status line came ({} bytes read{}): {head:?}", got.len(), read.err().map_or(String::new(), |e| format!(", then the read failed: {e}")));
    };
    (status, serde_json::from_str(body).unwrap_or_else(|_| Value::String(body.to_string())))
}

/// A streamed chat request: the status, and the body (an error's JSON, or the stream's text).
async fn chat_stream(addr: std::net::SocketAddr, messages: Value) -> (u16, Value) {
    post(addr, "/v1/chat/completions", &json!({"messages": messages, "max_tokens": 50, "stream": true}), Duration::from_secs(30)).await
}

/// The first bytes of a PNG whose header says `w` x `h` (its signature and IHDR; nothing after).
fn png_header(w: u32, h: u32) -> Vec<u8> {
    let mut v = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    v.extend(w.to_be_bytes());
    v.extend(h.to_be_bytes());
    v.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
    v
}

/// The first bytes of a baseline JPEG whose frame says `w` x `h`, three components (SOI, SOF0; nothing after).
fn jpeg_header(w: u16, h: u16) -> Vec<u8> {
    let mut v = vec![0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08];
    v.extend(h.to_be_bytes());
    v.extend(w.to_be_bytes());
    v.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    v
}

/// A baseline JPEG of 1,000 x 750 whose frame header follows `app_bytes` of APP2 segments (an ICC profile or EXIF of that size, as
/// phones and cameras write them), then 1,000 bytes of data.
fn jpeg_with_app(app_bytes: usize) -> Vec<u8> {
    let mut v = vec![0xff, 0xd8];
    let mut left = app_bytes;
    while left > 0 {
        let n = left.min(65_533);
        v.extend([0xff, 0xe2]);
        v.extend(((n + 2) as u16).to_be_bytes());
        v.extend(std::iter::repeat(0u8).take(n));
        left -= n;
    }
    v.extend_from_slice(&jpeg_header(1000, 750)[2..]);
    v.resize(v.len() + 1000, 0);
    v
}

fn data_url(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", crate::vision::base64(bytes))
}

/// The video frame budget of a request is its path's own image limit: an engine of version 7 takes 100 images and video frames, so
/// 80 images leave a clip 20 frames; a pulling engine takes 600, so the clip keeps its 100.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_video_frame_budget_is_the_paths_own_image_limit() {
    for (version, want) in [(VERSION_REFUSE, 20u64), (VERSION_PULL, 100)] {
        let r = rig_v(&format!("vbudget{version}"), VisionKind::Engine, 0, version).await;
        let mut content = vec![json!({"type": "text", "text": "look"})];
        content.extend((0..80).map(|i| json!({"type": "image_url", "image_url": {"url": image_url(3, 3, 1 + i)}})));
        content.push(json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}));
        let (status, a) = chat(r.addr, json!([{"role": "user", "content": content}])).await;
        assert_eq!(status, 200, "version {version}: {a}");
        let budget = r.workers.lock().unwrap().iter().find_map(|c| c.get("frame_budget").cloned());
        assert_eq!(budget, Some(json!(want)), "version {version}");
    }
}

/// The whole-frame paths (an engine of version 7, the encoder container) keep a server-wide bound on the image rows in flight
/// (--max-image-rows-in-flight), and a request over it WAITS for room, first come first served, never refused (requests
/// wait; no artificial limits). One whose client leaves while it waits gives its place up; at the end every row is given back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn whole_requests_wait_for_room_in_the_rows_in_flight() {
    let r = rig_cfg("inflight7", VisionKind::Engine, VERSION_REFUSE, |c| c.max_image_rows_in_flight = 40_000).await;
    let slow: Vec<String> = (0..40).map(|i| image_url(3, 3, if i == 0 { 777 } else { 1 + i })).collect();
    let addr = r.addr;
    let t0 = Instant::now();
    let first = tokio::spawn(async move {
        let a = chat(addr, json!([user("slow", &slow)])).await;
        (a, t0.elapsed())
    });
    tokio::time::sleep(Duration::from_millis(500)).await; // the first holds up to 40 x 1,100 rows: the whole bound
    // a streamed request that waits for room, and whose client then leaves
    let mut gone = TcpStream::connect(r.addr).await.unwrap();
    let body = json!({"messages": [user("leaving", &[image_url(3, 3, 3)])], "max_tokens": 20, "stream": true}).to_string();
    gone.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    drop(gone);
    let (status, a) = chat(r.addr, json!([user("one more", &[image_url(3, 3, 2)])])).await;
    let second = t0.elapsed();
    assert_eq!(status, 200, "a whole request over the bound waits for room, never refused: {a}");
    let ((status, a), first_took) = first.await.unwrap();
    assert_eq!(status, 200, "{a}");
    assert!(second >= first_took.saturating_sub(Duration::from_millis(300)), "the second went once the first gave its rows back: {second:?} vs {first_took:?}");
    let t1 = Instant::now();
    while r.app.image_rows.in_flight() != 0 && t1.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(r.app.image_rows.in_flight(), 0, "every row given back, the leaver's place too");
    let t2 = Instant::now();
    let (status, a) = chat(r.addr, json!([user("after", &[image_url(3, 3, 4)])])).await;
    assert_eq!(status, 200, "{a}");
    assert!(t2.elapsed() < Duration::from_secs(2), "room at once after: {:?}", t2.elapsed());
}

/// While the engine is not connected (a restart, a reconnect), an image request takes the route the configuration gives (here
/// --vision engine with media workers: pulled, up to 600 images, no rows of the whole paths reserved) and waits at the gate like any
/// request; it is never refused for limits of a route it will not take. After the gate the engine's own version decides.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn while_the_engine_is_unknown_an_image_request_takes_the_configured_route() {
    let r = rig_late("late", VERSION_PULL, Duration::from_millis(1500), |c| c.max_image_rows_in_flight = 40_000).await;
    assert!(r.app.engine.info().is_none(), "no engine yet");
    let imgs: Vec<String> = (0..150).map(|i| image_url(3, 3, 10 + i)).collect();
    let (status, a) = chat_within(r.addr, json!([user("many", &imgs)]), Duration::from_secs(60)).await;
    assert_eq!(status, 200, "150 images while the engine was reconnecting: {a}");
    assert_eq!(spans(&parts(&r)[0].1).len(), 150);
    assert_eq!(pulled(&r).len(), 150, "pulled once the engine said version 8");
    assert_eq!(r.app.image_rows.in_flight(), 0);
}
/// A pulled request is never refused for rows in flight, whatever the whole paths' bound: DeepSeek's limits bound each request and
/// the engine's admission decides when it runs. (Replaces a test that could not fail: this one fails if the bound reaches the pulled
/// path.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pulled_request_is_never_refused_for_rows_in_flight() {
    let r = rig_cfg("inflight8", VisionKind::Engine, VERSION_PULL, |c| c.max_image_rows_in_flight = 40_000).await;
    let slow: Vec<String> = (0..40).map(|i| image_url(3, 3, if i == 0 { 777 } else { 1 + i })).collect();
    let addr = r.addr;
    let first = tokio::spawn(async move { chat(addr, json!([user("slow", &slow)])).await });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let many: Vec<String> = (0..600).map(|i| image_url(3, 3, 10 + i % 200)).collect();
    let (status, a) = chat_within(r.addr, json!([user("all of them", &many)]), Duration::from_secs(120)).await;
    assert_eq!(status, 200, "600 images beside another image request: {a}");
    let (status, a) = first.await.unwrap();
    assert_eq!(status, 200, "{a}");
}

/// An image over DeepSeek's 32 MiB is one status everywhere: 400 invalid_request_error. An inline image's size is known from the
/// request, so the front-end refuses it before any PLAN.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_image_over_32_mib_is_400_before_any_plan() {
    let r = rig_v("big32", VisionKind::Engine, 0, VERSION_PULL).await; // a tag of its own: one socket a rig
    let mut png = png_header(100, 100);
    png.resize((32 << 20) + 1, 0);
    let url = data_url("image/png", &png);
    let (status, a) = chat_within(r.addr, json!([user("big", &[url])]), Duration::from_secs(180)).await;
    assert_eq!(status, 400, "{a}");
    assert_eq!(a["error"]["type"], "invalid_request_error", "{a}");
    assert!(a["error"]["message"].as_str().unwrap().starts_with("at most 32 MiB an image"), "{a}");
    assert!(r.workers.lock().unwrap().is_empty(), "refused before any PLAN");
}

/// What the request itself shows is refused before a stream opens (a 400, not an error event in a 200): more images than the path
/// takes, an inline image's side over DeepSeek's rule (8,192; 4,096 at 15 or more images) read from its header.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refusals_the_request_shows_come_before_its_stream_opens() {
    let r = rig_v("pre7", VisionKind::Engine, 0, VERSION_REFUSE).await;
    let imgs: Vec<String> = (0..101).map(|i| image_url(3, 3, 1 + i)).collect();
    let (status, a) = chat_stream(r.addr, json!([user("many", &imgs)])).await;
    assert_eq!(status, 400, "101 images on a version-7 engine: {a}");
    let r = rig_v("pre8", VisionKind::Engine, 0, VERSION_PULL).await;
    let (status, a) = chat_stream(r.addr, json!([user("wide", &[data_url("image/png", &png_header(8193, 10))])])).await;
    assert_eq!(status, 400, "{a}");
    assert!(a["error"]["message"].as_str().unwrap_or_default().contains("at most 8192 pixels a side"), "{a}");
    let mut fifteen: Vec<String> = (0..14).map(|i| image_url(3, 3, 1 + i)).collect();
    fifteen.push(data_url("image/png", &png_header(10, 4097)));
    let (status, a) = chat_stream(r.addr, json!([user("tall", &fifteen)])).await;
    assert_eq!(status, 400, "{a}");
    assert!(a["error"]["message"].as_str().unwrap_or_default().contains("at most 4096 pixels a side"), "{a}");
    assert!(r.workers.lock().unwrap().is_empty(), "refused before any PLAN");
}

/// The pulls of a request end with it: a PULL still waiting for its pixels when the request is cancelled (its DONE) is dropped, not
/// left running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_requests_pulls_end_with_it() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    struct Live(Arc<AtomicUsize>);
    impl Drop for Live {
        fn drop(&mut self) {
            self.0.fetch_sub(1, SeqCst);
        }
    }
    /// A source whose images never come; `0` counts the pulls waiting on it.
    struct Never(Arc<AtomicUsize>);
    impl crate::engine::PixelSource for Never {
        fn pixels(&self, _k: u32) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::engine::PixelBytes, String>> + Send + '_>> {
            let live = self.0.clone();
            Box::pin(async move {
                live.fetch_add(1, SeqCst);
                let _l = Live(live);
                std::future::pending::<Result<crate::engine::PixelBytes, String>>().await
            })
        }
    }
    let r = rig_v("abort", VisionKind::Engine, 0, VERSION_PULL).await;
    let live = Arc::new(AtomicUsize::new(0));
    let mut part = vec![0u8; 4 + 16 + 8];
    part[..4].copy_from_slice(&1u32.to_le_bytes());
    part[4 + 4..4 + 8].copy_from_slice(&4u32.to_le_bytes()); // a span of 4 rows at 0
    part[20..24].copy_from_slice(&[3, 0, 3, 0]); // a 3 x 3 grid
    let s = crate::protocol::Submit {
        req_id: 0,
        session_id: 78,
        base_session_id: 0,
        seed: 0,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        max_new_tokens: 4,
        flags: crate::protocol::FLAG_KEEP | FLAG_PIXELS | FLAG_PIXELS_PULL,
        n_top_logprobs: 0,
        prefix_hint: 0,
        stop_ids: vec![1],
        prompt: vec![crate::vision::IMAGE_TOKEN_ID; 4].into_iter().chain([5u32]).collect(),
        images: Some(part),
        prefix: None,
    };
    let meta = crate::dashboard::ReqMeta { key_label: "t".into(), ablit: false, prompt_tokens: 5, endpoint: "/v1/chat/completions", priority: "normal" };
    let (req_id, mut rx) = r.app.engine.submit_with(s, meta, Some(Arc::new(Never(live.clone())) as Arc<dyn crate::engine::PixelSource>)).unwrap();
    let t0 = Instant::now();
    while live.load(SeqCst) == 0 {
        assert!(t0.elapsed() < Duration::from_secs(10), "the engine's PULL never reached the source");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    r.app.engine.cancel(req_id);
    let done = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(e) = rx.recv().await {
            if matches!(e, crate::engine::Event::Done(_)) {
                return true;
            }
        }
        false
    })
    .await;
    assert!(matches!(done, Ok(true)), "the request ended");
    let t0 = Instant::now();
    while live.load(SeqCst) != 0 && t0.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(live.load(SeqCst), 0, "a pull of a request that ended still runs");
}

/// `detail` (DeepSeek: low = downscaled to 512 x 512 first; high, original and auto = the original) reaches the worker with the image
/// at low, in the PLAN and in the PIXELS call (the worker's hash then says low); the other details leave the record as it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn detail_low_reaches_the_worker_with_its_image() {
    let r = rig_v("detail", VisionKind::Engine, 0, VERSION_PULL).await;
    let msg = json!({"role": "user", "content": [{"type": "text", "text": "see"},
        {"type": "image_url", "image_url": {"url": image_url(3, 3, 1), "detail": "low"}},
        {"type": "image_url", "image_url": {"url": image_url(3, 3, 2), "detail": "high"}},
        {"type": "image_url", "image_url": {"url": image_url(3, 3, 3)}}]});
    let (status, a) = chat(r.addr, json!([msg])).await;
    assert_eq!(status, 200, "{a}");
    let w = r.workers.lock().unwrap().clone();
    let call = |kind: &str, tag: u32| w.iter().find(|c| c.get(kind).is_some_and(|p| p["url"] == image_url(3, 3, tag))).unwrap()[kind].clone();
    for kind in ["plan", "pixels"] {
        assert_eq!(call(kind, 1)["detail"], "low", "{kind}");
        assert!(call(kind, 2).get("detail").is_none() && call(kind, 3).get("detail").is_none(), "{kind}: high and none are the original");
    }
}

/// The Responses API carries images in function_call_output and custom_tool_call_output items too (DeepSeek's Vision guide): they reach
/// the workers and the engine as the request's images, with their detail.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn images_in_responses_tool_outputs_reach_the_engine() {
    let r = rig_v("rsp", VisionKind::Engine, 0, VERSION_PULL).await;
    let body = json!({"model": "m", "max_output_tokens": 50, "tools": [
            {"type": "function", "name": "shot", "parameters": {"type": "object", "properties": {}}},
            {"type": "custom", "name": "apply_patch"}],
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "take a shot"}]},
            {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": image_url(3, 3, 1), "detail": "low"}]},
            {"type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "x"},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": [{"type": "input_image", "image_url": image_url(5, 7, 2)}]}]});
    let (status, a) = post(r.addr, "/v1/responses", &body, Duration::from_secs(20)).await;
    assert_eq!(status, 200, "{a}");
    let w = r.workers.lock().unwrap().clone();
    let plans: Vec<Value> = w.iter().filter_map(|c| c.get("plan").cloned()).collect();
    assert_eq!(plans.len(), 2, "{plans:?}");
    assert!(plans.iter().any(|p| p["url"] == image_url(3, 3, 1) && p["detail"] == "low"), "{plans:?}");
    assert!(plans.iter().any(|p| p["url"] == image_url(5, 7, 2)), "{plans:?}");
    assert_eq!(spans(&parts(&r)[0].1).len(), 2, "both images in the SUBMIT");
    assert_eq!(pulled(&r).len(), 2, "both pulled");
}

/// An image given inline in a chat `file` block (`file_data`, a data URL, beside its filename) is an image source like `image_url`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_block_with_file_data_is_an_image() {
    let r = rig_v("file", VisionKind::Engine, 0, VERSION_PULL).await;
    let msg = json!({"role": "user", "content": [{"type": "text", "text": "see"},
        {"type": "file", "file": {"file_data": image_url(3, 3, 4), "filename": "a.png"}}]});
    let (status, a) = chat(r.addr, json!([msg])).await;
    assert_eq!(status, 200, "{a}");
    let w = r.workers.lock().unwrap().clone();
    assert!(w.iter().any(|c| c.get("plan").is_some_and(|p| p["url"] == image_url(3, 3, 4))), "{w:?}");
    assert_eq!(pulled(&r).len(), 1);
}

/// An image URL longer than 8,192 characters is refused (400) before anything is fetched (DeepSeek's limit).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_image_url_over_8192_characters_is_400() {
    let r = rig_v("longurl", VisionKind::Engine, 0, VERSION_PULL).await;
    let url = format!("https://example.com/{}", "a".repeat(8200));
    let (status, a) = chat(r.addr, json!([user("look", &[url])])).await;
    assert_eq!(status, 400, "{a}");
    assert!(r.workers.lock().unwrap().is_empty());
}

/// One user's image flood holds up nobody else (the acceptance rule): while user A's slow images are being planned, user
/// B's image request and user C's text request are answered in their own time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_users_image_flood_holds_up_no_other_request() {
    let r = rig_v("flood", VisionKind::Engine, 0, VERSION_PULL).await;
    let slow = vec![image_url(3, 3, 777); 6]; // each one's PLAN takes 2 s
    let addr = r.addr;
    let a = tokio::spawn(async move { chat_within(addr, json!([user("slow ones", &slow)]), Duration::from_secs(60)).await });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let t0 = Instant::now();
    let (status, b) = chat(r.addr, json!([user("mine", &[image_url(3, 3, 1), image_url(5, 7, 2), image_url(39, 39, 3)])])).await;
    let b_took = t0.elapsed();
    assert_eq!(status, 200, "{b}");
    let t0 = Instant::now();
    let (status, c) = chat(r.addr, json!([{"role": "user", "content": "just text"}])).await;
    let c_took = t0.elapsed();
    assert_eq!(status, 200, "{c}");
    assert!(b_took < Duration::from_millis(1500), "user B's images waited behind user A's: {b_took:?}");
    assert!(c_took < Duration::from_millis(1000), "user C's text waited: {c_took:?}");
    let (status, a) = a.await.unwrap();
    assert_eq!(status, 200, "{a}");
}

/// The gaps between the reads that brought a streamed reply's events, from the request's start to its end.
async fn stream_gaps(addr: std::net::SocketAddr, text: &str, max_tokens: u32) -> Vec<Duration> {
    let body = json!({"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": true}).to_string();
    let mut s = TcpStream::connect(addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len());
    s.write_all(head.as_bytes()).await.unwrap();
    let (mut gaps, mut last, mut buf) = (Vec::new(), None::<Instant>, vec![0u8; 1 << 16]);
    loop {
        let n = tokio::time::timeout(Duration::from_secs(30), s.read(&mut buf)).await.expect("the stream stalled 30 s").unwrap();
        if n == 0 {
            return gaps;
        }
        if buf[..n].windows(6).any(|w| w == b"data: ") {
            let now = Instant::now();
            if let Some(t) = last {
                gaps.push(now - t);
            }
            last = Some(now);
        }
    }
}

/// A big body's work (its JSON, recipe's conversion and checks, the inline images' checks) never holds up another user's token
/// stream: on a runtime of two threads, two bodies of 32 MiB images arrive while user B streams; B's events keep their pace (the mock's
/// 20 ms a token), no gap over 150 ms. The harness keeps its own work off that runtime's path: B's reply is long (MOCK_LONG 300, about
/// 6 s, over A's bodies' arrival), A's bodies are built and serialized before B starts and written as bytes, and the stand-in worker
/// runs on a runtime of its own (a short B reply, over before A's bodies came, or a stand-in worker that cannot read a real PNG, could
/// not detect a stall).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_big_image_body_never_holds_up_another_users_token_stream() {
    let r = rig_paced("g7", VERSION_PULL, Duration::from_millis(20)).await;
    let addr = r.addr;
    let mut png = png_header(100, 100);
    png.resize(32 << 20, 0);
    let body = std::sync::Arc::new(json!({"messages": [user("big", &[data_url("image/png", &png)])], "max_tokens": 50}).to_string().into_bytes());
    drop(png);
    let b = tokio::spawn(async move { stream_gaps(addr, "MOCK_LONG 300", 300).await });
    tokio::time::sleep(Duration::from_millis(400)).await;
    let a: Vec<_> = (0..2)
        .map(|_| {
            let body = body.clone();
            tokio::spawn(async move {
                let mut s = TcpStream::connect(addr).await.unwrap();
                let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
                s.write_all(head.as_bytes()).await.unwrap();
                s.write_all(&body).await.unwrap();
                let mut got = Vec::new();
                let _ = tokio::time::timeout(Duration::from_secs(120), s.read_to_end(&mut got)).await;
            })
        })
        .collect();
    let gaps = b.await.unwrap();
    for t in a {
        let _ = t.await;
    }
    let most = gaps.iter().max().copied().unwrap_or_default();
    assert!(gaps.len() > 200, "the stream ran: {} events", gaps.len());
    assert!(most < Duration::from_millis(150), "user B's stream stalled {most:?} while user A's bodies were worked on");
}

/// A clip goes to the workers like any image call (named by its request, spread, a worker that does not answer skipped), not
/// always to the first worker of the list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clip_goes_to_the_workers_like_any_call() {
    let r = rig_v("g10", VisionKind::Engine, 0, VERSION_PULL).await;
    let mut cfg = r.app.cfg.clone();
    cfg.media_addr = Some(format!("127.0.0.1:1,{}", cfg.media_addr.clone().unwrap())); // the first worker does not answer
    let app = App::new(cfg, tokenizer(), r.app.engine.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let routes = router(app.clone());
    let server = tokio::spawn(async move { axum::serve(crate::linger::LingerListener::new(l), routes).await.unwrap() });
    let msg = json!({"role": "user", "content": [{"type": "text", "text": "what happens"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]});
    let (status, a) = chat(addr, json!([msg])).await;
    assert_eq!(status, 200, "the clip went to a worker that answers: {a}");
    let w = r.workers.lock().unwrap().clone();
    let v = w.iter().find(|c| c.get("videos").is_some()).expect("the clip reached the live worker");
    assert_eq!(v.as_object().unwrap().keys().next().map(String::as_str), Some("req"), "named by its request: {v}");
    server.abort();
}


// ---- the memory lend (protocol 9) ----

fn stages(r: &Rig) -> Vec<crate::protocol::Stage> {
    r.seen.lock().unwrap().iter().filter_map(|s| if let Seen::Stage(st) = s { Some(*st) } else { None }).collect()
}

pub(super) fn real_png(len: usize) -> String {
    let mut v = png_header(100, 100);
    v.resize(len, 0);
    data_url("image/png", &v)
}

/// A text body of any size within the window takes no lease (4 MB of text, read first, its scan finds no image part).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_text_body_takes_no_lease() {
    let r = rig_v("lend-text", VisionKind::Engine, 0, VERSION_LEASE).await;
    assert!(r.app.engine.speaks_lease());
    // 4.2 MB of text: past the mock's window in tokens (answered 400 as too long) or not, it never stages a lease
    let (status, body) = chat(r.addr, json!([user(&"a few words ".repeat(350_000), &[])])).await;
    assert!(status == 200 || status == 400, "{status} {body}");
    assert!(stages(&r).is_empty(), "a text request staged a lease");
}

/// An inline image request runs under its lease: staged after the byte scan and before parsing (F = 4 x the body, E = the engine's
/// pull window), its final size (W > 0) right before the SUBMIT, whose req_id is the lease's (the mock refuses an image SUBMIT without
/// its final lease); every worker call names the lease and its charge.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_an_image_request_runs_under_its_lease() {
    let r = rig_v("lend-img", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (status, body) = chat(r.addr, json!([user("look", &[real_png(3000)])])).await;
    assert_eq!(status, 200, "{body}");
    let st = stages(&r);
    assert!(!st.is_empty(), "no lease staged");
    assert_eq!(st[0].flags & STAGE_FINAL, 0, "the first ask is not the final one: {st:?}");
    assert_eq!(st[0].e, 2 * 9216 * 588, "E is the engine's pull window");
    assert!(st[0].f >= 4 * 3000, "F covers the body's copies: {st:?}");
    let fin: Vec<_> = st.iter().filter(|s| s.flags & STAGE_FINAL != 0).collect();
    assert_eq!(fin.len(), 1, "{st:?}");
    assert!(fin[0].w > 0, "W covers the pixel call: {st:?}");
    let calls = r.workers.lock().unwrap().clone();
    let named: Vec<_> = calls.iter().filter(|c| c.get("plan").is_some() || c.get("pixels").is_some()).collect();
    assert!(!named.is_empty());
    for c in named {
        assert_eq!(c["lease"]["id"], json!(fin[0].req_id), "{c}");
        assert!(c["charge"].as_u64().is_some_and(|x| x > 0), "{c}");
    }
}

/// A URL image is fetched first (a fetch-only call, no decode), then checked as raw bytes with its exact charge.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_url_image_is_fetched_then_checked() {
    let r = rig_v("lend-url", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/a.png".to_string()])])).await;
    assert_eq!(status, 200, "{body}");
    let calls = r.workers.lock().unwrap().clone();
    let fetch = calls.iter().position(|c| c.get("fetch").is_some()).expect("a fetch-only call");
    let plan = calls.iter().position(|c| c.get("plan").is_some()).expect("a first look");
    assert!(fetch < plan, "fetched before its first look");
    assert!(calls[plan]["plan"].get("raw").is_some(), "the first look on the raw bytes: {}", calls[plan]);
    assert!(calls[plan]["plan"].get("url").is_none());
}

/// A body over T_read (the engine's window x 6 B: here 1,048,576 x 6 = 6 MiB) is leased as its bytes arrive: once 7 MiB have come
/// the lease covers them up to the next step (4 x 8 MiB) before more is kept; a client that goes mid-upload closes the lease.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_body_over_t_read_is_leased_as_it_arrives() {
    let r = rig_v("lend-tread", VisionKind::Engine, 0, VERSION_LEASE).await;
    let len = 10usize << 20;
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\n\r\n");
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}", "a".repeat(7 << 20)).as_bytes()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let st = stages(&r);
    assert!(st.first().is_some_and(|x| x.f == crate::lease::BODY_COPIES * crate::lease::BODY_STEP), "leased up to the next step: {st:?}");
    drop(s);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let st = stages(&r);
    assert!(st.last().is_some_and(|x| x.f == 0 && x.e == 0 && x.w == 0), "the lease closed when the upload ended: {st:?}");
}

/// A body that stops arriving for --body-idle-s (1 s here) ends with DeepSeek's 408, and its lease closes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_body_that_stops_arriving_ends_408_and_closes_its_lease() {
    let r = rig_cfg("lend-stall", VisionKind::Engine, VERSION_LEASE, |c| c.body_idle = Duration::from_secs(1)).await;
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    let head = "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 48000000\r\n\r\n";
    s.write_all(head.as_bytes()).await.unwrap();
    s.write_all(format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}", "a".repeat(7 << 20)).as_bytes()).await.unwrap();
    let mut got = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(10), async {
        let mut buf = [0u8; 4096];
        loop {
            match s.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    if got.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
            }
        }
    })
    .await;
    assert!(read.is_ok(), "no answer within 10 s");
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 408"), "{text}");
    let st = stages(&r);
    let id = st.first().expect("leased while 7 MiB came").req_id;
    let t0 = std::time::Instant::now();
    while !stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0) && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0), "the stalled body's lease was not closed");
}

/// Memory is given back after large requests: a 600-image request's memory goes back to the system once it has ended.
/// Its blocks are small (data URLs of ~66 KB, their decoded copies, the records, ~0.9 MB pixel frames), under the 1 MiB mmap
/// threshold, so they sit in glibc's arenas, one per busy thread; an arena gives memory back only from its top, and the freed holes
/// below stay resident (measured without a trim: dsfront 40 MiB idle, 180 during 600 images, ~100 after, flat). The probe runs in a process
/// of its own (this test binary again, the probe alone): RSS is the whole process's, which the tests running beside it would move.
#[test]
fn lend_a_600_image_request_gives_its_memory_back() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "server::pixels_test::rss_probe_600_images", "--ignored", "--nocapture", "--test-threads", "1"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(text.contains("1 passed") || text.contains("1 failed"), "the probe did not run: {text}");
    assert!(out.status.success(), "{text}");
}

/// The probe (run alone by the test above): the served allocator setting before any thread, the lend rig on a runtime of four
/// workers as `serve` has, a warm text request, then 600 distinct ~50 KB PNGs in one request. Its peak shows the request held its
/// images (the instrument); within 5 s of its end the process must be back within 16 MiB of where it stood before it.
#[test]
#[ignore = "measures the whole process's RSS: run alone, by lend_a_600_image_request_gives_its_memory_back"]
fn rss_probe_600_images() {
    crate::memory::fix_mmap_threshold();
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    rt.block_on(async {
        // each real PNG is 39 x 39 patches to the stand-in worker (184 rows): 600 of them take 110,400 rows, past the 40,000 default
        let r = rig_cfg("rss600", VisionKind::Engine, VERSION_LEASE, |c| c.max_image_rows = 120_000).await;
        let (status, body) = chat(r.addr, json!([user("hello", &[])])).await;
        assert_eq!(status, 200, "{body}");
        tokio::time::sleep(Duration::from_millis(500)).await;
        let rss = || crate::memory::rss_bytes().expect("VmRSS") as i64;
        let base = rss();
        let peak = Arc::new(std::sync::atomic::AtomicI64::new(base));
        let on = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let sampler = {
            let (peak, on) = (peak.clone(), on.clone());
            std::thread::spawn(move || {
                while on.load(std::sync::atomic::Ordering::Relaxed) {
                    peak.fetch_max(crate::memory::rss_bytes().unwrap_or(0) as i64, std::sync::atomic::Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        };
        let (status, body) = {
            let imgs: Vec<String> = (0..600u32)
                .map(|i| {
                    let mut v = png_header(100 + i % 50, 100);
                    v.resize(50_000, (i % 251) as u8);
                    data_url("image/png", &v)
                })
                .collect();
            chat_within(r.addr, json!([user("all of them", &imgs)]), Duration::from_secs(180)).await
        };
        assert_eq!(status, 200, "{body}");
        drop(body);
        let t0 = std::time::Instant::now();
        let mut after = rss();
        while after > base + (16 << 20) && t0.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(100)).await;
            after = rss();
        }
        on.store(false, std::sync::atomic::Ordering::Relaxed);
        sampler.join().unwrap();
        let (mib, peak) = (|b: i64| b as f64 / 1048576.0, peak.load(std::sync::atomic::Ordering::Relaxed));
        println!("rss probe: before {:.0} MiB, peak {:.0}, after {:.0} ({:.1} s after the reply)", mib(base), mib(peak), mib(after), t0.elapsed().as_secs_f64());
        assert!(peak - base >= 64 << 20, "the request never held its images (peak {:.0} MiB over {:.0}): the probe measures nothing", mib(peak), mib(base));
        assert!(after - base <= 16 << 20, "the request's memory stayed: {:.0} MiB before, {:.0} at its peak, {:.0} after", mib(base), mib(peak), mib(after));
    });
}

// ------------------------------------------------------------------ the lease's edges

/// A STAGE's whole size (F + E + W), as the engine sums it against its largest lease.
fn stage_total(s: &crate::protocol::Stage) -> u64 {
    s.f.saturating_add(s.e).saturating_add(s.w)
}

/// The pixel charge of a PNG of these bytes (charge.rs), as the front-end computes it from the header.
fn png_pixel_charge(bytes: &[u8]) -> u64 {
    crate::charge::charge_of(&crate::charge::fields_of(bytes, bytes.len() as u64).unwrap()).pixel
}

/// A URL image whose header claims sides past the limit (a GIF of 65,535 x 65,535: a first look of ~17 GB) is refused by its sides
/// before any charge is asked for: no STAGE ever goes past the largest lease (one would leave an orphan in the engine's book), and the
/// client reads which limit it broke.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_url_header_past_the_sides_is_refused_before_any_ask() {
    let r = rig_v("lend-sides", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/huge-gif.gif".to_string()])])).await;
    assert_eq!(status, 400, "{body}");
    assert!(body["error"]["message"].as_str().unwrap_or("").contains("pixels a side"), "{body}");
    let st = stages(&r);
    assert!(st.iter().all(|s| stage_total(s) <= crate::mock::MOCK_LEASE_MAX), "a STAGE past the largest lease: {st:?}");
    assert!(submits(&r).is_empty());
}

/// A request whose final size is over the engine's largest lease (CAPS lease_max_bytes; here 300 MiB, and a baseline 8,192 x
/// 8,192 JPEG's pixel call takes ~550 MiB) is refused by the front-end itself: 413 naming the limit (DeepSeek's "Request Too Large",
/// its error codes page; the engine says 413 for the same), no STAGE past the largest lease, no SUBMIT, its lease closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_final_past_the_largest_lease_is_refused_by_the_front() {
    let max = 300u64 << 20;
    let r = rig_cfg_max("lend-max", VisionKind::Engine, VERSION_LEASE, (max, max), |_| {}).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/big-jpeg.jpg".to_string()])])).await;
    assert_eq!(status, 413, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert!(body["error"]["message"].as_str().unwrap_or("").contains("image memory"), "{body}");
    let st = stages(&r);
    assert!(st.iter().all(|s| stage_total(s) <= max), "a STAGE past the largest lease: {st:?}");
    assert!(submits(&r).is_empty(), "no SUBMIT");
    let id = st[0].req_id;
    assert!(st.iter().any(|s| s.req_id == id && stage_total(s) == 0), "its lease closed: {st:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_one_large_still_webp_fits_the_served_lease() {
    let max = 1434u64 << 20;
    let r = rig_cfg_max("lend-webp", VisionKind::Engine, VERSION_LEASE, (max, max), |_| {}).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/big-webp.webp".to_string()])])).await;
    assert_eq!(status, 200, "{body}");
    let st = stages(&r);
    assert!(st.iter().all(|s| stage_total(s) <= max), "a STAGE past the largest lease: {st:?}");
    assert_eq!(submits(&r).len(), 1, "one SUBMIT");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_one_large_still_webp_beside_another_image_fits_the_served_lease() {
    use crate::charge::{charge_of, Fields, Kind};
    let max = 1434u64 << 20;
    let r = rig_cfg_max("lend-webp-two", VisionKind::Engine, VERSION_LEASE, (max, max), |_| {}).await;
    let urls = ["https://example.invalid/big-webp.webp".to_string(), "https://example.invalid/small.png".to_string()];
    let (status, body) = chat(r.addr, json!([user("look", &urls)])).await;
    assert_eq!(status, 200, "{body}");
    let st = stages(&r);
    assert!(st.iter().all(|s| stage_total(s) <= max), "a STAGE past the largest lease: {st:?}");
    assert_eq!(submits(&r).len(), 1, "one SUBMIT");
    let look = |format, w, h, bpp| charge_of(&Fields { kind: Kind::Image, format, width: w, height: h, file_bytes: 2000, bpp, interlaced: false, progressive: false, components: 3, animated: false }).look;
    let (big, small) = (look("WEBP", 8192, 8192, 4), look("PNG", 100, 100, 4));
    let asked = st.iter().filter(|s| s.flags & STAGE_FINAL == 0).map(|s| s.w).max().unwrap_or(0);
    assert_eq!(asked, big + small, "W before the final is the two looks' sum, not twice the large one ({} MiB): {st:?}", 2 * big >> 20);
}

fn webp_with(w: u32, h: u32, len: usize) -> Vec<u8> {
    let mut x = vec![0u8; 4];
    x.extend(&(w - 1).to_le_bytes()[..3]);
    x.extend(&(h - 1).to_le_bytes()[..3]);
    let mut v = [&b"RIFF\0\0\0\0WEBPVP8X"[..], &[10u8, 0, 0, 0][..], &x[..]].concat();
    v.resize(len, 0);
    v
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_two_looks_that_do_not_fit_together_run_one_after_the_other() {
    use crate::charge::{charge_of, fields_of};
    let max = 1434u64 << 20;
    let r = rig_cfg_max("lend-serial", VisionKind::Engine, VERSION_LEASE, (max, max), |_| {}).await;
    let (a, b) = (webp_with(6400, 6400, 12 << 20), webp_with(6400, 6400, (12 << 20) + 1000));
    let (look, pixel) = {
        let c = charge_of(&fields_of(&a, a.len() as u64).unwrap());
        (c.look, c.pixel)
    };
    let imgs = [data_url("image/webp", &a), data_url("image/webp", &b)];
    let (status, body) = chat_within(r.addr, json!([user("look", &imgs)]), Duration::from_secs(90)).await;
    assert_eq!(status, 200, "{body}");
    let st = stages(&r);
    assert!(st.iter().all(|s| stage_total(s) <= max), "a STAGE past the largest lease: {st:?}");
    assert_eq!(submits(&r).len(), 1, "one SUBMIT");
    let before = st.iter().filter(|s| s.flags & STAGE_FINAL == 0).map(|s| s.f + s.e).max().unwrap();
    assert!(before + 2 * look > max, "the looks fitted together anyway ({} MiB + 2 x {} MiB)", before >> 20, look >> 20);
    let fin = stages(&r).into_iter().find(|s| s.flags & STAGE_FINAL != 0).expect("a final STAGE");
    assert!(stage_total(&fin) <= max && fin.w >= 2 * pixel, "{fin:?}");
    let log: Vec<&str> = r.workers.lock().unwrap().iter().filter_map(|c| if c.get("look_done").is_some() { Some("done") } else if c.get("plan").is_some_and(|p| p.get("raw").and_then(Value::as_u64).is_some_and(|n| n >= 8 << 20)) { Some("look") } else { None }).collect();
    assert_eq!(log, ["look", "done", "look", "done"], "the looks overlapped: {log:?}");
}

/// When the engine refuses the final STAGE (the mock names 4 GiB in its CAPS but grants at most 300 MiB: refused as unavailable),
/// the request ends at once with 503, no SUBMIT goes, and the front-end sends no close after it: a refusal is terminal (the lease
/// ended in the engine's book).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_refused_final_ends_the_request_without_a_submit() {
    let r = rig_cfg_max("lend-refused", VisionKind::Engine, VERSION_LEASE, (crate::mock::MOCK_LEASE_MAX, 300 << 20), |_| {}).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/big-jpeg.jpg".to_string()])])).await;
    assert_eq!(status, 503, "{body}");
    assert!(submits(&r).is_empty(), "a SUBMIT went after its final was refused");
    let st = stages(&r);
    let fin = st.iter().position(|s| s.flags & STAGE_FINAL != 0).expect("a final STAGE");
    assert!(!st[fin + 1..].iter().any(|s| s.req_id == st[fin].req_id), "a STAGE for the lease after its refusal: {st:?}");
}

/// A clip's decode goes to the media worker under the request's lease, charged as a clip (charge.rs CLIP), with W covering it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_clip_decode_runs_under_the_lease() {
    let r = rig_v("lend-clip", VisionKind::Engine, 0, VERSION_LEASE).await;
    let content = json!([{"type": "text", "text": "watch"}, {"type": "video_url", "video_url": {"url": "https://example.invalid/a.mp4"}}]);
    let _ = chat(r.addr, json!([{"role": "user", "content": content}])).await;
    let calls = r.workers.lock().unwrap().clone();
    let clip = calls.iter().find(|c| c.get("videos").is_some()).expect("a clip call");
    assert_eq!(clip["charge"].as_u64(), Some(crate::charge::CLIP), "{clip}");
    assert!(clip["lease"]["w"].as_u64().is_some_and(|w| w >= crate::charge::CLIP), "{clip}");
    let st = stages(&r);
    assert!(st.iter().any(|s| s.req_id == clip["lease"]["id"].as_u64().unwrap()), "the lease is the request's: {st:?}");
}

/// A text request whose text holds a data URL (pasted HTML) takes no lease: only image parts do.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_data_url_inside_text_takes_no_lease() {
    let r = rig_v("lend-datatext", VisionKind::Engine, 0, VERSION_LEASE).await;
    let text = r#"<img src="data:image/png;base64,iVBORw0KGgo="> what does this HTML show?"#;
    let (status, body) = chat(r.addr, json!([{"role": "user", "content": text}])).await;
    assert_eq!(status, 200, "{body}");
    assert!(stages(&r).is_empty(), "a text request staged a lease: {:?}", stages(&r));
}

/// The final W covers the pixel calls of one request that can run at once on one worker (the engine's pull window is two
/// images): the two largest pixel charges together.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_the_final_w_covers_two_pixel_calls_at_once() {
    let r = rig_v("lend-two", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (a, b) = (png_with(100, 100, 3000), png_with(120, 90, 3000));
    let (status, body) = chat(r.addr, json!([user("look", &[data_url("image/png", &a), data_url("image/png", &b)])])).await;
    assert_eq!(status, 200, "{body}");
    let fin = stages(&r).into_iter().find(|s| s.flags & STAGE_FINAL != 0).expect("a final STAGE");
    assert!(fin.w >= png_pixel_charge(&a) + png_pixel_charge(&b), "W {} < the two pixel calls {}", fin.w, png_pixel_charge(&a) + png_pixel_charge(&b));
}

fn png_with(w: u32, h: u32, len: usize) -> Vec<u8> {
    let mut v = png_header(w, h);
    v.resize(len, 0);
    v
}

/// Images are held to the request's end: the engine may read a request's images again until its DONE, so the front-end
/// holds them, and counts them (the --front-mib governor reads RSS less this count), while the request decodes; at its end the count
/// is 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_images_are_held_and_counted_to_the_requests_end() {
    let r = rig_paced("lend-hold", VERSION_LEASE, Duration::from_millis(20)).await;
    let addr = r.addr;
    let req = tokio::spawn(async move { chat_within(addr, json!([user("MOCK_LONG 300", &[real_png(200_000)])]), Duration::from_secs(60)).await });
    let t0 = std::time::Instant::now();
    while pulled(&r).is_empty() && t0.elapsed() < Duration::from_secs(20) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!pulled(&r).is_empty(), "the image was never pulled");
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!req.is_finished(), "the request ended too soon to see");
    assert!(r.app.image_mem.image_bytes() >= 200_000, "the images are let go while the request decodes: {}", r.app.image_mem.image_bytes());
    let (status, body) = req.await.unwrap();
    assert_eq!(status, 200, "{body}");
    let t0 = std::time::Instant::now();
    while r.app.image_mem.image_bytes() > 0 && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(r.app.image_mem.image_bytes(), 0, "counted after the request's end");
}

/// A request that fails while its images are planned still ends its lease on the workers it reached (each keeps a record of a
/// lease until it is told the lease ended). A URL whose download is no image: the fetch-only call reached the worker under the lease,
/// then the header refuses it (400) before any PLAN; no pixel source was ever made.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_failed_plan_ends_its_lease_on_the_workers() {
    let r = rig_v("lend-endworker", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (status, body) = chat(r.addr, json!([user("look", &["https://example.invalid/not-image.png".to_string()])])).await;
    assert_eq!(status, 400, "{body}");
    assert!(submits(&r).is_empty(), "no SUBMIT");
    assert!(!r.workers.lock().unwrap().iter().any(|c| c.get("plan").is_some()), "no PLAN: the header refused it first");
    let id = r.workers.lock().unwrap().iter().find_map(|c| c.get("lease").and_then(|l| l.get("id")).and_then(Value::as_u64)).expect("a leased call");
    let t0 = std::time::Instant::now();
    let ended = || r.workers.lock().unwrap().iter().any(|c| c.get("lease").and_then(Value::as_u64) == Some(id) && c.get("end").and_then(Value::as_bool) == Some(true));
    while !ended() && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ended(), "the worker was never told lease {id} ended");
}

/// A chunked upload (no Content-Length) that passes T_read (the window x 6 B: 6 MiB here) is staged once it passes, before the
/// rest is read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_chunked_upload_past_t_read_is_staged_while_it_is_read() {
    let r = rig_v("lend-chunked", VisionKind::Engine, 0, VERSION_LEASE).await;
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\n\r\n").await.unwrap();
    let chunk = format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}", "a".repeat(7 << 20));
    s.write_all(format!("{:x}\r\n", chunk.len()).as_bytes()).await.unwrap();
    s.write_all(chunk.as_bytes()).await.unwrap();
    s.write_all(b"\r\n").await.unwrap();
    let t0 = std::time::Instant::now();
    while stages(&r).is_empty() && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!stages(&r).is_empty(), "7 MiB of a chunked body read with no lease staged");
    drop(s); // the client leaves mid-upload: the lease closes
    let id = stages(&r)[0].req_id;
    let t0 = std::time::Instant::now();
    while !stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0) && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0), "the lease of a client gone mid-upload was not closed");
}

// ------------------------------------------------------------------ DeepSeek's parity: where images go, what usage counts

/// Whether the mock saw a SUBMIT with images.
fn submitted_images(r: &Rig) -> bool {
    r.seen.lock().unwrap().iter().any(|s| matches!(s, Seen::Submit { images: true, .. }))
}

/// Images go in a system message, as DeepSeek's chat template takes them there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity_an_image_in_a_system_message_reaches_the_engine() {
    let r = rig_v("p4sys", VisionKind::Engine, 0, VERSION_LEASE).await;
    let sys = json!({"role": "system", "content": [{"type": "text", "text": "the reference"}, {"type": "image_url", "image_url": {"url": real_png(3000)}}]});
    let (status, body) = chat(r.addr, json!([sys, {"role": "user", "content": "describe the reference"}])).await;
    assert_eq!(status, 200, "{body}");
    assert!(submitted_images(&r));
}

/// Images go in a tool result (a tool that returns a screenshot).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity_an_image_in_a_tool_message_reaches_the_engine() {
    let r = rig_v("p4tool", VisionKind::Engine, 0, VERSION_LEASE).await;
    let call = json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]});
    let tool = json!({"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "the screen"}, {"type": "image_url", "image_url": {"url": real_png(3000)}}]});
    let body = json!({"messages": [{"role": "user", "content": "take a screenshot"}, call, tool], "max_tokens": 50,
                      "tools": [{"type": "function", "function": {"name": "shot", "parameters": {"type": "object", "properties": {}}}}]});
    let (status, b) = post(r.addr, "/v1/chat/completions", &body, Duration::from_secs(20)).await;
    assert_eq!(status, 200, "{b}");
    assert!(submitted_images(&r));
}

/// Responses: a function_call_output whose output is content parts with an input_image reaches the engine with its image.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity_an_image_in_a_function_call_output_reaches_the_engine() {
    let r = rig_v("p4resp", VisionKind::Engine, 0, VERSION_LEASE).await;
    let body = json!({"input": [
        {"role": "user", "content": "take a screenshot"},
        {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "the screen"}, {"type": "input_image", "image_url": real_png(3000)}]}],
        "tools": [{"type": "function", "name": "shot", "parameters": {"type": "object", "properties": {}}}], "max_output_tokens": 50});
    let (status, b) = post(r.addr, "/v1/responses", &body, Duration::from_secs(20)).await;
    assert_eq!(status, 200, "{b}");
    assert!(submitted_images(&r));
}

/// An image in an assistant message is refused (400) before anything reaches the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity_an_image_in_an_assistant_message_is_400() {
    let r = rig_v("p4asst", VisionKind::Engine, 0, VERSION_LEASE).await;
    let asst = json!({"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": real_png(3000)}}]});
    let (status, body) = chat(r.addr, json!([{"role": "user", "content": "draw"}, asst, {"role": "user", "content": "again"}])).await;
    assert_eq!(status, 400, "{body}");
    assert!(submits(&r).is_empty());
}

/// Usage counts an image's tokens: the prompt with an image is its rows longer than the same text alone (the stand-in worker's real
/// file is 39 x 39 patches: rows_of_grid 184).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parity_usage_counts_the_image_tokens() {
    let r = rig_v("p4usage", VisionKind::Engine, 0, VERSION_LEASE).await;
    let (s1, text) = chat(r.addr, json!([user("look at this", &[])])).await;
    let (s2, img) = chat(r.addr, json!([user("look at this", &[real_png(3000)])])).await;
    assert_eq!((s1, s2), (200, 200), "{text} {img}");
    let n = |v: &Value| v["usage"]["prompt_tokens"].as_u64().unwrap();
    let rows = rows_of_grid(39, 39);
    assert!(n(&img) >= n(&text) + rows - 1, "with the image {} tokens, without {}: the image's {rows} rows are not counted", n(&img), n(&text));
}

// ------------------------------------------------------------------ DeepSeek's limits, each its status and message

/// An Anthropic Messages request with `content`, through /v1/messages.
fn anthropic(content: Value) -> Value {
    json!({"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": content}]})
}

/// Every limit DeepSeek documents (api-docs.deepseek.com/guides/vision; error codes: /quick_start/error_codes), each with
/// its status and its message (the messages of deepseek-recipe, DeepSeek's own library, where it has one): nothing reaches the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_image_limit_has_deepseeks_status_and_message() {
    let r = rig_v("elimits", VisionKind::Engine, 0, VERSION_LEASE).await;
    let chat_body = |content: Value| json!({"messages": [{"role": "user", "content": content}], "max_tokens": 50});
    let parts = |urls: Vec<String>| Value::Array(urls.into_iter().map(|u| json!({"type": "image_url", "image_url": {"url": u}})).collect());
    let wide_at_15: Vec<String> = (0..15).map(|i| data_url("image/png", &png_header(if i == 0 { 4097 } else { 100 }, 100))).collect();
    let cases: Vec<(&str, &str, Value, u16, &str)> = vec![
        ("601 images", "/v1/chat/completions", chat_body(parts((0..601).map(|i| image_url(3, 3, 1 + i)).collect())), 400, "at most 600 images"),
        ("a side over 8192", "/v1/chat/completions", chat_body(parts(vec![data_url("image/png", &png_header(8193, 10))])), 400, "at most 8192 pixels a side"),
        ("a side over 4096 at 15 images", "/v1/chat/completions", chat_body(parts(wide_at_15)), 400, "at most 4096 pixels a side for a request of 15 or more images"),
        ("64 MiB of images", "/v1/chat/completions", chat_body(parts((0..3).map(|i| format!("https://example.invalid/size-30m-{i}.png")).collect())), 400, "at most 64 MiB of images per request"),
        ("a URL over 8192 characters", "/v1/chat/completions", chat_body(parts(vec![format!("https://example.invalid/{}.png", "a".repeat(8200))])), 400, "max link length 8192"),
        ("not an image", "/v1/chat/completions", chat_body(parts(vec!["data:image/png;base64,QUFBQUFBQUE=".to_string()])), 400, "You have uploaded an unsupported image"),
        ("a file_id (chat)", "/v1/chat/completions", chat_body(json!([{"type": "file", "file": {"file_id": "file-api-x"}}])), 400, "file_id is not supported"),
        ("a file_id (Responses)", "/v1/responses", json!({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file-api-x"}]}], "max_output_tokens": 50}), 400, "file_id is not supported"),
        ("a file_id (Anthropic)", "/v1/messages", anthropic(json!([{"type": "image", "source": {"type": "file", "file_id": "file-api-x"}}])), 400, "file_id is not supported"),
        ("Anthropic base64 with no media_type", "/v1/messages", anthropic(json!([{"type": "image", "source": {"type": "base64", "data": crate::vision::base64(&png_with(100, 100, 3000))}}])), 400, "media_type"),
        ("an image in an assistant message", "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "draw"}, {"role": "assistant", "content": parts(vec![real_png(3000)])}, {"role": "user", "content": "again"}], "max_tokens": 50}), 400, "Image in assistant message is not supported"),
    ];
    let mut wrong = Vec::new();
    for (name, path, body, status, msg) in cases {
        let (got, b) = post(r.addr, path, &body, Duration::from_secs(60)).await;
        let text = b.to_string();
        if got != status || !text.contains(msg) {
            wrong.push(format!("{name}: {got} {}", &text[..text.len().min(300)]));
        }
    }
    assert!(submits(&r).is_empty(), "a refused request reached the engine");
    assert!(wrong.is_empty(), "not DeepSeek's status and message:\n{}", wrong.join("\n"));
}

/// DeepSeek's request body limit: 48 MiB, over it 413 (error codes: 413 Request Too Large).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_body_over_48_mib_is_413() {
    let r = rig_v("e48", VisionKind::Engine, 0, VERSION_LEASE).await;
    let body = json!({"messages": [{"role": "user", "content": "x".repeat((48 << 20) + 16)}], "max_tokens": 50});
    let (status, b) = post(r.addr, "/v1/chat/completions", &body, Duration::from_secs(60)).await;
    assert_eq!(status, 413, "{b}");
}

/// An inline image in a chat `file` block (`file_data`, a base64 data URL; DeepSeek's Vision guide: mutually exclusive with `file_id`)
/// is an image like any data URL.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_inline_file_data_image_reaches_the_engine() {
    let r = rig_v("efiledata", VisionKind::Engine, 0, VERSION_LEASE).await;
    let content = json!([{"type": "text", "text": "what is it"}, {"type": "file", "file": {"file_data": real_png(3000), "filename": "a.png"}}]);
    let (status, b) = chat(r.addr, json!([{"role": "user", "content": content}])).await;
    assert_eq!(status, 200, "{b}");
    assert!(submitted_images(&r));
}

/// Responses: a custom_tool_call_output whose output carries an input_image reaches the engine with its image (DeepSeek's Vision
/// guide: images in function_call_output and custom_tool_call_output items).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_image_in_a_custom_tool_call_output_reaches_the_engine() {
    let r = rig_v("ecustom", VisionKind::Engine, 0, VERSION_LEASE).await;
    let body = json!({"input": [
        {"role": "user", "content": "take a screenshot"},
        {"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
        {"type": "custom_tool_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "the screen"}, {"type": "input_image", "image_url": real_png(3000)}]}],
        "tools": [{"type": "custom", "name": "apply_patch"}], "max_output_tokens": 50}); // recipe takes apply_patch as its one custom tool
    let (status, b) = post(r.addr, "/v1/responses", &body, Duration::from_secs(20)).await;
    assert_eq!(status, 200, "{b}");
    assert!(submitted_images(&r));
}

/// Each media worker gets the leases open here ({"leases": [ids]}): a lease open on the connection is in
/// the list, one that ended is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_workers_get_the_open_leases() {
    let r = rig_v("eleases", VisionKind::Engine, 0, VERSION_LEASE).await;
    let open = crate::lease::Lease::open(&r.app.engine, 1 << 20).await.unwrap();
    let gone = crate::lease::Lease::open(&r.app.engine, 1 << 20).await.unwrap();
    let gone_id = gone.req_id;
    drop(gone);
    assert_eq!(r.app.engine.open_lease_ids(), vec![open.req_id]);
    crate::vision::send_open_leases(&r.app.workers, &r.app.engine.open_lease_ids());
    let t0 = std::time::Instant::now();
    let listed = || r.workers.lock().unwrap().iter().find_map(|c| c.get("leases").cloned());
    while listed().is_none() && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(listed(), Some(json!([open.req_id])), "the open lease listed, the ended one ({gone_id}) not");
}

// ------------------------------------------------------------------ the leased path's header, body and token count

/// A JPEG's frame header may follow a large EXIF or ICC segment: on the leased path it is found past 256 KiB, in a URL image's whole
/// download and in an inline image's whole decode (bounded by the 32 MiB an image), and the image is taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_jpeg_frame_header_past_256_kib_is_found() {
    let r = rig_v("lend-deepjpeg", VisionKind::Engine, 0, VERSION_LEASE).await;
    for url in ["https://example.invalid/app-300k.jpg", "https://example.invalid/app-2m.jpg"] {
        let (status, body) = chat_within(r.addr, json!([user("look", &[url.to_string()])]), Duration::from_secs(60)).await;
        assert_eq!(status, 200, "{url}: {body}");
    }
    for size in [300usize << 10, 2 << 20] {
        let (status, body) = chat_within(r.addr, json!([user("look", &[data_url("image/jpeg", &jpeg_with_app(size))])]), Duration::from_secs(60)).await;
        assert_eq!(status, 200, "inline, {} KiB before the frame header: {body}", size >> 10);
    }
}

/// An inline image whose first 256 KiB hold no size is read further only as a JPEG (its frame header may follow a large EXIF or ICC
/// segment), by walking its markers through the base64: never decoded whole (32 MiB no lease counts). Another format the quick read
/// does not know (BMP here, HEIC or TIFF alike) is refused at once, never decoded.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_an_inline_image_past_its_head_is_never_decoded_whole() {
    let r = rig_v("lend-deepwalk", VisionKind::Engine, 0, VERSION_LEASE).await;
    let jpeg = data_url("image/jpeg", &jpeg_with_app((300 << 10) + 17));
    let (status, body) = chat_within(r.addr, json!([user("look", &[jpeg.clone()])]), Duration::from_secs(60)).await;
    assert_eq!(status, 200, "{body}");
    let jlen = jpeg.split_once(',').unwrap().1.len();
    let mut bmp = b"BM".to_vec();
    bmp.resize((300 << 10) + 29, 0);
    let bmp = data_url("image/bmp", &bmp);
    let (status, body) = chat_within(r.addr, json!([user("look", &[bmp.clone()])]), Duration::from_secs(60)).await;
    assert_eq!(status, 400, "{body}");
    let blen = bmp.split_once(',').unwrap().1.len();
    assert_eq!(crate::vision::deep_reads_of(jlen), [false], "the JPEG's markers walked once, never decoded whole");
    assert!(crate::vision::deep_reads_of(blen).is_empty(), "the BMP was read past its head");
}

/// A body that keeps coming, but too slowly, ends 408 once its rate falls under the minimum (--body-min-kib-s, measured over each
/// --body-idle-s), and its lease closes: the review's 25 MB at once then one byte every 25 s, scaled to the rig (T_read 6 MiB: 7 MiB at
/// once; --body-idle-s 2: one byte every 1.5 s, so the idle bound alone never ends it).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_body_that_drips_under_the_minimum_rate_ends_408_and_closes_its_lease() {
    let r = rig_cfg("lend-drip", VisionKind::Engine, VERSION_LEASE, |c| c.body_idle = Duration::from_secs(2)).await;
    let (mut rd, mut wr) = TcpStream::connect(r.addr).await.unwrap().into_split();
    wr.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 48000000\r\n\r\n").await.unwrap();
    wr.write_all(format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}", "a".repeat(7 << 20)).as_bytes()).await.unwrap();
    let drip = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            if wr.write_all(b"a").await.is_err() {
                return;
            }
        }
    });
    let mut got = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(20), async {
        let mut buf = [0u8; 4096];
        while let Ok(n) = rd.read(&mut buf).await {
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
            if got.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
    })
    .await;
    drip.abort();
    assert!(read.is_ok(), "no answer within 20 s: a dripping body kept its lease");
    let text = String::from_utf8_lossy(&got);
    assert!(text.starts_with("HTTP/1.1 408"), "{text}");
    let id = stages(&r).first().expect("leased while 7 MiB came").req_id;
    let t0 = std::time::Instant::now();
    while !stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0) && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(stages(&r).iter().any(|x| x.req_id == id && stage_total(x) == 0), "the dripping body's lease was not closed");
}

/// The minimum rate counts the client's bytes, not the front-end's own wait for a grant: a body sent at full speed whose growth ask
/// waits (here 2.5 s, past a 1 s --body-idle-s window, at a minimum of 4 MiB/s the client easily keeps) is not ended 408.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_fast_body_whose_grant_waits_is_not_ended_for_its_rate() {
    let r = rig_cfg("lend-slowgrant", VisionKind::Engine, VERSION_LEASE, |c| {
        c.body_idle = Duration::from_secs(1);
        c.body_min_rate = 4 << 20;
    })
    .await;
    crate::mock::control(&r.path, crate::mock::MockCtl { grant_delay: Duration::from_millis(2500), ..Default::default() });
    // past T_read (6 MiB) and two more 8 MiB steps: three asks, each granted 2.5 s late
    let body = json!({"messages": [{"role": "user", "content": "a".repeat(17 << 20)}], "max_tokens": 4});
    let (status, v) = post(r.addr, "/v1/chat/completions", &body, Duration::from_secs(60)).await;
    // its answer is the request's own (17M characters may be over the mock's window: 400), never the rate's 408
    assert_ne!(status, 408, "a body at full speed ended for the front-end's own wait: {v}");
    assert!(!v.to_string().contains("too slowly"), "{v}");
}

/// The minimum rate holds for every body, leased or not (one rule): a body under T_read that comes one byte at a time, under the
/// idle bound, ends 408 within about two windows (--body-idle-s 1 s here).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_small_body_that_drips_ends_408() {
    let r = rig_cfg("lend-smalldrip", VisionKind::Engine, VERSION_LEASE, |c| c.body_idle = Duration::from_secs(1)).await;
    let (mut rd, mut wr) = TcpStream::connect(r.addr).await.unwrap().into_split();
    wr.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 1000000\r\n\r\n{").await.unwrap();
    let drip = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(600)).await;
            if wr.write_all(b" ").await.is_err() {
                return;
            }
        }
    });
    let mut got = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(10), async {
        let mut buf = [0u8; 4096];
        while let Ok(n) = rd.read(&mut buf).await {
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
            if got.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
    })
    .await;
    drip.abort();
    assert!(read.is_ok(), "no answer within 10 s: a small dripping body is held");
    assert!(String::from_utf8_lossy(&got).starts_with("HTTP/1.1 408"), "{}", String::from_utf8_lossy(&got));
}

/// A declared Content-Length over the body limit (--max-body-mb) is refused 413 before any byte of it is read or leased.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_declared_length_over_the_body_limit_is_refused_before_it_is_read() {
    let r = rig_v("lend-overlen", VisionKind::Engine, 0, VERSION_LEASE).await;
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 900000000\r\n\r\n").await.unwrap();
    let mut got = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(3), async {
        let mut buf = [0u8; 4096];
        while let Ok(n) = s.read(&mut buf).await {
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
            if got.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
    })
    .await;
    assert!(read.is_ok(), "no answer within 3 s: the front-end waited for the body");
    assert!(String::from_utf8_lossy(&got).starts_with("HTTP/1.1 413"), "{}", String::from_utf8_lossy(&got));
    assert!(stages(&r).is_empty(), "a lease for a body over the limit: {:?}", stages(&r));
}

/// A body declared at 48 MB that does not come holds no lease: the body's lease follows the bytes that arrived (none here).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_a_declared_body_that_does_not_come_holds_no_lease() {
    let r = rig_v("lend-nobody", VisionKind::Engine, 0, VERSION_LEASE).await;
    let mut s = TcpStream::connect(r.addr).await.unwrap();
    s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 48000000\r\n\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let st = stages(&r);
    assert!(st.iter().all(|x| stage_total(x) == 0), "a lease held for a body that never came: {st:?}");
    drop(s);
}

/// Anthropic's token count takes the same image limits as /v1/messages: 601 images, an inline image over 32 MiB, each a 400 with
/// the same message, never a count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn count_tokens_applies_the_image_limits() {
    let r = rig_v("count-limits", VisionKind::Engine, 0, VERSION_LEASE).await;
    let png = crate::vision::base64(&png_with(100, 100, 3000));
    let img = |data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
    let many: Vec<Value> = (0..601).map(|_| img(&png)).collect();
    let body = json!({"model": "m", "messages": [{"role": "user", "content": many}]});
    let (status, b) = post(r.addr, "/v1/messages/count_tokens", &body, Duration::from_secs(30)).await;
    assert_eq!(status, 400, "601 images: {b}");
    assert!(b.to_string().contains("at most 600 images"), "{b}");
    let mut big = png_header(100, 100);
    big.resize((32 << 20) + 1, 0);
    let body = json!({"model": "m", "messages": [{"role": "user", "content": [img(&crate::vision::base64(&big))]}]});
    let (status, b) = post(r.addr, "/v1/messages/count_tokens", &body, Duration::from_secs(60)).await;
    assert_eq!(status, 400, "an image over 32 MiB: {b}");
    assert!(b.to_string().contains("at most 32 MiB an image"), "{b}");
}
