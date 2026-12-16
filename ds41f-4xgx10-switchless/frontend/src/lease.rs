//! An image request's memory lease (protocol 9, docs/protocol.md): F (what dsfront holds for it on rank 0's Spark), E (rank 0's frames: the engine's pull window), W (its worker calls' bytes on each
//! Spark), asked of the engine as whole sizes. A growth before the SUBMIT waits for the engine's grant, before anything is read or
//! sent; the final size goes right before the SUBMIT (which carries the lease's id), and after it the lease never grows. A lease
//! dropped before its SUBMIT (a client gone, an error) is closed; after the SUBMIT the engine closes it when the request ends.

use crate::engine::EngineClient;
use crate::protocol::{Stage, STAGE_FINAL};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The JSON bytes a token of text takes at most (an estimate of 6: about 4 characters a token, and JSON's
/// quoting): a body over the engine's window x this cannot be text alone, so it is staged before it is read.
pub const BODY_BYTES_A_TOKEN: u64 = 6;
/// A body's copies while it is worked on (the body, its parsed form, a re-serialized copy, recipe's conversion).
pub const BODY_COPIES: u64 = 4;
/// A body's lease grows in steps of this many of its bytes, before they are kept: a body that does not come holds nothing.
pub const BODY_STEP: u64 = 8 << 20;

/// Where a lease is: asked, granted, its final asked, its final held, its request admitted (the SUBMIT went:
/// the engine ends the lease at the request's end), ended. Every end goes through `Lease::end`, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Asked,
    Granted,
    FinalAsked,
    FinalHeld,
    Admitted,
    Ended(End),
}

/// Why a lease ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// the front-end closed it (a request that failed or ended before its SUBMIT, its images let go)
    Closed,
    /// its last holder dropped it (an admitted request's ends with the request: the engine closes it there)
    Dropped,
    /// the engine refused an ask (refused = closed in its book)
    Refused,
    /// the engine closed it (the request's end, or its own refusal of a waiting lease)
    EngineClosed,
    /// the connection ended (the engine closed every lease of it)
    EngineGone,
    /// an ask's answer never came (STAGE_WAIT_MAX)
    TimedOut,
}

pub struct Lease {
    engine: EngineClient,
    pub req_id: u64,
    sizes: tokio::sync::Mutex<Stage>,
    /// W as asked so far (read without waiting by the calls that name it)
    w_now: AtomicU64,
    state: std::sync::Mutex<State>,
    /// the media workers a call under this lease reached: told the lease ended when it ends (each keeps a record of it till then)
    workers: std::sync::Mutex<Option<Arc<crate::vision::Workers>>>,
    /// first look's charge of each image that has read its header (`need_looks`)
    looks: std::sync::Mutex<std::collections::BTreeMap<usize, u64>>,
    /// set once the first looks could not all be given room within
    /// the largest lease: W is held to what it has room for
    serial_looks: std::sync::atomic::AtomicBool,
    looks_in_flight: std::sync::Mutex<u64>,
    look_room: tokio::sync::Notify,
}

/// A first look's place among the request's looks in flight (`Lease::look_slot`).
pub struct LookSlot<'a> {
    lease: &'a Lease,
    charge: u64,
}

impl Drop for LookSlot<'_> {
    fn drop(&mut self) {
        let mut in_flight = self.lease.looks_in_flight.lock().unwrap();
        *in_flight = in_flight.saturating_sub(self.charge);
        drop(in_flight);
        self.lease.look_room.notify_waiters();
    }
}

/// The message of an ask past the engine's largest lease (a request error: 400, nothing staged).
fn over_max(need: u64, max: u64) -> String {
    format!("at most {} MiB of image memory per request (the engine's largest lease); this request's images need {} MiB", max >> 20, need.div_ceil(1 << 20))
}

impl Lease {
    /// A new lease of `f` bytes of F and the engine's pull window as E, granted (or Err: refused, or the engine gone).
    pub async fn open(engine: &EngineClient, f: u64) -> Result<Arc<Lease>, String> {
        let e = engine.caps().map_or(0, |c| c.pull_window_bytes);
        let req_id = engine.reserve_req_id();
        let l = Arc::new(Lease {
            engine: engine.clone(),
            req_id,
            sizes: tokio::sync::Mutex::new(Stage { req_id, ..Stage::default() }),
            w_now: AtomicU64::new(0),
            state: std::sync::Mutex::new(State::Asked),
            workers: std::sync::Mutex::new(None),
            looks: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            serial_looks: std::sync::atomic::AtomicBool::new(false),
            looks_in_flight: std::sync::Mutex::new(0),
            look_room: tokio::sync::Notify::new(),
        });
        engine.register_lease(&l);
        l.ask_with(|s| Stage { f, e, w: 0, ..*s }).await?;
        Ok(l)
    }

    /// Another lease on the same engine (a Loop Repair follow-up's).
    pub async fn open_beside(&self, f: u64) -> Result<Arc<Lease>, String> {
        Lease::open(&self.engine, f).await
    }

    /// Where the lease is.
    pub fn state(&self) -> State {
        *self.state.lock().unwrap()
    }

    /// The lease's sizes set to these (None: as they are). A growth waits for the grant; a shrink does not.
    pub async fn ask(&self, f: Option<u64>, e: Option<u64>, w: Option<u64>) -> Result<(), String> {
        self.ask_with(|s| Stage { f: f.unwrap_or(s.f), e: e.unwrap_or(s.e), w: w.unwrap_or(s.w), ..*s }).await
    }

    /// The lease's sizes as `next` makes them from the sizes held, computed and asked under one lock: asks made at once never build on
    /// a size another has changed meanwhile. Nothing past the engine's largest lease is asked: it would be refused.
    async fn ask_with(&self, next: impl FnOnce(&Stage) -> Stage) -> Result<(), String> {
        let mut s = self.sizes.lock().await;
        let next = Stage { req_id: self.req_id, flags: 0, ..next(&s) };
        if next == *s {
            return Ok(());
        }
        let grows = next.f > s.f || next.e > s.e || next.w > s.w;
        match self.state() {
            State::Ended(_) => return Err(crate::engine::STAGE_CLOSED.into()),
            State::FinalAsked | State::FinalHeld | State::Admitted if grows => {
                return Err("image memory asked for after the request's final size (a charge bug)".into());
            }
            _ => {}
        }
        if grows {
            self.fits(&next)?;
        }
        self.answer(self.engine.stage(next).await)?;
        *s = next;
        self.w_now.store(next.w, Ordering::Relaxed);
        self.advance(State::Asked, State::Granted);
        Ok(())
    }

    /// An ask's answer: Ok, or the lease ended by it (refused, the connection gone, no answer) and the request's error.
    fn answer(&self, got: Result<crate::protocol::Staged, String>) -> Result<(), String> {
        use crate::engine::{STAGE_CLOSED, STAGE_GONE, STAGE_NOT_CONNECTED, STAGE_REFUSED, STAGE_TIMED_OUT};
        let e = match got {
            Ok(_) => return Ok(()),
            Err(e) => e,
        };
        let why = if e == STAGE_REFUSED || e.starts_with("at most ") {
            End::Refused
        } else if e == STAGE_CLOSED {
            End::EngineClosed
        } else if e == STAGE_GONE || e == STAGE_NOT_CONNECTED {
            End::EngineGone
        } else if e.starts_with(STAGE_TIMED_OUT) {
            End::TimedOut
        } else {
            End::Closed
        };
        self.end(why);
        Err(e)
    }

    /// From `from` to `to`, only when it is at `from` (a lease that ended stays ended).
    fn advance(&self, from: State, to: State) {
        let mut st = self.state.lock().unwrap();
        if *st == from {
            *st = to;
        }
    }

    /// Err when `st` is past the engine's largest lease (CAPS lease_max_bytes).
    fn fits(&self, st: &Stage) -> Result<(), String> {
        let max = self.engine.caps().map_or(0, |c| c.lease_max_bytes);
        let need = st.f.saturating_add(st.e).saturating_add(st.w);
        if max > 0 && need > max {
            return Err(over_max(need, max));
        }
        Ok(())
    }

    /// W at least `w` (a call about to go): grown and granted first when it is less; never lowered.
    pub async fn need_w(&self, w: u64) -> Result<(), String> {
        if w <= self.w_now.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.ask_with(|s| Stage { w: s.w.max(w), ..*s }).await
    }

    /// W for the first looks that can run at once on one worker: it grows to the sum of the `at_once`
    /// largest looks noted so far, never lowered; past the engine's largest lease it is what the lease has
    /// room for, and the looks run one after the other (`look_slot`).
    pub async fn need_looks(&self, i: usize, charge: u64, at_once: usize) -> Result<(), String> {
        let (sum, largest) = {
            let mut looks = self.looks.lock().unwrap();
            looks.insert(i, charge);
            let mut all: Vec<u64> = looks.values().copied().collect();
            all.sort_unstable_by(|a, b| b.cmp(a));
            (all.iter().take(at_once.max(1)).fold(0u64, |a, &x| a.saturating_add(x)), all[0])
        };
        if sum > self.w_now.load(Ordering::Relaxed) {
            let max = self.engine.caps().map_or(0, |c| c.lease_max_bytes);
            self.ask_with(|s| {
                let room = if max > 0 { max.saturating_sub(s.f).saturating_sub(s.e) } else { u64::MAX };
                let w = if sum > room {
                    self.serial_looks.store(true, Ordering::Relaxed);
                    room.max(largest)
                } else {
                    sum
                };
                Stage { w: s.w.max(w), ..*s }
            })
            .await?;
            self.look_room.notify_waiters();
        }
        Ok(())
    }

    /// A place for a first look of `charge`: at once while the looks fit the lease together; once W was
    /// held, a look waits until those in flight leave room.
    pub async fn look_slot(&self, charge: u64) -> LookSlot<'_> {
        loop {
            let room = self.look_room.notified();
            {
                let mut in_flight = self.looks_in_flight.lock().unwrap();
                if !self.serial_looks.load(Ordering::Relaxed) || *in_flight == 0 || in_flight.saturating_add(charge) <= self.w() {
                    *in_flight = in_flight.saturating_add(charge);
                    return LookSlot { lease: self, charge };
                }
            }
            room.await;
        }
    }

    /// F changed by `delta` bytes (a URL fetch about to go: +32 MiB; its bytes come: what came less the 32 MiB).
    pub async fn add_f(&self, delta: i64) -> Result<(), String> {
        self.ask_with(|s| Stage { f: s.f.saturating_add_signed(delta), ..*s }).await
    }

    /// W as asked: what the calls name.
    pub fn w(&self) -> u64 {
        self.w_now.load(Ordering::Relaxed)
    }

    /// The final size, right before the SUBMIT: nothing past the largest lease is asked (413 here); a growth waits for its grant, and a
    /// refusal ends the lease and the request before its SUBMIT (the engine closed it). `admitted` follows once the SUBMIT
    /// is sent.
    pub async fn finalize(&self, f: u64, e: u64, w: u64) -> Result<(), String> {
        let mut s = self.sizes.lock().await;
        let next = Stage { req_id: self.req_id, f, e, w, flags: STAGE_FINAL };
        if let State::Ended(_) = self.state() {
            return Err(crate::engine::STAGE_CLOSED.into());
        }
        self.fits(&next)?;
        {
            let mut st = self.state.lock().unwrap();
            if !matches!(*st, State::Ended(_)) {
                *st = State::FinalAsked;
            }
        }
        self.answer(self.engine.stage(next).await)?;
        *s = Stage { flags: 0, ..next };
        self.w_now.store(w, Ordering::Relaxed);
        self.advance(State::FinalAsked, State::FinalHeld);
        Ok(())
    }

    /// The SUBMIT carrying this lease's id was sent: from here the engine ends the lease at the request's end.
    pub fn admitted(&self) {
        self.advance(State::FinalHeld, State::Admitted);
    }

    /// The engine ended the lease itself (kStagedClosed or kStagedRefused with no ask waiting).
    pub fn engine_ended(&self, refused: bool) {
        self.end(if refused { End::Refused } else { End::EngineClosed });
    }

    /// The connection to the engine ended: the engine closed every lease of it.
    pub fn engine_gone(&self) {
        self.end(End::EngineGone);
    }

    /// The one end of a lease, once: the closing STAGE when the engine may still hold it and will not end it itself, every worker a
    /// call reached told, the lease forgotten by the connection, and glibc's free pages given back.
    pub fn end(&self, why: End) {
        let before = {
            let mut st = self.state.lock().unwrap();
            if let State::Ended(_) = *st {
                return;
            }
            std::mem::replace(&mut *st, State::Ended(why))
        };
        let engine_ends_it = matches!(why, End::Refused | End::EngineClosed | End::EngineGone) || (why == End::Dropped && before == State::Admitted);
        if !engine_ends_it {
            self.engine.close_lease(self.req_id);
        }
        self.engine.forget_lease(self.req_id);
        if let Some(w) = self.workers.lock().unwrap().take() {
            crate::vision::end_lease_on(&w, self.req_id);
        }
        // the request's image memory is free now: glibc gives its arenas' free pages back
        crate::memory::trim_soon();
    }

    /// A call under this lease goes to these workers: they are told the lease ended when it ends.
    pub fn reaches(&self, workers: &Arc<crate::vision::Workers>) {
        let mut w = self.workers.lock().unwrap();
        if w.is_none() {
            *w = Some(workers.clone());
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // a lease whose request never went (a client gone, an error before the SUBMIT) is closed here; an admitted one the engine closes
        // when its request ends
        self.end(End::Dropped);
    }
}

/// Whether a body has image parts, by a byte scan before any parsing: a text body never takes a lease. An image
/// part is named by its key ("image_url", "input_image", "video_url") or by its "type" (image, image_url, input_image, video,
/// video_url), with any white space JSON allows around the colon; a data URL alone is no image part: pasted HTML or CSS in a
/// text message has them. A part the scan misses still runs under a lease: the parsed request opens one (server.rs).
pub fn has_image_parts(body: &[u8]) -> bool {
    const KEYS: [&[u8]; 3] = [b"\"image_url\"", b"\"input_image\"", b"\"video_url\""];
    if KEYS.iter().any(|m| find(body, m).is_some()) {
        return true;
    }
    const TYPES: [&[u8]; 5] = [b"image", b"image_url", b"input_image", b"video", b"video_url"];
    let mut at = 0;
    while let Some(p) = find(&body[at..], b"\"type\"") {
        let mut i = at + p + 6;
        let ws = |b: &[u8], mut i: usize| {
            while b.get(i).is_some_and(|&c| matches!(c, b' ' | b'\t' | b'\n' | b'\r')) {
                i += 1;
            }
            i
        };
        i = ws(body, i);
        if body.get(i) == Some(&b':') {
            i = ws(body, i + 1);
            if body.get(i) == Some(&b'"') {
                let v = &body[i + 1..];
                if let Some(end) = v.iter().take(16).position(|&c| c == b'"') {
                    if TYPES.contains(&&v[..end]) {
                        return true;
                    }
                }
            }
        }
        at = at + p + 1;
    }
    false
}

/// Where `needle` first starts in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = needle[0];
    let mut i = 0;
    while let Some(p) = hay[i..].iter().position(|&b| b == first) {
        let at = i + p;
        if hay.len() - at >= needle.len() && &hay[at..at + needle.len()] == needle {
            return Some(at);
        }
        i = at + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scan_finds_image_parts_and_never_text() {
        assert!(has_image_parts(br#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x/a.png"}}]}]}"#));
        assert!(has_image_parts(br#"{"input":[{"type": "input_image","image_url":"data:image/png;base64,AAAA"}]}"#));
        assert!(has_image_parts(br#"{"messages":[{"role":"user","content":[{"type": "image","source":{"type":"base64"}}]}]}"#));
        assert!(!has_image_parts(br#"{"messages":[{"role":"user","content":"what is an image_url? a data image is"}]}"#));
        assert!(!has_image_parts("plain text ".repeat(100_000).as_bytes()));
        // JSON allows white space around the colon: an image part spelled so is found too
        assert!(has_image_parts(br#"{"messages":[{"role":"user","content":[{"type" : "image" ,"source":{"type":"base64"}}]}]}"#));
        assert!(has_image_parts(b"{\"input\":[{\"type\"\n:\t\"input_image\",\"file_id\":\"f\"}]}"));
        assert!(!has_image_parts(br#"{"messages":[{"role":"user","content":[{"type" : "text","text":"the type is image"}]}]}"#));
        assert!(!has_image_parts(br#"{"messages":[{"role":"user","content":"<img src=\"data:image/png;base64,iVBORw0KGgo=\">"}]}"#));
    }
}
