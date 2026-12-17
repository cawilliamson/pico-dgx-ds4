//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::dashboard::{ReqLive, ReqMeta, Telemetry};
use crate::protocol::{pixels_head, read_frame, Caps, Done, DoneReason, Frame, HelloEngine, Stage, Staged, Submit, Tokens, STAGED_CLOSED, STAGED_GRANTED, STAGED_READ_ENDED, STAGED_REFUSED, VERSION, VERSION_KEYS, VERSION_LEASE, VERSION_PREFIX, VERSION_PULL, VERSION_REFUSE, VERSION_WAIT, CAPS_HELD_FOLLOWS, HELLO_DROPPED};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

/// Where a pulling request's images come from (vision::PulledImages): the engine's PULL for image `k` is answered with these bytes in a
/// PIXELS frame. An error cancels the request; its DONE then carries the error (reason Error) instead of the cancel.
pub trait PixelSource: Send + Sync {
    fn pixels(&self, k: u32) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<PixelBytes, String>> + Send + '_>>;
}

/// One image's pixels as a source answers them, and what counts them in the front-end's image memory while they are held (dropped
/// once their PIXELS frame is handed to the writer).
#[derive(Debug)]
pub struct PixelBytes {
    pub bytes: Vec<u8>,
    pub held: Option<crate::vision::Lent>,
}

impl std::ops::Deref for PixelBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    session_id: u64,
    n_top: u32,
    live: Arc<ReqLive>,
    /// a pulling request's images (None: its SUBMIT carries them, or it has none)
    source: Option<Arc<dyn PixelSource>>,
    /// why an image of it could not be sent: the request was cancelled for it
    pull_err: Option<String>,
    /// its PULLs being answered: aborted when the request ends (its DONE, or the connection's end), so no worker call runs on for a
    /// request that is gone
    pulls: Vec<tokio::task::AbortHandle>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        for p in &self.pulls {
            p.abort();
        }
    }
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    /// version 9: each lease's sizes granted, and the asks waiting for their STAGED
    granted: HashMap<u64, Stage>,
    waits: HashMap<u64, tokio::sync::oneshot::Sender<Staged>>,
    /// version 9: the front-end's open leases on this connection (their one end path: lease.rs `Lease::end`), told when the engine
    /// ends one itself (kStagedClosed with no ask waiting) or when the connection ends
    leases: HashMap<u64, std::sync::Weak<crate::lease::Lease>>,
    /// version 9: the lists of open leases sent (kReconcile), oldest first, each answered in order by a kReconciled
    reconciles: std::collections::VecDeque<Vec<u64>>,
    /// how many answers running left each lease out (one listing it again resets it): it ends at two (the grace
    /// both sides keep)
    reconcile_missed: HashMap<u64, u8>,
}

/// How often the front-end sends the engine its open leases, none included.
pub const RECONCILE_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

/// An ask's answers (lease.rs maps each to its end and its HTTP status).
pub const STAGE_REFUSED: &str = "the engine could not lend this request's image memory";
pub const STAGE_CLOSED: &str = "the request's image memory was let go";
pub const STAGE_GONE: &str = "the engine's connection ended while the request waited for its image memory";
pub const STAGE_NOT_CONNECTED: &str = "engine not connected";
pub const STAGE_TIMED_OUT: &str = "the engine did not answer for this request's image memory";
/// The most an ask waits for its answer (a lost answer ends here; the engine grants in order and a request waits for room, so this
/// is a bound on a fault, not on a wait for memory: the client's hold, served.rs HOLD_S, is 900 s too).
pub const STAGE_WAIT_MAX: std::time::Duration = std::time::Duration::from_secs(900);


struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
    telemetry: Arc<Telemetry>,
    /// Whether the next connection says `VERSION_PREFIX` (or newer): true until a connection that said it ended without the engine's
    /// answer (an engine of the older version closes at it), true again whenever the engine cannot be reached (if `allow_prefix`).
    try_prefix: AtomicBool,
    /// Whether the next connection says `VERSION_WAIT`, tried before `VERSION_PREFIX` on the same terms: an engine that closes at it is
    /// asked again with version 5 (if `allow_prefix`).
    try_wait: AtomicBool,
    /// Whether the next connection says `VERSION_REFUSE`, tried before `VERSION_WAIT` on the same terms: an engine that closes at it is
    /// asked again with version 6 (if `allow_prefix`).
    try_refuse: AtomicBool,
    /// Whether the next connection says `VERSION_PULL`, tried before `VERSION_REFUSE` on the same terms: an engine that closes at it is
    /// asked again with version 7 (if `allow_prefix`).
    try_pull: AtomicBool,
    /// Whether the next connection says `VERSION_KEYS`, tried before `VERSION_LEASE` on the same terms.
    try_keys: AtomicBool,
    /// Whether the next connection says `VERSION_LEASE`, tried before `VERSION_PULL` on the same terms.
    try_lease: AtomicBool,
    /// The open connection speaks `VERSION_KEYS`: a pulling request names its images by key.
    keys: AtomicBool,
    /// The open connection speaks `VERSION_LEASE`.
    lease: AtomicBool,
    /// The engine's CAPS on a connection of `VERSION_PULL` (None: another version, or none open).
    caps: Mutex<Option<Caps>>,
    /// Version 9: the sessions the engine said it holds at this connection's start (HELD; None: not said, or no connection).
    held: Mutex<Option<Arc<Vec<u64>>>>,
    /// Called with that list when it comes, before the connection is published (the session table drops what the engine lost).
    held_hook: Mutex<Option<HeldHook>>,
    /// Called with each DROPPED frame's sessions: the session table forgets them.
    dropped_hook: Mutex<Option<HeldHook>>,
    /// Called with the session of each DONE that kept it, on the reader in the wire's order.
    kept_hook: Mutex<Option<HeldHook>>,
    /// False: every connection says `VERSION` and every request carries its whole prompt (`--no-prefix`).
    allow_prefix: bool,
}

/// How long a connection whose CAPS says HELD follows waits for it (the engine sends it once its kept sessions are loaded, which a
/// start with many may take a while to do): past it, the connection is served with the table as it is, and the log says so.
const HELD_WAIT: Duration = Duration::from_secs(600);

/// What is told the sessions the engine holds at its connect (`EngineClient::on_held`).
pub type HeldHook = Arc<dyn Fn(&[u64]) + Send + Sync>;

/// How long a connection that said `VERSION_PREFIX` waits for the engine's second HELLO before it serves with the version-4
/// frames (an engine that ignores the unknown version, as a stand-in may, never answers).
const SECOND_HELLO_WAIT: Duration = Duration::from_millis(300);

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

/// The one front end of an engine socket: an exclusive lock on `<socket>.front.lock`, held while the returned file is open. The engine
/// takes one front-end connection and a new one replaces the old, so two front ends on one socket would replace each other every
/// reconnect (each in-flight request of both lost); the second is refused here instead.
pub fn claim_socket(socket: &std::path::Path) -> Result<std::fs::File, String> {
    let mut p = socket.as_os_str().to_owned();
    p.push(".front.lock");
    let path = PathBuf::from(p);
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    match f.try_lock() {
        Ok(()) => Ok(f),
        Err(std::fs::TryLockError::WouldBlock) => Err(format!(
            "another front end serves the engine socket {} (it holds {}): stop it first, or give this one its own --engine-socket",
            socket.display(),
            path.display()
        )),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("{}: {e}", path.display())),
    }
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        EngineClient::start_with(path, true)
    }

    /// `start`, with `prefix` false to say the older version at every connection: requests then carry their whole prompt.
    pub fn start_with(path: PathBuf, prefix: bool) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            info,
            telemetry: Arc::new(Telemetry::new()),
            try_prefix: AtomicBool::new(prefix),
            try_wait: AtomicBool::new(prefix),
            try_refuse: AtomicBool::new(prefix),
            try_pull: AtomicBool::new(prefix),
            try_keys: AtomicBool::new(prefix),
            try_lease: AtomicBool::new(prefix),
            keys: AtomicBool::new(false),
            lease: AtomicBool::new(false),
            caps: Mutex::new(None),
            held: Mutex::new(None),
            held_hook: Mutex::new(None),
            dropped_hook: Mutex::new(None),
            kept_hook: Mutex::new(None),
            allow_prefix: prefix,
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    /// The engine's CAPS while connected in `VERSION_PULL`: it pulls images, and what it takes. None: whole frames only.
    pub fn caps(&self) -> Option<Caps> {
        *self.inner.caps.lock().unwrap()
    }

    /// Version 9: the sessions the engine said it holds when this connection began (None: it did not say, or none is open).
    pub fn held(&self) -> Option<Arc<Vec<u64>>> {
        self.inner.held.lock().unwrap().clone()
    }

    pub fn on_dropped(&self, f: HeldHook) {
        *self.inner.dropped_hook.lock().unwrap() = Some(f);
    }

    pub fn on_kept(&self, f: HeldHook) {
        *self.inner.kept_hook.lock().unwrap() = Some(f);
    }

    /// `f` is told the sessions the engine holds at every connect that says them (version 9), before the connection is published,
    /// so no request is planned on a session the engine lost; told at once of the open connection's, when it said them.
    pub fn on_held(&self, f: HeldHook) {
        *self.inner.held_hook.lock().unwrap() = Some(f.clone());
        if let Some(h) = self.held() {
            f(&h);
        }
    }

    /// The engine's HELLO as it changes: Some on every connection, None while none is open.
    pub fn watch_info(&self) -> watch::Receiver<Option<HelloEngine>> {
        self.inner.info.subscribe()
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// What the dashboard knows of the engine and its requests (dashboard.rs).
    pub fn telemetry(&self) -> &Arc<Telemetry> {
        &self.inner.telemetry
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done. `meta` is what the dashboard shows of it.
    pub fn submit(&self, s: Submit, meta: ReqMeta) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        self.submit_with(s, meta, None)
    }

    /// `submit` with the request's images for the engine's PULLs (a SUBMIT with FLAG_PIXELS_PULL): each PULL of this request is answered
    /// from `source` until its DONE.
    pub fn submit_with(&self, mut s: Submit, meta: ReqMeta, source: Option<Arc<dyn PixelSource>>) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        if s.req_id == 0 {
            s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed); // a leased request carries the id it was staged under
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let req_id = s.req_id;
        let session_id = s.session_id;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 };
        // encoded from the request itself, which is dropped with it: a request with images carries their
        // rows (10 KiB each), and a clone here was one more copy of them. Encoded before the connection's lock is taken: the
        // reader takes that lock for every frame of every request, and an image request's copy is up to hundreds of MiB.
        let pulls = s.flags & crate::protocol::FLAG_PIXELS_PULL != 0;
        let frame = Frame::Submit(s).encode();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        // A pulling SUBMIT only on a connection that said version 8 and sent its CAPS: an engine of version 7 (a rollback between the
        // request's PLAN and now) would close the connection at the flag, and every request on it would end. This request alone fails.
        // CAPS is set before a version-8 connection is published and cleared when it ends, so under this lock it names this connection.
        if pulls && self.inner.caps.lock().unwrap().is_none() {
            return Err("the engine does not pull images now (it speaks protocol version 7 or older); send the request again".into());
        }
        let live = self.inner.telemetry.register(req_id, meta);
        c.pending.insert(req_id, Pending { tx, session_id, n_top, live, source, pull_err: None, pulls: Vec::new() });
        if wtx.send(frame).is_err() {
            c.pending.remove(&req_id);
            self.inner.telemetry.finish(&Done {
                req_id,
                reason: DoneReason::Error,
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                queue_us: 0,
                prefill_us: 0,
                decode_us: 0,
                error: String::new(),
                tail: None,
            });
            return Err("engine not connected".into());
        }
        Ok((req_id, rx))
    }

    /// Ask rank 0 for a STATS frame (the answer lands in the telemetry).
    pub fn request_stats(&self) {
        self.send(Frame::StatsReq);
    }

    /// Interleaved prefill's settings to rank 0, applied at once (the dashboard's live settings).
    /// Settings to rank 0; false when no engine is connected (the frame went nowhere).
    pub fn configure(&self, c: crate::protocol::ConfigFrame) -> bool {
        self.send(Frame::Config(c))
    }

    /// Whether the connection speaks `VERSION_KEYS`: a pulling request names each image by the SHA-256 of its bytes, and the engine may read back
    /// what it stored for the same image.
    pub fn speaks_keys(&self) -> bool {
        self.inner.keys.load(Ordering::Relaxed) && self.inner.info.borrow().is_some()
    }

    /// Whether the connection speaks `VERSION_LEASE` (and sent its CAPS): image requests then run under a lease.
    pub fn speaks_lease(&self) -> bool {
        // an engine of version 9 run without --leases names no largest lease (Caps.lease_max_bytes 0): no leases there. Only on a
        // published connection: while HELD is awaited an image request waits at the gate, as a text request does, and leases after
        self.inner.lease.load(Ordering::Relaxed) && self.caps().is_some_and(|c| c.lease_max_bytes > 0) && self.inner.info.borrow().is_some()
    }

    /// A lease opened on this connection: told when the engine ends it itself or the connection ends.
    pub fn register_lease(&self, l: &Arc<crate::lease::Lease>) {
        self.inner.conn.lock().unwrap().leases.insert(l.req_id, Arc::downgrade(l));
    }

    /// The leases open on this connection (asked, granted, final or admitted, not yet ended).
    pub fn open_lease_ids(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.inner.conn.lock().unwrap().leases.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// The leases whose grant this connection keeps (a test's view).
    #[cfg(test)]
    pub(crate) fn granted_ids(&self) -> Vec<u64> {
        self.inner.conn.lock().unwrap().granted.keys().copied().collect()
    }

    /// A lease that ended (its one end path).
    pub fn forget_lease(&self, req_id: u64) {
        let mut c = self.inner.conn.lock().unwrap();
        c.leases.remove(&req_id);
        c.reconcile_missed.remove(&req_id);
    }

    /// A req_id for a request whose lease is staged before its SUBMIT exists (the SUBMIT then carries it).
    pub fn reserve_req_id(&self) -> u64 {
        self.inner.next_req.fetch_add(1, Ordering::Relaxed)
    }

    /// A lease's whole size to rank 0 (`VERSION_LEASE`). An ask that grows the lease waits for its STAGED, the final one too (a
    /// SUBMIT after a refused final would have no lease in the engine): Ok when granted, Err when refused or when the connection
    /// ends. A shrink does not wait.
    pub async fn stage(&self, st: Stage) -> Result<Staged, String> {
        let rx = {
            let mut c = self.inner.conn.lock().unwrap();
            let wtx = c.tx.clone().ok_or(STAGE_NOT_CONNECTED)?;
            if !self.speaks_lease() {
                return Err("the engine lends no image memory (it speaks protocol version 8 or older, or runs without leases)".into());
            }
            let held = c.granted.get(&st.req_id).copied().unwrap_or_default();
            let grows = st.f > held.f || st.e > held.e || st.w > held.w;
            let rx = grows.then(|| {
                let (t, r) = tokio::sync::oneshot::channel();
                c.waits.insert(st.req_id, t);
                r
            });
            if wtx.send(Frame::Stage(st).encode()).is_err() {
                c.waits.remove(&st.req_id);
                return Err(STAGE_NOT_CONNECTED.into());
            }
            rx
        };
        let Some(rx) = rx else { return Ok(Staged { req_id: st.req_id, f: st.f, e: st.e, w: st.w, state: STAGED_GRANTED, flags: 0 }) };
        match tokio::time::timeout(STAGE_WAIT_MAX, rx).await {
            Ok(Ok(g)) if g.state == STAGED_GRANTED => Ok(g),
            Ok(Ok(g)) if g.state == STAGED_REFUSED && g.flags & crate::protocol::STAGED_REFUSED_UNAVAILABLE != 0 => Err(STAGE_REFUSED.into()),
            Ok(Ok(g)) if g.state == STAGED_REFUSED => {
                let max = self.caps().map_or(0, |c| c.lease_max_bytes);
                Err(format!("at most {} MiB of image memory per request (the engine's largest lease)", max >> 20))
            }
            Ok(Ok(_)) => Err(STAGE_CLOSED.into()),
            Ok(Err(_)) => Err(STAGE_GONE.into()),
            Err(_) => {
                self.inner.conn.lock().unwrap().waits.remove(&st.req_id);
                Err(format!("{STAGE_TIMED_OUT} within {} s", STAGE_WAIT_MAX.as_secs()))
            }
        }
    }

    /// A connection to the engine is up now (frames sent now reach it).
    pub fn connected(&self) -> bool {
        self.inner.conn.lock().unwrap().tx.is_some()
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    /// True when a connection took the frame.
    /// A lease closed now (all sizes 0), without waiting: a request whose images were let go, or that never went.
    pub fn close_lease(&self, req_id: u64) {
        let mut c = self.inner.conn.lock().unwrap();
        c.granted.remove(&req_id);
        c.waits.remove(&req_id);
        if let Some(tx) = &c.tx {
            if self.inner.lease.load(Ordering::Relaxed) {
                let _ = tx.send(Frame::Stage(Stage { req_id, ..Stage::default() }).encode());
            }
        }
    }

    fn send(&self, f: Frame) -> bool {
        match &self.inner.conn.lock().unwrap().tx {
            Some(tx) => tx.send(f.encode()).is_ok(),
            None => false,
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                inner.info.send_replace(None);
                *inner.caps.lock().unwrap() = None;
                *inner.held.lock().unwrap() = None;
                inner.lease.store(false, Ordering::Relaxed);
                inner.keys.store(false, Ordering::Relaxed);
                inner.telemetry.connected(false);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    // the engine closed every lease of the connection; the asks waiting are answered Err (their senders dropped)
                    c.granted.clear();
                    c.waits.clear();
                    c.reconciles.clear();
                    c.reconcile_missed.clear();
                    let leases: Vec<_> = c.leases.drain().filter_map(|(_, w)| w.upgrade()).collect();
                    (std::mem::take(&mut c.pending), leases)
                };
                let (pending, leases) = pending;
                for l in leases {
                    l.engine_gone();
                }
                inner.telemetry.clear_live();
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                        tail: None,
                    }));
                }
            }
            Err(e) => {
                // an engine that comes back may be a newer one
                inner.try_prefix.store(inner.allow_prefix, Ordering::Relaxed);
                inner.try_wait.store(inner.allow_prefix, Ordering::Relaxed);
                inner.try_refuse.store(inner.allow_prefix, Ordering::Relaxed);
                inner.try_pull.store(inner.allow_prefix, Ordering::Relaxed);
                inner.try_keys.store(inner.allow_prefix, Ordering::Relaxed);
                inner.try_lease.store(inner.allow_prefix, Ordering::Relaxed);
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    let say = if !inner.try_prefix.load(Ordering::Relaxed) {
        VERSION
    } else if inner.try_keys.load(Ordering::Relaxed) {
        VERSION_KEYS
    } else if inner.try_lease.load(Ordering::Relaxed) {
        VERSION_LEASE
    } else if inner.try_pull.load(Ordering::Relaxed) {
        VERSION_PULL
    } else if inner.try_refuse.load(Ordering::Relaxed) {
        VERSION_REFUSE
    } else if inner.try_wait.load(Ordering::Relaxed) {
        VERSION_WAIT
    } else {
        VERSION_PREFIX
    };
    // version 9: it takes DROPPED frames
    let flags = if say >= VERSION_LEASE { HELLO_DROPPED } else { 0 };
    wr.write_all(&Frame::Hello { version: say, flags }.encode()).await.map_err(|e| e.to_string())?;
    // The engine speaks first, in version 4; to a front-end that said version 5, 6, 7 or 8 it then answers with a second HELLO (and in
    // version 8 with its CAPS right after it).
    let (ty, p) = read_frame(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let greeting = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if !(greeting.version == VERSION || (VERSION_PREFIX..=VERSION_KEYS).contains(&greeting.version)) {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", greeting.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        greeting.name,
        greeting.max_context,
        greeting.vocab_size,
        greeting.eos_id,
        greeting.max_sessions
    );
    let (tx, btx, outbox) = outbox();
    let publish = |h: HelloEngine| {
        inner.conn.lock().unwrap().tx = Some(tx.clone());
        inner.info.send_replace(Some(h));
        inner.telemetry.connected(true);
    };
    let mut published = say == VERSION || greeting.version >= VERSION_PREFIX;
    let mut got_second = greeting.version >= VERSION_PREFIX;
    // version 8: the second HELLO is published once the CAPS after it is in, so that no request sees the version without the caps;
    // version 9: once the list of the sessions the engine holds (HELD) after the CAPS is in, so that no request is planned on a lost one
    let mut before_caps: Option<HelloEngine> = None;
    let mut before_held: Option<HelloEngine> = None;
    if published {
        publish(greeting.clone());
    }
    let writer = tokio::spawn(async move { write_out(&mut wr, outbox).await });
    // version 9: every RECONCILE_EVERY (an empty list too) the engine gets the open leases; its
    // answer names those it holds, and a lease it no longer holds ends here (a terminal frame lost)
    let reconciler = {
        let (inner, tx) = (inner.clone(), tx.clone());
        tokio::spawn(async move {
            let mut every = tokio::time::interval_at(tokio::time::Instant::now() + RECONCILE_EVERY, RECONCILE_EVERY);
            loop {
                every.tick().await;
                if !inner.lease.load(Ordering::Relaxed) {
                    continue;
                }
                // every period, the empty list too: the engine's no-SUBMIT bound counts from the last list
                // naming a lease, so an engine-side orphan ends at an empty list and a lease waiting for room is never cut
                let mut c = inner.conn.lock().unwrap();
                let mut ids: Vec<u64> = c.leases.keys().copied().collect();
                ids.sort_unstable();
                c.reconciles.push_back(ids.clone());
                if tx.send(Frame::Reconcile(ids).encode()).is_err() {
                    return;
                }
            }
        })
    };
    let timer = tokio::time::sleep(SECOND_HELLO_WAIT);
    tokio::pin!(timer);
    // armed when a CAPS says HELD follows
    let held_timer = tokio::time::sleep(HELD_WAIT);
    tokio::pin!(held_timer);
    let mut unknown_said: std::collections::HashSet<u16> = Default::default();
    let result = loop {
        let mut next = std::pin::pin!(read_frame(&mut rd));
        let read = loop {
            tokio::select! {
                r = &mut next => break r,
                _ = &mut held_timer, if before_held.is_some() => {
                    published = true;
                    eprintln!("engine: its CAPS said the sessions it holds follow, but none came in {} s; the session table keeps its sessions", HELD_WAIT.as_secs());
                    publish(before_held.take().unwrap());
                }
                _ = &mut timer, if !published && before_held.is_none() => {
                    published = true;
                    if let Some(h) = before_caps.take() {
                        eprintln!("engine: version {say} without its CAPS; image requests go whole");
                        publish(h);
                    } else {
                        eprintln!("engine: no answer to version {say}; sending whole prompts (version {VERSION} frames)");
                        publish(greeting.clone());
                    }
                }
            }
        };
        let (ty, p) = match read {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::HelloEngine(h)) if h.version == say && say >= VERSION_PREFIX && !got_second => {
                got_second = true;
                eprintln!(
                    "engine: version {say}: requests carry the suffix of their prompt{}{}{}",
                    if say >= VERSION_WAIT { ", and it says what a waiting request waits for" } else { "" },
                    if say >= VERSION_REFUSE { " and why a request it will not run ends" } else { "" },
                    if say >= VERSION_PULL { "; it pulls the images of a request one at a time" } else { "" }
                );
                if say >= VERSION_PULL {
                    before_caps = Some(h);
                } else {
                    published = true;
                    publish(h);
                }
            }
            Ok(Frame::Caps(c)) if say >= VERSION_PULL => {
                eprintln!("engine: it takes {} images a request and {} image rows", c.max_images, c.max_image_rows);
                if say >= VERSION_LEASE {
                    eprintln!("engine: version {say}: each image request runs under a lease of its image memory (at most {} MiB)", c.lease_max_bytes >> 20);
                    inner.lease.store(true, Ordering::Relaxed);
                }
                if say >= VERSION_KEYS {
                    eprintln!("engine: version {say}: each image is named by the SHA-256 of its bytes: the engine keeps its rows in the SSD cache and reads them back for the same image");
                    inner.keys.store(true, Ordering::Relaxed);
                }
                *inner.caps.lock().unwrap() = Some(c);
                if let Some(h) = before_caps.take() {
                    if say >= VERSION_LEASE && c.flags & CAPS_HELD_FOLLOWS != 0 {
                        // published once HELD is in, however long the engine's kept sessions take to load (HELD_WAIT at most)
                        eprintln!("engine: waiting for the sessions it holds");
                        held_timer.as_mut().reset(tokio::time::Instant::now() + HELD_WAIT);
                        before_held = Some(h);
                    } else {
                        published = true;
                        publish(h);
                    }
                }
            }
            Ok(Frame::Held(ids)) if say >= VERSION_LEASE => {
                // the sessions the engine holds as this connection begins: the table forgets the others before any request is
                // planned (the connection is published after this)
                eprintln!("engine: it holds {} sessions", ids.len());
                let ids = Arc::new(ids);
                *inner.held.lock().unwrap() = Some(ids.clone());
                let hook = inner.held_hook.lock().unwrap().clone();
                if let Some(f) = hook {
                    f(&ids);
                }
                if let Some(h) = before_held.take() {
                    published = true;
                    publish(h);
                }
            }
            Ok(Frame::Pull { req_id, image }) => {
                // an image of a pulling request: from its source, in a PIXELS frame, without holding up this reader; the task is the
                // request's, aborted at its end
                let mut c = inner.conn.lock().unwrap();
                match c.pending.get_mut(&req_id) {
                    Some(p) if p.source.is_some() => {
                        let source = p.source.clone().unwrap();
                        let (inner, wtx, btx) = (inner.clone(), tx.clone(), btx.clone());
                        let task = tokio::spawn(async move {
                            match source.pixels(image).await {
                                Ok(PixelBytes { bytes, held }) => {
                                    // the worker's bytes as they came, behind their 24-byte head, counted until they are written
                                    let _ = btx.send(Bulk { head: pixels_head(req_id, image, bytes.len()), body: bytes, _held: held });
                                }
                                Err(e) => {
                                    eprintln!("engine: req {req_id}: image {} not sent ({e}); the request is cancelled", image + 1);
                                    if let Some(p) = inner.conn.lock().unwrap().pending.get_mut(&req_id) {
                                        p.pull_err.get_or_insert(e);
                                    }
                                    let _ = wtx.send(Frame::Cancel { req_id }.encode());
                                }
                            }
                        });
                        p.pulls.retain(|t| !t.is_finished());
                        p.pulls.push(task.abort_handle());
                    }
                    Some(_) => eprintln!("engine: a PULL of image {} for req {req_id}, which pulls no images: ignored", image + 1),
                    None => eprintln!("engine: a PULL of image {} for req {req_id}, which is not in flight here: ignored", image + 1),
                }
            }
            Ok(Frame::Tokens(t)) => {
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    inner.telemetry.tokens(&p.live, t.ids.len());
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Progress { req_id, computed, total }) => {
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&req_id) {
                    inner.telemetry.progress(&p.live, computed, total);
                }
            }
            Ok(Frame::Wait { req_id, kind, seconds, text }) => {
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&req_id) {
                    inner.telemetry.wait(&p.live, kind, seconds, text);
                }
            }
            Ok(Frame::Stats(s)) => inner.telemetry.set_stats(s),
            Ok(Frame::Reconciled(held)) => {
                // the engine's answer to the oldest list sent: a lease of that list it left out of two answers running ends here (an
                // ask waiting for it is answered closed: 503); a lease opened after the list was sent is not judged by it
                let mut c = inner.conn.lock().unwrap();
                let sent = c.reconciles.pop_front().unwrap_or_default();
                let mut gone = Vec::new();
                for id in sent {
                    if held.contains(&id) {
                        c.reconcile_missed.remove(&id);
                        continue;
                    }
                    let missed = c.reconcile_missed.entry(id).or_insert(0);
                    *missed += 1;
                    if *missed < 2 {
                        continue;
                    }
                    c.reconcile_missed.remove(&id);
                    if let Some(w) = c.waits.remove(&id) {
                        let _ = w.send(Staged { req_id: id, state: STAGED_CLOSED, ..Staged::default() });
                    } else if let Some(l) = c.leases.get(&id).and_then(std::sync::Weak::upgrade) {
                        gone.push(l);
                    }
                    c.granted.remove(&id);
                }
                drop(c);
                for l in gone {
                    eprintln!("engine: lease {} is no longer held by the engine (a terminal frame lost): ended", l.req_id);
                    l.engine_ended(false);
                }
            }
            Ok(Frame::Staged(st)) => {
                // version 9: a lease's news. Granted or refused answers the ask that waits; "read ended" goes to the request's pixel source
                let mut c = inner.conn.lock().unwrap();
                match st.state {
                    STAGED_GRANTED => {
                        // kept only for a lease still open here (an ask waits for it, or the lease is registered): a grant that
                        // arrives after its lease ended would stay for the connection's life
                        let waiter = c.waits.remove(&st.req_id);
                        if waiter.is_some() || c.leases.contains_key(&st.req_id) {
                            c.granted.insert(st.req_id, Stage { req_id: st.req_id, f: st.f, e: st.e, w: st.w, flags: 0 });
                        }
                        if let Some(w) = waiter {
                            let _ = w.send(st);
                        }
                    }
                    // "read ended" (sent by older engines): the images are held to the request's end whatever it says
                    STAGED_READ_ENDED => {}
                    STAGED_REFUSED | STAGED_CLOSED => {
                        // refused = closed in the engine's book: either way the lease is gone there
                        c.granted.remove(&st.req_id);
                        let waiter = c.waits.remove(&st.req_id);
                        let lease = if waiter.is_none() { c.leases.get(&st.req_id).and_then(std::sync::Weak::upgrade) } else { None };
                        drop(c);
                        if let Some(w) = waiter {
                            let _ = w.send(st); // its ask ends the lease (lease.rs)
                        } else if let Some(l) = lease {
                            l.engine_ended(st.state == STAGED_REFUSED);
                        }
                    }
                    _ => eprintln!("engine: a STAGED of state {} for lease {}: ignored", st.state, st.req_id),
                }
            }
            Ok(Frame::Done(mut d)) => {
                let p = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                if let Some(p) = p {
                    // a DONE that kept its session is told to the table here, before any DROPPED that
                    // follows it on the wire
                    if d.tail.is_some_and(|t| t.n_hist > 0) {
                        let hook = inner.kept_hook.lock().unwrap().clone();
                        if let Some(f) = hook {
                            f(&[p.session_id]);
                        }
                    }
                    // cancelled for an image that could not be sent: the request ends in that error
                    if let (Some(e), DoneReason::Cancelled) = (&p.pull_err, d.reason) {
                        d.reason = DoneReason::Error;
                        d.error = e.clone();
                    }
                    inner.telemetry.finish(&d);
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(Frame::Dropped(ids)) if say >= VERSION_LEASE => {
                eprintln!("engine: it dropped {} sessions", ids.len());
                let hook = inner.dropped_hook.lock().unwrap().clone();
                if let Some(f) = hook {
                    f(&ids);
                }
            }
            Ok(Frame::Unknown(ty)) => {
                // a frame of an engine newer than this front-end: read by its length and skipped, the connection kept
                if unknown_said.insert(ty) {
                    eprintln!("engine: a frame of type {ty:#x} this front-end does not know: skipped");
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    reconciler.abort();
    if say >= VERSION_PREFIX && !got_second {
        // an engine that closes at the version it does not know: the next connection says the next older one
        if say == VERSION_KEYS {
            inner.try_keys.store(false, Ordering::Relaxed);
        } else if say == VERSION_LEASE {
            inner.try_lease.store(false, Ordering::Relaxed);
        } else if say == VERSION_PULL {
            inner.try_pull.store(false, Ordering::Relaxed);
        } else if say == VERSION_REFUSE {
            inner.try_refuse.store(false, Ordering::Relaxed);
        } else if say == VERSION_WAIT {
            inner.try_wait.store(false, Ordering::Relaxed);
        } else {
            inner.try_prefix.store(false, Ordering::Relaxed);
        }
    }
    result
}

/// The frames waiting for the engine's socket, in two queues: control frames (SUBMIT, CANCEL, every frame but pixels) and bulk frames
/// (an image's PIXELS, up to 5.4 MB each). The writer takes a waiting control frame before any waiting bulk frame, so a text request's
/// SUBMIT never queues behind pulled images: it waits at most for the one frame being written, as it would behind another request's
/// prompt. Frames are written whole, never interleaved; a request's PIXELS follow its SUBMIT anyway (the engine asks for them).
pub(crate) struct Outbox {
    ctrl: mpsc::UnboundedReceiver<Vec<u8>>,
    bulk: mpsc::UnboundedReceiver<Bulk>,
}

/// A bulk frame: its head, then its body as it came (a PIXELS frame's pixel bytes, never copied into one buffer with the head), and
/// the count that holds its bytes in the front-end's image memory until the frame is written.
pub(crate) struct Bulk {
    pub(crate) head: Vec<u8>,
    pub(crate) body: Vec<u8>,
    pub(crate) _held: Option<crate::vision::Lent>,
}

impl Bulk {
    /// A whole frame with no count.
    #[cfg(test)]
    pub(crate) fn whole(frame: Vec<u8>) -> Bulk {
        Bulk { head: Vec::new(), body: frame, _held: None }
    }
}

/// The senders of control and bulk frames, and their outbox.
pub(crate) fn outbox() -> (mpsc::UnboundedSender<Vec<u8>>, mpsc::UnboundedSender<Bulk>, Outbox) {
    let (tx, ctrl) = mpsc::unbounded_channel::<Vec<u8>>();
    let (btx, bulk) = mpsc::unbounded_channel::<Bulk>();
    (tx, btx, Outbox { ctrl, bulk })
}

/// Writes the outbox's frames, each whole, control frames first, until the socket fails or no sender of either queue is left.
pub(crate) async fn write_out<W: tokio::io::AsyncWrite + Unpin>(wr: &mut W, mut ob: Outbox) {
    let (mut ctrl_open, mut bulk_open) = (true, true);
    loop {
        let b = tokio::select! {
            biased;
            m = ob.ctrl.recv(), if ctrl_open => match m {
                Some(b) => Bulk { head: Vec::new(), body: b, _held: None },
                None => {
                    ctrl_open = false;
                    continue;
                }
            },
            m = ob.bulk.recv(), if bulk_open => match m {
                Some(b) => b,
                None => {
                    bulk_open = false;
                    continue;
                }
            },
            else => break,
        };
        if wr.write_all(&b.head).await.is_err() || wr.write_all(&b.body).await.is_err() {
            break;
        }
        drop(b); // its count ends once it is written
    }
}

#[cfg(test)]
mod writer_test {
    use super::*;
    use tokio::io::AsyncReadExt;

    /// A control frame (a text request's SUBMIT, a CANCEL) never waits behind queued image pixels: it goes out after at most the frame
    /// being written. Six 1 MiB PIXELS frames are queued, then a SUBMIT; the SUBMIT is written first.
    #[tokio::test]
    async fn control_frames_go_before_queued_pixels() {
        let (ctrl, bulk, ob) = outbox();
        for k in 0..6u8 {
            bulk.send(Bulk::whole(vec![k; 1 << 20])).unwrap();
        }
        ctrl.send(b"SUBMIT".to_vec()).unwrap();
        drop((ctrl, bulk));
        let (mut a, mut b) = tokio::io::duplex(64 << 10);
        let w = tokio::spawn(async move { write_out(&mut a, ob).await });
        let mut out = Vec::new();
        b.read_to_end(&mut out).await.unwrap();
        w.await.unwrap();
        assert_eq!(out.len(), 6 * (1 << 20) + 6, "every frame written whole");
        let at = out.windows(6).position(|x| x == b"SUBMIT").unwrap();
        assert_eq!(at, 0, "the SUBMIT went out after {} bytes of pixels", at);
        // the pixels after it, each frame whole and in its order
        for k in 0..6usize {
            assert!(out[6 + k * (1 << 20)..6 + (k + 1) * (1 << 20)].iter().all(|&x| x == k as u8), "frame {k}");
        }
    }
}

#[cfg(test)]
mod bulk_test {
    use super::*;
    use tokio::io::AsyncReadExt;

    /// A PIXELS frame goes out as its head and the worker's bytes, the bytes not copied, and they stay counted in the
    /// image memory while the frame waits to be written; once written the count ends.
    #[tokio::test]
    async fn a_pixels_frame_is_counted_until_it_is_written() {
        let mem = crate::vision::ImageMemory::new();
        let bytes = vec![7u8; 1 << 20];
        let at = bytes.as_ptr();
        let held = mem.lend(bytes.len());
        let (ctrl, bulk, ob) = outbox();
        let b = Bulk { head: crate::protocol::pixels_head(9, 2, bytes.len()), body: bytes, _held: Some(held) };
        assert_eq!(b.body.as_ptr(), at, "the worker's bytes, not a copy");
        bulk.send(b).unwrap();
        assert_eq!(mem.image_bytes(), 1 << 20, "counted while it waits");
        drop((ctrl, bulk));
        let (mut a, mut r) = tokio::io::duplex(64 << 10);
        let w = tokio::spawn(async move { write_out(&mut a, ob).await });
        let mut out = Vec::new();
        r.read_to_end(&mut out).await.unwrap();
        w.await.unwrap();
        assert_eq!(out, crate::protocol::pixels_frame(9, 2, &vec![7u8; 1 << 20]), "the same frame as one buffer would be");
        assert_eq!(mem.image_bytes(), 0, "the count ends once it is written");
    }
}

#[cfg(test)]
mod claim_test {
    use super::EngineClient;
    use std::sync::Arc;
    use std::time::Duration;

    async fn lease_engine(tag: &str) -> EngineClient {
        let path = std::env::temp_dir().join(format!("dsfront-lease-{}-{tag}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let cfg = crate::mock::MockConfig { socket: path.clone(), tok: Arc::new(crate::tokenizer::synthetic::tokenizer()), delay: Duration::from_millis(1), prefill_tok_per_s: 0.0, max_context: 1 << 20,
                                            version: crate::protocol::VERSION_LEASE, seen: None, lease_max: crate::mock::MOCK_LEASES };
        tokio::spawn(crate::mock::run(cfg));
        let e = EngineClient::start(path);
        assert!(e.wait_connected(Duration::from_secs(10)).await.is_some());
        e
    }

    /// Protocol v9: the client speaks it, a growing ask waits for its STAGED and gets the sizes held, a growing final ask
    /// too, an ask past the engine's largest lease is refused, and a req_id can be reserved before its SUBMIT.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_lease_is_staged_granted_and_refused() {
        use crate::protocol::{Stage, STAGED_GRANTED, STAGE_FINAL};
        let e = lease_engine("stage").await;
        assert!(e.speaks_lease(), "the client says version 9 to an engine of version 9");
        let id = e.reserve_req_id();
        assert!(id > 0 && e.reserve_req_id() > id);
        let got = tokio::time::timeout(Duration::from_secs(2), e.stage(Stage { req_id: id, f: 4 << 20, e: 10 << 20, w: 0, flags: 0 })).await.expect("answered").unwrap();
        assert_eq!((got.state, got.f, got.e), (STAGED_GRANTED, 4 << 20, 10 << 20));
        let fin = tokio::time::timeout(Duration::from_secs(2), e.stage(Stage { req_id: id, f: 5 << 20, e: 10 << 20, w: 1 << 20, flags: STAGE_FINAL }))
            .await
            .expect("the final ask is answered")
            .unwrap();
        assert_eq!((fin.state, fin.w), (STAGED_GRANTED, 1 << 20), "a growing final waits for its grant");
        let big = e.reserve_req_id();
        let r = tokio::time::timeout(Duration::from_secs(2), e.stage(Stage { req_id: big, f: crate::mock::MOCK_LEASE_MAX + 1, e: 0, w: 0, flags: 0 })).await.expect("answered");
        assert!(r.is_err(), "past the largest lease: refused");
    }

    /// Asks made at once on one lease (the PLAN tasks of a request run together) lose nothing: each F growth adds to
    /// the one before it, and W never shrinks below the largest asked. Sixteen tasks a round, on eight threads, fifty rounds.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn asks_made_at_once_on_one_lease_lose_nothing() {
        use crate::mock::Seen;
        let path = std::env::temp_dir().join(format!("dsfront-lease-{}-race.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cfg = crate::mock::MockConfig { socket: path.clone(), tok: Arc::new(crate::tokenizer::synthetic::tokenizer()), delay: Duration::from_millis(1), prefill_tok_per_s: 0.0, max_context: 1 << 20,
                                            version: crate::protocol::VERSION_LEASE, seen: Some(seen.clone()), lease_max: crate::mock::MOCK_LEASES };
        tokio::spawn(crate::mock::run(cfg));
        let e = EngineClient::start(path);
        assert!(e.wait_connected(Duration::from_secs(10)).await.is_some());
        for round in 0..50u64 {
            let l = crate::lease::Lease::open(&e, 1 << 20).await.unwrap();
            let mut tasks = Vec::new();
            for k in 0..16u64 {
                let l = l.clone();
                tasks.push(tokio::spawn(async move {
                    l.add_f(1 << 20).await.unwrap();
                    l.need_w((k + 1) << 20).await.unwrap();
                }));
            }
            for t in tasks {
                t.await.unwrap();
            }
            let last = seen.lock().unwrap().iter().rev().find_map(|x| if let Seen::Stage(st) = x { (st.req_id == l.req_id).then_some(*st) } else { None }).unwrap();
            assert_eq!(last.f, 17 << 20, "round {round}: F {} MiB after sixteen +1 MiB asks on 1 MiB", last.f >> 20);
            assert_eq!((last.w, l.w()), (16 << 20, 16 << 20), "round {round}: W shrank below the largest asked");
        }
    }

    /// A mock engine of version 9 with these lease limits (CAPS, grants), recording what it saw.
    async fn lease_engine_seen(tag: &str, lease_max: (u64, u64)) -> (EngineClient, Arc<std::sync::Mutex<Vec<crate::mock::Seen>>>) {
        let path = std::env::temp_dir().join(format!("dsfront-lease-{}-{tag}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cfg = crate::mock::MockConfig { socket: path.clone(), tok: Arc::new(crate::tokenizer::synthetic::tokenizer()), delay: Duration::from_millis(1), prefill_tok_per_s: 0.0, max_context: 1 << 20,
                                            version: crate::protocol::VERSION_LEASE, seen: Some(seen.clone()), lease_max };
        tokio::spawn(crate::mock::run(cfg));
        let e = EngineClient::start(path);
        assert!(e.wait_connected(Duration::from_secs(10)).await.is_some());
        (e, seen)
    }

    fn closes(seen: &std::sync::Mutex<Vec<crate::mock::Seen>>, id: u64) -> usize {
        seen.lock().unwrap().iter().filter(|x| matches!(x, crate::mock::Seen::Stage(st) if st.req_id == id && st.f == 0 && st.e == 0 && st.w == 0)).count()
    }

    /// A refused ask ends the lease with no closing STAGE after it (refused =
    /// closed in the engine's book: a close would name a lease the engine no longer has); a lease dropped before its SUBMIT is closed
    /// exactly once; an admitted lease (its SUBMIT sent) is never closed by the front-end, the engine ends it with its request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_lease_ends_once_by_one_path() {
        let (e, seen) = lease_engine_seen("b1", (crate::mock::MOCK_LEASE_MAX, 64 << 20)).await;
        // refused: the mock grants at most 64 MiB
        let l = crate::lease::Lease::open(&e, 1 << 20).await.unwrap();
        let id = l.req_id;
        assert!(l.add_f(128 << 20).await.is_err(), "refused past 64 MiB");
        drop(l);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(closes(&seen, id), 0, "a refused lease closed again by the front-end");
        // dropped before its SUBMIT: closed once
        let l = crate::lease::Lease::open(&e, 1 << 20).await.unwrap();
        let id = l.req_id;
        l.add_f(1 << 20).await.unwrap();
        drop(l);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(closes(&seen, id), 1, "a lease dropped before its SUBMIT is closed exactly once");
    }

    /// A lease the engine no longer holds (its terminal frame lost: the mock forgets a lease of F 777 with no
    /// frame) ends on the front-end's side once two of the engine's answers running leave it out (the grace both sides keep).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_lease_the_engine_no_longer_holds_ends() {
        let (e, _) = lease_engine_seen("b3", crate::mock::MOCK_LEASES).await;
        let kept = crate::lease::Lease::open(&e, 1 << 20).await.unwrap();
        let lost = crate::lease::Lease::open(&e, crate::mock::MOCK_FORGET).await.unwrap();
        let t0 = std::time::Instant::now();
        while lost.state() != crate::lease::State::Ended(crate::lease::End::EngineClosed) && t0.elapsed() < Duration::from_secs(25) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(lost.state(), crate::lease::State::Ended(crate::lease::End::EngineClosed), "a lease the engine lost stays open here");
        assert_eq!(kept.state(), crate::lease::State::Granted, "a lease the engine holds stays");
    }

    /// The open-leases list goes every RECONCILE_EVERY, the empty one too (the engine's no-SUBMIT bound counts from
    /// the last list naming a lease: an engine-side orphan ends at the empty list, and a lease waiting for room is not cut at 120 s).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_open_leases_list_goes_empty_too() {
        let (_e, seen) = lease_engine_seen("emptylist", crate::mock::MOCK_LEASES).await;
        let listed = || seen.lock().unwrap().iter().any(|x| matches!(x, crate::mock::Seen::Reconcile(ids) if ids.is_empty()));
        let t0 = std::time::Instant::now();
        while !listed() && t0.elapsed() < Duration::from_secs(12) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(listed(), "no empty list in 12 s while the front-end held no lease");
    }

    /// A grant that arrives after its lease ended (the front-end dropped the ask and closed the lease while the grant was on its way)
    /// is not kept: nothing would ever remove it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_late_grant_after_the_lease_ended_is_not_kept() {
        let (e, _) = lease_engine_seen("lategrant", crate::mock::MOCK_LEASES).await;
        let asked = tokio::time::timeout(Duration::from_millis(100), crate::lease::Lease::open(&e, crate::mock::MOCK_SLOW_GRANT)).await;
        assert!(asked.is_err(), "the grant came within 100 ms");
        tokio::time::sleep(Duration::from_millis(900)).await;
        assert!(e.granted_ids().is_empty(), "a grant kept for an ended lease: {:?}", e.granted_ids());
    }

    /// An engine of version 9 run without --leases names no largest lease (Caps.lease_max_bytes 0): the client stages nothing there.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_engine_without_leases_is_not_staged() {
        let (e, _) = lease_engine_seen("noleases", (0, 0)).await;
        assert!(!e.speaks_lease(), "lease_max_bytes 0: no leases");
    }

    /// One front end a socket: a second claim of the same socket is refused while the first is held, and given back when it ends.
    #[test]
    fn a_second_front_end_on_one_socket_is_refused() {
        let sock = std::env::temp_dir().join(format!("dsfront-claim-{}.sock", std::process::id()));
        let first = super::claim_socket(&sock).expect("the first front end");
        let e = super::claim_socket(&sock).expect_err("a second front end on the same socket");
        assert!(e.contains("another front end"), "{e}");
        drop(first);
        assert!(super::claim_socket(&sock).is_ok(), "free again once the first ends");
        let _ = std::fs::remove_file(sock.with_extension("sock.front.lock"));
    }
}
