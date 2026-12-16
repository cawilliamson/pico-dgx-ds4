//! The process's memory as the system sees it: glibc's allocator settings and the resident size.

extern "C" {
    fn mallopt(param: i32, value: i32) -> i32;
    fn malloc_trim(pad: usize) -> i32;
}

/// glibc's M_MMAP_THRESHOLD (-3) fixed at 1 MiB: every block of 1 MiB or more (a request body, its parsed copies, a fetched image, a
/// pixel answer) is its own mapping, given back to the system when freed, so lent image memory really goes back when a request lets
/// it go (the media worker does the same).
pub fn fix_mmap_threshold() {
    // SAFETY: mallopt only sets an allocator parameter; it is called once, before any thread starts
    if unsafe { mallopt(-3, 1 << 20) } != 1 {
        eprintln!("dsfront: mallopt(M_MMAP_THRESHOLD, 1 MiB) was not accepted; freed image memory may stay in the process");
    }
}

/// The process's resident memory (VmRSS), bytes; None where /proc is not there.
pub fn rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = s.lines().find(|l| l.starts_with("VmRSS:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb << 10)
}

/// The least time between two trims (each walks every arena under its lock: a few ms for hundreds of MiB, off the async threads).
const TRIM_EVERY: std::time::Duration = std::time::Duration::from_secs(2);
/// How long after the request lets go the trim runs: the last frees of its tasks come first.
const TRIM_AFTER: std::time::Duration = std::time::Duration::from_millis(200);

static TRIM_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A reply ended while a trim was due: it may run before the reply's last frees, so one more follows.
static TRIM_AGAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_TRIM_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// An image request let go of its memory: glibc's `malloc_trim(0)` gives the free pages of every arena back to the system, soon and
/// at most once every TRIM_EVERY (one trim covers all the frees before it). Its blocks are small (data URLs of ~66 KB, their copies,
/// the records), under the 1 MiB mmap threshold, so they sit in the arenas of the threads that ran the request; an arena gives
/// memory back only from its top, and the freed holes below stay resident until a trim (measured: dsfront 40 MiB idle, 180 during
/// 600 images, ~100 after and flat; with the trim, back near idle). A text request never calls this. No runtime: nothing.
pub fn trim_soon() {
    if TRIM_PENDING.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return; // one is due already: it covers these frees too
    }
    let Ok(rt) = tokio::runtime::Handle::try_current() else {
        TRIM_PENDING.store(false, std::sync::atomic::Ordering::Release);
        return;
    };
    let since = now_ms().saturating_sub(LAST_TRIM_MS.load(std::sync::atomic::Ordering::Relaxed));
    let wait = TRIM_AFTER.max(TRIM_EVERY.saturating_sub(std::time::Duration::from_millis(since)));
    rt.spawn(async move {
        tokio::time::sleep(wait).await;
        TRIM_PENDING.store(false, std::sync::atomic::Ordering::Release);
        let _ = tokio::task::spawn_blocking(|| {
            // SAFETY: malloc_trim only returns free pages of the allocator's own arenas; it takes their locks itself
            unsafe { malloc_trim(0) };
            LAST_TRIM_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
        })
        .await;
        if TRIM_AGAIN.swap(false, std::sync::atomic::Ordering::AcqRel) {
            trim_soon();
        }
    });
}

/// The reply to an image request, its body ending with a trim of its own: the lease
/// ends before the client has the reply, and the trim asked there can run before
/// the request's last frees. At most one more trim a request, under TRIM_EVERY.
pub fn trim_after_reply(r: axum::response::Response) -> axum::response::Response {
    r.map(|body| axum::body::Body::new(ReplyBody { body, _end: ReplyEnd }))
}

struct ReplyEnd;

impl Drop for ReplyEnd {
    fn drop(&mut self) {
        if TRIM_PENDING.load(std::sync::atomic::Ordering::Acquire) {
            TRIM_AGAIN.store(true, std::sync::atomic::Ordering::Release);
        }
        trim_soon();
    }
}

/// A body that says when it was let go: its last bytes sent, or its client gone
struct ReplyBody {
    body: axum::body::Body,
    _end: ReplyEnd,
}

impl axum::body::HttpBody for ReplyBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        std::pin::Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use axum::body::HttpBody;
    use axum::response::IntoResponse;

    #[tokio::test]
    async fn the_reply_keeps_its_length_and_its_bytes() {
        let r = super::trim_after_reply("hello".into_response());
        assert_eq!(r.body().size_hint().exact(), Some(5), "a reply with a known length is not sent in chunks");
        assert_eq!(&axum::body::to_bytes(r.into_body(), 64).await.unwrap()[..], b"hello");
    }
}
