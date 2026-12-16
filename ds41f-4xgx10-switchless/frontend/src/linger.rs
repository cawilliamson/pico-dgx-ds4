//! A socket closed with the peer's bytes unread is reset, and a client (Windows) that drops an unread
//! answer on a reset never reads it. So the answer is sent, the write side shut, and the peer's remaining
//! bytes read and thrown away (at most `LINGER_BYTES`, for `LINGER_FOR`) before the socket is closed.

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpListener, TcpStream};

/// The most bytes the peer of a closing connection may still send; they are read and thrown away.
pub const LINGER_BYTES: u64 = 64 << 20;
/// How long a closing connection waits for them.
pub const LINGER_FOR: Duration = Duration::from_secs(5);
/// The most connections that linger at once: past it a connection is closed at once.
const MAX_LINGERING: usize = 256;

fn places() -> &'static Arc<tokio::sync::Semaphore> {
    static PLACES: OnceLock<Arc<tokio::sync::Semaphore>> = OnceLock::new();
    PLACES.get_or_init(|| Arc::new(tokio::sync::Semaphore::new(MAX_LINGERING)))
}

pub struct LingerListener {
    inner: TcpListener,
    bytes: u64,
    wait: Duration,
}

impl LingerListener {
    pub fn new(inner: TcpListener) -> LingerListener {
        LingerListener { inner, bytes: LINGER_BYTES, wait: LINGER_FOR }
    }

    pub fn with_bounds(mut self, bytes: u64, wait: Duration) -> LingerListener {
        self.bytes = bytes;
        self.wait = wait;
        self
    }
}

impl axum::serve::Listener for LingerListener {
    type Io = Lingering;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Lingering, SocketAddr) {
        let (io, addr) = <TcpListener as axum::serve::Listener>::accept(&mut self.inner).await;
        (Lingering { io: Some(io), bytes: self.bytes, wait: self.wait }, addr)
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Peer(pub SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, LingerListener>> for Peer {
    fn connect_info(stream: axum::serve::IncomingStream<'_, LingerListener>) -> Peer {
        Peer(*stream.remote_addr())
    }
}

pub struct Lingering {
    io: Option<TcpStream>,
    bytes: u64,
    wait: Duration,
}

impl Lingering {
    fn io(self: Pin<&mut Self>) -> Pin<&mut TcpStream> {
        Pin::new(self.get_mut().io.as_mut().expect("a connection is used until it is dropped"))
    }
}

impl AsyncRead for Lingering {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        self.io().poll_read(cx, buf)
    }
}

impl AsyncWrite for Lingering {
    fn poll_write(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        self.io().poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.io().poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.io().poll_shutdown(cx)
    }

    fn poll_write_vectored(self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[io::IoSlice<'_>]) -> Poll<io::Result<usize>> {
        self.io().poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.as_ref().is_some_and(|io| io.is_write_vectored())
    }
}

impl Drop for Lingering {
    fn drop(&mut self) {
        let Some(io) = self.io.take() else { return };
        let (bytes, wait) = (self.bytes, self.wait);
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        let Ok(place) = places().clone().try_acquire_owned() else { return };
        rt.spawn(async move {
            linger(io, bytes, wait).await;
            drop(place);
        });
    }
}

/// Shuts the write side, then discards what the peer sends: at most `bytes`, for `wait`, or until it closes.
async fn linger(mut io: TcpStream, bytes: u64, wait: Duration) {
    if io.shutdown().await.is_err() {
        return;
    }
    let mut buf = vec![0u8; 32 << 10];
    let mut left = bytes;
    let _ = tokio::time::timeout(wait, async {
        while left > 0 {
            let take = (left as usize).min(buf.len());
            match io.read(&mut buf[..take]).await {
                Ok(0) | Err(_) => return,
                Ok(n) => left -= n as u64,
            }
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use std::time::Instant;

    async fn serve(l: impl axum::serve::Listener<Addr = SocketAddr>) -> SocketAddr {
        let addr = l.local_addr().unwrap();
        let app = axum::Router::new().route("/", post(|body: axum::body::Bytes| async move { body.len().to_string() })).layer(axum::extract::DefaultBodyLimit::max(1024));
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        addr
    }

    /// Sends a body of `len` bytes; returns the bytes sent, the first line read, and whether it was reset.
    async fn upload(addr: SocketAddr, len: usize) -> (usize, String, bool) {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let head = format!("POST / HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: {len}\r\n\r\n");
        let mut reset = s.write_all(head.as_bytes()).await.is_err();
        let mut sent = 0;
        let piece = vec![0u8; 64 << 10];
        while !reset && sent < len {
            let n = piece.len().min(len - sent);
            match s.write_all(&piece[..n]).await {
                Ok(()) => sent += n,
                Err(_) => reset = true,
            }
        }
        let mut got = Vec::new();
        reset |= tokio::time::timeout(Duration::from_secs(20), s.read_to_end(&mut got)).await.expect("the server never ended the connection").is_err();
        let first = String::from_utf8_lossy(&got).lines().next().unwrap_or("").to_string();
        (sent, first, reset)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_plain_listener_resets_a_connection_closed_with_its_body_unread() {
        let addr = serve(TcpListener::bind("127.0.0.1:0").await.unwrap()).await;
        let (sent, first, reset) = upload(addr, 8 << 20).await;
        println!("plain listener: the client sent {sent} of {} bytes, read {first:?}, reset: {reset}", 8 << 20);
        assert!(reset, "the control did not reset: the test cannot tell the two closes apart (sent {sent} bytes, read {first:?})");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_lingering_close_gives_the_answer_and_no_reset() {
        let addr = serve(LingerListener::new(TcpListener::bind("127.0.0.1:0").await.unwrap())).await;
        let (sent, first, reset) = upload(addr, 8 << 20).await;
        assert_eq!((sent, first.as_str(), reset), (8 << 20, "HTTP/1.1 413 Payload Too Large", false));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_drain_stops_at_its_bytes() {
        let addr = serve(LingerListener::new(TcpListener::bind("127.0.0.1:0").await.unwrap()).with_bounds(1 << 20, Duration::from_secs(30))).await;
        let t0 = Instant::now();
        let (sent, first, reset) = upload(addr, 64 << 20).await;
        assert!(first.starts_with("HTTP/1.1 413"), "{first:?}");
        assert!(reset && sent < 64 << 20, "the server read past its bound: sent {sent}, reset {reset}");
        assert!(t0.elapsed() < Duration::from_secs(20), "it waited for its seconds, not for its bytes");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_drain_stops_at_its_seconds() {
        let addr = serve(LingerListener::new(TcpListener::bind("127.0.0.1:0").await.unwrap()).with_bounds(1 << 30, Duration::from_millis(600))).await;
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"POST / HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: 1000000\r\n\r\n").await.unwrap();
        s.write_all(&[0u8; 4096]).await.unwrap();
        let mut got = vec![0u8; 4096];
        let n = tokio::time::timeout(Duration::from_secs(10), s.read(&mut got)).await.expect("no answer").unwrap();
        assert!(String::from_utf8_lossy(&got[..n]).starts_with("HTTP/1.1 413"));
        tokio::time::sleep(Duration::from_millis(100)).await;
        s.write_all(&[0u8; 10]).await.expect("closed inside its time");
        tokio::time::sleep(Duration::from_millis(900)).await;
        let mut failed = false;
        for _ in 0..30 {
            if s.write_all(&[0u8; 10]).await.is_err() {
                failed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(failed, "the server kept reading past its seconds");
    }
}
