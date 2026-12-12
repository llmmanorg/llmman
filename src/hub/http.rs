//! HTTP plumbing shared by both protocols: streamed request bodies into a
//! blocking sink, Range-aware file responses read with `pread`, and the
//! response builders for errors.

use std::fs::File;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Response, StatusCode};
use bytes::{Bytes, BytesMut};
use futures::StreamExt;

use super::registry::OciError;

/// Request body bytes are handed to the sink in blocks of about this size.
pub const PUMP_BLOCK: usize = 256 << 10;
/// Bytes of request body that may wait for a disk write across every upload at once.
const PUMP_BUDGET: usize = 48 << 20;

fn pump_budget() -> &'static Arc<tokio::sync::Semaphore> {
    static BUDGET: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    BUDGET.get_or_init(|| Arc::new(tokio::sync::Semaphore::new(PUMP_BUDGET / PUMP_BLOCK)))
}
/// Read size of a served file; `LLMMAN_HUB_SERVE_BLOCK_KIB` overrides it for the benchmark.
pub fn serve_block() -> usize {
    static BLOCK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BLOCK.get_or_init(|| {
        std::env::var("LLMMAN_HUB_SERVE_BLOCK_KIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|k| (4..=65536).contains(k))
            .map_or(256 << 10, |k| k << 10)
    })
}

#[derive(Debug)]
pub enum PumpError {
    /// The sink (the disk side) failed.
    Sink(std::io::Error),
    /// The client's body failed or went idle.
    Body(String),
    TooLarge,
}

impl PumpError {
    /// The HTTP status each protocol answers a failed body with. A sink reports a removed target
    /// as `NotFound`, an over-limit write as `FileTooLarge` and a malformed body as `InvalidData`.
    pub fn status(&self) -> u16 {
        use std::io::ErrorKind::{FileTooLarge, InvalidData, NotFound};
        match self {
            PumpError::Body(_) => 400,
            PumpError::TooLarge => 413,
            PumpError::Sink(e) => match e.kind() {
                NotFound => 404,
                FileTooLarge => 413,
                InvalidData => 400,
                _ => 500,
            },
        }
    }

    pub fn message(&self) -> String {
        match self {
            PumpError::Body(m) => m.clone(),
            PumpError::TooLarge => "the body is larger than this server accepts".into(),
            PumpError::Sink(e) => e.to_string(),
        }
    }
}

/// Streams `body` into `sink` on a blocking thread, a block at a time, with
/// bounded buffering (a few blocks) and an idle timeout. Returns the sink and
/// the bytes delivered.
pub async fn pump<S>(
    body: Body,
    idle: Duration,
    max_bytes: Option<u64>,
    mut sink: S,
) -> Result<(S, u64), PumpError>
where
    S: FnMut(&[u8]) -> std::io::Result<()> + Send + 'static,
{
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(Bytes, tokio::sync::OwnedSemaphorePermit)>(2);
    let writer = tokio::task::spawn_blocking(move || {
        while let Some((block, _permit)) = rx.blocking_recv() {
            sink(&block)?;
        }
        Ok::<S, std::io::Error>(sink)
    });
    let mut stream = body.into_data_stream();
    let mut buf = BytesMut::with_capacity(PUMP_BLOCK + (64 << 10));
    let mut total = 0u64;
    let mut failure: Option<PumpError> = None;
    loop {
        let next = tokio::time::timeout(idle, stream.next()).await;
        match next {
            Err(_) => {
                failure = Some(PumpError::Body(
                    "the client sent nothing for too long".into(),
                ));
                break;
            }
            Ok(None) => break,
            Ok(Some(Err(e))) => {
                failure = Some(PumpError::Body(e.to_string()));
                break;
            }
            Ok(Some(Ok(chunk))) => {
                total += chunk.len() as u64;
                if max_bytes.is_some_and(|m| total > m) {
                    failure = Some(PumpError::TooLarge);
                    break;
                }
                buf.extend_from_slice(&chunk);
                if buf.len() >= PUMP_BLOCK {
                    let Ok(permit) = pump_budget().clone().acquire_owned().await else {
                        break;
                    };
                    if tx.send((buf.split().freeze(), permit)).await.is_err() {
                        break;
                    }
                }
            }
        }
    }
    if failure.is_none() && !buf.is_empty() {
        if let Ok(permit) = pump_budget().clone().acquire_owned().await {
            let _ = tx.send((buf.split().freeze(), permit)).await;
        }
    }
    drop(tx);
    let sink = writer.await.map_err(|e| PumpError::Body(e.to_string()))?;
    match (failure, sink) {
        (_, Err(e)) => Err(PumpError::Sink(e)),
        (Some(f), Ok(_)) => Err(f),
        (None, Ok(s)) => Ok((s, total)),
    }
}

/// Reads a whole small body, refusing more than `max` bytes.
pub async fn read_limited(body: Body, max: u64, idle: Duration) -> Result<Bytes, PumpError> {
    let mut out = BytesMut::new();
    let mut stream = body.into_data_stream();
    loop {
        match tokio::time::timeout(idle, stream.next()).await {
            Err(_) => {
                return Err(PumpError::Body(
                    "the client sent nothing for too long".into(),
                ))
            }
            Ok(None) => return Ok(out.freeze()),
            Ok(Some(Err(e))) => return Err(PumpError::Body(e.to_string())),
            Ok(Some(Ok(c))) => {
                if out.len() as u64 + c.len() as u64 > max {
                    return Err(PumpError::TooLarge);
                }
                out.extend_from_slice(&c);
            }
        }
    }
}

/// One byte range of a resource of `size` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeSpec {
    Whole,
    /// Inclusive `(first, last)`.
    Part(u64, u64),
    Unsatisfiable,
}

/// Parses a `Range` header. Only the first range of a multi-range request is
/// served (the spec lets a server answer with fewer ranges); a malformed
/// header is ignored, as RFC 9110 says.
pub fn parse_range(header: Option<&str>, size: u64) -> RangeSpec {
    let Some(h) = header.map(str::trim) else {
        return RangeSpec::Whole;
    };
    let Some(spec) = h.strip_prefix("bytes=") else {
        return RangeSpec::Whole;
    };
    let first = spec.split(',').next().unwrap_or("").trim();
    let Some((a, b)) = first.split_once('-') else {
        return RangeSpec::Whole;
    };
    let (a, b) = (a.trim(), b.trim());
    if a.is_empty() {
        let Ok(n) = b.parse::<u64>() else {
            return RangeSpec::Whole;
        };
        if n == 0 || size == 0 {
            return RangeSpec::Unsatisfiable;
        }
        return RangeSpec::Part(size.saturating_sub(n), size - 1);
    }
    let Ok(start) = a.parse::<u64>() else {
        return RangeSpec::Whole;
    };
    let end = if b.is_empty() {
        size.saturating_sub(1)
    } else {
        match b.parse::<u64>() {
            Ok(e) => e.min(size.saturating_sub(1)),
            Err(_) => return RangeSpec::Whole,
        }
    };
    if start >= size || start > end {
        return RangeSpec::Unsatisfiable;
    }
    RangeSpec::Part(start, end)
}

pub fn hv(s: &str) -> HeaderValue {
    HeaderValue::from_str(s).unwrap_or_else(|_| HeaderValue::from_static(""))
}

pub fn header_str<'a>(h: &'a HeaderMap, name: &str) -> Option<&'a str> {
    h.get(name).and_then(|v| v.to_str().ok())
}

/// A streaming body over `[start, start+len)` of `file`, read with pread in
/// [`serve_block`] blocks ahead of the client (the channel holds three).
pub fn file_body(
    file: File,
    start: u64,
    len: u64,
    on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
) -> Body {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(3);
    tokio::task::spawn_blocking(move || {
        let mut at = start;
        let end = start + len;
        while at < end {
            let want = ((end - at) as usize).min(serve_block());
            match read_block(&file, want, at) {
                Ok(buf) if buf.len() == want => {
                    at += want as u64;
                    on_bytes(want as u64);
                    if tx.blocking_send(Ok(buf)).is_err() {
                        return;
                    }
                }
                Ok(_) => {
                    let _ = tx.blocking_send(Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "blob is shorter than its size",
                    )));
                    return;
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(e));
                    return;
                }
            }
        }
    });
    Body::from_stream(tokio_stream_from(rx))
}

/// `want` bytes of `file` at `at` (fewer at the end of the file), read straight into a fresh
/// buffer: a zero-filled one would be written twice, and a served block is read once.
#[cfg(unix)]
fn read_block(file: &File, want: usize, at: u64) -> std::io::Result<Bytes> {
    use std::os::fd::AsRawFd;
    let mut buf: Vec<u8> = Vec::with_capacity(want);
    let mut got = 0usize;
    while got < want {
        // SAFETY: the pointer and length name the unused capacity of `buf`, which pread fills
        // with at most that many bytes; only the bytes it reports are marked as initialised.
        let n = unsafe {
            libc::pread(
                file.as_raw_fd(),
                buf.as_mut_ptr().add(got).cast(),
                want - got,
                (at + got as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            break;
        }
        got += n as usize;
    }
    // SAFETY: `got` bytes were written by pread above.
    unsafe { buf.set_len(got) };
    Ok(Bytes::from(buf))
}

#[cfg(not(unix))]
fn read_block(file: &File, want: usize, at: u64) -> std::io::Result<Bytes> {
    let mut buf = vec![0u8; want];
    let n = super::chunker::read_full_at(file, &mut buf, at)?;
    buf.truncate(n);
    Ok(Bytes::from(buf))
}

fn tokio_stream_from(
    mut rx: tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> {
    futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

/// A response serving `file` (of `size` bytes), honouring `Range`. `head`
/// sends headers only. `extra` headers are added to the 200 and 206.
pub fn serve_file(
    file: File,
    size: u64,
    req: &HeaderMap,
    head: bool,
    extra: &[(&str, String)],
    on_bytes: Arc<dyn Fn(u64) + Send + Sync>,
) -> Response<Body> {
    // If-Range: a stale validator gets the whole file, not a slice of a new one.
    let current = extra
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("etag"))
        .map(|(_, v)| v.as_str());
    let stale = header_str(req, "if-range").is_some_and(|v| Some(v.trim()) != current);
    let range = if stale || head {
        RangeSpec::Whole
    } else {
        parse_range(header_str(req, "range"), size)
    };
    let (status, start, len) = match range {
        RangeSpec::Whole => (StatusCode::OK, 0, size),
        RangeSpec::Part(a, b) => (StatusCode::PARTIAL_CONTENT, a, b - a + 1),
        RangeSpec::Unsatisfiable => {
            let mut r = Response::new(Body::empty());
            *r.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
            r.headers_mut()
                .insert(header::CONTENT_RANGE, hv(&format!("bytes */{size}")));
            return r;
        }
    };
    let mut r = Response::new(if head || len == 0 {
        Body::empty()
    } else {
        file_body(file, start, len, on_bytes)
    });
    *r.status_mut() = status;
    let h = r.headers_mut();
    h.insert(header::CONTENT_LENGTH, hv(&len.to_string()));
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if status == StatusCode::PARTIAL_CONTENT {
        h.insert(
            header::CONTENT_RANGE,
            hv(&format!("bytes {}-{}/{size}", start, start + len - 1)),
        );
    }
    for (k, v) in extra {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            h.insert(name, val);
        }
    }
    r
}

pub fn json_response(status: u16, value: &serde_json::Value) -> Response<Body> {
    let mut r = Response::new(Body::from(serde_json::to_vec(value).unwrap_or_default()));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    r.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    r
}

pub fn oci_error_response(e: &OciError) -> Response<Body> {
    json_response(e.status, &e.to_json())
}

pub fn empty(status: u16) -> Response<Body> {
    let mut r = Response::new(Body::empty());
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    r
}

pub trait ResponseExt {
    fn with(self, name: &str, value: &str) -> Self;
}

impl ResponseExt for Response<Body> {
    fn with(mut self, name: &str, value: &str) -> Self {
        if let (Ok(n), Ok(v)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            self.headers_mut().insert(n, v);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_at_every_edge() {
        let r = |h: &str, size| parse_range(Some(h), size);
        assert_eq!(parse_range(None, 10), RangeSpec::Whole);
        assert_eq!(r("bytes=0-3", 10), RangeSpec::Part(0, 3));
        assert_eq!(r("bytes=0-0", 10), RangeSpec::Part(0, 0));
        assert_eq!(r("bytes=9-9", 10), RangeSpec::Part(9, 9));
        assert_eq!(r("bytes=5-", 10), RangeSpec::Part(5, 9));
        assert_eq!(r("bytes=5-500", 10), RangeSpec::Part(5, 9));
        assert_eq!(r("bytes=-3", 10), RangeSpec::Part(7, 9));
        assert_eq!(r("bytes=-30", 10), RangeSpec::Part(0, 9));
        assert_eq!(r("bytes=10-", 10), RangeSpec::Unsatisfiable);
        assert_eq!(r("bytes=10-12", 10), RangeSpec::Unsatisfiable);
        assert_eq!(r("bytes=5-2", 10), RangeSpec::Unsatisfiable);
        assert_eq!(r("bytes=-0", 10), RangeSpec::Unsatisfiable);
        assert_eq!(r("bytes=0-3", 0), RangeSpec::Unsatisfiable);
        assert_eq!(r("bytes=0-3,5-6", 10), RangeSpec::Part(0, 3));
        assert_eq!(r("items=0-3", 10), RangeSpec::Whole);
        assert_eq!(r("bytes=a-b", 10), RangeSpec::Whole);
        assert_eq!(r("bytes=1-2-3", 10), RangeSpec::Whole);
    }
}
