//! One file read over several connections: each contiguous range is fetched with its own
//! `Range` request and written at its place in a staging file, while a hasher follows the
//! front of the bytes that have arrived in order, so the sha256 is known without a re-read.
//!
//! A host that ignores `Range` answers `200`, reported as [`Outcome::Unsupported`].

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

use super::client::{self, HttpStatusError};

/// A file smaller than this is read with one request.
pub(crate) const MIN_RANGED_SIZE: u64 = 64 << 20;
/// A range is never cut shorter than this.
const MIN_SEGMENT: u64 = 16 << 20;
const DEFAULT_RANGE_STREAMS: usize = 4;
const MAX_RANGE_STREAMS: usize = 16;

/// Connections per file, from `LLMMAN_RANGE_STREAMS`: unset or unparseable
/// is 4, `0` and `1` read a file with a single connection.
pub(crate) fn range_streams() -> usize {
    parse_range_streams(std::env::var("LLMMAN_RANGE_STREAMS").ok().as_deref())
}

fn parse_range_streams(value: Option<&str>) -> usize {
    match value.map(str::trim).and_then(|v| v.parse::<usize>().ok()) {
        None => DEFAULT_RANGE_STREAMS,
        Some(n) => n.clamp(1, MAX_RANGE_STREAMS),
    }
}

/// How many ranges a file of `size` bytes is cut into; one means no ranged read.
pub(crate) fn segments_for(size: u64, streams: usize) -> usize {
    if size < MIN_RANGED_SIZE {
        return 1;
    }
    streams.min((size / MIN_SEGMENT).max(1) as usize).max(1)
}

pub(crate) enum Outcome {
    /// Every byte arrived; the file's lowercase hex sha256.
    Done(String),
    /// The host does not serve ranges (or not the ones asked for).
    Unsupported,
}

/// `[start, end]` (inclusive) of each of `n` ranges of `size` bytes.
fn bounds(size: u64, n: usize) -> Vec<(u64, u64)> {
    let each = size.div_ceil(n as u64);
    (0..n as u64)
        .map(|i| (i * each, ((i + 1) * each).min(size).saturating_sub(1)))
        .filter(|(start, _)| *start < size)
        .collect()
}

struct Shared {
    ranges: Vec<(u64, u64)>,
    written: Vec<AtomicU64>,
    unsupported: AtomicBool,
    finished: AtomicBool,
}

/// Reads `size` bytes of the file `request` builds a GET for into `path` over `segments`
/// connections. `credit` is told each chunk's bytes, and gets them all back (negative)
/// unless the result is [`Outcome::Done`].
pub(crate) async fn download(
    request: impl Fn() -> reqwest::RequestBuilder + Sync,
    path: &Path,
    size: u64,
    segments: usize,
    label: &str,
    credit: impl Fn(i64) + Sync,
) -> Result<Outcome> {
    let ranges = bounds(size, segments.max(1));
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.set_len(size)
        .with_context(|| format!("size {}", path.display()))?;
    let shared = Arc::new(Shared {
        written: ranges.iter().map(|_| AtomicU64::new(0)).collect(),
        ranges,
        unsupported: AtomicBool::new(false),
        finished: AtomicBool::new(false),
    });

    // Set on every way out, including this future being dropped.
    let finish = FinishOnDrop(shared.clone());
    let hasher = {
        let (path, shared) = (path.to_path_buf(), shared.clone());
        tokio::task::spawn_blocking(move || follow(&path, size, &shared))
    };
    let credited = AtomicU64::new(0);
    let counting = |n: u64| {
        credited.fetch_add(n, Ordering::Relaxed);
        credit(n as i64);
    };
    let work = futures::future::try_join_all(shared.ranges.iter().enumerate().map(
        |(i, &(start, end))| {
            segment(
                &request,
                &file,
                size,
                (i, start, end),
                &shared,
                label,
                &counting,
            )
        },
    ))
    .await;
    drop(finish);
    let hashed = hasher.await.context("hash task panicked");
    let outcome = work.and_then(|_| {
        if shared.unsupported.load(Ordering::Acquire) {
            Ok(Outcome::Unsupported)
        } else {
            hashed.and_then(|hex| hex).map(Outcome::Done)
        }
    });
    if !matches!(outcome, Ok(Outcome::Done(_))) {
        credit(-(credited.load(Ordering::Relaxed) as i64));
    }
    outcome
}

struct FinishOnDrop(Arc<Shared>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.finished.store(true, Ordering::Release);
    }
}

/// The length of the file that has arrived in order from the start.
fn frontier(shared: &Shared) -> u64 {
    for (&(start, end), done) in shared.ranges.iter().zip(&shared.written) {
        let len = end - start + 1;
        let got = done.load(Ordering::Acquire).min(len);
        if got < len {
            return start + got;
        }
    }
    shared.ranges.last().map_or(0, |&(_, end)| end + 1)
}

/// Hashes the file as its front grows, until `finished` is set and all of it has been read.
fn follow(path: &Path, size: u64, shared: &Shared) -> Result<String> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut at = 0u64;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let stop = shared.finished.load(Ordering::Acquire);
        let ready = frontier(shared);
        if ready > at {
            while at < ready {
                let want = ((ready - at) as usize).min(buf.len());
                read_exact_at(&file, &mut buf[..want], at)?;
                hasher.update(&buf[..want]);
                at += want as u64;
            }
            continue;
        }
        if stop {
            break;
        }
        std::thread::sleep(Duration::from_millis(4));
    }
    // A range that failed leaves a gap: the caller has the error, not a hash.
    if at != size {
        anyhow::bail!("hashed {at} of {size} bytes");
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(windows)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// One range, re-requested from where it stopped after a failure or a short body.
async fn segment(
    request: &(impl Fn() -> reqwest::RequestBuilder + Sync),
    file: &File,
    size: u64,
    (index, start, end): (usize, u64, u64),
    shared: &Shared,
    label: &str,
    credit: &(impl Fn(u64) + Sync),
) -> Result<()> {
    let written = &shared.written[index];
    let mut attempt = 0;
    loop {
        let from = start + written.load(Ordering::Acquire);
        if from > end {
            return Ok(());
        }
        let got = attempt_range(
            request,
            file,
            size,
            (start, from, end),
            shared,
            index,
            label,
            credit,
        )
        .await;
        if shared.unsupported.load(Ordering::Acquire) {
            return Ok(());
        }
        attempt += 1;
        match got {
            Ok(()) if start + written.load(Ordering::Acquire) > end => return Ok(()),
            Ok(()) => {
                if attempt >= client::MAX_ATTEMPTS {
                    anyhow::bail!("{label}: range {from}-{end} ended short");
                }
                super::progress::interrupted(label, attempt + 1, Duration::ZERO);
            }
            Err(e) => {
                let delay = match super::download::should_retry(&e, attempt) {
                    Some(delay) if attempt < client::MAX_ATTEMPTS => delay,
                    _ => return Err(e),
                };
                eprintln!(
                    "\n[llmman] retrying {label} range {from}-{end} (attempt {}/{}, wait {delay:?})",
                    attempt + 1,
                    client::MAX_ATTEMPTS
                );
                super::progress::interrupted(label, attempt + 1, delay);
                tokio::time::sleep(delay).await;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn attempt_range(
    request: &(impl Fn() -> reqwest::RequestBuilder + Sync),
    file: &File,
    size: u64,
    (start, from, end): (u64, u64, u64),
    shared: &Shared,
    index: usize,
    label: &str,
    credit: &(impl Fn(u64) + Sync),
) -> Result<()> {
    let resp = request()
        // never compressed: a Range counts bytes of the file itself
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .header(reqwest::header::RANGE, format!("bytes={from}-{end}"))
        .send()
        .await
        .with_context(|| label.to_string())?;
    let status = resp.status();
    if status == reqwest::StatusCode::OK {
        shared.unsupported.store(true, Ordering::Release);
        return Ok(());
    }
    if status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(
            HttpStatusError::new(label.to_string(), status.as_u16(), resp.headers()).into(),
        );
    }
    let served = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_content_range);
    match served {
        Some((first, last, total))
            if first == from && last <= end && total.is_none_or(|t| t == size) => {}
        _ => {
            // not the bytes asked for: the caller reads the file the plain way
            shared.unsupported.store(true, Ordering::Release);
            return Ok(());
        }
    }
    let mut at = from;
    let mut disk_error = None;
    let copied = client::copy_with_idle_timeout(resp.bytes_stream(), |chunk| {
        if shared.unsupported.load(Ordering::Acquire) {
            return Err(std::io::Error::other("another range was refused"));
        }
        let room = (end + 1 - at) as usize;
        let chunk = &chunk[..chunk.len().min(room)];
        if let Err(e) = write_all_at(file, chunk, at) {
            disk_error = Some(e);
            return Err(std::io::Error::other("write failed"));
        }
        at += chunk.len() as u64;
        shared.written[index].store(at - start, Ordering::Release);
        credit(chunk.len() as u64);
        Ok(())
    })
    .await;
    if let Some(e) = disk_error {
        return Err(e).with_context(|| format!("write {label}"));
    }
    if shared.unsupported.load(Ordering::Acquire) {
        return Ok(());
    }
    copied.map(drop)
}

/// `(first, last, total)` of `Content-Range: bytes first-last/total` (`*` total is `None`).
pub(crate) fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let (range, total) = value.trim().strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    Some((
        first.trim().parse().ok()?,
        last.trim().parse().ok()?,
        total.trim().parse().ok(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, AtomicUsize};

    #[test]
    fn range_streams_defaults_to_four_and_clamps() {
        assert_eq!(parse_range_streams(None), 4);
        assert_eq!(parse_range_streams(Some("x")), 4);
        assert_eq!(parse_range_streams(Some("0")), 1);
        assert_eq!(parse_range_streams(Some("1")), 1);
        assert_eq!(parse_range_streams(Some("8")), 8);
        assert_eq!(parse_range_streams(Some("500")), MAX_RANGE_STREAMS);
    }

    #[test]
    fn a_file_is_cut_into_whole_contiguous_ranges() {
        assert_eq!(segments_for(MIN_RANGED_SIZE - 1, 4), 1);
        assert_eq!(segments_for(MIN_RANGED_SIZE, 4), 4);
        assert_eq!(segments_for(MIN_RANGED_SIZE, 1), 1);
        assert_eq!(segments_for(100 << 20, 16), 6, "no range under 16 MiB");
        assert_eq!(bounds(10, 3), vec![(0, 3), (4, 7), (8, 9)]);
        assert_eq!(bounds(8, 4), vec![(0, 1), (2, 3), (4, 5), (6, 7)]);
        assert_eq!(bounds(5, 8).last(), Some(&(4, 4)));
    }

    #[test]
    fn the_front_stops_at_the_first_range_that_is_not_whole() {
        let shared = |a, b, c| Shared {
            ranges: vec![(0, 9), (10, 19), (20, 29)],
            written: vec![AtomicU64::new(a), AtomicU64::new(b), AtomicU64::new(c)],
            unsupported: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        };
        assert_eq!(frontier(&shared(0, 10, 10)), 0);
        assert_eq!(frontier(&shared(10, 4, 10)), 14);
        assert_eq!(frontier(&shared(10, 10, 3)), 23);
        assert_eq!(frontier(&shared(10, 10, 10)), 30);
    }

    #[test]
    fn content_range_is_read() {
        assert_eq!(
            parse_content_range("bytes 5-9/100"),
            Some((5, 9, Some(100)))
        );
        assert_eq!(parse_content_range("bytes 5-9/*"), Some((5, 9, None)));
        assert_eq!(parse_content_range("items 5-9/100"), None);
        assert_eq!(parse_content_range("bytes 4-/10"), None);
        assert_eq!(parse_content_range("bytes */10"), None);
    }

    /// A one-file server: `ranges` selects 206 vs 200, `cut_first` cuts each range's first body
    /// short, and no request is answered until `together` are in flight.
    struct Served {
        origin: String,
        requests: Arc<std::sync::Mutex<Vec<Option<String>>>>,
        peak: Arc<AtomicUsize>,
    }

    async fn serve(body: Vec<u8>, ranges: bool, cut_first: bool, together: usize) -> Served {
        use axum::http::{header, HeaderMap, StatusCode};
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let cut = Arc::new(std::sync::Mutex::new(
            std::collections::HashSet::<u64>::new(),
        ));
        let rendezvous = crate::testserver::Rendezvous::new(together);
        let app = {
            let (requests, peak) = (requests.clone(), peak.clone());
            axum::Router::new().fallback(move |headers: HeaderMap| {
                let (body, requests, in_flight, peak, cut, rendezvous) = (
                    body.clone(),
                    requests.clone(),
                    in_flight.clone(),
                    peak.clone(),
                    cut.clone(),
                    rendezvous.clone(),
                );
                async move {
                    let range = headers
                        .get(header::RANGE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    requests.lock().unwrap().push(range.clone());
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    rendezvous.meet().await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    let Some(spec) = range.filter(|_| ranges) else {
                        return (StatusCode::OK, HeaderMap::new(), body);
                    };
                    let (a, b) = spec
                        .strip_prefix("bytes=")
                        .unwrap()
                        .split_once('-')
                        .unwrap();
                    let a: u64 = a.parse().unwrap();
                    let b: u64 = b.parse().unwrap();
                    let mut part = body[a as usize..=b as usize].to_vec();
                    // Keyed by range end: a retry has the same end and must not be cut again.
                    if cut_first && cut.lock().unwrap().insert(b) {
                        part.truncate(part.len() / 2);
                    }
                    let mut h = HeaderMap::new();
                    h.insert(
                        header::CONTENT_RANGE,
                        format!("bytes {a}-{b}/{}", body.len()).parse().unwrap(),
                    );
                    (StatusCode::PARTIAL_CONTENT, h, part)
                }
            })
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}/f", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Served {
            origin,
            requests,
            peak,
        }
    }

    fn sample(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 + i / 7) as u8).collect()
    }

    fn hex_sha256(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    async fn run(s: &Served, len: usize, segments: usize) -> (Outcome, Vec<u8>, i64) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("staged");
        let client = reqwest::Client::new();
        let credited = AtomicI64::new(0);
        let out = download(
            || client.get(&s.origin),
            &path,
            len as u64,
            segments,
            "test",
            |n| {
                credited.fetch_add(n, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        (
            out,
            std::fs::read(&path).unwrap(),
            credited.load(Ordering::SeqCst),
        )
    }

    /// Dropping a download before its ranges return leaves no hashing task running.
    #[test]
    fn an_abandoned_download_leaves_no_hasher_running() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let body = sample(1 << 20);
            // No request is answered: the ranges wait for a peer that never comes.
            let s = serve(body.clone(), true, false, usize::MAX).await;
            let dropped =
                tokio::time::timeout(Duration::from_millis(300), run(&s, body.len(), 2)).await;
            assert!(dropped.is_err(), "the download should still be waiting");
        });
        let (done, stopped) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(runtime);
            let _ = done.send(());
        });
        stopped
            .recv_timeout(Duration::from_secs(20))
            .expect("the hasher of an abandoned download is still running");
    }

    #[tokio::test]
    async fn ranges_arrive_together_and_hash_to_the_whole_file() {
        let body = sample(3 * 1024 * 1024 + 17);
        let s = serve(body.clone(), true, false, 2).await;
        let (out, got, credited) = run(&s, body.len(), 4).await;
        let Outcome::Done(hex) = out else {
            panic!("ranges were served")
        };
        assert_eq!(hex, hex_sha256(&body));
        assert_eq!(got, body);
        assert_eq!(credited, body.len() as i64);
        assert_eq!(s.requests.lock().unwrap().len(), 4);
        assert!(
            s.peak.load(Ordering::SeqCst) >= 2,
            "ranges were read one after another"
        );
    }

    #[tokio::test]
    async fn a_host_that_sends_the_whole_file_is_reported_unsupported() {
        let body = sample(1 << 20);
        let s = serve(body.clone(), false, false, 1).await;
        let (out, _, credited) = run(&s, body.len(), 4).await;
        assert!(matches!(out, Outcome::Unsupported));
        assert_eq!(credited, 0, "nothing stays counted");
    }

    #[tokio::test]
    async fn a_range_that_ends_short_is_asked_for_again_from_where_it_stopped() {
        let body = sample(2 * 1024 * 1024 + 5);
        let s = serve(body.clone(), true, true, 1).await;
        let key = "hf-ranged-short";
        crate::hf::progress::reset(key, "pulling");
        let (out, got, _) = crate::hf::progress::scoped(key, true, run(&s, body.len(), 2)).await;
        let Outcome::Done(hex) = out else {
            panic!("ranges were served")
        };
        assert_eq!(hex, hex_sha256(&body));
        assert_eq!(got, body);
        let seen = s.requests.lock().unwrap();
        assert!(seen.len() > 2, "no range was asked for again: {seen:?}");
        let heard = crate::hf::progress::take_notices(key);
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert!(
            heard[0].ends_with("was interrupted, trying again now (attempt 2 of 8)"),
            "{heard:?}"
        );
        crate::hf::progress::done(key);
    }
}
