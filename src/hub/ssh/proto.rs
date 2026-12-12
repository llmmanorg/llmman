//! The store protocol: length-prefixed frames (`kind u8 | length u32 BE | payload <= MAX_FRAME`)
//! over the stdin and stdout of `llmman store-serve --stdio`, which the client runs through ssh.
//! Control frames carry JSON, data frames raw bytes; one operation per connection.

use std::io::{self, Read, Write};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

/// The protocol version. A different value on the other end is refused with a
/// message saying which side to upgrade.
pub const PROTOCOL: u32 = 1;

/// The largest frame payload either end accepts.
pub const MAX_FRAME: usize = 16 << 20;

/// The server writes this before anything else, so a login shell's rc banner
/// (which an ssh command inherits on stdout) is skipped by the client.
pub const MARKER: &[u8] = b"\n\x00\xffllmman-store-serve/1\xff\x00\n";

/// The most bytes of shell noise the client skips before giving up.
pub const MAX_PREAMBLE: usize = 1 << 20;

pub const CAP_CHUNKS: &str = "chunks";
pub const CAP_SIGS: &str = "sigs";

/// Frame kinds.
pub mod kind {
    pub const HELLO: u8 = 1;
    pub const ERROR: u8 = 2;
    pub const PUSH: u8 = 0x10;
    pub const PULL: u8 = 0x11;
    pub const LIST: u8 = 0x12;
    pub const LISTING: u8 = 0x13;
    pub const OFFER: u8 = 0x20;
    pub const MANIFEST: u8 = 0x21;
    pub const INLINE: u8 = 0x22;
    pub const OFFER_END: u8 = 0x23;
    pub const NEED: u8 = 0x30;
    pub const BLOB_BEGIN: u8 = 0x40;
    pub const RECIPE_PART: u8 = 0x41;
    pub const RECIPE_END: u8 = 0x42;
    pub const PLAN: u8 = 0x43;
    pub const CHUNK: u8 = 0x44;
    pub const DATA: u8 = 0x45;
    pub const BLOB_END: u8 = 0x46;
    pub const BLOB_OK: u8 = 0x47;
    pub const COMMIT: u8 = 0x50;
    pub const RESULT: u8 = 0x51;
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub kind: u8,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn json<T: Serialize>(kind: u8, v: &T) -> Frame {
        Frame {
            kind,
            payload: serde_json::to_vec(v).expect("serializable message"),
        }
    }

    pub fn empty(kind: u8) -> Frame {
        Frame {
            kind,
            payload: Vec::new(),
        }
    }

    pub fn parse<T: for<'de> Deserialize<'de>>(&self) -> Result<T> {
        serde_json::from_slice(&self.payload)
            .with_context(|| format!("malformed {} frame", kind_name(self.kind)))
    }
}

pub fn kind_name(k: u8) -> &'static str {
    match k {
        kind::HELLO => "HELLO",
        kind::ERROR => "ERROR",
        kind::PUSH => "PUSH",
        kind::PULL => "PULL",
        kind::LIST => "LIST",
        kind::LISTING => "LISTING",
        kind::OFFER => "OFFER",
        kind::MANIFEST => "MANIFEST",
        kind::INLINE => "INLINE",
        kind::OFFER_END => "OFFER_END",
        kind::NEED => "NEED",
        kind::BLOB_BEGIN => "BLOB_BEGIN",
        kind::RECIPE_PART => "RECIPE_PART",
        kind::RECIPE_END => "RECIPE_END",
        kind::PLAN => "PLAN",
        kind::CHUNK => "CHUNK",
        kind::DATA => "DATA",
        kind::BLOB_END => "BLOB_END",
        kind::BLOB_OK => "BLOB_OK",
        kind::COMMIT => "COMMIT",
        kind::RESULT => "RESULT",
        _ => "unknown",
    }
}

pub fn write_frame<W: Write + ?Sized>(w: &mut W, kind: u8, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "frame larger than the protocol allows",
        ));
    }
    let mut head = [0u8; 5];
    head[0] = kind;
    head[1..].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    w.write_all(&head)?;
    w.write_all(payload)
}

pub fn send<W: Write + ?Sized>(w: &mut W, f: &Frame) -> io::Result<()> {
    write_frame(w, f.kind, &f.payload)
}

/// Reads one frame. `Ok(None)` is a clean end of stream between frames.
pub fn read_frame<R: Read + ?Sized>(r: &mut R) -> io::Result<Option<Frame>> {
    let mut head = [0u8; 5];
    let mut got = 0;
    while got < head.len() {
        match r.read(&mut head[got..])? {
            0 if got == 0 => return Ok(None),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection ended inside a frame header",
                ))
            }
            n => got += n,
        }
    }
    let len = u32::from_be_bytes(head[1..].try_into().unwrap()) as usize;
    if len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame of {len} bytes exceeds the {MAX_FRAME} byte limit"),
        ));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection ended inside a frame",
            )
        } else {
            e
        }
    })?;
    Ok(Some(Frame {
        kind: head[0],
        payload,
    }))
}

/// Reads a frame that must exist; a remote `ERROR` frame becomes the error.
pub fn expect_frame<R: Read + ?Sized>(r: &mut R, want: u8) -> Result<Frame> {
    let f = read_frame(r)
        .context("read from the remote")?
        .ok_or_else(|| {
            anyhow!(ConnectionLost(format!(
                "the connection closed while waiting for {}",
                kind_name(want)
            )))
        })?;
    if f.kind == kind::ERROR {
        return Err(remote_error(&f));
    }
    if f.kind != want {
        bail!(
            "protocol error: expected {} but received {}",
            kind_name(want),
            kind_name(f.kind)
        );
    }
    Ok(f)
}

/// Skips shell noise until [`MARKER`], leaving the reader just past it.
/// Returns how many bytes of noise were skipped.
pub fn skip_to_marker<R: Read + ?Sized>(r: &mut R) -> io::Result<usize> {
    let mut window: Vec<u8> = Vec::with_capacity(MARKER.len());
    let mut skipped = 0usize;
    let mut byte = [0u8; 1];
    loop {
        if r.read(&mut byte)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the remote ended before starting the transfer protocol",
            ));
        }
        if window.len() == MARKER.len() {
            window.remove(0);
            skipped += 1;
            if skipped > MAX_PREAMBLE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("more than {MAX_PREAMBLE} bytes of remote output before the protocol"),
                ));
            }
        }
        window.push(byte[0]);
        if window == MARKER {
            return Ok(skipped);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hello {
    pub protocol: u32,
    pub version: String,
    #[serde(default)]
    pub caps: Vec<String>,
    #[serde(default)]
    pub os: String,
}

impl Hello {
    pub fn local(caps: &[&str]) -> Hello {
        Hello {
            protocol: PROTOCOL,
            version: env!("LLMMAN_VERSION").to_string(),
            caps: caps.iter().map(|c| c.to_string()).collect(),
            os: std::env::consts::OS.to_string(),
        }
    }

    pub fn has(&self, cap: &str) -> bool {
        self.caps.iter().any(|c| c == cap)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorMsg {
    pub code: String,
    pub message: String,
}

pub fn error_frame(code: &str, message: impl Into<String>) -> Frame {
    Frame::json(
        kind::ERROR,
        &ErrorMsg {
            code: code.to_string(),
            message: message.into(),
        },
    )
}

/// The error a remote `ERROR` frame stands for.
pub fn remote_error(f: &Frame) -> anyhow::Error {
    match f.parse::<ErrorMsg>() {
        Ok(e) => anyhow!(PeerError {
            code: e.code,
            message: e.message
        }),
        Err(_) => anyhow!("the remote reported an error"),
    }
}

/// An error raised on this end, with the code an ERROR frame carries if it has
/// to be reported to the other end. The message is what the user reads.
#[derive(Debug)]
pub struct RemoteError {
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for RemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RemoteError {}

/// An error that arrived in an ERROR frame: the other end refused or failed,
/// and said why.
#[derive(Debug)]
pub struct PeerError {
    pub code: String,
    pub message: String,
}

impl PeerError {
    /// The receiving end declined on purpose: an existing tag or no room.
    /// These are refusals, not failures.
    pub fn is_refusal(&self) -> bool {
        matches!(self.code.as_str(), "exists" | "space")
    }
}

impl std::fmt::Display for PeerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PeerError {}

/// The connection ended or broke before the exchange was over: the other end
/// closed it, the process on the other side died, or ssh did.
#[derive(Debug)]
pub struct ConnectionLost(pub String);

impl std::fmt::Display for ConnectionLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConnectionLost {}

/// Whether `e` is a refusal by the receiving end, whether it arrived in an ERROR
/// frame or was raised here because this end is the receiver.
pub fn is_refusal(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<PeerError>()
            .is_some_and(PeerError::is_refusal)
            || c.downcast_ref::<RemoteError>()
                .is_some_and(|r| matches!(r.code.as_str(), "exists" | "space"))
    })
}

/// Whether `e` is a connection that ended or broke, however it surfaced.
pub fn is_connection_loss(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.is::<ConnectionLost>()
            || c.downcast_ref::<io::Error>().is_some_and(|io| {
                matches!(
                    io.kind(),
                    io::ErrorKind::BrokenPipe
                        | io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                )
            })
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushReq {
    /// The reference to store the model under at the receiver.
    pub name: String,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullReq {
    /// The model to send, spelled as the user wrote it.
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListReq {
    #[serde(default)]
    pub filter: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListEntry {
    pub reference: String,
    pub digest: String,
    pub media_type: String,
    pub size: u64,
    #[serde(default)]
    pub modified: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Listing {
    pub entries: Vec<ListEntry>,
}

/// One manifest or blob of the graph being offered.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Node {
    pub digest: String,
    pub size: u64,
    #[serde(default)]
    pub media_type: String,
}

/// A tag the model carries along in its repository (a cosign signature).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuxTag {
    pub tag: String,
    pub digest: String,
}

/// What the sender has: the whole reachable graph of one model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Offer {
    /// The reference the model is stored under at the receiver.
    pub reference: String,
    pub root: String,
    pub root_media_type: String,
    /// Manifests, the root first; their bytes follow as MANIFEST frames.
    pub manifests: Vec<Node>,
    /// Every other blob: configs, layers, signature payloads.
    pub blobs: Vec<Node>,
    /// The blobs whose bytes follow as INLINE frames, in this order.
    pub inline: Vec<String>,
    pub aux: Vec<AuxTag>,
    /// Index children the sender does not hold (not transferred).
    #[serde(default)]
    pub absent: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Need {
    /// The offered blobs the receiver lacks and wants sent, in order.
    pub blobs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobBegin {
    pub digest: String,
    pub size: u64,
    /// A recipe (the chunk list) follows and a PLAN comes back; otherwise the
    /// bytes follow directly.
    pub recipe: bool,
    /// The bytes (or chunks) of a blob whose recipe was sent earlier follow.
    #[serde(default)]
    pub planned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobRef {
    pub digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TransferResult {
    pub reference: String,
    pub digest: String,
    /// The receiver's store changed.
    pub changed: bool,
    /// Bytes of blob data and chunks that crossed the wire for this model.
    pub payload_bytes: u64,
    pub notices: Vec<String>,
    /// Human-readable detail for the user ("already up to date", ...).
    #[serde(default)]
    pub detail: String,
}

/// What a receiver replies per recipe: `mode` 0 sends everything from
/// `offset`; mode 1 sends the chunks whose bit is set in `missing`.
pub const PLAN_STREAM: u8 = 0;
pub const PLAN_CHUNKS: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub mode: u8,
    pub offset: u64,
    pub missing: Vec<u8>,
}

impl Plan {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(9 + self.missing.len());
        out.push(self.mode);
        out.extend_from_slice(&self.offset.to_be_bytes());
        out.extend_from_slice(&self.missing);
        out
    }

    pub fn decode(b: &[u8]) -> Result<Plan> {
        if b.len() < 9 {
            bail!("malformed PLAN frame");
        }
        let mode = b[0];
        if mode != PLAN_STREAM && mode != PLAN_CHUNKS {
            bail!("unknown plan mode {mode}");
        }
        Ok(Plan {
            mode,
            offset: u64::from_be_bytes(b[1..9].try_into().unwrap()),
            missing: b[9..].to_vec(),
        })
    }

    pub fn is_missing(&self, i: usize) -> bool {
        self.missing
            .get(i / 8)
            .is_some_and(|byte| byte & (1 << (i % 8)) != 0)
    }
}

pub fn bitmap_set(bits: &mut [u8], i: usize) {
    bits[i / 8] |= 1 << (i % 8);
}

/// Counts bytes through a reader or writer, for the report the user sees.
pub struct Counting<T> {
    pub inner: T,
    pub count: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl<T: Write> Write for Counting<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.count
            .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<T: Read> Read for Counting<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.count
            .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_round_trip() {
        let mut buf = Vec::new();
        write_frame(&mut buf, kind::DATA, b"hello").unwrap();
        write_frame(&mut buf, kind::COMMIT, b"").unwrap();
        let mut r = &buf[..];
        let a = read_frame(&mut r).unwrap().unwrap();
        assert_eq!((a.kind, a.payload.as_slice()), (kind::DATA, &b"hello"[..]));
        let b = read_frame(&mut r).unwrap().unwrap();
        assert_eq!((b.kind, b.payload.len()), (kind::COMMIT, 0));
        assert!(read_frame(&mut r).unwrap().is_none());
    }

    #[test]
    fn oversized_and_truncated_frames_are_errors() {
        let mut head = vec![kind::DATA];
        head.extend_from_slice(&((MAX_FRAME as u32) + 1).to_be_bytes());
        assert!(read_frame(&mut &head[..]).is_err());
        let mut buf = Vec::new();
        write_frame(&mut buf, kind::DATA, b"abcdef").unwrap();
        buf.truncate(buf.len() - 2);
        assert_eq!(
            read_frame(&mut &buf[..]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(read_frame(&mut &buf[..3]).is_err());
        assert!(write_frame(&mut Vec::new(), kind::DATA, &vec![0; MAX_FRAME + 1]).is_err());
    }

    #[test]
    fn the_marker_is_found_after_noise_and_noise_is_bounded() {
        let mut stream = b"Welcome to box\nLast login: today\n".to_vec();
        stream.extend_from_slice(MARKER);
        stream.extend_from_slice(b"after");
        let mut r = &stream[..];
        let skipped = skip_to_marker(&mut r).unwrap();
        assert_eq!(skipped, 33);
        assert_eq!(r, b"after");
        // A partial marker inside the noise does not confuse the scan.
        let mut stream = MARKER[..10].to_vec();
        stream.extend_from_slice(MARKER);
        let mut r = &stream[..];
        assert_eq!(skip_to_marker(&mut r).unwrap(), 10);
        assert!(skip_to_marker(&mut &b"no protocol here"[..]).is_err());
        let noise = vec![b'x'; MAX_PREAMBLE + MARKER.len() + 10];
        assert_eq!(
            skip_to_marker(&mut &noise[..]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn plans_round_trip() {
        let mut bits = vec![0u8; 3];
        bitmap_set(&mut bits, 0);
        bitmap_set(&mut bits, 9);
        let p = Plan {
            mode: PLAN_CHUNKS,
            offset: 7,
            missing: bits,
        };
        let q = Plan::decode(&p.encode()).unwrap();
        assert_eq!(p, q);
        assert!(q.is_missing(0) && q.is_missing(9) && !q.is_missing(1) && !q.is_missing(100));
        assert!(Plan::decode(&[0, 1]).is_err());
        assert!(Plan::decode(&[9, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }

    #[test]
    fn a_remote_error_frame_is_the_error_message() {
        let f = error_frame("exists", "tag already points elsewhere");
        let mut buf = Vec::new();
        send(&mut buf, &f).unwrap();
        let e = expect_frame(&mut &buf[..], kind::NEED).unwrap_err();
        assert_eq!(e.to_string(), "tag already points elsewhere");
        let re = e.downcast_ref::<PeerError>().unwrap();
        assert_eq!(re.code, "exists");
        assert!(re.is_refusal());
        assert!(!PeerError {
            code: "digest".into(),
            message: String::new()
        }
        .is_refusal());
    }

    #[test]
    fn a_lost_connection_is_recognised_however_it_surfaced() {
        let closed = anyhow!(ConnectionLost("gone".into()));
        assert!(is_connection_loss(&closed));
        let io_err = anyhow::Error::new(io::Error::new(io::ErrorKind::BrokenPipe, "pipe"))
            .context("send the offer");
        assert!(is_connection_loss(&io_err));
        assert!(!is_connection_loss(&anyhow!("protocol error")));
        let denied = anyhow::Error::new(io::Error::new(io::ErrorKind::PermissionDenied, "no"));
        assert!(!is_connection_loss(&denied));
    }
}
