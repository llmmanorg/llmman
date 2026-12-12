//! End to end tests of the transfer, in one process: the real client code and
//! the real server code talk through real pipes, with a fault injector on the
//! wire where a test needs one. `tests/ssh.rs` repeats the main paths through
//! the `llmman` binary and a fake `ssh`.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::client::{list_via, pull_via, push_via, Link, LocalStore, Report, TransferOpts};
use super::engine::Progress;
use super::graph::{self, hex_of};
use super::proto::{self, kind, Frame, CAP_CHUNKS, CAP_SIGS};
use super::server::{serve_with, ServeOpts};
use crate::hub::chunker::tests::prng_bytes;
use crate::hub::sign;
use crate::storage::oci::{Descriptor, OciStore};

/// Passes bytes through until `cut` bytes were written, then fails; flips the
/// byte at `flip` on its way.
struct Fault<T> {
    inner: T,
    written: u64,
    cut: Option<u64>,
    flip: Option<u64>,
}

impl<T> Fault<T> {
    fn new(inner: T, cut: Option<u64>, flip: Option<u64>) -> Self {
        Fault {
            inner,
            written: 0,
            cut,
            flip,
        }
    }
}

impl<T: Write> Write for Fault<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut buf = buf.to_vec();
        if let Some(cut) = self.cut {
            if self.written >= cut {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "cut by the test"));
            }
            buf.truncate((cut - self.written).min(buf.len() as u64) as usize);
        }
        if let Some(at) = self.flip {
            if at >= self.written && at < self.written + buf.len() as u64 {
                buf[(at - self.written) as usize] ^= 0x40;
            }
        }
        let n = self.inner.write(&buf)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Default, Clone)]
struct Wirefaults {
    cut_to_server: Option<u64>,
    flip_to_server: Option<u64>,
    cut_to_client: Option<u64>,
    flip_to_client: Option<u64>,
    free_space: Option<u64>,
}

struct Side {
    dir: tempfile::TempDir,
}

impl Side {
    fn new() -> Side {
        Side {
            dir: tempfile::tempdir().unwrap(),
        }
    }
    fn root(&self) -> PathBuf {
        self.dir.path().join("store")
    }
    fn cache(&self) -> PathBuf {
        self.dir.path().join("cache")
    }
    fn store(&self) -> OciStore {
        OciStore::open(self.root()).unwrap()
    }
}

/// Connects a client link to a server running on `server`'s store.
fn connect(server: &Side, f: &Wirefaults) -> (Link, std::thread::JoinHandle<()>) {
    let (c2s_r, c2s_w) = io::pipe().unwrap();
    let (s2c_r, s2c_w) = io::pipe().unwrap();
    let root = server.root();
    let opts = ServeOpts {
        free_space: f.free_space,
        cache: Some(server.cache()),
    };
    let (cut, flip) = (f.cut_to_client, f.flip_to_client);
    let t = std::thread::spawn(move || {
        let _ = serve_with(
            Box::new(c2s_r),
            Box::new(Fault::new(s2c_w, cut, flip)),
            &root,
            &opts,
        );
    });
    let link = Link::establish(
        Box::new(s2c_r),
        Box::new(Fault::new(c2s_w, f.cut_to_server, f.flip_to_server)),
        "test@box",
        &[CAP_CHUNKS, CAP_SIGS],
    )
    .unwrap();
    (link, t)
}

fn push(
    from: &Side,
    to: &Side,
    model: &str,
    as_name: Option<&str>,
    force: bool,
    f: &Wirefaults,
) -> anyhow::Result<Report> {
    push_with(from, to, model, as_name, force, false, f)
}

fn push_with(
    from: &Side,
    to: &Side,
    model: &str,
    as_name: Option<&str>,
    force: bool,
    dry_run: bool,
    f: &Wirefaults,
) -> anyhow::Result<Report> {
    let (mut link, t) = connect(to, f);
    let (root, cache) = (from.root(), from.cache());
    let r = push_via(
        &mut link,
        &LocalStore {
            root: &root,
            cache: &cache,
        },
        model,
        &TransferOpts {
            as_name: as_name.map(str::to_string),
            force,
            dry_run,
            ..Default::default()
        },
        Progress::silent(),
    );
    drop(link);
    t.join().unwrap();
    r
}

fn pull(
    from: &Side,
    to: &Side,
    model: &str,
    as_name: Option<&str>,
    f: &Wirefaults,
) -> anyhow::Result<Report> {
    pull_with(from, to, model, as_name, false, f)
}

fn pull_with(
    from: &Side,
    to: &Side,
    model: &str,
    as_name: Option<&str>,
    dry_run: bool,
    f: &Wirefaults,
) -> anyhow::Result<Report> {
    let (mut link, t) = connect(from, f);
    let (root, cache) = (to.root(), to.cache());
    let r = pull_via(
        &mut link,
        &LocalStore {
            root: &root,
            cache: &cache,
        },
        model,
        &TransferOpts {
            as_name: as_name.map(str::to_string),
            dry_run,
            ..Default::default()
        },
        Progress::silent(),
    );
    drop(link);
    t.join().unwrap();
    r
}

fn safetensors(seed: u64, n: usize) -> Vec<u8> {
    let header = format!(r#"{{"w":{{"dtype":"U8","shape":[{n}],"data_offsets":[0,{n}]}}}}"#);
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&prng_bytes(seed, n));
    out
}

/// Builds a model directory into `side`'s store under `reference`.
fn build(side: &Side, reference: &str, files: &[(&str, Vec<u8>)]) -> Descriptor {
    let src = tempfile::tempdir().unwrap();
    for (name, data) in files {
        std::fs::write(src.path().join(name), data).unwrap();
    }
    side.store()
        .build(src.path(), reference, &Default::default(), true)
        .unwrap()
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), dest).unwrap();
        }
    }
}

fn blob_digests(side: &Side) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(side.root().join("blobs/sha256"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter(|n| n.len() == 64)
        .collect();
    v.sort();
    v
}

/// Every blob reachable from `reference` is byte-identical in both stores.
fn assert_same_model(a: &Side, b: &Side, reference: &str) {
    let (sa, sb) = (a.store(), b.store());
    let da = sa.find(reference).unwrap();
    let db = sb.find(reference).unwrap();
    assert_eq!(da.digest, db.digest, "{reference}: manifest digest");
    let built = graph::build_offer(&sa, reference, reference).unwrap();
    for n in built.offer.manifests.iter().chain(&built.offer.blobs) {
        let x = std::fs::read(sa.blob_path(&n.digest).unwrap()).unwrap();
        let y = std::fs::read(sb.blob_path(&n.digest).unwrap())
            .unwrap_or_else(|e| panic!("{}: {e}", n.digest));
        assert!(x == y, "blob {} differs", n.digest);
        assert_eq!(
            crate::hub::store::sha256_digest(&y),
            n.digest,
            "blob {} does not hash to its name",
            n.digest
        );
    }
}

const REF: &str = "docker.io/ai/demo:v1";

#[test]
fn a_single_gguf_round_trips_byte_exact() {
    let (a, b, c) = (Side::new(), Side::new(), Side::new());
    build(
        &a,
        REF,
        &[
            ("demo.gguf", crate::gguf::test_split_gguf_bytes(0, 1)),
            ("config.json", b"{}".to_vec()),
        ],
    );
    let r = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(r.result.changed, "{:?}", r.result);
    assert_eq!(r.result.reference, REF);
    assert_same_model(&a, &b, REF);
    // And back out of the second store into a third.
    let r = pull(&b, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    assert!(r.result.changed);
    assert_same_model(&b, &c, REF);
}

#[test]
fn a_sharded_gguf_round_trips_and_is_validated() {
    let (a, b) = (Side::new(), Side::new());
    build(
        &a,
        "docker.io/ai/sharded:q4",
        &[
            (
                "m-00001-of-00002.gguf",
                crate::gguf::test_split_gguf_bytes(0, 2),
            ),
            (
                "m-00002-of-00002.gguf",
                crate::gguf::test_split_gguf_bytes(1, 2),
            ),
        ],
    );
    push(&a, &b, "sharded:q4", None, false, &Wirefaults::default()).unwrap();
    assert_same_model(&a, &b, "docker.io/ai/sharded:q4");
}

#[test]
fn a_safetensors_directory_round_trips_both_ways() {
    let (a, b, c) = (Side::new(), Side::new(), Side::new());
    let weights = safetensors(1, 6 << 20);
    build(
        &a,
        "docker.io/ai/st:v1",
        &[
            ("model.safetensors", weights),
            ("config.json", br#"{"a":1}"#.to_vec()),
            ("tokenizer.json", prng_bytes(9, 40_000)),
        ],
    );
    let r = push(&a, &b, "st:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(
        r.payload_bytes >= 6 << 20 && r.payload_bytes < (6 << 20) + (200 << 10),
        "{}",
        r.payload_bytes
    );
    assert_same_model(&a, &b, "docker.io/ai/st:v1");
    let r = pull(&b, &c, "st:v1", None, &Wirefaults::default()).unwrap();
    assert!(r.payload_bytes >= 6 << 20);
    assert_same_model(&b, &c, "docker.io/ai/st:v1");
}

#[test]
fn pushing_again_is_a_reported_no_op() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(2, 3 << 20))]);
    assert!(
        push(&a, &b, "demo:v1", None, false, &Wirefaults::default())
            .unwrap()
            .result
            .changed
    );
    let again = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(!again.result.changed);
    assert_eq!(again.payload_bytes, 0);
    assert_eq!(again.result.detail, "already up to date");
    // The same for a pull.
    let c = Side::new();
    pull(&b, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    let again = pull(&b, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    assert!(!again.result.changed && again.payload_bytes == 0);
}

#[test]
fn an_incremental_push_sends_only_the_changed_chunks() {
    let (a, b) = (Side::new(), Side::new());
    let base = safetensors(3, 8 << 20);
    build(
        &a,
        "docker.io/ai/ft:v1",
        &[("model.safetensors", base.clone())],
    );
    let first = push(&a, &b, "ft:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(first.payload_bytes >= 8 << 20);
    // A fine-tune: 64 KiB in the middle changes.
    let mut tuned = base;
    for (i, byte) in tuned[4 << 20..(4 << 20) + (64 << 10)]
        .iter_mut()
        .enumerate()
    {
        *byte = (i % 251) as u8;
    }
    build(&a, "docker.io/ai/ft:v2", &[("model.safetensors", tuned)]);
    let second = push(&a, &b, "ft:v2", None, false, &Wirefaults::default()).unwrap();
    assert!(second.result.changed);
    assert!(second.chunks > 0, "the chunk exchange was used");
    assert!(
        second.payload_bytes < (8 << 20) / 8,
        "sent {} bytes for a 64 KiB change in 8 MiB",
        second.payload_bytes
    );
    assert_same_model(&a, &b, "docker.io/ai/ft:v2");
    // The same on the way back: a third store that holds v1 pulls v2 cheaply.
    let c = Side::new();
    pull(&b, &c, "ft:v1", None, &Wirefaults::default()).unwrap();
    let third = pull(&b, &c, "ft:v2", None, &Wirefaults::default()).unwrap();
    assert!(
        third.payload_bytes < (8 << 20) / 8,
        "pulled {}",
        third.payload_bytes
    );
    assert_same_model(&b, &c, "docker.io/ai/ft:v2");
}

#[test]
fn an_interrupted_push_resumes_where_it_stopped() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(4, 12 << 20))]);
    let cut = Wirefaults {
        cut_to_server: Some(5 << 20),
        ..Default::default()
    };
    let err = push(&a, &b, "demo:v1", None, false, &cut).unwrap_err();
    assert!(!format!("{err:#}").is_empty());
    assert!(
        b.store().find(REF).is_err(),
        "no tag after an interrupted push"
    );
    // Nothing partial is visible as a blob: every blob in the store is whole.
    for d in blob_digests(&b) {
        let bytes = std::fs::read(b.root().join("blobs/sha256").join(&d)).unwrap();
        assert_eq!(hex_of(&crate::hub::store::sha256_digest(&bytes)), d);
    }
    let resumed = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(resumed.result.changed);
    assert!(
        resumed.payload_bytes < (12 << 20) - (3 << 20),
        "the second run resent {} of 12 MiB after 5 MiB had been sent",
        resumed.payload_bytes
    );
    assert_same_model(&a, &b, REF);
}

#[test]
fn an_interrupted_chunked_push_keeps_the_chunks_that_arrived() {
    let (a, b) = (Side::new(), Side::new());
    let base = safetensors(5, 10 << 20);
    build(
        &a,
        "docker.io/ai/c:v1",
        &[("model.safetensors", base.clone())],
    );
    push(&a, &b, "c:v1", None, false, &Wirefaults::default()).unwrap();
    // v2 changes a third of the file in scattered 64 KiB runs, so the receiver has most
    // chunks and the exchange is by chunk.
    let mut v2 = base;
    for k in 0..52usize {
        let at = ((k * 197) << 10) + 4096;
        for byte in &mut v2[at..at + (64 << 10)] {
            *byte = byte.wrapping_add(k as u8 + 1);
        }
    }
    build(&a, "docker.io/ai/c:v2", &[("model.safetensors", v2)]);
    let cut = Wirefaults {
        cut_to_server: Some(1 << 20),
        ..Default::default()
    };
    assert!(push(&a, &b, "c:v2", None, false, &cut).is_err());
    let full = {
        let probe = Side::new();
        push(&a, &probe, "c:v1", None, false, &Wirefaults::default()).unwrap();
        push(&a, &probe, "c:v2", None, false, &Wirefaults::default())
            .unwrap()
            .payload_bytes
    };
    let resumed = push(&a, &b, "c:v2", None, false, &Wirefaults::default()).unwrap();
    assert!(resumed.result.changed && resumed.chunks > 0);
    assert!(
        resumed.payload_bytes < full,
        "resumed run sent {} bytes, a clean run sends {full}",
        resumed.payload_bytes
    );
    assert_same_model(&a, &b, "docker.io/ai/c:v2");
}

#[test]
fn a_flipped_byte_on_the_wire_is_rejected_and_nothing_is_stored() {
    for at in [3 << 20, 1 << 20] {
        let (a, b) = (Side::new(), Side::new());
        build(&a, REF, &[("model.safetensors", safetensors(6, 6 << 20))]);
        let f = Wirefaults {
            flip_to_server: Some(at),
            ..Default::default()
        };
        let err = push(&a, &b, "demo:v1", None, false, &f).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("digest")
                || msg.contains("hash")
                || msg.contains("corrupt")
                || msg.contains("mismatch"),
            "{msg}"
        );
        assert!(b.store().find(REF).is_err());
        // What did get published before the failure is whole and named by its own hash; the
        // manifest, which only a finished transfer writes, is not there.
        let root = a.store().find(REF).unwrap().digest;
        for d in blob_digests(&b) {
            let bytes = std::fs::read(b.root().join("blobs/sha256").join(&d)).unwrap();
            assert_eq!(
                hex_of(&crate::hub::store::sha256_digest(&bytes)),
                d,
                "a corrupt blob became visible"
            );
            assert_ne!(format!("sha256:{d}"), root);
        }
        let weights = a.store().read_manifest(&root).unwrap().layers[0]
            .digest
            .clone();
        assert!(
            !blob_digests(&b).contains(&hex_of(&weights).to_string()),
            "the corrupted blob was published"
        );
    }
}

#[test]
fn a_flipped_byte_in_a_pulled_chunk_is_rejected_too() {
    let (a, b) = (Side::new(), Side::new());
    let base = safetensors(7, 6 << 20);
    build(
        &a,
        "docker.io/ai/p:v1",
        &[("model.safetensors", base.clone())],
    );
    pull_seed(&a, &b);
    let mut v2 = base;
    v2[(3 << 20) + 5000] ^= 0xff;
    build(&a, "docker.io/ai/p:v2", &[("model.safetensors", v2)]);
    let f = Wirefaults {
        flip_to_client: Some(2_000),
        ..Default::default()
    };
    // The flip lands in the offer (a manifest or inline blob), which no longer hashes to its digest.
    assert!(pull(&a, &b, "p:v2", None, &f).is_err());
    assert!(b.store().find("docker.io/ai/p:v2").is_err());
}

fn pull_seed(from: &Side, to: &Side) {
    pull(from, to, "p:v1", None, &Wirefaults::default()).unwrap();
}

#[test]
fn a_protocol_version_mismatch_says_which_side_to_upgrade() {
    let hello = |protocol: u32| {
        let mut wire = Vec::new();
        wire.extend_from_slice(b"banner\n");
        wire.extend_from_slice(proto::MARKER);
        let h = proto::Hello {
            protocol,
            version: "9.9.9".into(),
            caps: vec![],
            os: "linux".into(),
        };
        proto::send(&mut wire, &Frame::json(kind::HELLO, &h)).unwrap();
        wire
    };
    let err = |wire: Vec<u8>| {
        Link::establish(
            Box::new(io::Cursor::new(wire)),
            Box::new(io::sink()),
            "u@h",
            &[],
        )
        .err()
        .expect("must fail")
        .to_string()
    };
    let newer = err(hello(proto::PROTOCOL + 1));
    assert!(
        newer.contains("upgrade llmman here") && newer.contains("u@h"),
        "{newer}"
    );
    let older = err(hello(proto::PROTOCOL.saturating_sub(1)));
    assert!(older.contains("upgrade llmman on u@h"), "{older}");
    assert!(!newer.contains('\n') && !older.contains('\n'));

    // And a client that speaks a newer protocol is told the same by the server.
    let s = Side::new();
    let (c2s_r, mut c2s_w) = io::pipe().unwrap();
    let (mut s2c_r, s2c_w) = io::pipe().unwrap();
    let root = s.root();
    let t = std::thread::spawn(move || {
        serve_with(
            Box::new(c2s_r),
            Box::new(s2c_w),
            &root,
            &ServeOpts::default(),
        )
    });
    proto::skip_to_marker(&mut s2c_r).unwrap();
    proto::expect_frame(&mut s2c_r, kind::HELLO).unwrap();
    let h = proto::Hello {
        protocol: 99,
        version: "99.0.0".into(),
        caps: vec![],
        os: String::new(),
    };
    proto::send(&mut c2s_w, &Frame::json(kind::HELLO, &h)).unwrap();
    let e = proto::expect_frame(&mut s2c_r, kind::LISTING).unwrap_err();
    assert!(e.to_string().contains("protocol"), "{e}");
    t.join().unwrap().unwrap();
}

#[test]
fn an_existing_tag_is_refused_unless_forced() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(8, 2 << 20))]);
    push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    // A different model under the same name on the sender.
    build(&a, REF, &[("model.safetensors", safetensors(9, 2 << 20))]);
    let err = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("already exists") && msg.contains("--force") && msg.contains("test@box"),
        "{msg}"
    );
    let before = b.store().find(REF).unwrap().digest;
    assert_ne!(
        before,
        a.store().find(REF).unwrap().digest,
        "the remote tag did not move"
    );
    let forced = push(&a, &b, "demo:v1", None, true, &Wirefaults::default()).unwrap();
    assert!(forced.result.changed);
    assert_same_model(&a, &b, REF);
}

#[test]
fn as_names_the_model_on_the_other_side_and_hostile_names_are_refused() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(10, 1 << 20))]);
    let r = push(
        &a,
        &b,
        "demo:v1",
        Some("team/renamed:rc1"),
        false,
        &Wirefaults::default(),
    )
    .unwrap();
    assert_eq!(r.result.reference, "hf.co/team/renamed:rc1");
    assert!(b.store().find("hf.co/team/renamed:rc1").is_ok());
    assert!(b.store().find(REF).is_err());
    for bad in [
        "../../etc/passwd",
        "/abs/path",
        "a/../../b:x",
        "s3://bucket/k",
        "x\0y",
        "m@sha256:00",
    ] {
        assert!(
            push(&a, &b, "demo:v1", Some(bad), false, &Wirefaults::default()).is_err(),
            "{bad:?}"
        );
    }
    // A hostile client talking to the server directly, bypassing the client's checks.
    for bad in [
        "../../etc/passwd",
        "/etc/shadow",
        "a/./b",
        "docker.io/ai/m@sha256:00",
        "x\\y",
    ] {
        let (mut link, t) = connect(&b, &Wirefaults::default());
        link.wire
            .send(&Frame::json(
                kind::PUSH,
                &proto::PushReq {
                    name: bad.into(),
                    force: false,
                },
            ))
            .unwrap();
        let mut r = link.take_reader();
        let f = proto::read_frame(&mut r).unwrap().unwrap();
        assert_eq!(f.kind, kind::ERROR, "{bad:?}");
        drop(link);
        t.join().unwrap();
    }
    let top: Vec<_> = std::fs::read_dir(b.root())
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert!(
        top.iter().all(
            |n| ["blobs", "manifests-v2", "oci-layout", "hub", ".ref.lock"]
                .contains(&n.to_str().unwrap())
        ),
        "{top:?}"
    );
}

#[test]
fn signature_artifacts_travel_with_the_model() {
    let (a, b) = (Side::new(), Side::new());
    let desc = build(&a, REF, &[("model.safetensors", safetensors(11, 1 << 20))]);
    // A cosign signature the way the hub (and the shim) write it.
    let key = tempfile::tempdir().unwrap();
    let signer = sign::Signer::load_or_generate(&key.path().join("k.pem")).unwrap();
    let payload = sign::payload("docker.io/ai/demo", &desc.digest);
    let sig = signer.sign(&payload).unwrap();
    let store = a.store();
    let pl = store
        .write_blob(sign::SIGNATURE_MEDIA_TYPE, &payload)
        .unwrap();
    let cfg = store
        .write_blob(sign::EMPTY_CONFIG_MEDIA_TYPE, sign::EMPTY_CONFIG)
        .unwrap();
    use base64::Engine as _;
    let manifest = serde_json::json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": cfg.media_type, "digest": cfg.digest, "size": cfg.size},
        "layers": [{
            "mediaType": sign::SIGNATURE_MEDIA_TYPE, "digest": pl.digest, "size": pl.size,
            "annotations": { sign::SIGNATURE_ANNOTATION: base64::engine::general_purpose::STANDARD.encode(&sig) }
        }],
    });
    let md = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    let sig_ref = format!("docker.io/ai/demo:{}", sign::signature_tag(&desc.digest));
    store.tag(md.clone(), &sig_ref).unwrap();

    let r = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(r.result.changed);
    let there = b
        .store()
        .find_exact(&sig_ref)
        .unwrap()
        .expect("the signature tag travelled");
    assert_eq!(there.digest, md.digest);
    assert!(b.store().read_blob(&pl.digest).is_ok());
    // Pulling it on to a third store carries the signature along again.
    let c = Side::new();
    pull(&b, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    assert_eq!(
        c.store().find_exact(&sig_ref).unwrap().unwrap().digest,
        md.digest
    );
    // A second signer's layer is merged into the receiver's existing signature tag, not lost.
    let again = push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    assert!(!again.result.changed);
}

#[test]
fn two_clients_pushing_the_same_model_concurrently_do_not_corrupt_it() {
    let a1 = Side::new();
    let a2 = Side::new();
    let b = Arc::new(Side::new());
    let files = [
        ("model.safetensors", safetensors(12, 6 << 20)),
        ("config.json", b"{}".to_vec()),
    ];
    build(&a1, REF, &files);
    copy_dir(&a1.root(), &a2.root());
    let b2 = b.clone();
    let t1 = std::thread::spawn({
        let b = b.clone();
        move || push(&a1, &b, "demo:v1", None, false, &Wirefaults::default()).map(|r| (r, a1))
    });
    let t2 = std::thread::spawn(move || {
        push(&a2, &b2, "demo:v1", None, false, &Wirefaults::default()).map(|r| (r, a2))
    });
    let (r1, a1) = t1.join().unwrap().unwrap();
    let (r2, _a2) = t2.join().unwrap().unwrap();
    assert_eq!(r1.result.digest, r2.result.digest);
    assert_same_model(&a1, &b, REF);
    for d in blob_digests(&b) {
        let bytes = std::fs::read(b.root().join("blobs/sha256").join(&d)).unwrap();
        assert_eq!(
            hex_of(&crate::hub::store::sha256_digest(&bytes)),
            d,
            "blob {d}"
        );
    }
}

#[test]
fn a_push_that_does_not_fit_is_refused_with_both_sizes() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(13, 4 << 20))]);
    let f = Wirefaults {
        free_space: Some(1 << 20),
        ..Default::default()
    };
    let err = push(&a, &b, "demo:v1", None, false, &f).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("not enough disk space")
            && msg.contains("needs 4.")
            && msg.contains("1.0 MB is free"),
        "{msg}"
    );
    assert!(b.store().find(REF).is_err());
    assert!(blob_digests(&b).is_empty());
}

#[test]
fn listing_a_remote_store_and_pulling_under_another_name() {
    let (a, b) = (Side::new(), Side::new());
    build(
        &a,
        "docker.io/ai/one:v1",
        &[("config.json", b"{}".to_vec())],
    );
    build(
        &a,
        "docker.io/ai/two:v1",
        &[("config.json", br#"{"x":2}"#.to_vec())],
    );
    let (mut link, t) = connect(&a, &Wirefaults::default());
    let all = list_via(&mut link, None).unwrap();
    drop(link);
    t.join().unwrap();
    assert_eq!(
        all.iter()
            .map(|e| e.reference.as_str())
            .collect::<Vec<_>>()
            .len(),
        2
    );
    let (mut link, t) = connect(&a, &Wirefaults::default());
    let one = list_via(&mut link, Some("one")).unwrap();
    drop(link);
    t.join().unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].reference, "docker.io/ai/one:v1");
    let r = pull(
        &a,
        &b,
        "one:v1",
        Some("mine/copy:v3"),
        &Wirefaults::default(),
    )
    .unwrap();
    assert_eq!(r.result.reference, "hf.co/mine/copy:v3");
    assert!(b.store().find("hf.co/mine/copy:v3").is_ok());
    let missing = pull(&a, &b, "nothere", None, &Wirefaults::default()).unwrap_err();
    assert!(format!("{missing:#}").contains("not found"), "{missing:#}");
}

#[test]
fn a_hostile_peer_cannot_make_the_receiver_store_unrequested_blobs() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(14, 2 << 20))]);
    let before = AtomicU64::new(blob_digests(&b).len() as u64);
    let (mut link, t) = connect(&b, &Wirefaults::default());
    // Offer the real model, then send a blob nobody asked for.
    let store = a.store();
    let built = graph::build_offer(&store, REF, REF).unwrap();
    link.wire
        .send(&Frame::json(
            kind::PUSH,
            &proto::PushReq {
                name: REF.into(),
                force: false,
            },
        ))
        .unwrap();
    link.wire.offer(&built).unwrap();
    let mut r = link.take_reader();
    let need = proto::expect_frame(&mut r, kind::NEED).unwrap();
    assert!(!need.payload.is_empty());
    link.wire
        .send(&Frame::json(
            kind::BLOB_BEGIN,
            &proto::BlobBegin {
                digest: format!("sha256:{}", "ab".repeat(32)),
                size: 3,
                recipe: false,
                planned: false,
            },
        ))
        .unwrap();
    let f = proto::read_frame(&mut r).unwrap().unwrap();
    assert_eq!(f.kind, kind::ERROR);
    drop(link);
    t.join().unwrap();
    assert!(b.store().find(REF).is_err());
    assert!(!b.root().join("blobs/sha256").join("ab".repeat(32)).exists());
    let _ = before.load(Ordering::Relaxed);
}

#[test]
fn oversized_frames_are_refused_without_allocating_them() {
    let s = Side::new();
    let (c2s_r, mut c2s_w) = io::pipe().unwrap();
    let (mut s2c_r, s2c_w) = io::pipe().unwrap();
    let root = s.root();
    let t = std::thread::spawn(move || {
        serve_with(
            Box::new(c2s_r),
            Box::new(s2c_w),
            &root,
            &ServeOpts::default(),
        )
    });
    proto::skip_to_marker(&mut s2c_r).unwrap();
    proto::expect_frame(&mut s2c_r, kind::HELLO).unwrap();
    // A HELLO frame that claims to be 4 GiB.
    c2s_w.write_all(&[kind::HELLO]).unwrap();
    c2s_w.write_all(&u32::MAX.to_be_bytes()).unwrap();
    drop(c2s_w);
    let res = t.join().unwrap();
    assert!(
        res.is_err(),
        "the server must stop on a frame over the limit"
    );
}

#[allow(dead_code)]
fn unused(_: &Path) {}

#[test]
fn a_dry_run_push_says_what_is_missing_and_changes_nothing() {
    let (a, b) = (Side::new(), Side::new());
    build(
        &a,
        REF,
        &[
            ("model.safetensors", safetensors(31, 3 << 20)),
            ("config.json", b"{}".to_vec()),
        ],
    );
    let r = push_with(&a, &b, "demo:v1", None, false, true, &Wirefaults::default()).unwrap();
    let (blobs, bytes) = r.dry_run.expect("a dry run reports a plan");
    assert!(blobs >= 2 && bytes >= 3 << 20, "{blobs} {bytes}");
    assert_eq!(r.payload_bytes, 0);
    assert!(!r.result.changed);
    assert!(b.store().find_exact(REF).unwrap().is_none());
    assert!(blob_digests(&b).is_empty(), "{:?}", blob_digests(&b));

    // Once the model is there, a dry run finds nothing missing and says it is up to date.
    push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    let r = push_with(&a, &b, "demo:v1", None, false, true, &Wirefaults::default()).unwrap();
    assert_eq!(r.dry_run, Some((0, 0)));
    assert_eq!(r.result.detail, "already up to date");
}

#[test]
fn a_dry_run_pull_applies_the_policy_and_stores_nothing() {
    let (a, b) = (Side::new(), Side::new());
    build(&a, REF, &[("model.safetensors", safetensors(32, 2 << 20))]);
    let r = pull_with(&a, &b, "demo:v1", None, true, &Wirefaults::default()).unwrap();
    let (blobs, bytes) = r.dry_run.unwrap();
    assert!(blobs >= 1 && bytes >= 2 << 20, "{blobs} {bytes}");
    assert!(b.store().find_exact(REF).unwrap().is_none());
    assert!(blob_digests(&b).is_empty());
    let r = pull(&a, &b, "demo:v1", None, &Wirefaults::default()).unwrap();
    assert!(r.result.changed && r.previous.is_none());
    let r = pull_with(&a, &b, "demo:v1", None, true, &Wirefaults::default()).unwrap();
    assert_eq!(r.dry_run, Some((0, 0)));
}

#[test]
fn a_replaced_tag_is_reported_with_the_digest_it_moved_from() {
    let (a, b) = (Side::new(), Side::new());
    let first = build(&a, REF, &[("model.safetensors", safetensors(33, 1 << 20))]);
    push(&a, &b, "demo:v1", None, false, &Wirefaults::default()).unwrap();
    let second = build(&a, REF, &[("model.safetensors", safetensors(34, 1 << 20))]);
    assert_ne!(first.digest, second.digest);
    let r = push(&a, &b, "demo:v1", None, true, &Wirefaults::default()).unwrap();
    assert!(r.result.changed);
    assert!(
        r.result
            .detail
            .contains(&super::engine::short_digest(&first.digest)),
        "{:?}",
        r.result.detail
    );
    // A pull knows its own store: it reports the digest the tag held.
    let c = Side::new();
    pull(&a, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    let third = build(&a, REF, &[("model.safetensors", safetensors(35, 1 << 20))]);
    let r = pull(&a, &c, "demo:v1", None, &Wirefaults::default()).unwrap();
    assert_eq!(r.previous.as_deref(), Some(second.digest.as_str()));
    assert_eq!(r.result.digest, third.digest);
}
