//! End to end over loopback only: a second `librqbit` session seeds a payload
//! made at test time, and the pull finds it by the magnet link's `x.pe` peer.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use librqbit::limits::LimitsConfig;
use librqbit::{
    AddTorrent, AddTorrentOptions, CreateTorrentOptions, ListenerMode, ListenerOptions,
    ManagedTorrent, Session, SessionOptions,
};
use sha2::{Digest, Sha256};

use super::reference::InfoHash;
use super::swarm::Settings;
use super::*;
use crate::hf::progress;
use crate::storage::OciStore;

/// Every wait in these tests ends in a failure, not a hang.
const LIMIT: Duration = Duration::from_secs(90);
const PIECE: u32 = 32 * 1024;

/// Deterministic bytes that do not repeat, so no two pieces are alike.
fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

pub(crate) fn model_dir(name: &str, files: &[(&str, Vec<u8>)]) -> (tempfile::TempDir, PathBuf) {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join(name);
    for (path, bytes) in files {
        let at = root.join(path);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at, bytes).unwrap();
    }
    (parent, root)
}

/// The usual payload: weights, configs, a README, and two files no source packs.
pub(crate) fn standard_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("config.json", br#"{"architectures":["Test"]}"#.to_vec()),
        ("model.safetensors", noise(7, 600_000)),
        ("tokenizer/tokenizer.json", noise(9, 5_000)),
        ("README.md", b"# a test model\n".to_vec()),
        ("cache.db", noise(11, 3_000)),
        (".gitattributes", b"*.bin filter=lfs\n".to_vec()),
    ]
}

/// The packable part of [`standard_files`], which is what gets stored.
pub(crate) const PACKED: [&str; 4] = [
    "README.md",
    "config.json",
    "model.safetensors",
    "tokenizer/tokenizer.json",
];

pub(crate) async fn make_torrent(root: &Path) -> (Bytes, InfoHash) {
    let made = librqbit::create_torrent(
        root,
        CreateTorrentOptions {
            piece_length: Some(PIECE),
            ..Default::default()
        },
        &librqbit::spawn_utils::BlockingSpawner::new(1),
    )
    .await
    .unwrap();
    (made.as_bytes().unwrap(), InfoHash(made.info_hash().0))
}

/// A BitTorrent peer on loopback that has all of `root`.
pub(crate) struct Seeder {
    handle: Arc<ManagedTorrent>,
    pub(crate) addr: SocketAddr,
    _session: Arc<Session>,
}

impl Seeder {
    pub(crate) async fn start(root: &Path, torrent: &Bytes, upload_bps: Option<u32>) -> Self {
        let session = Session::new_with_opts(
            std::env::temp_dir().join("llmman-torrent-test-unused"),
            SessionOptions {
                dht: None,
                persistence: None,
                listen: Some(ListenerOptions {
                    mode: ListenerMode::TcpOnly,
                    listen_addr: ([127, 0, 0, 1], 0).into(),
                    ..Default::default()
                }),
                disable_local_service_discovery: true,
                disable_trackers: true,
                ratelimits: LimitsConfig {
                    upload_bps: upload_bps.and_then(std::num::NonZeroU32::new),
                    download_bps: None,
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let addr = session.listen_addr().expect("the seeder listens");
        let handle = session
            .add_torrent(
                AddTorrent::from_bytes(torrent.clone()),
                Some(AddTorrentOptions {
                    overwrite: true,
                    output_folder: Some(root.to_str().unwrap().to_string()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap()
            .into_handle()
            .unwrap();
        tokio::time::timeout(LIMIT, async {
            while !handle.stats().finished {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the seeder checks its files");
        Self {
            handle,
            addr,
            _session: session,
        }
    }

    fn uploaded(&self) -> u64 {
        self.handle.stats().uploaded_bytes
    }
}

impl Drop for Seeder {
    /// The session's listener task keeps it alive after the last handle goes.
    fn drop(&mut self) {
        self._session.cancellation_token().cancel();
    }
}

fn settings() -> Settings {
    Settings {
        listen: None,
        seed: Duration::ZERO,
        dht: false,
        metadata_timeout: Duration::from_secs(30),
        stall_timeout: Duration::from_secs(30),
    }
}

fn impatient() -> Settings {
    Settings {
        metadata_timeout: Duration::from_millis(200),
        stall_timeout: Duration::from_millis(200),
        ..settings()
    }
}

fn target<'a>(layout: &'a Path, key: &'a str) -> Target<'a> {
    Target {
        layout_dir: layout,
        progress_key: key,
        store_as: None,
        replaces: None,
    }
}

async fn pull_within_limit(reference: &str, target: &Target<'_>) {
    tokio::time::timeout(LIMIT, pull_with(reference, target, settings()))
        .await
        .expect("the pull ends")
        .unwrap();
}

fn assert_not_stored(layout: &Path, reference: &str) {
    assert!(OciStore::open(layout).unwrap().find(reference).is_err());
}

pub(crate) fn magnet(hash: &InfoHash, name: &str, peer: SocketAddr) -> String {
    format!("magnet:?xt=urn:btih:{}&dn={name}&x.pe={peer}", hash.hex())
}

/// What `llmman pull` sends and the daemon resolves: the stored name.
fn resolved(reference: &str) -> String {
    crate::shortnames::resolve(reference).unwrap()
}

fn staging_of(layout: &Path, hash: &InfoHash) -> PathBuf {
    layout
        .join("blobs")
        .join("tmp")
        .join(format!("torrent-{}", hash.hex()))
}

/// `(path, media type, digest, size)` of every layer stored under `reference`.
fn layers(layout: &Path, reference: &str) -> Vec<(String, String, String, u64)> {
    let store = OciStore::open(layout).unwrap();
    let desc = store.find(reference).unwrap();
    let manifest = store.read_manifest(&desc.digest).unwrap();
    let mut layers: Vec<_> = manifest
        .layers
        .iter()
        .map(|l| {
            (
                l.annotations.as_ref().unwrap()[oci::ANNOTATION_FILEPATH].clone(),
                l.media_type.clone(),
                l.digest.clone(),
                l.size,
            )
        })
        .collect();
    layers.sort();
    layers
}

fn sha256_of(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

fn bytes_under(dir: &Path) -> u64 {
    walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

/// What a pull left in `blobs/tmp` besides the lock files, which stay.
fn staging_left(layout: &Path) -> Vec<PathBuf> {
    let tmp = layout.join("blobs").join("tmp");
    let Ok(entries) = std::fs::read_dir(tmp) else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_none_or(|ext| ext != "lock"))
        .collect()
}

/// The files under `dir`, not counting the lock files a pull leaves.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| e.path().extension().is_none_or(|ext| ext != "lock"))
        .map(|e| e.path().to_path_buf())
        .collect()
}

// -- magnet end to end ---------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_magnet_pull_stores_what_a_local_import_of_the_same_files_stores() {
    let files = standard_files();
    let (_keep, root) = model_dir("example-test", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let layout = tempfile::tempdir().unwrap();

    let reference = resolved(&magnet(&hash, "Example Test", seeder.addr));
    assert_eq!(reference, format!("torrent://{}/Example-Test", hash.hex()));
    let key = "torrent-e2e-magnet";
    progress::reset(key, "pulling");
    pull_within_limit(&reference, &target(layout.path(), key)).await;

    // The same files imported from disk, straight through the importer: the
    // dispatcher only takes a leading `/`, which a Windows path lacks.
    let imported = tempfile::tempdir().unwrap();
    let source = root.to_str().unwrap().to_string();
    crate::hf::oci::ensure_layout(imported.path()).unwrap();
    crate::sources::local::pull(&source, &target(imported.path(), "")).unwrap();

    let got = layers(layout.path(), &reference);
    assert_eq!(got, layers(imported.path(), &source));
    let names: Vec<&str> = got.iter().map(|l| l.0.as_str()).collect();
    assert_eq!(names, PACKED);
    for (path, media_type, digest, size) in &got {
        let bytes = &files.iter().find(|(p, _)| p == path).unwrap().1;
        assert_eq!(digest, &sha256_of(bytes), "{path}");
        assert_eq!(*size as usize, bytes.len(), "{path}");
        let expected = crate::sources::classify_file(path);
        assert_eq!(media_type, expected, "{path}");
    }
    // Same manifest, byte for byte, apart from the order the import walked.
    let store = OciStore::open(layout.path()).unwrap();
    let theirs = OciStore::open(imported.path()).unwrap();
    let manifest = store
        .read_manifest(&store.find(&reference).unwrap().digest)
        .unwrap();
    let other = theirs
        .read_manifest(&theirs.find(&source).unwrap().digest)
        .unwrap();
    assert_eq!(manifest.config.digest, other.config.digest);
    assert_eq!(manifest.annotations, other.annotations);

    let packed_bytes: usize = got.iter().map(|l| l.3 as usize).sum();
    let snap = progress::poll(key);
    assert_eq!(snap.total as usize, packed_bytes);
    assert_eq!(snap.completed as usize, packed_bytes);
    progress::done(key);
    assert!(!staging_of(layout.path(), &hash).exists());
    // One copy only: the blobs, plus the small manifest and config.
    let stored = bytes_under(&layout.path().join("blobs"));
    assert!(
        stored < packed_bytes as u64 + 4096,
        "{stored} bytes under blobs for {packed_bytes} of payload"
    );
    assert!(
        staging_left(layout.path()).is_empty(),
        "nothing is left in blobs/tmp"
    );
}

// -- a .torrent file -----------------------------------------------------

/// Peers a pull of `hash` should try, as a magnet link's `x.pe` gives them.
fn know_peer(hash: InfoHash, peer: SocketAddr) {
    reference::remember(&Swarm {
        hash,
        name: None,
        trackers: Vec::new(),
        peers: vec![peer],
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_torrent_file_pull_stores_the_same_layers_under_its_path() {
    let files = standard_files();
    let (_keep, root) = model_dir("from-file", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    know_peer(hash, seeder.addr);
    let place = tempfile::tempdir().unwrap();
    let path = place.path().join("from-file.torrent");
    std::fs::write(&path, &torrent).unwrap();
    let reference = path.to_str().unwrap().to_string();
    assert!(crate::sources::handles(&reference));
    assert!(is_metainfo_path(&reference));

    let layout = tempfile::tempdir().unwrap();
    pull_within_limit(&reference, &target(layout.path(), "torrent-e2e-file")).await;

    let got = layers(layout.path(), &reference);
    let names: Vec<&str> = got.iter().map(|l| l.0.as_str()).collect();
    assert_eq!(names, PACKED);
    for (path, _, digest, _) in &got {
        let bytes = &files.iter().find(|(p, _)| p == path).unwrap().1;
        assert_eq!(digest, &sha256_of(bytes), "{path}");
    }
    assert!(!staging_of(layout.path(), &hash).exists());
}

// -- a second pull ---------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_pull_is_a_cache_hit_with_no_peer_and_no_staging() {
    let files = standard_files();
    let (_keep, root) = model_dir("cached", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let layout = tempfile::tempdir().unwrap();
    let reference = {
        let seeder = Seeder::start(&root, &torrent, None).await;
        let reference = resolved(&magnet(&hash, "cached", seeder.addr));
        pull_with(&reference, &target(layout.path(), ""), settings())
            .await
            .unwrap();
        reference
    };
    // The seeder is gone and the settings would give up at once.
    let started = std::time::Instant::now();
    pull_with(&reference, &target(layout.path(), ""), impatient())
        .await
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(!staging_of(layout.path(), &hash).exists());

    let other = format!("torrent://{}/another-name", hash.hex());
    pull_with(&other, &target(layout.path(), ""), impatient())
        .await
        .unwrap();
    let store = OciStore::open(layout.path()).unwrap();
    assert_eq!(
        store.find(&other).unwrap().digest,
        store.find(&reference).unwrap().digest
    );
    assert!(!staging_of(layout.path(), &hash).exists());

    let bare = format!("torrent://{}", hash.hex());
    crate::sources::pull(&bare, layout.path(), "torrent-bare", None)
        .await
        .unwrap();
    assert_eq!(
        store.find(&bare).unwrap().digest,
        store.find(&reference).unwrap().digest
    );

    // A transfer never trusts the destination layout: it starts empty.
    let staged = Target {
        store_as: Some("registry.example/me/x:v1"),
        ..target(layout.path(), "")
    };
    assert!(!cached(&staged, &reference, &hash, "x").unwrap());
}

// -- resume ----------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_interrupted_pull_continues_without_fetching_verified_pieces_again() {
    let files = standard_files();
    let (_keep, root) = model_dir("resumable", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let layout = tempfile::tempdir().unwrap();

    // A slow seeder, so the first pull can be cut part of the way.
    let slow = Seeder::start(&root, &torrent, Some(150_000)).await;
    let reference = resolved(&magnet(&hash, "resumable", slow.addr));
    let key = "torrent-resume";
    progress::reset(key, "pulling");
    let layout_path = layout.path().to_path_buf();
    let first = {
        let reference = reference.clone();
        tokio::spawn(
            async move { pull_with(&reference, &target(&layout_path, key), settings()).await },
        )
    };
    let wanted: i64 = files
        .iter()
        .filter(|(p, _)| PACKED.contains(p))
        .map(|(_, b)| b.len() as i64)
        .sum();
    let cut_at = wanted * 2 / 5;
    tokio::time::timeout(LIMIT, async {
        while progress::poll(key).completed < cut_at {
            assert!(!first.is_finished(), "the pull ended before it was cut");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the pull makes progress");
    first.abort();
    let _ = first.await;
    let verified = progress::poll(key).completed;
    progress::done(key);
    drop(slow);
    tokio::time::sleep(Duration::from_millis(300)).await;

    let staging = staging_of(layout.path(), &hash);
    assert!(
        staging.join("data").join("model.safetensors").exists(),
        "the staged files stay for the next pull"
    );
    assert!(staging.join("metainfo.torrent").exists());
    assert_not_stored(layout.path(), &reference);

    // A fresh seeder: how much of the payload it has to send shows what was kept.
    let fast = Seeder::start(&root, &torrent, None).await;
    know_peer(hash, fast.addr);
    pull_with(&reference, &target(layout.path(), ""), settings())
        .await
        .unwrap();
    let sent = fast.uploaded() as i64;
    let total_selected = wanted;
    assert!(
        sent <= total_selected - verified + 4 * i64::from(PIECE),
        "the second pull fetched {sent} bytes after {verified} of {total_selected} were verified"
    );
    assert!(
        sent < total_selected - verified / 2,
        "{sent} bytes sent: verified pieces were fetched again"
    );
    let got = layers(layout.path(), &reference);
    let weights = got.iter().find(|l| l.0 == "model.safetensors").unwrap();
    assert_eq!(weights.2, sha256_of(&files[1].1));
    assert!(!staging.exists());
}

// -- peers are not trusted -------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn data_that_fails_its_piece_hash_is_never_stored() {
    let files = standard_files();
    let (_keep, root) = model_dir("tampered", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    // The files change after the seeder checked them, so it sends bytes that
    // fail the torrent's piece hashes.
    let weights = root.join("model.safetensors");
    let mut bytes = std::fs::read(&weights).unwrap();
    for b in &mut bytes[200_000..300_000] {
        *b ^= 0xff;
    }
    std::fs::write(&weights, bytes).unwrap();

    let layout = tempfile::tempdir().unwrap();
    let reference = resolved(&magnet(&hash, "tampered", seeder.addr));
    let impatient = Settings {
        stall_timeout: Duration::from_secs(6),
        ..settings()
    };
    let err = tokio::time::timeout(
        LIMIT,
        pull_with(&reference, &target(layout.path(), ""), impatient),
    )
    .await
    .expect("the pull ends")
    .unwrap_err();
    assert!(format!("{err:#}").contains("no data"), "{err:#}");
    assert_not_stored(layout.path(), &reference);
    assert!(
        files_under(&layout.path().join("blobs").join("sha256"))
            .iter()
            .all(|f| f.metadata().unwrap().len() < 1000),
        "no payload blob was stored"
    );
}

// -- metainfo is not trusted -----------------------------------------------

fn bstr(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend(format!("{}:", bytes.len()).as_bytes());
    out.extend(bytes);
}

struct Listed {
    path: Vec<&'static str>,
    len: u64,
    attr: Option<&'static str>,
    link: Option<Vec<&'static str>>,
}

fn listed(path: &[&'static str]) -> Listed {
    Listed {
        path: path.to_vec(),
        len: 100,
        attr: None,
        link: None,
    }
}

/// A `.torrent` with exactly the file list, piece length and pieces given.
fn hostile_torrent(
    name: &str,
    files: &[Listed],
    piece_length: u32,
    pieces: Option<Vec<u8>>,
) -> Vec<u8> {
    let total = files.iter().fold(0u64, |sum, f| sum.wrapping_add(f.len));
    let pieces = pieces
        .unwrap_or_else(|| vec![0u8; 20 * total.div_ceil(u64::from(piece_length.max(1))) as usize]);
    let mut info = b"d5:filesl".to_vec();
    for f in files {
        info.push(b'd');
        if let Some(attr) = f.attr {
            info.extend(b"4:attr");
            bstr(&mut info, attr.as_bytes());
        }
        info.extend(format!("6:lengthi{}e4:pathl", f.len).as_bytes());
        for part in &f.path {
            bstr(&mut info, part.as_bytes());
        }
        info.push(b'e');
        if let Some(link) = &f.link {
            info.extend(b"12:symlink pathl");
            for part in link {
                bstr(&mut info, part.as_bytes());
            }
            info.push(b'e');
        }
        info.push(b'e');
    }
    info.extend(b"e4:name");
    bstr(&mut info, name.as_bytes());
    info.extend(format!("12:piece lengthi{piece_length}e6:pieces").as_bytes());
    bstr(&mut info, &pieces);
    info.push(b'e');
    let mut out = b"d4:info".to_vec();
    out.extend(info);
    out.push(b'e');
    out
}

/// Pulling `torrent` from a file fails, and leaves nothing behind.
async fn assert_refused(torrent: Vec<u8>, what: &str) -> String {
    let place = tempfile::tempdir().unwrap();
    let path = place.path().join("hostile.torrent");
    std::fs::write(&path, torrent).unwrap();
    let layout = tempfile::tempdir().unwrap();
    let err = tokio::time::timeout(
        Duration::from_secs(20),
        pull_with(
            path.to_str().unwrap(),
            &target(layout.path(), ""),
            impatient(),
        ),
    )
    .await
    .unwrap_or_else(|_| panic!("{what}: the pull hangs"))
    .expect_err(what);
    assert!(
        staging_left(layout.path()).is_empty(),
        "{what}: staging left behind"
    );
    assert!(
        files_under(&layout.path().join("manifests-v2")).is_empty(),
        "{what}: a manifest was written"
    );
    assert!(
        files_under(&layout.path().join("blobs")).is_empty(),
        "{what}: a blob was written"
    );
    format!("{err:#}")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_torrent_with_an_unsafe_path_is_refused_whole_before_anything_is_written() {
    let model = || listed(&["model.safetensors"]);
    let cases: Vec<(&str, Vec<Listed>)> = vec![
        (
            "parent directory",
            vec![model(), listed(&["..", "evil.json"])],
        ),
        (
            "nested parent",
            vec![model(), listed(&["a", "..", "..", "evil.json"])],
        ),
        (
            "absolute path",
            vec![model(), listed(&["", "etc", "passwd"])],
        ),
        ("drive letter", vec![model(), listed(&["C:", "evil.json"])]),
        ("backslashes", vec![model(), listed(&["a\\..\\evil.json"])]),
        ("reserved name", vec![model(), listed(&["NUL.json"])]),
        (
            "reserved directory",
            vec![model(), listed(&["aux", "x.json"])],
        ),
        ("colon stream", vec![model(), listed(&["config.json:evil"])]),
        (
            "control character",
            vec![model(), listed(&["bad\u{1}.json"])],
        ),
        ("trailing dot", vec![model(), listed(&["config.json."])]),
        ("duplicate", vec![model(), listed(&["model.safetensors"])]),
        (
            "case duplicate",
            vec![model(), listed(&["MODEL.safetensors"])],
        ),
        (
            "symlink attribute",
            vec![
                model(),
                Listed {
                    attr: Some("l"),
                    ..listed(&["link.json"])
                },
            ],
        ),
        (
            "symlink path",
            vec![
                model(),
                Listed {
                    link: Some(vec!["..", "..", "etc", "passwd"]),
                    ..listed(&["link.json"])
                },
            ],
        ),
    ];
    for (what, entries) in cases {
        let err = assert_refused(hostile_torrent("hostile", &entries, PIECE, None), what).await;
        assert!(!err.is_empty(), "{what}");
    }
    // The ones the BitTorrent library does not refuse itself say why.
    let err = assert_refused(
        hostile_torrent(
            "h",
            &[listed(&["model.safetensors"]), listed(&["NUL.json"])],
            PIECE,
            None,
        ),
        "reserved",
    )
    .await;
    assert!(err.contains("reserved name"), "{err}");
    let err = assert_refused(
        hostile_torrent(
            "h",
            &[
                listed(&["model.safetensors"]),
                Listed {
                    attr: Some("l"),
                    ..listed(&["l.json"])
                },
            ],
            PIECE,
            None,
        ),
        "link",
    )
    .await;
    assert!(err.contains("symbolic link"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_torrent_with_numbers_that_do_not_add_up_is_refused_without_a_panic() {
    let one = [listed(&["model.safetensors"])];
    // a zero piece length divides by zero inside the library
    assert_refused(
        hostile_torrent("z", &one, 0, Some(vec![0; 20])),
        "zero piece length",
    )
    .await;
    assert_refused(
        hostile_torrent("z", &one, u32::MAX, Some(vec![0; 20])),
        "huge pieces",
    )
    .await;
    assert_refused(
        hostile_torrent("z", &one, 16, Some(vec![0; 20])),
        "short pieces",
    )
    .await;
    assert_refused(
        hostile_torrent("z", &one, PIECE, Some(vec![0; 60])),
        "long pieces",
    )
    .await;
    assert_refused(
        hostile_torrent("z", &one, PIECE, Some(vec![0; 21])),
        "ragged pieces",
    )
    .await;
    let overflow = [
        Listed {
            len: u64::MAX - 5,
            ..listed(&["a.safetensors"])
        },
        Listed {
            len: 100,
            ..listed(&["b.safetensors"])
        },
    ];
    assert_refused(
        hostile_torrent("z", &overflow, PIECE, Some(vec![0; 20])),
        "overflow",
    )
    .await;
    // 2^32 chunks, which the library counts in a u32
    let huge = [Listed {
        len: 64 << 40,
        ..listed(&["a.safetensors"])
    }];
    let err = assert_refused(hostile_torrent("z", &huge, 256 << 20, None), "chunk count").await;
    assert!(err.contains("chunks"), "{err}");
    assert_refused(b"not bencode".to_vec(), "garbage").await;
    assert_refused(Vec::new(), "empty").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_torrent_with_too_many_files_or_too_large_a_file_is_refused() {
    let many: Vec<Listed> = (0..=files::MAX_FILES)
        .map(|i| Listed {
            path: vec![Box::leak(format!("f{i}.json").into_boxed_str())],
            len: 1,
            attr: None,
            link: None,
        })
        .collect();
    let err = assert_refused(hostile_torrent("many", &many, PIECE, None), "too many").await;
    assert!(err.contains("at most"), "{err}");

    let place = tempfile::tempdir().unwrap();
    let path = place.path().join("huge.torrent");
    std::fs::write(&path, vec![b'x'; files::MAX_METAINFO_BYTES + 1]).unwrap();
    let err = read_metainfo_source(&Metainfo::Path(path.to_str().unwrap().into()))
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("larger than"), "{err:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_torrent_with_nothing_worth_packing_is_refused() {
    let only_junk = [listed(&["cache.db"]), listed(&["notes.bin.tmp"])];
    let err = assert_refused(hostile_torrent("junk", &only_junk, PIECE, None), "junk").await;
    assert!(err.contains("no model files"), "{err}");
}

// -- a .torrent over https -----------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_torrent_url_is_fetched_with_a_size_limit_and_its_errors_are_clear() {
    use axum::http::{header, StatusCode};
    use axum::routing::get;

    let (_keep, root) = model_dir("served", &standard_files());
    let (torrent, hash) = make_torrent(&root).await;
    let body = torrent.to_vec();
    let app = axum::Router::new()
        .route(
            "/ok.torrent",
            get(move || {
                let body = body.clone();
                async move { ([(header::CONTENT_TYPE, "application/x-bittorrent")], body) }
            }),
        )
        .route("/missing.torrent", get(|| async { StatusCode::NOT_FOUND }))
        .route(
            "/hop.torrent",
            get(|| async { axum::response::Redirect::temporary("/ok.torrent") }),
        )
        .route(
            "/huge.torrent",
            get(|| async { vec![0u8; files::MAX_METAINFO_BYTES + 1024] }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let meta = read_metainfo_source(&Metainfo::Url(format!("{base}/ok.torrent")))
        .await
        .unwrap();
    assert_eq!(meta.hash, hash);
    assert_eq!(meta.name, "served");
    let err = read_metainfo_source(&Metainfo::Url(format!("{base}/missing.torrent")))
        .await
        .unwrap_err();
    assert!(crate::storage::oci::is_source_not_found(&err), "{err:#}");
    // A redirect to a URL that is not https is refused, not followed.
    let err = read_metainfo_source(&Metainfo::Url(format!("{base}/hop.torrent")))
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("not https"), "{err:#}");
    let err = read_metainfo_source(&Metainfo::Url(format!("{base}/huge.torrent")))
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("larger than"), "{err:#}");
}

#[tokio::test(flavor = "multi_thread")]
async fn each_pull_of_a_torrent_url_fetches_with_its_own_credentials() {
    use axum::extract::Query;
    use axum::http::StatusCode;
    use axum::routing::get;
    use std::collections::HashMap;

    let (_keep, root) = model_dir("signed", &standard_files());
    let (torrent, hash) = make_torrent(&root).await;
    let body = torrent.to_vec();
    let app = axum::Router::new().route(
        "/m.torrent",
        get(move |Query(query): Query<HashMap<String, String>>| {
            let body = body.clone();
            async move {
                match query.get("sig").map(String::as_str) {
                    Some("valid") => Ok(body),
                    _ => Err(StatusCode::FORBIDDEN),
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let shown = format!("http://{}/m.torrent", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let pull = |sig: &'static str| {
        let fetch = reference::Fetch {
            shown: shown.clone(),
            url: format!("{shown}?sig={sig}"),
        };
        let source = Metainfo::Url(shown.clone());
        reference::Fetch::scope(
            Some(fetch),
            async move { read_metainfo_source(&source).await },
        )
    };
    let (valid, expired) = tokio::join!(pull("valid"), pull("expired"));
    assert_eq!(valid.unwrap().hash, hash);
    let err = format!("{:#}", expired.unwrap_err());
    assert!(err.contains("403"), "{err}");
    assert!(!err.contains("expired"), "{err}");
}

// -- policy ----------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn by_default_nothing_listens_and_nothing_is_shared_afterwards() {
    let defaults = Settings::from_policy(crate::config::TorrentPolicy::default());
    assert_eq!(defaults.listen, None);
    assert!(defaults.seed.is_zero());
    let quiet = swarm::Client::start(Settings {
        dht: false,
        ..defaults.clone()
    })
    .await
    .unwrap();
    assert_eq!(quiet.listen_addr(), None, "no inbound port by default");
    quiet.stop().await;

    let open = swarm::Client::start(Settings {
        listen: Some(0),
        dht: false,
        ..defaults
    })
    .await
    .unwrap();
    assert!(open.listen_addr().is_some_and(|a| a.port() != 0));
    open.stop().await;
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Every status `key` shows until `pull` ends, in order, without repeats.
async fn statuses_until_done(
    key: &str,
    pull: &mut tokio::task::JoinHandle<Result<()>>,
) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    while !pull.is_finished() {
        let status = progress::poll(key).status;
        if seen.last() != Some(&status) {
            seen.push(status);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    seen
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn by_default_nothing_is_shared_once_the_download_ends() {
    let (_keep, root) = model_dir("not-sharing", &standard_files());
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let reference = resolved(&magnet(&hash, "not-sharing", seeder.addr));
    let layout = tempfile::tempdir().unwrap();
    let key = "torrent-not-sharing";
    progress::reset(key, "pulling");
    let layout_path = layout.path().to_path_buf();
    let mut pull =
        tokio::spawn(
            async move { pull_with(&reference, &target(&layout_path, key), settings()).await },
        );
    let statuses = statuses_until_done(key, &mut pull).await;
    pull.await.unwrap().unwrap();
    progress::done(key);
    assert!(
        statuses.iter().all(|s| s != "seeding"),
        "never shares by default: {statuses:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn with_listen_and_seed_set_a_third_peer_can_fetch_from_the_pull_before_it_ends() {
    let files = standard_files();
    let (_keep, root) = model_dir("sharing", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let reference = resolved(&magnet(&hash, "sharing", seeder.addr));
    let layout = tempfile::tempdir().unwrap();
    let key = "torrent-sharing";
    progress::reset(key, "pulling");
    let port = free_port();
    let layout_path = layout.path().to_path_buf();
    let mut pull = tokio::spawn(async move {
        pull_with(
            &reference,
            &target(&layout_path, key),
            Settings {
                listen: Some(port),
                seed: Duration::from_secs(60),
                ..settings()
            },
        )
        .await
    });
    tokio::time::timeout(LIMIT, async {
        while progress::poll(key).status != "seeding" {
            assert!(!pull.is_finished(), "the pull ended before it shared");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the pull reaches its sharing time");

    // A peer that knows only the pull: the original seeder is not told of.
    let meta = swarm::read_metainfo(torrent.clone(), "").unwrap();
    let wanted: Vec<usize> = files::plan(&meta.entries)
        .unwrap()
        .files
        .iter()
        .map(|(i, _, _)| *i)
        .collect();
    let there = tempfile::tempdir().unwrap();
    let leecher = Session::new_with_opts(
        there.path().to_path_buf(),
        SessionOptions {
            dht: None,
            persistence: None,
            disable_local_service_discovery: true,
            disable_trackers: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let handle = leecher
        .add_torrent(
            AddTorrent::from_bytes(torrent.clone()),
            Some(AddTorrentOptions {
                overwrite: true,
                only_files: Some(wanted),
                output_folder: Some(there.path().to_str().unwrap().to_string()),
                initial_peers: Some(vec![SocketAddr::from(([127, 0, 0, 1], port))]),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_handle()
        .unwrap();
    tokio::time::timeout(LIMIT, handle.wait_until_completed())
        .await
        .expect("the third peer finishes")
        .unwrap();
    let weights = std::fs::read(there.path().join("model.safetensors")).unwrap();
    assert_eq!(weights, files[1].1, "what the pull shared is the real file");
    assert!(seeder.uploaded() > 0);
    pull.abort();
    let _ = (&mut pull).await;
    progress::done(key);
}

// -- what a stored torrent is, to the rest of llmman ------------------------------

/// Two shards of a split GGUF, plus a config: small enough for one piece each.
fn split_gguf_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "model-00001-of-00002.gguf",
            crate::gguf::test_split_gguf_bytes(0, 2),
        ),
        (
            "model-00002-of-00002.gguf",
            crate::gguf::test_split_gguf_bytes(1, 2),
        ),
        ("config.json", b"{}".to_vec()),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pulled_torrent_lists_resolves_verifies_and_is_removed_like_any_model() {
    use crate::modelpack::{resolve_model, ModelPath};
    use crate::storage::gc;

    let (_keep, root) = model_dir("split-model", &split_gguf_files());
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let layout = tempfile::tempdir().unwrap();
    let reference = resolved(&magnet(&hash, "split-model", seeder.addr));
    pull_with(&reference, &target(layout.path(), ""), settings())
        .await
        .unwrap();

    let store = OciStore::open(layout.path()).unwrap();
    let listed: Vec<String> = store
        .list()
        .unwrap()
        .into_iter()
        .map(|i| i.reference)
        .collect();
    assert_eq!(listed, std::slice::from_ref(&reference));
    // run / serve: the model resolves to its first shard
    let cache = tempfile::tempdir().unwrap();
    match resolve_model(layout.path(), cache.path(), &reference).unwrap() {
        ModelPath::Gguf(path, None) => {
            assert!(path.to_string_lossy().contains("model-00001-of-00002.gguf"));
            assert!(path.is_file());
            crate::scan::scan_path(&path, "torrent", &[], &Default::default()).unwrap();
        }
        _ => panic!("expected the split GGUF model"),
    }
    let desc = store.find(&reference).unwrap();
    let notices =
        crate::verify::verify_layers(crate::verify::Mode::Enforce, &store, &reference, &desc)
            .unwrap();
    assert!(notices.is_empty(), "{notices:?}");
    let manifest = store.read_manifest(&desc.digest).unwrap();
    crate::modelpack::validate_stored_gguf_splits(layout.path(), &manifest).unwrap();
    crate::storage::repair::repair_store(layout.path()).unwrap();
    let swept = gc::sweep(&store, cache.path()).unwrap();
    assert_eq!(swept.0.count, 0, "{:?}", swept.0.count);
    assert!(oci::check_cached(layout.path(), &reference, None).unwrap());
    let before = gc::held_by_manifests(&store).unwrap();
    store.remove(&reference).unwrap();
    gc::reclaim_removed(&store, cache.path(), &before, &[]).unwrap();
    assert!(files_under(&layout.path().join("blobs").join("sha256")).is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_incomplete_split_gguf_is_refused_as_it_is_for_other_sources() {
    let mut files = split_gguf_files();
    files.remove(1);
    let (_keep, root) = model_dir("half-split", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let layout = tempfile::tempdir().unwrap();
    let reference = resolved(&magnet(&hash, "half-split", seeder.addr));
    let err = pull_with(&reference, &target(layout.path(), ""), settings())
        .await
        .unwrap_err();
    assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");
    assert_not_stored(layout.path(), &reference);
}

// -- reference classification ---------------------------------------------------------

#[tokio::test]
async fn every_entry_point_classifies_torrent_references_as_sources() {
    use crate::hf::{classify, ClassifiedRef};
    use crate::shortnames::{resolve, validate_reference};

    let hash = "0123456789abcdef0123456789abcdef01234567";
    let magnet = format!(
        "magnet:?xt=urn:btih:{hash}&dn=example-model&tr=udp%3A%2F%2Ftracker.example%3A1337%2Fannounce"
    );
    let stored = format!("torrent://{hash}/example-model");
    // The CLI validates what was typed; the daemon, `run` and `serve` resolve it.
    validate_reference(&magnet).unwrap();
    assert_eq!(resolve(&magnet).unwrap(), stored);
    assert_eq!(resolve(&stored).unwrap(), stored, "resolving is idempotent");
    assert_eq!(
        resolve(&format!(
            "magnet:?xt=urn:btih:{}",
            "AERUKZ4JVPG66AJDIVTYTK6N54ASGRLH"
        ))
        .unwrap(),
        format!("torrent://{hash}")
    );
    // The stored name is a plain reference everywhere: no tag is added.
    assert_eq!(crate::storage::default_tag(&stored), stored);

    for (typed, kept) in [
        (stored.as_str(), stored.as_str()),
        (magnet.as_str(), magnet.as_str()),
        (
            "https://models.example/m/example.torrent",
            "https://models.example/m/example.torrent",
        ),
        (
            "https://models.example/m/example.torrent?token=1",
            "https://models.example/m/example.torrent?token=1",
        ),
        (
            "/srv/torrents/example.torrent",
            "/srv/torrents/example.torrent",
        ),
    ] {
        assert!(crate::sources::handles(typed), "{typed}");
        assert!(!crate::verify::is_registry_reference(typed), "{typed}");
        match classify(typed).await {
            ClassifiedRef::Source(reference) => assert_eq!(reference, kept),
            _ => panic!("{typed} is not a source"),
        }
        let again = resolve(typed).unwrap();
        assert_eq!(resolve(&again).unwrap(), again, "{typed}");
    }
    assert_eq!(
        resolve("https://models.example/m/example.torrent").unwrap(),
        "https://models.example/m/example.torrent"
    );
    // The name a pulled model is stored, listed and logged under has no credentials.
    for typed in [
        "https://models.example/m/example.torrent?token=1",
        "https://user:pass@models.example/m/example.torrent#top",
    ] {
        assert_eq!(
            resolve(typed).unwrap(),
            "https://models.example/m/example.torrent",
            "{typed}"
        );
    }

    // Refused with a reason, before any network.
    for (bad, why) in [
        ("magnet:?dn=nothing", "no info hash"),
        ("magnet:?xt=urn:btih:zzz", "40 hex"),
        (
            "magnet:?xt=urn:btmh:1220aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "v2",
        ),
        ("http://models.example/example.torrent", "https"),
        ("torrent://nothash", "40 hex"),
    ] {
        let err = validate_reference(bad).unwrap_err().to_string();
        assert!(err.contains(why), "{bad}: {err}");
        assert!(resolve(bad).is_err(), "{bad}");
    }

    // What it must not claim.
    for other in [
        "https://models.example/model.gguf",
        "https://models.example/example.torrent.txt",
        "magnet",
        "hf://owner/repo",
        "owner/repo",
        "docker.io/ai/gemma4:latest",
        "s3://bucket/model.torrent",
        "/srv/models/dir",
    ] {
        assert!(!is_ref(other), "{other}");
    }
    assert!(!crate::sources::handles(
        "https://models.example/model.gguf"
    ));
    assert!(!crate::sources::handles("owner/repo"));
}

#[test]
fn an_error_about_a_magnet_link_does_not_repeat_its_trackers() {
    let secret = "magnet:?xt=urn:btih:nothash&tr=https%3A%2F%2Ftracker.example%2Fannounce%3Fpasskey%3Dhunter2";
    let err = crate::shortnames::validate_reference(secret)
        .unwrap_err()
        .to_string();
    assert!(
        !err.contains("hunter2") && !err.contains("passkey"),
        "{err}"
    );
    let err = crate::shortnames::validate_reference(
        "http://alice:hunter2@models.example/m.torrent?token=hunter3",
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("https only"), "{err}");
    assert!(!err.contains("alice") && !err.contains("hunter"), "{err}");
}

// -- a real swarm, by hand ----------------------------------------------------------

/// `LLMMAN_TORRENT_LIVE_MAGNET=<magnet link> cargo test --lib live_metadata -- --ignored --nocapture`
///
/// Fetches only the metadata of one magnet link from the real network and
/// prints the file list and what llmman would store. Needs peers, so it is ignored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the internet and a live swarm: set LLMMAN_TORRENT_LIVE_MAGNET"]
async fn live_metadata() {
    let Ok(link) = std::env::var("LLMMAN_TORRENT_LIVE_MAGNET") else {
        panic!("set LLMMAN_TORRENT_LIVE_MAGNET to a magnet link");
    };
    let Some(Parsed::Swarm(swarm)) = reference::parse(&link).unwrap() else {
        panic!("not a magnet link");
    };
    let mut live = Settings::from_policy(crate::config::TorrentPolicy::default());
    if let Ok(secs) = std::env::var("LLMMAN_TORRENT_LIVE_SECONDS") {
        live.metadata_timeout = Duration::from_secs(secs.parse().unwrap());
    }
    if std::env::var("LLMMAN_TORRENT_LIVE_DHT").as_deref() == Ok("off") {
        live.dht = false;
    }
    println!(
        "info hash {}; {} tracker(s) from the link; DHT {}",
        swarm.hash.hex(),
        swarm.trackers.len(),
        if live.dht { "on" } else { "off" }
    );
    let started = std::time::Instant::now();
    let client = swarm::Client::start(live).await.unwrap();
    let meta = client.resolve(&swarm).await;
    client.stop().await;
    let meta = meta.unwrap();
    println!("metadata after {:.1}s", started.elapsed().as_secs_f32());
    println!("name {:?}", meta.name);
    println!("piece length {} bytes", meta.piece_length);
    println!("total {} bytes, private={}", meta.total_bytes, meta.private);
    println!("{} entries:", meta.entries.len());
    for e in &meta.entries {
        println!(
            "  {:>16}  {}{}{}",
            e.len,
            e.components.join("/"),
            if e.padding { "  [padding]" } else { "" },
            if e.symlink { "  [symlink]" } else { "" }
        );
    }
    match files::plan(&meta.entries) {
        Ok(plan) => {
            println!(
                "llmman would store {} files, {} bytes:",
                plan.files.len(),
                plan.bytes
            );
            for (_, path, len) in &plan.files {
                println!(
                    "  {len:>16}  {path}  {}",
                    crate::sources::classify_file(path)
                );
            }
        }
        Err(e) => println!("llmman would refuse this torrent: {e:#}"),
    }
}

/// A Mistral native release's file list (stand-in contents) through the same
/// selection and packing a pull uses.
#[tokio::test(flavor = "multi_thread")]
async fn a_mistral_native_release_is_stored_as_a_safetensors_pack_without_its_nfo() {
    use crate::modelpack::{resolve_model, stored_format, ModelFormat, ModelPath};

    let names = [
        "example-model.nfo",
        "consolidated-00001-of-00004.safetensors",
        "consolidated-00002-of-00004.safetensors",
        "consolidated-00003-of-00004.safetensors",
        "consolidated-00004-of-00004.safetensors",
        "consolidated.safetensors.index.json",
        "params.json",
        "tekken.json",
    ];
    let entries: Vec<files::Entry> = names
        .iter()
        .map(|n| files::Entry {
            components: vec![n.to_string()],
            len: 8,
            padding: false,
            symlink: false,
        })
        .collect();
    let plan = files::plan(&entries).unwrap();
    let kept: Vec<&str> = plan.files.iter().map(|(_, p, _)| p.as_str()).collect();
    assert_eq!(kept, &names[1..], "only the .nfo is left out");

    let stage = tempfile::tempdir().unwrap();
    let layout = tempfile::tempdir().unwrap();
    oci::ensure_layout(layout.path()).unwrap();
    let packed: Vec<PackFile> = plan
        .files
        .iter()
        .map(|(_, rel, _)| {
            let path = stage.path().join(rel);
            std::fs::write(&path, format!("{rel:.8}")).unwrap();
            PackFile {
                local_path: path,
                relative_path: rel.clone(),
                owned: true,
                stored: None,
                hashed: None,
            }
        })
        .collect();
    pack_as_model_pack(
        &target(layout.path(), ""),
        "torrent://x/real",
        "real",
        packed,
        String::new(),
    )
    .unwrap();
    let got = layers(layout.path(), "torrent://x/real");
    let types: Vec<(&str, &str)> = got.iter().map(|l| (l.0.as_str(), l.1.as_str())).collect();
    for (path, media_type) in &types {
        let weight = path.ends_with(".safetensors");
        assert_eq!(
            *media_type,
            if weight {
                oci::MEDIA_TYPE_MODEL_WEIGHT_RAW
            } else {
                oci::MEDIA_TYPE_MODEL_WEIGHT_CONFIG_RAW
            },
            "{path}"
        );
    }
    assert_eq!(
        stored_format(layout.path(), "torrent://x/real").unwrap(),
        ModelFormat::SafeTensors
    );
    let cache = tempfile::tempdir().unwrap();
    match resolve_model(layout.path(), cache.path(), "torrent://x/real") {
        Ok(ModelPath::SafeTensors(dir)) => {
            assert!(dir.join("params.json").is_file());
            assert!(dir.join("tekken.json").is_file());
            assert!(
                !dir.join("config.json").exists(),
                "the release has no config.json"
            );
            assert!(crate::modelpack::mistral::dir_is_native_layout(&dir));
        }
        Ok(_) => panic!("a safetensors pack resolves to a directory"),
        Err(e) => panic!("{e:#}"),
    }
}

/// A Mistral native release pulled over BitTorrent is recognised as that layout,
/// like a local import of the same files.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_torrent_pulled_pack_in_the_mistral_native_layout_is_recognised_like_an_imported_one() {
    use crate::modelpack::mistral::{self, testing};
    use crate::modelpack::{resolve_model, ModelPath};

    let files = testing::files();
    let (_keep, root) = model_dir("example-model", &files);
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let layout = tempfile::tempdir().unwrap();
    let reference = resolved(&magnet(&hash, "example-model", seeder.addr));
    let key = "torrent-native-layout";
    progress::reset(key, "pulling");
    pull_within_limit(&reference, &target(layout.path(), key)).await;
    progress::done(key);

    let imported = testing::Imported::new(&files);
    let cache = tempfile::tempdir().unwrap();
    let pulled = resolve_model(layout.path(), cache.path(), &reference).unwrap();
    assert!(matches!(pulled, ModelPath::SafeTensors(_)));
    assert!(pulled.is_mistral_native());
    assert!(imported.resolve().is_mistral_native());
    assert!(crate::modelpack::stored_is_mistral_native(
        layout.path(),
        &reference
    ));
    let listing = |dir: &Path| {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    };
    assert_eq!(listing(pulled.path()), listing(&imported.dir()));
    assert_eq!(
        mistral::dir_mtp_depth(pulled.path()),
        mistral::dir_mtp_depth(&imported.dir())
    );
}

/// `LLMMAN_TORRENT_LIVE_MAGNET=<link> LLMMAN_TORRENT_LIVE_SUFFIX=.srt cargo test --lib live_download -- --ignored --nocapture`
///
/// Real swarm, throwaway layout: downloads only the files ending in the suffix
/// (the piece hashes check every byte) and stores them as a pull does, which
/// shows the rest of the pipeline for a torrent with nothing llmman packs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the internet and a live swarm: set LLMMAN_TORRENT_LIVE_MAGNET"]
async fn live_download() {
    let link = std::env::var("LLMMAN_TORRENT_LIVE_MAGNET").expect("a magnet link");
    let suffix = std::env::var("LLMMAN_TORRENT_LIVE_SUFFIX").expect("a file name suffix");
    let Some(Parsed::Swarm(swarm)) = reference::parse(&link).unwrap() else {
        panic!("not a magnet link");
    };
    let started = std::time::Instant::now();
    let client = swarm::Client::start(Settings::from_policy(
        crate::config::TorrentPolicy::default(),
    ))
    .await
    .unwrap();
    let meta = client.resolve(&swarm).await.unwrap();
    println!(
        "{:?}: {} entries, {} bytes, metadata after {:.1}s",
        meta.name,
        meta.entries.len(),
        meta.total_bytes,
        started.elapsed().as_secs_f32()
    );
    files::check(&meta.entries).unwrap();
    let chosen: Vec<(usize, &files::Entry)> = meta
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.padding && e.components.last().is_some_and(|n| n.ends_with(&suffix)))
        .collect();
    assert!(!chosen.is_empty(), "no file ends in {suffix}");
    let only: Vec<usize> = chosen.iter().map(|(i, _)| *i).collect();
    let bytes: u64 = chosen.iter().map(|(_, e)| e.len).sum();
    let layout = tempfile::tempdir().unwrap();
    let staging = layout.path().join("blobs").join("tmp").join("data");
    let key = "live-download";
    progress::reset(key, "pulling");
    let downloading = std::time::Instant::now();
    client
        .download(&meta, &only, bytes, &staging, &swarm, key)
        .await
        .unwrap();
    client.stop().await;
    println!(
        "downloaded {} files, {bytes} bytes in {:.1}s",
        chosen.len(),
        downloading.elapsed().as_secs_f32()
    );
    oci::ensure_layout(layout.path()).unwrap();
    let packed: Vec<PackFile> = chosen
        .iter()
        .map(|(_, e)| {
            let rel = e.components.join("/");
            let local_path = e.components.iter().fold(staging.clone(), |p, c| p.join(c));
            assert_eq!(
                std::fs::metadata(&local_path).unwrap().len(),
                e.len,
                "{rel}"
            );
            PackFile {
                local_path,
                relative_path: rel,
                owned: true,
                stored: None,
                hashed: None,
            }
        })
        .collect();
    let name = reference::canonical(&swarm);
    pack_as_model_pack(
        &target(layout.path(), ""),
        &name,
        &meta.name,
        packed,
        String::new(),
    )
    .unwrap();
    assert!(oci::check_cached(layout.path(), &name, None).unwrap());
    for (path, media_type, digest, size) in layers(layout.path(), &name) {
        println!("stored {size:>10}  {digest}  {media_type}  {path}");
    }
    let snap = progress::poll(key);
    println!("progress {}/{}", snap.completed, snap.total);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transfer_stores_the_model_under_its_destination_name_and_trusts_no_cache() {
    let (_keep, root) = model_dir("transferred", &standard_files());
    let (torrent, hash) = make_torrent(&root).await;
    let seeder = Seeder::start(&root, &torrent, None).await;
    let reference = resolved(&magnet(&hash, "transferred", seeder.addr));
    let layout = tempfile::tempdir().unwrap();
    // The destination layout starts out holding the same torrent under its own name.
    pull_with(&reference, &target(layout.path(), ""), settings())
        .await
        .unwrap();
    let destination = "registry.example/me/transferred:v1";
    let staged = Target {
        store_as: Some(destination),
        ..target(layout.path(), "")
    };
    // It is fetched again, because a transfer's staging layout is never a cache.
    let before = seeder.uploaded();
    pull_with(&reference, &staged, settings()).await.unwrap();
    assert!(
        seeder.uploaded() > before,
        "the second pull used the network"
    );
    assert_eq!(
        layers(layout.path(), destination),
        layers(layout.path(), &reference)
    );
}

#[test]
fn staging_from_an_earlier_pull_survives_a_pull_that_fails_early() {
    let layout = tempfile::tempdir().unwrap();
    let hash = InfoHash([7; 20]);
    let dir = staging_of(layout.path(), &hash);
    std::fs::create_dir_all(dir.join("data")).unwrap();
    std::fs::write(dir.join("data").join("w.bin"), b"kept").unwrap();
    drop(Staging::open(layout.path(), &hash).unwrap());
    assert!(dir.join("data").join("w.bin").exists());

    let fresh = InfoHash([8; 20]);
    let created = staging_of(layout.path(), &fresh);
    std::fs::create_dir_all(&created).unwrap();
    drop(Staging::open(layout.path(), &fresh).unwrap());
    assert!(!created.exists(), "an empty directory is cleaned up");
}

#[cfg(unix)]
#[test]
fn the_saved_metainfo_is_readable_only_by_its_owner() {
    use std::os::unix::fs::PermissionsExt as _;
    let layout = tempfile::tempdir().unwrap();
    let staging = Staging::open(layout.path(), &InfoHash([9; 20])).unwrap();
    std::fs::create_dir_all(&staging.dir).unwrap();
    write_saved_metainfo(&staging, &Bytes::from_static(b"d4:infod")).unwrap();
    let mode = std::fs::metadata(staging.saved_metainfo())
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[cfg(any(unix, windows))]
#[test]
fn only_the_blocks_not_yet_on_disk_count_as_needed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("w.bin");
    assert_eq!(bytes_needed(&path, 1 << 20), 1 << 20);
    #[cfg(unix)]
    {
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(1 << 20).unwrap();
        assert_eq!(
            bytes_needed(&path, 1 << 20),
            1 << 20,
            "a sparse file is empty"
        );
    }
    std::fs::write(&path, vec![1u8; 1 << 20]).unwrap();
    assert_eq!(bytes_needed(&path, 1 << 20), 0);
}
