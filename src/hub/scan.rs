//! Automatic scanning: every file a manifest or commit references is scanned with [`crate::scan`]
//! before the manifest becomes visible, and the result is cached by content digest. The scanner
//! reads the stored blob in place through a hard link named like the file, so nothing is held
//! whole in memory.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::store::HubStore;
use crate::scan::{Finding, Options, Severity};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    /// A manifest or commit is answered after its files were scanned.
    Inline,
    /// It is accepted, held back from every reader, and published when the scan passes.
    Async,
}

#[derive(Debug, Clone)]
pub struct ScanPolicy {
    /// Also scan the model-like files inside container image layers (off: images are not scanned).
    pub image_layers: bool,
    pub enabled: bool,
    /// A finding at or above this severity blocks the manifest; `None` never blocks.
    pub block_on: Option<Severity>,
    pub mode: ScanMode,
}

impl Default for ScanPolicy {
    fn default() -> Self {
        ScanPolicy {
            image_layers: false,
            enabled: true,
            block_on: Some(Severity::High),
            mode: ScanMode::Inline,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannerId {
    pub engine: String,
    pub rules_version: u32,
    pub llmman_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanRecord {
    pub sha256: String,
    pub size: u64,
    /// The class of file name the reader was chosen by (see [`name_class`]).
    pub name_class: String,
    pub format: String,
    pub scanner: ScannerId,
    pub scanned_at: String,
    pub findings: Vec<Finding>,
}

impl ScanRecord {
    pub fn highest(&self) -> Option<Severity> {
        self.findings.iter().map(|f| f.severity).max()
    }

    /// The first finding at or above `threshold`.
    pub fn blocking(&self, threshold: Option<Severity>) -> Option<&Finding> {
        let t = threshold?;
        self.findings.iter().find(|f| f.severity >= t)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Stored {
    sha256: String,
    results: std::collections::BTreeMap<String, ScanRecord>,
}

/// The name a container image layer is scanned under when the policy asks for the model-like
/// files inside layers: its class holds those files' result, not a string scan of the archive.
pub const IMAGE_LAYER_NAME: &str = "layer.imglayer";

const LAYER_MODEL_EXTENSIONS: &[&str] = &[
    "gguf",
    "safetensors",
    "pt",
    "pth",
    "bin",
    "pkl",
    "pickle",
    "ggml",
    "ckpt",
    "jinja",
];
const LAYER_MAX_FILES: usize = 64;
const LAYER_MAX_FILE_BYTES: u64 = 32 << 30;
const LAYER_MAX_TOTAL_BYTES: u64 = 64 << 30;

/// `(name in the directory, path in the layer)` of each extracted file, and the paths left out.
type LayerModels = (Vec<(String, String)>, Vec<String>);

/// Streams the tar in `blob` (plain, gzip or zstd), writes its model-like files under `dir` and
/// returns `(name in dir, path in the layer)` for each, plus what had to be left out.
fn extract_layer_models(
    blob: &std::path::Path,
    dir: &std::path::Path,
) -> anyhow::Result<LayerModels> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(blob)?;
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic)?;
    f.seek(SeekFrom::Start(0))?;
    let reader: Box<dyn Read> = if n >= 2 && magic[..2] == [0x1f, 0x8b] {
        Box::new(flate2::read::MultiGzDecoder::new(std::io::BufReader::new(
            f,
        )))
    } else if n == 4 && magic == [0x28, 0xb5, 0x2f, 0xfd] {
        Box::new(zstd::stream::read::Decoder::new(f)?)
    } else {
        Box::new(f)
    };
    let mut archive = tar::Archive::new(reader);
    let (mut out, mut skipped) = (Vec::new(), Vec::new());
    let mut total = 0u64;
    for entry in archive.entries()? {
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?.to_string_lossy().into_owned();
        let ext = path
            .rsplit_once('.')
            .map(|(_, e)| e.to_ascii_lowercase())
            .unwrap_or_default();
        if !LAYER_MODEL_EXTENSIONS.contains(&ext.as_str()) {
            continue;
        }
        let size = entry.header().size()?;
        if out.len() >= LAYER_MAX_FILES
            || size > LAYER_MAX_FILE_BYTES
            || total + size > LAYER_MAX_TOTAL_BYTES
        {
            skipped.push(path);
            continue;
        }
        total += size;
        let name = format!("{:03}-{}", out.len(), scan_file_name(&path));
        let mut dst = std::fs::File::create(dir.join(&name))?;
        std::io::copy(&mut entry, &mut dst)?;
        out.push((name, path));
    }
    Ok((out, skipped))
}

/// What decides which reader a file gets: its extension and a few special names.
pub fn name_class(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    let ext = base.rsplit_once('.').map_or("", |(_, e)| e);
    let special = if base.starts_with("chat_template") && ext != "json" {
        "chat_template"
    } else if base == "modelfile" {
        "modelfile"
    } else if base == "tokenizer.json" {
        "tokenizer"
    } else if base == crate::modelpack::mistral::TOKENIZER_FILE {
        "tekken"
    } else if base.ends_with("config.json") {
        "config"
    } else {
        ""
    };
    format!("{ext}|{special}")
}

/// A file name that is safe to create in a private directory and keeps what the reader looks at.
fn scan_file_name(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(120)
        .collect();
    let cleaned = cleaned.trim_start_matches('.').to_string();
    if name_class(&cleaned) != name_class(name) {
        class_name(&name_class(name))
    } else if cleaned.is_empty() {
        "file".into()
    } else {
        cleaned
    }
}

pub fn current_scanner() -> ScannerId {
    ScannerId {
        engine: "llmman-scan".into(),
        rules_version: crate::scan::RULES_VERSION,
        llmman_version: env!("CARGO_PKG_VERSION").into(),
    }
}

pub struct Scanner {
    dir: PathBuf,
    pub policy: ScanPolicy,
}

impl Scanner {
    pub fn new(hub_dir: &std::path::Path, policy: ScanPolicy) -> Scanner {
        Scanner {
            dir: hub_dir.join("scans"),
            policy,
        }
    }

    fn path(&self, hex: &str) -> PathBuf {
        self.dir.join(format!("{hex}.json"))
    }

    fn read(&self, hex: &str) -> Option<Stored> {
        serde_json::from_slice(&std::fs::read(self.path(hex)).ok()?).ok()
    }

    /// Every stored result for a digest, newest scanner only.
    pub fn lookup(&self, hex: &str) -> Vec<ScanRecord> {
        if !super::store::is_hex_digest(hex) {
            return Vec::new();
        }
        self.read(hex)
            .map(|s| s.results.into_values().collect())
            .unwrap_or_default()
    }

    pub fn is_current(rec: &ScanRecord) -> bool {
        rec.scanner.rules_version == crate::scan::RULES_VERSION
    }

    /// The cached result for `hex` read as a file named `name`, if current.
    pub fn cached(&self, hex: &str, name: &str) -> Option<ScanRecord> {
        let stored = self.read(hex)?;
        stored
            .results
            .get(&name_class(name))
            .filter(|r| Self::is_current(r))
            .cloned()
    }

    /// Scans the stored blob `hex` as a file called `name`, or returns the
    /// cached result when this content was scanned as that kind of file before.
    pub fn scan_blob(&self, store: &HubStore, hex: &str, name: &str) -> anyhow::Result<ScanRecord> {
        match self.cached(hex, name) {
            Some(rec) => Ok(rec),
            None => self.scan_fresh(store, hex, name),
        }
    }

    fn scan_fresh(&self, store: &HubStore, hex: &str, name: &str) -> anyhow::Result<ScanRecord> {
        let blob = store.blob_path(hex);
        let work = store.tmp_path("scan");
        std::fs::create_dir_all(&work)?;
        let _cleanup = Cleanup(work.clone());
        let layer = name_class(name) == name_class(IMAGE_LAYER_NAME);
        let mut listed = Vec::new();
        let mut skipped = Vec::new();
        let report = if layer {
            let tree = work.join("layer");
            std::fs::create_dir_all(&tree)?;
            (listed, skipped) = extract_layer_models(&blob, &tree)?;
            crate::scan::scan_path(&tree, name, &[], &Options { progress: false })?
        } else {
            let target = work.join(scan_file_name(name));
            std::fs::hard_link(&blob, &target)
                .or_else(|_| std::fs::copy(&blob, &target).map(|_| ()))?;
            crate::scan::scan_path(&target, name, &[], &Options { progress: false })?
        };
        let size = std::fs::metadata(&blob)?.len();
        let record = ScanRecord {
            sha256: hex.to_string(),
            size,
            name_class: name_class(name),
            format: report.format.clone(),
            scanner: current_scanner(),
            scanned_at: chrono::Utc::now().to_rfc3339(),
            findings: report
                .findings
                .into_iter()
                .map(|mut f| {
                    f.file = listed
                        .iter()
                        .find(|(n, _)| *n == f.file)
                        .map_or_else(|| name.to_string(), |(_, p)| p.clone());
                    f
                })
                .chain(skipped.iter().map(|p| {
                    let mut f = Finding::new(
                        "LLMMAN-IMAGE-LAYER-LIMIT",
                        Severity::Low,
                        "model-like file in an image layer was not scanned",
                        "the layer holds more or larger model-like files than the hub scans",
                    );
                    f.file = p.clone();
                    f
                }))
                .collect(),
        };
        let mut stored = self.read(hex).unwrap_or_default();
        stored.sha256 = hex.to_string();
        stored
            .results
            .insert(record.name_class.clone(), record.clone());
        crate::fsutil::write_atomic(&self.path(hex), &serde_json::to_vec_pretty(&stored)?)?;
        Ok(record)
    }

    /// Digests with a stored result whose rules version is not the current one.
    pub fn stale(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for e in entries.flatten() {
                let Some(hex) = e
                    .file_name()
                    .to_str()
                    .and_then(|n| n.strip_suffix(".json"))
                    .map(str::to_string)
                else {
                    continue;
                };
                if self
                    .read(&hex)
                    .is_some_and(|s| s.results.values().any(|r| !Self::is_current(r)))
                {
                    out.push(hex);
                }
            }
        }
        out.sort();
        out
    }

    /// Re-scans `hex` under every name class it was scanned as; drops the result if the blob is gone.
    pub fn rescan(&self, store: &HubStore, hex: &str) -> anyhow::Result<usize> {
        let Some(stored) = self.read(hex) else {
            return Ok(0);
        };
        if !store.has_blob(hex) {
            let _ = std::fs::remove_file(self.path(hex));
            return Ok(0);
        }
        let mut n = 0;
        let classes: Vec<ScanRecord> = stored.results.into_values().collect();
        // Re-scan under a file name that yields the same class: the stored
        // finding file name is the one the first scan used.
        for rec in classes {
            let name = rec
                .findings
                .first()
                .map(|f| f.file.clone())
                .unwrap_or_else(|| class_name(&rec.name_class));
            let name = if name_class(&name) == rec.name_class {
                name
            } else {
                class_name(&rec.name_class)
            };
            self.scan_fresh(store, hex, &name)?;
            n += 1;
        }
        Ok(n)
    }
}

/// A file name of the given class.
fn class_name(class: &str) -> String {
    let (ext, special) = class.split_once('|').unwrap_or((class, ""));
    match special {
        "chat_template" => "chat_template.jinja".into(),
        "modelfile" => "Modelfile".into(),
        "tokenizer" => "tokenizer.json".into(),
        "tekken" => crate::modelpack::mistral::TOKENIZER_FILE.into(),
        "config" => "config.json".into(),
        _ if ext.is_empty() || ext.len() > 16 => "file".into(),
        _ => format!("file.{ext}"),
    }
}

struct Cleanup(PathBuf);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::clone::CopyCloner;
    use crate::hub::store::tests::{put, temp_store};

    #[test]
    fn classes_and_file_names() {
        assert_eq!(name_class("a/b/Model.GGUF"), "gguf|");
        assert_eq!(name_class("chat_template.jinja"), "jinja|chat_template");
        assert_eq!(name_class("Modelfile"), "|modelfile");
        assert_ne!(name_class("config.json"), name_class("ordinary.json"));
        assert_ne!(name_class("tokenizer.json"), name_class("config.json"));
        assert_ne!(name_class("tekken.json"), name_class("tokenizer.json"));
        assert_ne!(name_class("tekken.json"), name_class("params.json"));
        assert_eq!(class_name(&name_class("a/Tekken.json")), "tekken.json");
        assert_eq!(scan_file_name("../../etc/passwd"), "passwd");
        assert_eq!(scan_file_name(".."), "file");
        assert_eq!(scan_file_name("a b?.json"), "a_b_.json");
        assert_eq!(
            scan_file_name(&format!("{}.sh", "a".repeat(200))),
            "file.sh"
        );
        assert_eq!(
            name_class(&class_name("jinja|chat_template")),
            "jinja|chat_template"
        );
    }

    #[test]
    fn a_scan_is_cached_by_digest_and_records_the_scanner_version() {
        let (_d, store) = temp_store(Box::new(CopyCloner));
        let scanner = Scanner::new(&store.dir, ScanPolicy::default());
        let bad = br#"{"chat_template": "{{ ''.__class__.__mro__[1].__subclasses__() }}"}"#;
        let info = put(&store, bad);
        let hex = info.digest.strip_prefix("sha256:").unwrap();
        let first = scanner
            .scan_blob(&store, hex, "tokenizer_config.json")
            .unwrap();
        assert_eq!(first.scanner.rules_version, crate::scan::RULES_VERSION);
        assert_eq!(first.sha256, hex);
        assert!(
            first.findings.iter().any(|f| f.severity >= Severity::High),
            "{:?}",
            first.findings
        );
        assert!(first.blocking(Some(Severity::High)).is_some());
        assert!(first.blocking(None).is_none());
        let second = scanner
            .scan_blob(&store, hex, "tokenizer_config.json")
            .unwrap();
        assert_eq!(
            first.scanned_at, second.scanned_at,
            "the second call must come from the cache"
        );
        assert_eq!(scanner.lookup(hex).len(), 1);
        assert!(scanner.stale().is_empty());
        // A stored result of an older rules version is stale and is re-scanned.
        let mut stored = scanner.read(hex).unwrap();
        for r in stored.results.values_mut() {
            r.scanner.rules_version = 0;
        }
        std::fs::write(scanner.path(hex), serde_json::to_vec(&stored).unwrap()).unwrap();
        assert_eq!(scanner.stale(), vec![hex.to_string()]);
        assert_eq!(scanner.rescan(&store, hex).unwrap(), 1);
        assert!(scanner.stale().is_empty());
        assert!(
            std::fs::read_dir(store.dir.join("tmp"))
                .unwrap()
                .next()
                .is_none(),
            "scan scratch removed"
        );
    }

    #[test]
    fn a_clean_file_has_no_findings() {
        let (_d, store) = temp_store(Box::new(CopyCloner));
        let info = put(&store, br#"{"hello": "world"}"#);
        let scanner = Scanner::new(&store.dir, ScanPolicy::default());
        let rec = scanner
            .scan_blob(
                &store,
                info.digest.strip_prefix("sha256:").unwrap(),
                "config.json",
            )
            .unwrap();
        assert!(rec.findings.is_empty(), "{:?}", rec.findings);
    }
}
