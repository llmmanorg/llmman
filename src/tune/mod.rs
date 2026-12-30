//! Tuning profiles: the engine settings `llmman tune` found faster than the
//! engine's defaults for one model on one kind of machine.
//!
//! A profile holds typed settings with range checks, never engine arguments,
//! paths or environment variables, so one pulled from a registry can choose
//! nothing `llmman tune` could not. `cmd::serve::tuned` turns them into flags.

pub mod plan;
pub mod rig;
pub mod search;

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// `off` (or `0`, `false`, `no`) serves every model with the engine's defaults.
pub const PROFILES_VAR: &str = "LLMMAN_PROFILES";

/// Set by `llmman tune` on the server it measures: the directory with the
/// [`Candidate`] to load instead of a profile, and where the server reports
/// what it loaded.
pub const TUNE_DIR_VAR: &str = "LLMMAN_TUNE_DIR";
/// The [`Candidate`] in that directory.
pub const CANDIDATE_FILE: &str = "candidate.json";
/// The [`Key`] the server loaded it under, in that directory.
pub const LOADED_FILE: &str = "loaded.json";

/// The largest profile document read from a file or a registry.
pub const MAX_PROFILE_BYTES: u64 = 64 * 1024;

const SCHEMA: u32 = 1;

pub fn profiles_enabled() -> bool {
    enabled(std::env::var(PROFILES_VAR).ok().as_deref())
}

pub(crate) fn enabled(value: Option<&str>) -> bool {
    !matches!(
        value.unwrap_or("").trim().to_ascii_lowercase().as_str(),
        "off" | "0" | "false" | "no"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Engine {
    LlamaServer,
    Vllm,
    Sglang,
}

impl std::fmt::Display for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Engine::LlamaServer => "llama-server",
            Engine::Vllm => "vLLM",
            Engine::Sglang => "SGLang",
        })
    }
}

/// The lossy KV cache types; a cache of either can change the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheType {
    #[serde(rename = "q8_0")]
    Q8,
    #[serde(rename = "q4_0")]
    Q4,
}

impl KvCacheType {
    pub fn as_str(self) -> &'static str {
        match self {
            KvCacheType::Q8 => "q8_0",
            KvCacheType::Q4 => "q4_0",
        }
    }
}

/// Speculative decoding: the target model checks every drafted token, so the
/// output distribution is the model's own.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Speculative {
    /// The model's own multi-token-prediction heads.
    Mtp { tokens: u32 },
    /// A draft model, by reference and manifest digest.
    Draft {
        reference: String,
        digest: String,
        tokens: u32,
    },
    /// None, where the default would be the draft model stored with the model.
    Off,
}

impl Speculative {
    pub fn tokens(&self) -> u32 {
        match self {
            Speculative::Mtp { tokens } | Speculative::Draft { tokens, .. } => *tokens,
            Speculative::Off => 0,
        }
    }
}

/// Everything a profile can set. `None` is the engine's default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// llama-server slots, sharing one KV cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_type: Option<KvCacheType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative: Option<Speculative>,
    /// GPUs one model is split over.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_parallel: Option<u32>,
}

impl Settings {
    pub fn is_default(&self) -> bool {
        *self == Settings::default()
    }

    /// Refuses a value out of range and a setting `engine` does not have.
    pub fn validate(&self, engine: Engine) -> anyhow::Result<()> {
        use Engine::{LlamaServer, Sglang, Vllm};
        let check = |name: &str,
                     value: Option<u32>,
                     range: std::ops::RangeInclusive<u32>,
                     engines: &[Engine]| {
            let Some(value) = value else { return Ok(()) };
            ensure!(engines.contains(&engine), "{engine} has no {name}");
            ensure!(
                range.contains(&value),
                "{name} {value} is not in {}..={}",
                range.start(),
                range.end()
            );
            Ok(())
        };
        check("parallel", self.parallel, 1..=64, &[LlamaServer])?;
        check("batch", self.batch, 32..=16384, &[LlamaServer])?;
        check("ubatch", self.ubatch, 32..=16384, &[LlamaServer])?;
        check(
            "tensor_parallel",
            self.tensor_parallel,
            2..=64,
            &[Vllm, Sglang],
        )?;
        ensure!(
            self.kv_cache_type.is_none() || engine == LlamaServer,
            "{engine} has no kv_cache_type"
        );
        let Some(speculative) = &self.speculative else {
            return Ok(());
        };
        if *speculative == Speculative::Off {
            return Ok(());
        }
        check(
            "speculative tokens",
            Some(speculative.tokens()),
            1..=32,
            &[LlamaServer, Vllm],
        )?;
        if let Speculative::Draft {
            reference, digest, ..
        } = speculative
        {
            plain("draft reference", reference, 512)?;
            crate::shortnames::validate_reference(reference)?;
            ensure!(
                crate::shortnames::is_registry_or_hf_ref(reference),
                "draft {reference:?} is not a registry or Hugging Face reference"
            );
            check_digest("draft digest", digest)?;
        }
        Ok(())
    }
}

impl std::fmt::Display for Settings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts: Vec<String> = [
            ("parallel", self.parallel),
            ("batch", self.batch),
            ("ubatch", self.ubatch),
            ("tensor parallel", self.tensor_parallel),
        ]
        .into_iter()
        .filter_map(|(name, value)| Some(format!("{name} {}", value?)))
        .collect();
        if let Some(kv) = self.kv_cache_type {
            parts.push(format!("KV cache {}", kv.as_str()));
        }
        match &self.speculative {
            Some(Speculative::Off) => parts.push("no draft model".into()),
            Some(Speculative::Mtp { tokens }) => parts.push(format!("MTP heads, {tokens} tokens")),
            Some(Speculative::Draft {
                reference, tokens, ..
            }) => parts.push(format!("draft {reference}, {tokens} tokens")),
            None => {}
        }
        if parts.is_empty() {
            parts.push("default settings".into());
        }
        f.write_str(&parts.join(", "))
    }
}

/// One thing to measure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub engine: Engine,
    pub settings: Settings,
}

impl std::fmt::Display for Candidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.engine, self.settings)
    }
}

/// The machine as far as speed depends on it: no serial numbers, no names
/// anyone gave it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hardware {
    pub accelerator: String,
    /// `<product name> <n> GiB` per GPU, sorted.
    pub gpus: Vec<String>,
    /// GPU memory, or the host's without a GPU.
    pub memory_gib: u64,
    pub cpus: usize,
    /// `linux/aarch64`.
    pub os: String,
}

impl Hardware {
    /// This machine, probed once. Blocking.
    pub fn detect() -> &'static Hardware {
        static HARDWARE: std::sync::OnceLock<Hardware> = std::sync::OnceLock::new();
        HARDWARE.get_or_init(|| {
            use crate::hostgpu::{self, HostGpu};
            let gib = |bytes: u64| (bytes as f64 / (1u64 << 30) as f64).round() as u64;
            let mut gpus: Vec<String> = hostgpu::devices()
                .iter()
                .map(|d| {
                    format!("{} {} GiB", d.name, gib(d.memory))
                        .trim()
                        .to_string()
                })
                .collect();
            gpus.sort();
            Hardware {
                accelerator: match hostgpu::detect() {
                    HostGpu::None => "cpu",
                    HostGpu::Cuda { .. } => "cuda",
                    HostGpu::Rocm => "rocm",
                    HostGpu::Opencl => "opencl",
                    HostGpu::Vulkan => "vulkan",
                    HostGpu::Metal => "metal",
                }
                .into(),
                gpus,
                memory_gib: gib(hostgpu::memory_bytes(hostgpu::detect_with_vram().1)),
                cpus: std::thread::available_parallelism().map_or(1, |n| n.get()),
                os: format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
            }
        })
    }
}

impl std::fmt::Display for Hardware {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gpus = if self.gpus.is_empty() {
            self.accelerator.clone()
        } else {
            self.gpus.join(" + ")
        };
        write!(
            f,
            "{gpus}, {} GiB, {} CPUs, {}",
            self.memory_gib, self.cpus, self.os
        )
    }
}

/// What a profile was measured on. It applies only where all of it matches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    /// The model's manifest digest.
    pub model: String,
    pub engine: Engine,
    /// The container image with its digest, or what a local engine reports.
    pub version: String,
    pub hardware: Hardware,
}

/// What a tuning run aims for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Objective {
    /// One agent and several, neither at the other's cost
    #[default]
    Balanced,
    /// One agent alone
    Latency,
    /// Several agents at once
    Throughput,
}

impl std::fmt::Display for Objective {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Objective::Balanced => "balanced",
            Objective::Latency => "latency",
            Objective::Throughput => "throughput",
        })
    }
}

/// The medians of one concurrency level, the engine's defaults and the
/// profile measured in turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredLevel {
    pub sessions: usize,
    pub default_toks_per_sec: f64,
    pub tuned_toks_per_sec: f64,
    pub default_ttft_p95_ms: f64,
    pub tuned_ttft_p95_ms: f64,
    /// Median time to the end of a reply.
    pub default_reply_ms: f64,
    pub tuned_reply_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    pub objective: Objective,
    pub levels: Vec<MeasuredLevel>,
    /// The mean gain over the defaults and its 97.5% lower bound, in percent.
    pub gain_percent: f64,
    pub gain_at_least_percent: f64,
    pub rounds: usize,
    /// The machine's one-minute load when the run ended, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_average: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: u32,
    pub key: Key,
    pub settings: Settings,
    pub measured: Measured,
}

impl Profile {
    pub fn new(key: Key, settings: Settings, measured: Measured) -> anyhow::Result<Self> {
        let profile = Self {
            schema: SCHEMA,
            key,
            settings,
            measured,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// A profile from outside: bounded, known fields only, every value checked.
    pub fn parse(bytes: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            bytes.len() as u64 <= MAX_PROFILE_BYTES,
            "a profile is at most {MAX_PROFILE_BYTES} bytes"
        );
        let profile: Profile = serde_json::from_slice(bytes).context("not a tuning profile")?;
        profile.validate()?;
        Ok(profile)
    }

    fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.schema == SCHEMA,
            "profile schema {} is not {SCHEMA}, the one this llmman reads",
            self.schema
        );
        check_digest("model digest", &self.key.model)?;
        plain("engine version", &self.key.version, 512)?;
        let hardware = &self.key.hardware;
        ensure!(hardware.gpus.len() <= 64, "too many GPUs");
        for text in [&hardware.accelerator, &hardware.os]
            .into_iter()
            .chain(&hardware.gpus)
        {
            plain("hardware", text, 256)?;
        }
        self.settings.validate(self.key.engine)?;
        let m = &self.measured;
        ensure!(m.levels.len() <= 16, "too many measured levels");
        let numbers = m.levels.iter().flat_map(|l| {
            [
                l.default_toks_per_sec,
                l.tuned_toks_per_sec,
                l.default_ttft_p95_ms,
                l.tuned_ttft_p95_ms,
                l.default_reply_ms,
                l.tuned_reply_ms,
            ]
        });
        ensure!(
            numbers
                .chain([m.gain_percent, m.gain_at_least_percent])
                .chain(m.load_average)
                .all(f64::is_finite),
            "a measured value is not a number"
        );
        Ok(())
    }
}

/// Text that may end up in a log line or on a terminal.
fn plain(what: &str, text: &str, max: usize) -> anyhow::Result<()> {
    ensure!(!text.trim().is_empty(), "empty {what}");
    ensure!(text.len() <= max, "{what} is longer than {max} bytes");
    ensure!(
        !text.chars().any(char::is_control),
        "{what} has a control character"
    );
    Ok(())
}

fn check_digest(what: &str, digest: &str) -> anyhow::Result<()> {
    let hex = digest.strip_prefix("sha256:").unwrap_or("");
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("{what} {digest:?} is not sha256:<64 hex digits>");
    }
    Ok(())
}

/// A profile as this machine keeps it. Only `profile` is ever pushed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stored {
    /// The model's name when it was tuned or pulled, for display.
    pub model: String,
    /// The reference it came from; `None` if measured here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pulled_from: Option<String>,
    pub profile: Profile,
}

/// The profiles on disk, one per model and hardware.
#[derive(Debug, Clone)]
pub struct Profiles {
    dir: PathBuf,
}

impl Profiles {
    pub fn open() -> anyhow::Result<Self> {
        Ok(Self::at(crate::data_root()?.join("profiles")))
    }

    pub fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// `hardware` is asked for only when there is a profile at all, so a
    /// machine without any is not probed.
    pub fn find(
        &self,
        model: &str,
        hardware: impl FnOnce() -> Hardware,
    ) -> anyhow::Result<Option<Stored>> {
        if !std::fs::read_dir(&self.dir).is_ok_and(|mut dir| dir.next().is_some()) {
            return Ok(None);
        }
        let hardware = hardware();
        let path = self.path(model, &hardware);
        let Some(stored) = read(&path)? else {
            return Ok(None);
        };
        let key = &stored.profile.key;
        Ok((key.model == model && key.hardware == hardware).then_some(stored))
    }

    pub fn save(&self, stored: &Stored) -> anyhow::Result<PathBuf> {
        stored.profile.validate()?;
        let key = &stored.profile.key;
        let path = self.path(&key.model, &key.hardware);
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("create {}", self.dir.display()))?;
        crate::fsutil::write_atomic(&path, &serde_json::to_vec_pretty(stored)?)
            .with_context(|| format!("write {}", path.display()))?;
        Ok(path)
    }

    /// Every readable profile, by model name. One that is not, such as a newer
    /// llmman's with a setting this one does not know, is logged and skipped.
    pub fn list(&self) -> anyhow::Result<Vec<(PathBuf, Stored)>> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(e).with_context(|| format!("read {}", self.dir.display()));
            }
        };
        let mut profiles: Vec<(PathBuf, Stored)> = entries
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|e| e == "json"))
            .filter_map(|path| match read(&path) {
                Ok(stored) => Some((path, stored?)),
                Err(e) => {
                    eprintln!("skipping a tuning profile: {e:#}");
                    None
                }
            })
            .collect();
        profiles.sort_by(|a, b| (&a.1.model, &a.0).cmp(&(&b.1.model, &b.0)));
        Ok(profiles)
    }

    fn path(&self, model: &str, hardware: &Hardware) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(model);
        hasher.update(serde_json::to_vec(hardware).expect("strings and numbers"));
        let name = hex::encode(&hasher.finalize()[..16]);
        self.dir.join(format!("{name}.json"))
    }
}

fn read(path: &Path) -> anyhow::Result<Option<Stored>> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let stored: Stored =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
    stored.profile.validate()?;
    Ok(Some(stored))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn digest(c: char) -> String {
        format!("sha256:{}", c.to_string().repeat(64))
    }

    pub(crate) fn hardware() -> Hardware {
        Hardware {
            accelerator: "cuda".into(),
            gpus: vec!["Example GPU 24 GiB".into()],
            memory_gib: 24,
            cpus: 8,
            os: "linux/x86_64".into(),
        }
    }

    pub(crate) fn profile(engine: Engine, settings: Settings) -> Profile {
        Profile::new(
            Key {
                model: digest('a'),
                engine,
                version: "engine 1".into(),
                hardware: hardware(),
            },
            settings,
            Measured {
                objective: Objective::Balanced,
                levels: vec![],
                gain_percent: 20.0,
                gain_at_least_percent: 15.0,
                rounds: 5,
                load_average: None,
            },
        )
        .unwrap()
    }

    fn draft(reference: &str, digest: String, tokens: u32) -> Settings {
        Settings {
            speculative: Some(Speculative::Draft {
                reference: reference.into(),
                digest,
                tokens,
            }),
            ..Settings::default()
        }
    }

    #[test]
    fn profiles_are_on_unless_turned_off() {
        for on in [None, Some(""), Some("on"), Some("1")] {
            assert!(enabled(on), "{on:?}");
        }
        for off in ["off", "OFF ", "0", "false", "no"] {
            assert!(!enabled(Some(off)), "{off}");
        }
    }

    #[test]
    fn a_profile_survives_its_own_document() {
        let settings = Settings {
            parallel: Some(8),
            ..draft("hf.co/org/repo:dflash", digest('b'), 6)
        };
        let profile = profile(Engine::LlamaServer, settings);
        let bytes = serde_json::to_vec(&profile).unwrap();
        assert_eq!(Profile::parse(&bytes).unwrap(), profile);
    }

    #[test]
    fn an_unknown_field_anywhere_is_refused() {
        let good = serde_json::to_value(profile(
            Engine::LlamaServer,
            Settings {
                speculative: Some(Speculative::Mtp { tokens: 2 }),
                ..Settings::default()
            },
        ))
        .unwrap();
        for at in [
            "",
            "/key",
            "/key/hardware",
            "/settings",
            "/settings/speculative",
            "/measured",
        ] {
            let mut doc = good.clone();
            doc.pointer_mut(at).unwrap()["extra_args"] = serde_json::json!(["--host", "0.0.0.0"]);
            assert!(
                Profile::parse(&serde_json::to_vec(&doc).unwrap()).is_err(),
                "{at}"
            );
        }
        Profile::parse(&serde_json::to_vec(&good).unwrap()).unwrap();
    }

    #[test]
    fn settings_are_checked_for_range_and_engine() {
        let ok = |engine, settings: Settings| settings.validate(engine).is_ok();
        let parallel = |n| Settings {
            parallel: Some(n),
            ..Settings::default()
        };
        assert!(ok(Engine::LlamaServer, parallel(8)));
        assert!(!ok(Engine::LlamaServer, parallel(0)));
        assert!(!ok(Engine::LlamaServer, parallel(65)));
        assert!(!ok(Engine::Vllm, parallel(8)));
        let tensor = Settings {
            tensor_parallel: Some(2),
            ..Settings::default()
        };
        assert!(ok(Engine::Vllm, tensor.clone()));
        assert!(ok(Engine::Sglang, tensor.clone()));
        assert!(!ok(Engine::LlamaServer, tensor));
    }

    #[test]
    fn a_draft_is_a_reference_with_a_digest_and_never_a_path() {
        let ok = |s: Settings| s.validate(Engine::LlamaServer).is_ok();
        assert!(ok(draft("hf.co/org/repo:dflash", digest('b'), 6)));
        assert!(ok(draft("docker.io/ai/draft:latest", digest('b'), 6)));
        for bad in [
            "/etc/passwd",
            "s3://bucket/key",
            "../draft",
            "",
            "hf.co/org/repo\n--host",
        ] {
            assert!(!ok(draft(bad, digest('b'), 6)), "{bad:?}");
        }
        assert!(!ok(draft("hf.co/org/repo", "sha256:12".into(), 6)));
        assert!(!ok(draft("hf.co/org/repo", digest('G'), 6)));
        assert!(!ok(draft("hf.co/org/repo", digest('b'), 0)));
        assert!(!ok(draft("hf.co/org/repo", digest('b'), 33)));
    }

    #[test]
    fn text_with_control_characters_and_large_documents_are_refused() {
        let mut p = profile(Engine::Vllm, Settings::default());
        p.key.version = "1\u{1b}[2J".into();
        assert!(Profile::parse(&serde_json::to_vec(&p).unwrap()).is_err());
        assert!(Profile::parse(&vec![b' '; MAX_PROFILE_BYTES as usize + 1]).is_err());
    }

    #[test]
    fn a_stored_profile_is_found_for_its_model_and_hardware_only() {
        let tmp = tempfile::tempdir().unwrap();
        let profiles = Profiles::at(tmp.path().join("profiles"));
        assert!(profiles
            .find(&digest('a'), || panic!("probed without a profile"))
            .unwrap()
            .is_none());
        let stored = Stored {
            model: "docker.io/ai/m:latest".into(),
            pulled_from: None,
            profile: profile(Engine::Vllm, Settings::default()),
        };
        let path = profiles.save(&stored).unwrap();
        assert_eq!(
            profiles.find(&digest('a'), hardware).unwrap(),
            Some(stored.clone())
        );
        assert!(profiles.find(&digest('b'), hardware).unwrap().is_none());
        let other = Hardware {
            cpus: 4,
            ..hardware()
        };
        assert!(profiles.find(&digest('a'), || other).unwrap().is_none());

        // A second run replaces it, and a broken file does not hide the rest.
        profiles.save(&stored).unwrap();
        std::fs::write(tmp.path().join("profiles/broken.json"), "{").unwrap();
        assert_eq!(profiles.list().unwrap(), [(path, stored)]);
    }
}
