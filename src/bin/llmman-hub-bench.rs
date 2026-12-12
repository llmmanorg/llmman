//! `llmman-hub-bench`: reproducible, in-tree measurements of llmman-hub
//! (docs/hub.md, "Benchmarks"). Every byte is generated at run time from a
//! seeded PRNG; nothing is read from or written to the repository.
//!
//! Scenarios: `chunker` (chunk size choice), `dedup` (physical and wire bytes
//! against registry:3 and models of Hugging Face's LFS and Xet), `pushpull`
//! (time, bytes, server CPU and peak RSS against registry:3) and `overhead`
//! (what automatic scanning and signing cost). `all` runs the lot.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context};
use clap::{Parser, Subcommand};
use futures::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use llmman::hub::chunker::{self, Cdc, ChunkId, Params};
use llmman::hub::clone::RecordingCloner;
use llmman::hub::registry::{Hub, HubOptions};
use llmman::hub::scan::{ScanMode, ScanPolicy};
use llmman::hub::server::{Limits, ServeConfig};
use llmman::hub::store::{ChunkMode, HubStore, StoreConfig};

#[derive(Parser, Debug)]
#[command(name = "llmman-hub-bench", about = "Measure llmman-hub against registry:3 and models of Hugging Face's storage", version = env!("LLMMAN_VERSION"))]
struct Args {
    #[command(subcommand)]
    scenario: Scenario,
    /// Total size of the dedup corpus in MiB (base safetensors plus base GGUF)
    #[arg(long, default_value_t = 256, global = true)]
    scale_mib: u64,
    /// Runs per measurement (median and p95 are over these)
    #[arg(long, default_value_t = 5, global = true)]
    runs: usize,
    /// Scratch directory (corpora and data directories; deleted when done)
    #[arg(long, default_value = "hub-bench-work", global = true)]
    work_dir: PathBuf,
    /// The llmman binary to start as the hub server
    #[arg(long, global = true)]
    llmman: Option<PathBuf>,
    /// Do not start registry:3 (rows against it are left out)
    #[arg(long, global = true)]
    no_docker: bool,
    #[arg(long, default_value = "registry:3", global = true)]
    registry_image: String,
    /// First port to use for throwaway servers (20000-29999)
    #[arg(long, default_value_t = 24100, global = true)]
    port_base: u16,
    /// Seed of the corpus PRNG
    #[arg(long, default_value_t = 1, global = true)]
    seed: u64,
    /// Concurrent clients for the push scenario
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 8, 32], global = true)]
    clients: Vec<usize>,
    /// MiB each concurrent client pushes
    #[arg(long, default_value_t = 16, global = true)]
    client_mib: u64,
    /// Size of the one-big-layer image in MiB (images scenario)
    #[arg(long, default_value_t = 2048, global = true)]
    image_big_mib: u64,
    /// Images scenario: run only the workloads whose name contains this text (and not the
    /// repository, concurrency and resume tables), to repeat a row that a busy host disturbed
    #[arg(long, global = true)]
    only: Option<String>,
}

#[derive(Subcommand, Debug, Clone, Copy)]
enum Scenario {
    Chunker,
    Dedup,
    Pushpull,
    Overhead,
    /// Which ingest and serving options earn their place (fsync, write-behind, chunking, read block)
    Tuning,
    /// Container images: push and pull of layered images, a 50-tag repository, concurrent clients
    Images,
    All,
}

// ---------------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let b = self.0.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.fill(&mut v);
        v
    }
}

struct Tensor {
    name: String,
    len: usize,
    seed: u64,
}

fn tensor_plan(total: u64, seed: u64) -> Vec<Tensor> {
    let layers = 16usize;
    let per_layer = total / layers as u64;
    // q, k, v, o: 1 unit each; up, down: 2 units each; two small norms.
    let unit = ((per_layer - 8192) / 8) as usize / 8 * 8;
    let mut out = Vec::new();
    for l in 0..layers {
        for (n, mult) in [
            ("q", 1),
            ("k", 1),
            ("v", 1),
            ("o", 1),
            ("up", 2),
            ("down", 2),
        ] {
            out.push(Tensor {
                name: format!("model.layers.{l}.{n}.weight"),
                len: unit * mult,
                seed: seed * 1000 + (l * 10 + out.len() % 10) as u64,
            });
        }
        for n in ["ln1", "ln2"] {
            out.push(Tensor {
                name: format!("model.layers.{l}.{n}.weight"),
                len: 4096,
                seed: seed * 1000 + 500 + out.len() as u64,
            });
        }
    }
    out
}

fn tensor_bytes(t: &Tensor) -> Vec<u8> {
    Rng::new(t.seed + 77).bytes(t.len)
}

fn write_safetensors(path: &Path, tensors: &[(&str, Vec<u8>)], meta: &str) -> anyhow::Result<()> {
    let mut at = 0u64;
    let mut hdr = serde_json::Map::new();
    hdr.insert(
        "__metadata__".into(),
        json!({ "format": "pt", "note": meta }),
    );
    for (n, d) in tensors {
        hdr.insert((*n).into(), json!({ "dtype": "F16", "shape": [d.len() / 2], "data_offsets": [at, at + d.len() as u64] }));
        at += d.len() as u64;
    }
    let mut j = serde_json::to_vec(&hdr)?;
    while !j.len().is_multiple_of(8) {
        j.push(b' ');
    }
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(&(j.len() as u64).to_le_bytes())?;
    f.write_all(&j)?;
    for (_, d) in tensors {
        f.write_all(d)?;
    }
    Ok(())
}

fn gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf(
    path: &Path,
    tensors: &[(&str, Vec<u8>)],
    name: &str,
    vocab: &[u8],
) -> anyhow::Result<()> {
    let mut h = b"GGUF".to_vec();
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&4u64.to_le_bytes());
    gguf_string(&mut h, "general.architecture");
    h.extend_from_slice(&8u32.to_le_bytes());
    gguf_string(&mut h, "llama");
    gguf_string(&mut h, "general.name");
    h.extend_from_slice(&8u32.to_le_bytes());
    gguf_string(&mut h, name);
    gguf_string(&mut h, "general.alignment");
    h.extend_from_slice(&4u32.to_le_bytes());
    h.extend_from_slice(&32u32.to_le_bytes());
    gguf_string(&mut h, "tokenizer.ggml.tokens");
    h.extend_from_slice(&9u32.to_le_bytes());
    h.extend_from_slice(&8u32.to_le_bytes());
    let words: Vec<&[u8]> = vocab.chunks(8).collect();
    h.extend_from_slice(&(words.len() as u64).to_le_bytes());
    for w in words {
        h.extend_from_slice(&(w.len() as u64).to_le_bytes());
        h.extend_from_slice(w);
    }
    let mut at = 0u64;
    for (n, d) in tensors {
        gguf_string(&mut h, n);
        h.extend_from_slice(&1u32.to_le_bytes());
        h.extend_from_slice(&((d.len() / 2) as u64).to_le_bytes());
        h.extend_from_slice(&1u32.to_le_bytes());
        h.extend_from_slice(&at.to_le_bytes());
        at += (d.len() as u64).div_ceil(32) * 32;
    }
    while !h.len().is_multiple_of(32) {
        h.push(0);
    }
    let mut f = std::io::BufWriter::new(File::create(path)?);
    f.write_all(&h)?;
    for (_, d) in tensors {
        f.write_all(d)?;
        f.write_all(&vec![0u8; (32 - d.len() % 32) % 32])?;
    }
    Ok(())
}

fn as_ref(d: &[(String, Vec<u8>)]) -> Vec<(&str, Vec<u8>)> {
    d.iter().map(|(n, b)| (n.as_str(), b.clone())).collect()
}

struct Model {
    name: &'static str,
    files: Vec<PathBuf>,
}

struct Corpus {
    models: Vec<Model>,
}

fn generate_corpus(dir: &Path, scale_mib: u64, seed: u64) -> anyhow::Result<Corpus> {
    std::fs::create_dir_all(dir)?;
    let half = scale_mib / 2 * (1 << 20);
    let plan = tensor_plan(half, seed);
    let data: Vec<(String, Vec<u8>)> = plan
        .iter()
        .map(|t| (t.name.clone(), tensor_bytes(t)))
        .collect();
    let refs = |d: &[(String, Vec<u8>)]| -> Vec<(String, Vec<u8>)> { d.to_vec() };
    let vocab = Rng::new(seed + 5).bytes(2 << 20);
    let p = |n: &str| dir.join(n);
    write_safetensors(&p("base.safetensors"), &as_ref(&data), "base")?;
    write_gguf(&p("base.gguf"), &as_ref(&data), "demo-7b", &vocab)?;
    // a fine-tune: every tenth tensor is new, the header is unchanged
    let mut ft = refs(&data);
    for (i, (_, b)) in ft.iter_mut().enumerate() {
        if i % 10 == 3 {
            *b = Rng::new(seed * 7 + i as u64).bytes(b.len());
        }
    }
    write_safetensors(&p("finetune.safetensors"), &as_ref(&ft), "base")?;
    // a re-sharded copy: the same tensors in two files with new headers
    let mid = data.len() / 2;
    write_safetensors(
        &p("model-00001-of-00002.safetensors"),
        &as_ref(&data[..mid]),
        "base",
    )?;
    write_safetensors(
        &p("model-00002-of-00002.safetensors"),
        &as_ref(&data[mid..]),
        "base",
    )?;
    // a metadata-edited GGUF: a longer name moves every tensor
    write_gguf(
        &p("base-renamed.gguf"),
        &as_ref(&data),
        "demo-7b-instruct-v2-with-a-longer-display-name",
        &vocab,
    )?;
    // a quantized-style variant: same structure and vocabulary, half-size tensors of new bytes
    let quant: Vec<(String, Vec<u8>)> = data
        .iter()
        .enumerate()
        .map(|(i, (n, b))| {
            (
                n.clone(),
                Rng::new(seed * 11 + i as u64).bytes(b.len() / 2 / 8 * 8),
            )
        })
        .collect();
    write_gguf(&p("quant.gguf"), &as_ref(&quant), "demo-7b", &vocab)?;
    std::fs::write(
        p("config.json"),
        br#"{"architectures":["LlamaForCausalLM"],"hidden_size":4096}"#,
    )?;
    std::fs::write(
        p("tokenizer.json"),
        Rng::new(seed + 9)
            .bytes(300_000)
            .iter()
            .map(|b| b'a' + b % 26)
            .collect::<Vec<u8>>(),
    )?;
    let f = |names: &[&str]| names.iter().map(|n| p(n)).collect::<Vec<_>>();
    Ok(Corpus {
        models: vec![
            Model {
                name: "base",
                files: f(&[
                    "base.safetensors",
                    "base.gguf",
                    "config.json",
                    "tokenizer.json",
                ]),
            },
            Model {
                name: "fine-tune (10% of tensors)",
                files: f(&["finetune.safetensors", "config.json", "tokenizer.json"]),
            },
            Model {
                name: "re-sharded copy",
                files: f(&[
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                    "config.json",
                ]),
            },
            Model {
                name: "metadata-edited GGUF",
                files: f(&["base-renamed.gguf"]),
            },
            Model {
                name: "quantized-style GGUF",
                files: f(&["quant.gguf"]),
            },
            Model {
                name: "same files, second repo",
                files: f(&[
                    "base.safetensors",
                    "base.gguf",
                    "config.json",
                    "tokenizer.json",
                ]),
            },
        ],
    })
}

// ---------------------------------------------------------------------------
// Machine and statistics
// ---------------------------------------------------------------------------

fn fs_name(dir: &Path) -> String {
    Command::new("stat")
        .args(["-f", "-c", "%T"])
        .arg(dir)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn machine_info(work: &Path) -> String {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
        })
        .unwrap_or_else(|| "unknown cpu".into());
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    let mem = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| {
            t.lines().find(|l| l.starts_with("MemTotal")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|n| n.parse::<u64>().ok())
            })
        })
        .map_or(0, |kb| kb / 1024 / 1024);
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .unwrap_or_default()
        .trim()
        .to_string();
    let fs = fs_name(work);
    let fs = if fs == "ext2/ext3" {
        "ext4 (statfs reports the ext2/ext3 magic); no reflink".to_string()
    } else {
        fs
    };
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(env!("CARGO_MANIFEST_DIR"))
            .args(args)
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };
    let commit = git(&["rev-parse", "HEAD"]);
    let dirty = !git(&["status", "--porcelain"]).is_empty();
    format!(
        "machine: {cpu}, {cores} threads, {mem} GiB RAM, Linux {kernel}\nwork dir filesystem: {fs}\ncommit: {commit}{}\nllmman {}",
        if dirty { " (+ uncommitted changes)" } else { "" },
        env!("LLMMAN_VERSION")
    )
}

fn median_p95(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let med = v[v.len() / 2];
    let idx = ((v.len() as f64 * 0.95).ceil() as usize).clamp(1, v.len()) - 1;
    (med, v[idx])
}

fn mib(b: u64) -> f64 {
    b as f64 / (1 << 20) as f64
}

fn verdict(hub: f64, base: f64, lower_is_better: bool) -> String {
    if base <= 0.0 || hub <= 0.0 {
        return "n/a".into();
    }
    let ratio = if lower_is_better {
        base / hub
    } else {
        hub / base
    };
    if ratio >= 1.05 {
        format!("WIN {ratio:.2}x")
    } else if ratio <= 0.95 {
        format!("LOSS {:.2}x", 1.0 / ratio)
    } else {
        "TIE".into()
    }
}

/// A verdict on `(median, p95)` wall times (lower is better) that is only a win or a loss when the
/// slower side's median is beyond the faster side's p95: otherwise the runs overlap.
fn verdict_spread(hub: (f64, f64), base: (f64, f64)) -> String {
    if hub.0 <= 0.0 || base.0 <= 0.0 {
        return "n/a".into();
    }
    let ratio = base.0 / hub.0;
    let clear = if ratio >= 1.0 {
        base.0 > hub.1
    } else {
        hub.0 > base.1
    };
    if ratio >= 1.05 {
        if clear {
            format!("WIN {ratio:.2}x")
        } else {
            format!("TIE ({ratio:.2}x faster, spread overlaps)")
        }
    } else if ratio <= 0.95 {
        if clear {
            format!("LOSS {:.2}x", 1.0 / ratio)
        } else {
            format!("TIE ({:.2}x slower, spread overlaps)", 1.0 / ratio)
        }
    } else {
        "TIE".into()
    }
}

fn table(title: &str, header: &[&str], rows: &[Vec<String>]) {
    println!("\n### {title}\n");
    let widths: Vec<usize> = (0..header.len())
        .map(|i| {
            rows.iter()
                .map(|r| r[i].len())
                .chain(std::iter::once(header[i].len()))
                .max()
                .unwrap()
        })
        .collect();
    let line = |cells: Vec<String>| {
        println!(
            "| {} |",
            cells
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{c:<w$}", w = widths[i]))
                .collect::<Vec<_>>()
                .join(" | ")
        )
    };
    line(header.iter().map(|h| h.to_string()).collect());
    println!(
        "|{}|",
        widths
            .iter()
            .map(|w| "-".repeat(w + 2))
            .collect::<Vec<_>>()
            .join("|")
    );
    for r in rows {
        line(r.clone());
    }
}

// ---------------------------------------------------------------------------
// Processes: the hub server and registry:3
// ---------------------------------------------------------------------------

struct Proc {
    pid: u32,
    child: Option<Child>,
    container: Option<String>,
    base: String,
}

fn cpu_seconds(pid: u32) -> f64 {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return 0.0;
    };
    let after = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = after.split_whitespace().collect();
    let tick = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    (tick(11) + tick(12)) / 100.0
}

fn peak_rss_mib(pid: u32) -> f64 {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()
        .and_then(|t| {
            t.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|n| n.parse::<f64>().ok())
            })
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

impl Proc {
    fn hub(args: &Args, port: u16, data: &Path, extra: &[&str]) -> anyhow::Result<Proc> {
        Proc::hub_env(args, port, data, extra, &[])
    }

    fn hub_env(
        args: &Args,
        port: u16,
        data: &Path,
        extra: &[&str],
        env: &[(&str, &str)],
    ) -> anyhow::Result<Proc> {
        let bin = args.llmman.clone().unwrap_or_else(|| {
            std::env::current_exe()
                .unwrap()
                .parent()
                .unwrap()
                .join("llmman")
        });
        let child = Command::new(&bin)
            .args(["hub", "serve", "--data-dir"])
            .arg(data)
            .args(["--listen", &format!("127.0.0.1:{port}"), "--open"])
            .args(extra)
            .envs(env.iter().copied())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("start {}", bin.display()))?;
        let p = Proc {
            pid: child.id(),
            child: Some(child),
            container: None,
            base: format!("http://127.0.0.1:{port}"),
        };
        p.wait_ready()?;
        Ok(p)
    }

    fn registry(args: &Args, port: u16, data: &Path) -> anyhow::Result<Proc> {
        let name = format!("hubtest-registry-{port}");
        let _ = Command::new("docker").args(["rm", "-f", &name]).output();
        std::fs::create_dir_all(data)?;
        // Run as this user so the data it writes can be measured and deleted without privileges.
        let id = |flag: &str| {
            Command::new("id")
                .arg(flag)
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };
        let out = Command::new("docker")
            .args([
                "run",
                "-d",
                "--name",
                &name,
                "--user",
                &format!("{}:{}", id("-u"), id("-g")),
                "-p",
                &format!("127.0.0.1:{port}:5000"),
                "-v",
            ])
            .arg(format!(
                "{}:/var/lib/registry",
                data.canonicalize()?.display()
            ))
            .arg(&args.registry_image)
            .output()?;
        if !out.status.success() {
            bail!(
                "docker run {}: {}",
                args.registry_image,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let pid = Command::new("docker")
            .args(["inspect", "-f", "{{.State.Pid}}", &name])
            .output()?;
        let pid: u32 = String::from_utf8_lossy(&pid.stdout)
            .trim()
            .parse()
            .unwrap_or(0);
        let p = Proc {
            pid,
            child: None,
            container: Some(name),
            base: format!("http://127.0.0.1:{port}"),
        };
        p.wait_ready()?;
        Ok(p)
    }

    fn wait_ready(&self) -> anyhow::Result<()> {
        let url = format!("{}/v2/", self.base);
        for _ in 0..100 {
            if let Ok(out) = Command::new("curl")
                .args(["-s", "-o", "/dev/null", "-w", "%{http_code}", &url])
                .output()
            {
                if String::from_utf8_lossy(&out.stdout).starts_with('2') {
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        bail!("{} did not come up", self.base)
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        if let Some(c) = &mut self.child {
            // SIGTERM through kill(1) so the hub shuts down gracefully, then reap it.
            let _ = Command::new("kill").arg(c.id().to_string()).output();
            let _ = c.wait();
        }
        if let Some(name) = &self.container {
            let _ = Command::new("docker").args(["rm", "-f", name]).output();
        }
    }
}

// ---------------------------------------------------------------------------
// A plain OCI client (the same code drives registry:3 and the hub)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Plain {
    http: reqwest::Client,
    base: String,
    sent: Arc<AtomicU64>,
    received: Arc<AtomicU64>,
}

impl Plain {
    fn new(base: &str) -> Plain {
        Plain {
            http: reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .build()
                .unwrap(),
            base: base.to_string(),
            sent: Arc::new(AtomicU64::new(0)),
            received: Arc::new(AtomicU64::new(0)),
        }
    }

    async fn head(&self, repo: &str, digest: &str) -> anyhow::Result<bool> {
        Ok(self
            .http
            .head(format!("{}/v2/{repo}/blobs/{digest}", self.base))
            .send()
            .await?
            .status()
            .is_success())
    }

    /// Docker's way: HEAD, POST for a session, PUT the body with the digest.
    async fn push_blob(
        &self,
        repo: &str,
        path: &Path,
        digest: &str,
        size: u64,
    ) -> anyhow::Result<()> {
        if self.head(repo, digest).await? {
            return Ok(());
        }
        let r = self
            .http
            .post(format!("{}/v2/{repo}/blobs/uploads/", self.base))
            .send()
            .await?;
        let loc = r
            .headers()
            .get("location")
            .context("no Location")?
            .to_str()?
            .to_string();
        let url = if loc.starts_with("http") {
            loc
        } else {
            format!("{}{loc}", self.base)
        };
        let sep = if url.contains('?') { '&' } else { '?' };
        let file = tokio::fs::File::open(path).await?;
        let sent = self.sent.clone();
        let stream = tokio_util::io::ReaderStream::with_capacity(file, 1 << 20).map(move |c| {
            if let Ok(b) = &c {
                sent.fetch_add(b.len() as u64, Ordering::Relaxed);
            }
            c
        });
        let r = self
            .http
            .put(format!("{url}{sep}digest={digest}"))
            .header("content-length", size)
            .header("content-type", "application/octet-stream")
            .body(reqwest::Body::wrap_stream(stream))
            .send()
            .await?;
        if !r.status().is_success() {
            bail!("PUT blob {digest}: {}", r.status());
        }
        Ok(())
    }

    async fn push_manifest(&self, repo: &str, tag: &str, manifest: &[u8]) -> anyhow::Result<()> {
        self.sent
            .fetch_add(manifest.len() as u64, Ordering::Relaxed);
        let r = self
            .http
            .put(format!("{}/v2/{repo}/manifests/{tag}", self.base))
            .header("content-type", "application/vnd.oci.image.manifest.v1+json")
            .body(manifest.to_vec())
            .send()
            .await?;
        if !r.status().is_success() {
            bail!(
                "PUT manifest: {} {}",
                r.status(),
                r.text().await.unwrap_or_default()
            );
        }
        Ok(())
    }

    async fn pull_blob(&self, repo: &str, digest: &str, dest: &Path) -> anyhow::Result<()> {
        let r = self
            .http
            .get(format!("{}/v2/{repo}/blobs/{digest}", self.base))
            .send()
            .await?;
        if !r.status().is_success() {
            bail!("GET blob {digest}: {}", r.status());
        }
        let mut f = tokio::fs::File::create(dest).await?;
        let mut s = r.bytes_stream();
        while let Some(c) = s.next().await {
            let c = c?;
            self.received.fetch_add(c.len() as u64, Ordering::Relaxed);
            tokio::io::AsyncWriteExt::write_all(&mut f, &c).await?;
        }
        Ok(())
    }

    async fn pull_manifest(&self, repo: &str, tag: &str) -> anyhow::Result<Vec<u8>> {
        let r = self
            .http
            .get(format!("{}/v2/{repo}/manifests/{tag}", self.base))
            .header("accept", "application/vnd.oci.image.manifest.v1+json")
            .send()
            .await?;
        let b = r.bytes().await?.to_vec();
        self.received.fetch_add(b.len() as u64, Ordering::Relaxed);
        Ok(b)
    }
}

struct Image {
    manifest: Vec<u8>,
    blobs: Vec<(PathBuf, String, u64)>,
}

fn file_digest(path: &Path) -> anyhow::Result<(String, u64)> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let n = std::io::copy(&mut f, &mut h)?;
    Ok((format!("sha256:{}", hex::encode(h.finalize())), n))
}

/// A ModelPack-shaped manifest over `files` (config blob written beside them).
fn make_image(files: &[PathBuf], cfg_dir: &Path) -> anyhow::Result<Image> {
    let cfg_path = cfg_dir.join("config.blob");
    std::fs::write(&cfg_path, b"{}")?;
    let (cd, cs) = file_digest(&cfg_path)?;
    let mut blobs = vec![(cfg_path, cd.clone(), cs)];
    let mut layers = Vec::new();
    for f in files {
        let (d, n) = file_digest(f)?;
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        layers.push(json!({
            "mediaType": "application/vnd.cncf.model.weight.v1.raw", "digest": d, "size": n,
            "annotations": { "org.cncf.model.filepath": name, "org.opencontainers.image.title": name },
        }));
        blobs.push((f.clone(), d, n));
    }
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "artifactType": "application/vnd.cncf.model.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cd, "size": cs },
        "layers": layers,
    });
    Ok(Image {
        manifest: serde_json::to_vec(&m)?,
        blobs,
    })
}

async fn push_image(
    c: &Plain,
    repo: &str,
    tag: &str,
    img: &Image,
    parallel: usize,
) -> anyhow::Result<()> {
    let results: Vec<anyhow::Result<()>> = futures::stream::iter(img.blobs.iter().cloned())
        .map(|(p, d, n)| {
            let (c, repo) = (c.clone(), repo.to_string());
            async move { c.push_blob(&repo, &p, &d, n).await }
        })
        .buffer_unordered(parallel)
        .collect()
        .await;
    for r in results {
        r?;
    }
    c.push_manifest(repo, tag, &img.manifest).await
}

async fn pull_image(
    c: &Plain,
    repo: &str,
    tag: &str,
    dest: &Path,
    parallel: usize,
) -> anyhow::Result<()> {
    let m: Value = serde_json::from_slice(&c.pull_manifest(repo, tag).await?)?;
    let mut digests: Vec<(String, u64)> =
        vec![(m["config"]["digest"].as_str().unwrap().to_string(), 2)];
    for l in m["layers"].as_array().unwrap() {
        digests.push((
            l["digest"].as_str().unwrap().to_string(),
            l["size"].as_u64().unwrap(),
        ));
    }
    std::fs::create_dir_all(dest)?;
    let results: Vec<anyhow::Result<()>> = futures::stream::iter(digests)
        .map(|(d, _)| {
            let (c, repo, dest) = (c.clone(), repo.to_string(), dest.to_path_buf());
            async move {
                let p = dest.join(d.replace(':', "-"));
                if p.exists() {
                    return Ok(());
                }
                c.pull_blob(&repo, &d, &p).await
            }
        })
        .buffer_unordered(parallel)
        .collect()
        .await;
    for r in results {
        r?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scenario: chunker
// ---------------------------------------------------------------------------

fn scenario_chunker(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("chunker");
    let corpus = generate_corpus(&dir, 64, args.seed)?;
    let base = std::fs::read(&corpus.models[0].files[0])?;
    let finetuned = std::fs::read(dir.join("finetune.safetensors"))?;
    let renamed_gguf = std::fs::read(dir.join("base-renamed.gguf"))?;
    let gguf = std::fs::read(dir.join("base.gguf"))?;
    let mut rows = Vec::new();
    for avg in [16u32, 32, 64, 128, 256, 1024] {
        let params = Params {
            min: (avg << 10) / 4,
            avg: avg << 10,
            max: (avg << 10) * 4,
        };
        params.validate().map_err(|e| anyhow!(e))?;
        let cdc = Cdc::new(params);
        let t = Instant::now();
        let lens = cdc.split(&base);
        let secs = t.elapsed().as_secs_f64();
        let ids = |d: &[u8], lens: &[usize]| {
            let mut at = 0;
            lens.iter()
                .map(|n| {
                    let id = ChunkId::of(&d[at..at + n]);
                    at += n;
                    (id, *n)
                })
                .collect::<Vec<_>>()
        };
        let mut edited = base.clone();
        edited.splice(
            base.len() / 2..base.len() / 2,
            b"0123456789abcdef".iter().copied(),
        );
        let a: HashSet<ChunkId> = ids(&base, &lens).into_iter().map(|x| x.0).collect();
        let b = ids(&edited, &cdc.split(&edited));
        let shared_bytes: usize = b.iter().filter(|(i, _)| a.contains(i)).map(|x| x.1).sum();
        let plain_ft = {
            let fa: HashSet<ChunkId> = ids(&base, &lens).into_iter().map(|x| x.0).collect();
            let fb = ids(&finetuned, &cdc.split(&finetuned));
            fb.iter()
                .filter(|(i, _)| fa.contains(i))
                .map(|x| x.1)
                .sum::<usize>()
        };
        // format-aware, through a file
        let tmp = dir.join("fa.tmp");
        let write_chunks = |d: &[u8]| -> anyhow::Result<Vec<chunker::ChunkRef>> {
            std::fs::write(&tmp, d)?;
            let f = File::open(&tmp)?;
            Ok(chunker::chunk_whole_file(&f, d.len() as u64, params, 4)?.1)
        };
        let ga: HashSet<ChunkId> = write_chunks(&gguf)?.into_iter().map(|c| c.id).collect();
        let gb = write_chunks(&renamed_gguf)?;
        let fa_shared: u64 = gb
            .iter()
            .filter(|c| ga.contains(&c.id))
            .map(|c| u64::from(c.len))
            .sum();
        let fsa: HashSet<ChunkId> = write_chunks(&base)?.into_iter().map(|c| c.id).collect();
        let fsb = write_chunks(&finetuned)?;
        let fsa_shared: u64 = fsb
            .iter()
            .filter(|c| fsa.contains(&c.id))
            .map(|c| u64::from(c.len))
            .sum();
        rows.push(vec![
            format!("{avg} KiB"),
            format!("{:.0}", mib(base.len() as u64) / secs),
            format!("{}", lens.len()),
            format!("{:.1}", lens.len() as f64 * 36.0 / 1024.0),
            format!("{:.1}%", shared_bytes as f64 * 100.0 / edited.len() as f64),
            format!("{:.1}%", plain_ft as f64 * 100.0 / finetuned.len() as f64),
            format!("{:.1}%", fsa_shared as f64 * 100.0 / finetuned.len() as f64),
            format!(
                "{:.1}%",
                fa_shared as f64 * 100.0 / renamed_gguf.len() as f64
            ),
        ]);
    }
    table(
        "Chunk size: speed, index size and how much survives an edit",
        &[
            "average",
            "gear CDC MiB/s (1 thread)",
            "chunks in 32 MiB",
            "recipe KiB",
            "reused after a 16 byte insertion (plain)",
            "reused, fine-tune (plain)",
            "reused, fine-tune (format-aware)",
            "reused, renamed GGUF (format-aware)",
        ],
        &rows,
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

// ---------------------------------------------------------------------------
// Scenario: dedup
// ---------------------------------------------------------------------------

fn cdc_unique_bytes(files: &[PathBuf], params: Params) -> anyhow::Result<u64> {
    let mut seen: HashSet<ChunkId> = HashSet::new();
    let mut total = 0u64;
    for f in files {
        let file = File::open(f)?;
        let size = file.metadata()?.len();
        let seg = [chunker::Segment {
            start: 0,
            end: size,
        }];
        for c in chunker::chunk_file(&file, &seg, params, 4)? {
            if seen.insert(c.id) {
                total += u64::from(c.len);
            }
        }
    }
    Ok(total)
}

fn ingest_all(
    corpus: &Corpus,
    root: &Path,
    cfg: StoreConfig,
    modeled: bool,
) -> anyhow::Result<(u64, llmman::hub::clone::Usage, u64, u64, u64)> {
    let cloner: Box<dyn llmman::hub::clone::Cloner> = if modeled {
        Box::new(RecordingCloner::new(4096))
    } else {
        std::fs::create_dir_all(root)?;
        llmman::hub::clone::detect(root)
    };
    let store = HubStore::open(root, cfg, Some(cloner))?;
    let mut logical = 0u64;
    for m in &corpus.models {
        for f in &m.files {
            let mut staged = store.new_staged()?;
            let mut r = File::open(f)?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = std::io::Read::read(&mut r, &mut buf)?;
                if n == 0 {
                    break;
                }
                staged.write(&buf[..n])?;
            }
            logical += staged.size;
            store.publish(staged, None).map_err(|e| anyhow!("{e}"))?;
        }
    }
    let usage = store.usage();
    let c = &store.counters;
    Ok((
        logical,
        usage,
        c.chunk_matched_bytes.load(Ordering::Relaxed),
        c.cloned_bytes.load(Ordering::Relaxed),
        c.clone_lost_to_alignment_bytes.load(Ordering::Relaxed),
    ))
}

fn sharing_verdict(fs: &str, cloner: &dyn llmman::hub::clone::Cloner) -> String {
    if cloner.supported() {
        format!(
            "Filesystem sub-file sharing: MEASURED on this filesystem ({fs}, {}, block size {} bytes). The \"this filesystem\" rows clone with the kernel and their physical and shared-extent columns come from FIEMAP; the MODELED rows copy bytes and count the ranges a 4 KiB reflink filesystem would share.",
            cloner.name(),
            cloner.block_size()
        )
    } else {
        format!(
            "Filesystem sub-file sharing: NOT VERIFIED on a reflink filesystem here (the work directory's filesystem, {fs}, has none). The MODELED rows copy bytes and count the ranges a 4 KiB reflink filesystem would share; verify with:\n  llmman-hub-bench dedup --work-dir /path/on/btrfs-or-xfs-reflink"
        )
    }
}

async fn scenario_dedup(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("dedup");
    let _ = std::fs::remove_dir_all(&dir);
    let corpus = generate_corpus(&dir.join("corpus"), args.scale_mib, args.seed)?;
    let all_files: Vec<PathBuf> = corpus.models.iter().flat_map(|m| m.files.clone()).collect();
    let mut unique: HashMap<String, u64> = HashMap::new();
    let mut logical_total = 0u64;
    for f in &all_files {
        let (d, n) = file_digest(f)?;
        logical_total += n;
        unique.insert(d, n);
    }
    let unique_bytes: u64 = unique.values().sum();
    println!(
        "\ncorpus: {} models, {} files, {:.1} MiB pushed in total ({:.1} MiB of distinct files)",
        corpus.models.len(),
        all_files.len(),
        mib(logical_total),
        mib(unique_bytes)
    );
    for m in &corpus.models {
        let sz: u64 = m
            .files
            .iter()
            .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()))
            .sum();
        println!(
            "  {:<32} {:>8.1} MiB  {}",
            m.name,
            mib(sz),
            m.files
                .iter()
                .map(|f| f.file_name().unwrap().to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let params = Params::DEFAULT;
    let cloner = llmman::hub::clone::detect(&dir);
    let mut rows = Vec::new();
    let mut hub_physical = 0u64;
    let mut hub_whole = 0u64;
    for (label, mode, modeled) in [
        ("hub, whole-blob only", ChunkMode::Off, false),
        (
            "hub, plain CDC + block cloning, this filesystem",
            ChunkMode::Plain,
            false,
        ),
        (
            "hub, format-aware CDC + block cloning, this filesystem",
            ChunkMode::FormatAware,
            false,
        ),
        (
            "hub, plain CDC + block cloning, MODELED 4 KiB reflink",
            ChunkMode::Plain,
            true,
        ),
        (
            "hub, format-aware CDC + block cloning, MODELED 4 KiB reflink",
            ChunkMode::FormatAware,
            true,
        ),
    ] {
        let root = dir.join(format!("hub-{}", rows.len()));
        let cfg = StoreConfig {
            chunking: mode,
            params,
            hash_threads: 4,
            ..StoreConfig::default()
        };
        let (logical, usage, matched, cloned, lost) = ingest_all(&corpus, &root, cfg, modeled)?;
        let stored = usage.stored_bytes();
        // A modeled run copies the bytes and records which ranges a reflink filesystem would have shared.
        let physical = if modeled {
            stored.saturating_sub(cloned)
        } else {
            stored
        };
        if label.starts_with("hub, format-aware CDC + block cloning, this") {
            hub_physical = physical;
        }
        if mode == ChunkMode::Off {
            hub_whole = physical;
        }
        rows.push(vec![
            label.to_string(),
            format!("{:.1}", mib(logical)),
            format!("{:.1}", mib(physical)),
            usage
                .shared_extent_bytes
                .filter(|_| !modeled)
                .map_or("n/a".into(), |s| format!("{:.1}", mib(s))),
            format!("{:.1}", mib(matched)),
            format!("{:.1}", mib(cloned)),
            format!("{:.1}", mib(lost)),
            format!("{:.2}", logical as f64 / physical.max(1) as f64),
        ]);
        let _ = std::fs::remove_dir_all(&root);
    }
    // registry:3 (layer-level), measured on disk
    let mut registry_physical = 0u64;
    let mut registry_wire = 0u64;
    if !args.no_docker {
        let rdata = dir.join("registry");
        let reg = Proc::registry(args, args.port_base, &rdata)?;
        let c = Plain::new(&reg.base);
        for (i, m) in corpus.models.iter().enumerate() {
            let img = make_image(&m.files, &dir)?;
            push_image(&c, "bench/m", &format!("t{i}"), &img, 3).await?;
        }
        registry_wire = c.sent.load(Ordering::Relaxed);
        drop(reg);
        let files = walk_files(&rdata.join("docker/registry/v2/blobs"));
        registry_physical = llmman::hub::clone::usage_of(files).stored_bytes();
    }
    rows.push(vec![
        "registry:3 (layer-level dedup), docker, measured on disk".into(),
        format!("{:.1}", mib(logical_total)),
        if args.no_docker {
            "n/a".into()
        } else {
            format!("{:.1}", mib(registry_physical))
        },
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        if registry_physical > 0 {
            format!("{:.2}", logical_total as f64 / registry_physical as f64)
        } else {
            "n/a".into()
        },
    ]);
    rows.push(vec![
        "Hugging Face LFS model: physical = distinct sha256 files (MODEL)".into(),
        format!("{:.1}", mib(logical_total)),
        format!("{:.1}", mib(unique_bytes)),
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        format!("{:.2}", logical_total as f64 / unique_bytes as f64),
    ]);
    let xet = cdc_unique_bytes(
        &all_files,
        Params {
            min: 8 << 10,
            avg: 64 << 10,
            max: 128 << 10,
        },
    )?;
    rows.push(vec![
        "Hugging Face Xet model: distinct 64 KiB-average chunks (MODEL, not the service)".into(),
        format!("{:.1}", mib(logical_total)),
        format!("{:.1}", mib(xet)),
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        "n/a".into(),
        format!("{:.2}", logical_total as f64 / xet as f64),
    ]);
    table(
        "De-duplication: physical bytes stored (MiB)",
        &[
            "system",
            "pushed",
            "physical",
            "shared extents",
            "CDC-matched",
            "cloned",
            "lost to block alignment",
            "ratio",
        ],
        &rows,
    );
    let mut v = Vec::new();
    if registry_physical > 0 {
        v.push(vec![
            "hub (this filesystem) vs registry:3, physical bytes".to_string(),
            verdict(hub_physical as f64, registry_physical as f64, true),
        ]);
    }
    v.push(vec![
        "hub (this filesystem) vs HF LFS model, physical bytes".into(),
        verdict(hub_physical as f64, unique_bytes as f64, true),
    ]);
    v.push(vec![
        "hub (this filesystem) vs HF Xet model, physical bytes".into(),
        verdict(hub_physical as f64, xet as f64, true),
    ]);
    v.push(vec![
        "hub format-aware vs whole-blob only, this filesystem".into(),
        verdict(hub_physical as f64, hub_whole as f64, true),
    ]);
    table(
        "Verdicts (physical bytes, lower is better)",
        &["row", "verdict"],
        &v,
    );

    // Wire bytes with the hub protocol: push the six models in order to one hub, in process.
    let wire = hub_wire_bytes(args, &corpus, &dir).await?;
    let mut wrows = vec![vec![
        "plain OCI client, layer-level (HEAD skips known digests)".to_string(),
        format!(
            "{:.1}",
            mib(if registry_wire > 0 {
                registry_wire
            } else {
                wire.1
            })
        ),
        "-".into(),
    ]];
    wrows.push(vec![
        "hub protocol client (only missing chunks)".into(),
        format!("{:.1}", mib(wire.0)),
        verdict(wire.0 as f64, wire.1 as f64, true),
    ]);
    table(
        "Bytes on the wire to push all six models (payload bytes sent, MiB)",
        &["client", "sent", "vs plain OCI"],
        &wrows,
    );
    println!("\n{}", sharing_verdict(&fs_name(&dir), cloner.as_ref()));
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(es) = std::fs::read_dir(dir) {
        for e in es.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk_files(&p));
            } else {
                out.push(p);
            }
        }
    }
    out
}

/// Starts an in-process hub; returns its base URL and a shutdown handle.
async fn in_process_hub(
    root: &Path,
    configure: impl FnOnce(&mut HubOptions),
) -> anyhow::Result<(String, Arc<Hub>, tokio::sync::oneshot::Sender<()>)> {
    let mut o = HubOptions::new(root);
    o.scan = ScanPolicy {
        image_layers: false,
        enabled: false,
        block_on: None,
        mode: ScanMode::Inline,
    };
    configure(&mut o);
    let hub = tokio::task::spawn_blocking(move || Hub::open(o)).await??;
    let (btx, brx) = tokio::sync::oneshot::channel();
    let (stx, srx) = tokio::sync::oneshot::channel::<()>();
    let h = hub.clone();
    tokio::spawn(async move {
        let _ = llmman::hub::serve(
            h,
            ServeConfig {
                listen: "127.0.0.1:0".parse().unwrap(),
                tls: None,
                limits: Limits::default(),
            },
            Some(btx),
            async move {
                let _ = srx.await;
            },
        )
        .await;
    });
    let addr = brx.await?;
    Ok((format!("127.0.0.1:{}", addr.port()), hub, stx))
}

async fn hub_wire_bytes(args: &Args, corpus: &Corpus, dir: &Path) -> anyhow::Result<(u64, u64)> {
    let (authority, _hub, _stop) = in_process_hub(&dir.join("wire-hub"), |_| {}).await?;
    let client_store = dir.join("wire-client");
    let opts = llmman::hub::client::ClientOpts {
        concurrency: 8,
        ..Default::default()
    };
    let mut sent = 0u64;
    let mut plain_known: HashSet<String> = HashSet::new();
    let mut plain_sent = 0u64;
    let store = llmman::storage::OciStore::open(&client_store)?;
    for (i, m) in corpus.models.iter().enumerate() {
        let src = dir.join(format!("wire-src-{i}"));
        std::fs::create_dir_all(&src)?;
        for f in &m.files {
            let _ = std::fs::remove_file(src.join(f.file_name().unwrap()));
            std::fs::hard_link(f, src.join(f.file_name().unwrap()))
                .or_else(|_| std::fs::copy(f, src.join(f.file_name().unwrap())).map(|_| ()))?;
        }
        let reference = format!("{authority}/bench/m:t{i}");
        store.build(&src, &reference, &Default::default(), true)?;
        let rep = llmman::hub::client::push(&client_store, &reference, &opts).await?;
        sent += rep.bytes_transferred;
        for f in &m.files {
            let (d, n) = file_digest(f)?;
            if plain_known.insert(d) {
                plain_sent += n;
            }
        }
    }
    let _ = args;
    Ok((sent, plain_sent))
}

// ---------------------------------------------------------------------------
// Scenario: push and pull
// ---------------------------------------------------------------------------

struct Workload {
    name: &'static str,
    files: Vec<PathBuf>,
}

fn workloads(dir: &Path, mib_total: u64, seed: u64) -> anyhow::Result<Vec<Workload>> {
    let mut out = Vec::new();
    let huge = dir.join("huge");
    std::fs::create_dir_all(&huge)?;
    write_big(&huge.join("model.bin"), mib_total << 20, seed)?;
    out.push(Workload {
        name: "one huge file",
        files: vec![huge.join("model.bin")],
    });
    let small = dir.join("small");
    std::fs::create_dir_all(&small)?;
    let mut files = Vec::new();
    for i in 0..400u64 {
        let p = small.join(format!("f{i:04}.json"));
        std::fs::write(
            &p,
            Rng::new(seed + i).bytes(4096 + (i as usize % 16) * 1024),
        )?;
        files.push(p);
    }
    out.push(Workload {
        name: "400 small files",
        files,
    });
    let mixed = dir.join("mixed");
    std::fs::create_dir_all(&mixed)?;
    let mut files = Vec::new();
    write_big(&mixed.join("w.bin"), (mib_total / 2) << 20, seed + 1)?;
    files.push(mixed.join("w.bin"));
    for i in 0..60u64 {
        let p = mixed.join(format!("s{i:03}.txt"));
        std::fs::write(&p, Rng::new(seed + 500 + i).bytes(20_000))?;
        files.push(p);
    }
    out.push(Workload {
        name: "mixed repo",
        files,
    });
    Ok(out)
}

fn write_big(path: &Path, len: u64, seed: u64) -> anyhow::Result<()> {
    let mut f = std::io::BufWriter::new(File::create(path)?);
    let mut rng = Rng::new(seed);
    let mut left = len;
    let mut buf = vec![0u8; 1 << 20];
    while left > 0 {
        let n = left.min(buf.len() as u64) as usize;
        rng.fill(&mut buf[..n]);
        f.write_all(&buf[..n])?;
        left -= n as u64;
    }
    Ok(())
}

#[derive(Default, Clone)]
struct Sample {
    secs: f64,
    sent: u64,
    received: u64,
    cpu: f64,
    rss: f64,
}

fn summarize(name: &str, samples: &[Sample], bytes: u64) -> Vec<String> {
    let (t, t95) = median_p95(samples.iter().map(|s| s.secs).collect());
    let (cpu, _) = median_p95(samples.iter().map(|s| s.cpu).collect());
    let (rss, _) = median_p95(samples.iter().map(|s| s.rss).collect());
    let (wire, _) = median_p95(
        samples
            .iter()
            .map(|s| (s.sent + s.received) as f64)
            .collect(),
    );
    vec![
        name.to_string(),
        format!("{t:.2}"),
        format!("{t95:.2}"),
        format!("{:.0}", mib(bytes) / t.max(1e-9)),
        format!("{:.1}", wire / (1 << 20) as f64),
        format!("{cpu:.2}"),
        format!("{rss:.0}"),
    ]
}

/// Cold and warm push and pull of `w` against one target, in one fresh server.
#[allow(clippy::too_many_arguments)]
async fn pushpull_run(
    args: &Args,
    dir: &Path,
    w: &Workload,
    target: &str,
    hub_flags: &[&str],
    run: usize,
    img: &Image,
) -> anyhow::Result<[Sample; 4]> {
    let data = dir.join(format!("srv-{run}"));
    let _ = std::fs::remove_dir_all(&data);
    let port = args.port_base + 1 + (run % 8) as u16;
    let server = if target == "registry:3" {
        Proc::registry(args, port, &data)?
    } else {
        Proc::hub(args, port, &data, hub_flags)?
    };
    let local = dir.join(format!("client-{run}"));
    let _ = std::fs::remove_dir_all(&local);
    let dest = dir.join(format!("pull-{run}"));
    let _ = std::fs::remove_dir_all(&dest);
    let authority = server.base.trim_start_matches("http://").to_string();
    let plain = Plain::new(&server.base);
    let sample = |t: Instant, cpu0: f64, sent: u64, received: u64| Sample {
        secs: t.elapsed().as_secs_f64(),
        sent,
        received,
        cpu: cpu_seconds(server.pid) - cpu0,
        rss: peak_rss_mib(server.pid),
    };
    let out = if target.contains("hub-protocol client") {
        let store = llmman::storage::OciStore::open(&local)?;
        let src = dir.join(format!("src-{run}"));
        let _ = std::fs::remove_dir_all(&src);
        std::fs::create_dir_all(&src)?;
        for f in &w.files {
            std::fs::hard_link(f, src.join(f.file_name().unwrap()))
                .or_else(|_| std::fs::copy(f, src.join(f.file_name().unwrap())).map(|_| ()))?;
        }
        for tag in ["cold", "warm"] {
            store.build(
                &src,
                &format!("{authority}/bench/m:{tag}"),
                &Default::default(),
                true,
            )?;
        }
        let opts = llmman::hub::client::ClientOpts {
            concurrency: 8,
            ..Default::default()
        };
        let (cold, warm) = (
            format!("{authority}/bench/m:cold"),
            format!("{authority}/bench/m:warm"),
        );
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        let rep = llmman::hub::client::push(&local, &cold, &opts).await?;
        let cold_push = sample(t, c, rep.bytes_transferred, 0);
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        let rep = llmman::hub::client::push(&local, &warm, &opts).await?;
        let warm_push = sample(t, c, rep.bytes_transferred, 0);
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        let rep = llmman::hub::client::pull(&dest, &cold, &opts).await?;
        let cold_pull = sample(t, c, 0, rep.bytes_transferred);
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        let rep = llmman::hub::client::pull(&dest, &warm, &opts).await?;
        let warm_pull = sample(t, c, 0, rep.bytes_transferred);
        [cold_push, warm_push, cold_pull, warm_pull]
    } else {
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        push_image(&plain, "bench/m", "cold", img, 3).await?;
        let cold_push = sample(t, c, plain.sent.swap(0, Ordering::Relaxed), 0);
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        push_image(&plain, "bench/m", "warm", img, 3).await?;
        let warm_push = sample(t, c, plain.sent.swap(0, Ordering::Relaxed), 0);
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        pull_image(&plain, "bench/m", "cold", &dest, 3).await?;
        let cold_pull = sample(t, c, 0, plain.received.swap(0, Ordering::Relaxed));
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        pull_image(&plain, "bench/m", "warm", &dest, 3).await?;
        let warm_pull = sample(t, c, 0, plain.received.swap(0, Ordering::Relaxed));
        [cold_push, warm_push, cold_pull, warm_pull]
    };
    drop(server);
    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&local);
    let _ = std::fs::remove_dir_all(&dest);
    Ok(out)
}

const CASES: [&str; 4] = [
    "cold push",
    "warm push (same content, new tag)",
    "cold pull",
    "warm pull (client has the blobs)",
];

async fn scenario_pushpull(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("pushpull");
    let _ = std::fs::remove_dir_all(&dir);
    let loads = workloads(&dir.join("corpus"), args.scale_mib.min(512), args.seed)?;
    let hdr = [
        "case",
        "median s",
        "p95 s",
        "MiB/s (payload)",
        "wire MiB (median)",
        "server CPU s",
        "server peak RSS MiB",
    ];
    let targets: Vec<(&str, Vec<&str>)> = [
        ("registry:3", vec![]),
        ("hub, plain OCI client", vec!["--no-scan"]),
        (
            "hub, plain OCI client, --no-fsync",
            vec!["--no-scan", "--no-fsync"],
        ),
        ("hub, hub-protocol client", vec!["--no-scan"]),
        (
            "hub, hub-protocol client, --no-fsync",
            vec!["--no-scan", "--no-fsync"],
        ),
    ]
    .into_iter()
    .filter(|(t, _)| !(*t == "registry:3" && args.no_docker))
    .collect();
    println!("\ndisk probe before: {}", disk_probe(&args.work_dir)?);
    for w in &loads {
        let total: u64 = w
            .files
            .iter()
            .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()))
            .sum();
        let img = make_image(&w.files, &dir)?;
        // Runs are the outer loop and the targets rotate inside it, so a slow stretch of this
        // shared disk lands on every target alike instead of on whichever ran then.
        let mut samples: HashMap<(usize, usize), Vec<Sample>> = HashMap::new();
        for run in 0..args.runs {
            for (ti, (target, flags)) in targets.iter().enumerate() {
                let out = pushpull_run(args, &dir, w, target, flags, run, &img).await?;
                for (ci, s) in out.into_iter().enumerate() {
                    samples.entry((ti, ci)).or_default().push(s);
                }
            }
        }
        let mut rows = Vec::new();
        let mut secs: HashMap<(&str, usize), f64> = HashMap::new();
        for (ti, (target, _)) in targets.iter().enumerate() {
            for (ci, case) in CASES.iter().enumerate() {
                let s = &samples[&(ti, ci)];
                rows.push(summarize(&format!("{target}: {case}"), s, total));
                secs.insert(
                    (target, ci),
                    median_p95(s.iter().map(|x| x.secs).collect()).0,
                );
            }
        }
        table(
            &format!(
                "{} ({:.0} MiB), loopback, {} runs, targets interleaved",
                w.name,
                mib(total),
                args.runs
            ),
            &hdr,
            &rows,
        );
        if !args.no_docker {
            let mut v = Vec::new();
            for (ci, case) in CASES.iter().enumerate() {
                for hub in ["hub, plain OCI client", "hub, plain OCI client, --no-fsync"] {
                    v.push(vec![
                        format!("{hub} vs registry:3, {case}, wall time"),
                        verdict(secs[&(hub, ci)], secs[&("registry:3", ci)], true),
                    ]);
                }
            }
            table("Verdicts (median wall time, lower is better; both over loopback with the same client code)", &["row", "verdict"], &v);
        }
    }
    println!("\ndisk probe after: {}", disk_probe(&args.work_dir)?);
    resume_scenario(args, &dir).await?;
    concurrency_scenario(args, &dir).await?;
    hf_scenario(args, &dir).await?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// Sustained write speed of the work directory's disk right now: random data, `fdatasync`ed, three times.
fn disk_probe(dir: &Path) -> anyhow::Result<String> {
    let path = dir.join("disk-probe.tmp");
    let data = Rng::new(99).bytes(64 << 20);
    let mut speeds = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        let mut f = File::create(&path)?;
        f.write_all(&data)?;
        f.sync_data()?;
        speeds.push(mib(data.len() as u64) / t.elapsed().as_secs_f64());
        drop(f);
        std::fs::remove_file(&path)?;
    }
    Ok(format!(
        "64 MiB written and fdatasync'ed three times: {}  MiB/s (this host shares its disk with other jobs, so write speed varies from run to run)",
        speeds.iter().map(|s| format!("{s:.0}")).collect::<Vec<_>>().join(", ")
    ))
}

async fn resume_scenario(args: &Args, dir: &Path) -> anyhow::Result<()> {
    let file = dir.join("resume.bin");
    write_big(&file, 64 << 20, args.seed + 9)?;
    let (digest, size) = file_digest(&file)?;
    let data = std::fs::read(&file)?;
    let mut rows = Vec::new();
    for target in ["registry:3", "hub"] {
        if target == "registry:3" && args.no_docker {
            continue;
        }
        let d = dir.join(format!("resume-{}", target.replace(':', "-")));
        let _ = std::fs::remove_dir_all(&d);
        let server = if target == "hub" {
            Proc::hub(args, args.port_base + 20, &d, &["--no-scan"])?
        } else {
            Proc::registry(args, args.port_base + 20, &d)?
        };
        let http = reqwest::Client::new();
        let r = http
            .post(format!("{}/v2/bench/r/blobs/uploads/", server.base))
            .send()
            .await?;
        let loc = r.headers()["location"].to_str()?.to_string();
        let url = if loc.starts_with("http") {
            loc
        } else {
            format!("{}{loc}", server.base)
        };
        // half the bytes, then the connection is gone
        let half = (size / 2) as usize;
        let r = http
            .patch(&url)
            .header("content-range", format!("0-{}", half - 1))
            .body(data[..half].to_vec())
            .send()
            .await?;
        let url2 = r.headers().get("location").map_or(url.clone(), |l| {
            let l = l.to_str().unwrap_or("");
            if l.starts_with("http") {
                l.to_string()
            } else {
                format!("{}{l}", server.base)
            }
        });
        // a new client asks where the upload stands and resumes
        let t = Instant::now();
        let st = http.get(&url2).send().await?;
        let range = st
            .headers()
            .get("range")
            .map_or(String::new(), |r| r.to_str().unwrap_or("").to_string());
        let at: usize = range
            .rsplit('-')
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .map_or(0, |n| n + 1);
        let sep = if url2.contains('?') { '&' } else { '?' };
        let r = http
            .put(format!("{url2}{sep}digest={digest}"))
            .body(data[at..].to_vec())
            .send()
            .await?;
        rows.push(vec![
            target.to_string(),
            format!("{}", r.status()),
            format!("{:.1}", mib(at as u64)),
            format!("{:.1}", mib(size - at as u64)),
            format!("{:.2}", t.elapsed().as_secs_f64()),
        ]);
    }
    table(
        "Resumed upload of a 64 MiB blob (half sent, then the client resumes)",
        &[
            "target",
            "final status",
            "MiB the server kept",
            "MiB re-sent",
            "resume wall s",
        ],
        &rows,
    );
    Ok(())
}

async fn concurrency_scenario(args: &Args, dir: &Path) -> anyhow::Result<()> {
    let cdir = dir.join("clients");
    std::fs::create_dir_all(&cdir)?;
    let max = *args.clients.iter().max().unwrap_or(&1);
    let mut images = Vec::new();
    for i in 0..max {
        let d = cdir.join(format!("c{i}"));
        std::fs::create_dir_all(&d)?;
        let f = d.join("model.bin");
        write_big(&f, args.client_mib << 20, args.seed * 100 + i as u64)?;
        let s = d.join("cfg.json");
        std::fs::write(&s, Rng::new(i as u64).bytes(2000))?;
        images.push(Arc::new(make_image(&[f, s], &d)?));
    }
    let targets: Vec<(&str, Vec<&str>)> = [
        ("registry:3", vec![]),
        ("hub (plain OCI)", vec!["--no-scan"]),
        (
            "hub (plain OCI, --no-fsync)",
            vec!["--no-scan", "--no-fsync"],
        ),
    ]
    .into_iter()
    .filter(|(t, _)| !(*t == "registry:3" && args.no_docker))
    .collect();
    let mut samples: HashMap<(usize, usize), Vec<Sample>> = HashMap::new();
    for run in 0..args.runs.min(5) {
        for (ti, (target, flags)) in targets.iter().enumerate() {
            for (ni, &n) in args.clients.iter().enumerate() {
                let d = dir.join(format!("conc-{run}"));
                let _ = std::fs::remove_dir_all(&d);
                let server = if *target == "registry:3" {
                    Proc::registry(args, args.port_base + 30, &d)?
                } else {
                    Proc::hub(args, args.port_base + 30, &d, flags)?
                };
                let cpu0 = cpu_seconds(server.pid);
                let plain = Plain::new(&server.base);
                let t = Instant::now();
                let mut tasks = Vec::new();
                for (i, img) in images.iter().take(n).enumerate() {
                    let (c, img) = (plain.clone(), img.clone());
                    tasks.push(tokio::spawn(async move {
                        push_image(&c, &format!("bench/c{i}"), "v1", &img, 2).await
                    }));
                }
                for t in tasks {
                    t.await??;
                }
                samples.entry((ti, ni)).or_default().push(Sample {
                    secs: t.elapsed().as_secs_f64(),
                    sent: plain.sent.load(Ordering::Relaxed),
                    cpu: cpu_seconds(server.pid) - cpu0,
                    rss: peak_rss_mib(server.pid),
                    ..Default::default()
                });
                drop(server);
                let _ = std::fs::remove_dir_all(&d);
            }
        }
    }
    let mut rows = Vec::new();
    for (ti, (target, _)) in targets.iter().enumerate() {
        for (ni, &n) in args.clients.iter().enumerate() {
            rows.push(summarize(
                &format!("{target}: {n} concurrent clients"),
                &samples[&(ti, ni)],
                n as u64 * (args.client_mib << 20),
            ));
        }
    }
    table(
        &format!(
            "Concurrent cold pushes ({} MiB per client, targets interleaved)",
            args.client_mib
        ),
        &[
            "case",
            "median s",
            "p95 s",
            "MiB/s (aggregate)",
            "wire MiB",
            "server CPU s",
            "server peak RSS MiB",
        ],
        &rows,
    );
    Ok(())
}

/// One Hugging Face upload (LFS batch, PUTs, commit) and download against a fresh hub.
async fn hf_run(
    args: &Args,
    dir: &Path,
    flags: &[&str],
    run: usize,
    data: &[u8],
    oid: &str,
) -> anyhow::Result<(Sample, Sample)> {
    let d = dir.join(format!("hf-{run}"));
    let _ = std::fs::remove_dir_all(&d);
    let server = Proc::hub(args, args.port_base + 40, &d, flags)?;
    let http = reqwest::Client::new();
    http.post(format!("{}/api/repos/create", server.base))
        .json(&json!({ "name": "m", "organization": "bench" }))
        .send()
        .await?;
    let (t, cpu0) = (Instant::now(), cpu_seconds(server.pid));
    let b: Value = http
        .post(format!(
            "{}/bench/m.git/info/lfs/objects/batch",
            server.base
        ))
        .json(&json!({ "operation": "upload", "objects": [ { "oid": oid, "size": data.len() } ] }))
        .send()
        .await?
        .json()
        .await?;
    let up = &b["objects"][0]["actions"]["upload"];
    let href = up["href"].as_str().context("no upload action")?;
    if up["header"]["chunk_size"].is_string() {
        let chunk: usize = up["header"]["chunk_size"].as_str().unwrap().parse()?;
        let mut parts = Vec::new();
        for (i, c) in data.chunks(chunk).enumerate() {
            let url = up["header"][format!("{:05}", i + 1)]
                .as_str()
                .context("part url")?;
            let r = http.put(url).body(c.to_vec()).send().await?;
            parts.push(json!({ "partNumber": i + 1, "etag": r.headers()["etag"].to_str()? }));
        }
        http.post(href)
            .json(&json!({ "oid": oid, "parts": parts }))
            .send()
            .await?;
    } else {
        http.put(href).body(data.to_vec()).send().await?;
    }
    let nd = format!(
        "{}\n{}\n",
        json!({ "key": "header", "value": { "summary": "bench" } }),
        json!({ "key": "lfsFile", "value": { "path": "hf.bin", "algo": "sha256", "oid": oid, "size": data.len() } })
    );
    let r = http
        .post(format!("{}/api/models/bench/m/commit/main", server.base))
        .header("content-type", "application/x-ndjson")
        .body(nd)
        .send()
        .await?;
    if !r.status().is_success() {
        bail!("commit: {}", r.text().await?);
    }
    let up = Sample {
        secs: t.elapsed().as_secs_f64(),
        sent: data.len() as u64,
        cpu: cpu_seconds(server.pid) - cpu0,
        rss: peak_rss_mib(server.pid),
        ..Default::default()
    };
    let (t, cpu0) = (Instant::now(), cpu_seconds(server.pid));
    let n = http
        .get(format!("{}/bench/m/resolve/main/hf.bin", server.base))
        .send()
        .await?
        .bytes()
        .await?
        .len() as u64;
    let down = Sample {
        secs: t.elapsed().as_secs_f64(),
        received: n,
        cpu: cpu_seconds(server.pid) - cpu0,
        rss: peak_rss_mib(server.pid),
        ..Default::default()
    };
    drop(server);
    let _ = std::fs::remove_dir_all(&d);
    Ok((up, down))
}

async fn hf_scenario(args: &Args, dir: &Path) -> anyhow::Result<()> {
    let file = dir.join("hf.bin");
    write_big(&file, 128 << 20, args.seed + 3)?;
    let data = std::fs::read(&file)?;
    let oid = hex::encode(Sha256::digest(&data));
    let configs: [(&str, Vec<&str>); 3] = [
        ("hub, chunking on (default)", vec!["--no-scan"]),
        (
            "hub, file-level only (--chunking off)",
            vec!["--no-scan", "--chunking", "off"],
        ),
        (
            "hub, chunking on, --no-fsync",
            vec!["--no-scan", "--no-fsync"],
        ),
    ];
    let mut samples: Vec<(Vec<Sample>, Vec<Sample>)> =
        configs.iter().map(|_| Default::default()).collect();
    for run in 0..args.runs.min(5) {
        for (i, (_, flags)) in configs.iter().enumerate() {
            let (u, d) = hf_run(args, dir, flags, run, &data, &oid).await?;
            samples[i].0.push(u);
            samples[i].1.push(d);
        }
    }
    let mut rows = Vec::new();
    for (i, (label, _)) in configs.iter().enumerate() {
        rows.push(summarize(
            &format!("{label}: upload (batch, PUT parts, commit)"),
            &samples[i].0,
            data.len() as u64,
        ));
        rows.push(summarize(
            &format!("{label}: download (resolve)"),
            &samples[i].1,
            data.len() as u64,
        ));
    }
    // The public hub is not self-hostable: a small model, labeled as internet-bound.
    let t = Instant::now();
    let net = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;
    let mut got = 0u64;
    let mut ok = false;
    if let Ok(r) = net
        .get("https://huggingface.co/api/models/sshleifer/tiny-gpt2/tree/main")
        .send()
        .await
    {
        if let Ok(v) = r.json::<Value>().await {
            for f in v.as_array().into_iter().flatten().filter(|f| {
                f["type"] == "file" && f["size"].as_u64().unwrap_or(u64::MAX) < (20 << 20)
            }) {
                if let Ok(r) = net
                    .get(format!(
                        "https://huggingface.co/sshleifer/tiny-gpt2/resolve/main/{}",
                        f["path"].as_str().unwrap()
                    ))
                    .send()
                    .await
                {
                    got += r.bytes().await.map_or(0, |b| b.len() as u64);
                    ok = true;
                }
            }
        }
    }
    if ok {
        rows.push(vec![
            "huggingface.co sshleifer/tiny-gpt2 (INTERNET-BOUND, not comparable to loopback)"
                .into(),
            format!("{:.2}", t.elapsed().as_secs_f64()),
            "-".into(),
            format!("{:.1}", mib(got) / t.elapsed().as_secs_f64()),
            format!("{:.1}", mib(got)),
            "-".into(),
            "-".into(),
        ]);
    } else {
        rows.push(vec![
            "huggingface.co download: NOT RUN (no network)".into(),
            "-".into(),
            "-".into(),
            "-".into(),
            "-".into(),
            "-".into(),
            "-".into(),
        ]);
    }
    table("Hugging Face API: upload and download of a 128 MiB file, loopback; the hosted service is not comparable", &["case", "median s", "p95 s", "MiB/s", "wire MiB", "server CPU s", "server peak RSS MiB"], &rows);
    Ok(())
}

// ---------------------------------------------------------------------------
// Scenario: scan and sign overhead
// ---------------------------------------------------------------------------

/// Runs `configs` (label, server flags) `runs` times, interleaved, pushing `img` cold each time.
async fn interleaved_push(
    args: &Args,
    dir: &Path,
    img: &Image,
    configs: &[(&str, Vec<&str>)],
    runs: usize,
    port: u16,
) -> anyhow::Result<Vec<Vec<Sample>>> {
    let mut samples: Vec<Vec<Sample>> = configs.iter().map(|_| Vec::new()).collect();
    for run in 0..runs {
        for (i, (_, flags)) in configs.iter().enumerate() {
            let d = dir.join(format!("srv-{run}-{i}"));
            let _ = std::fs::remove_dir_all(&d);
            let server = Proc::hub(args, port, &d, flags)?;
            let plain = Plain::new(&server.base);
            let cpu0 = cpu_seconds(server.pid);
            let t = Instant::now();
            push_image(&plain, "bench/m", "v1", img, 3).await?;
            samples[i].push(Sample {
                secs: t.elapsed().as_secs_f64(),
                sent: plain.sent.load(Ordering::Relaxed),
                cpu: cpu_seconds(server.pid) - cpu0,
                rss: peak_rss_mib(server.pid),
                ..Default::default()
            });
            drop(server);
            let _ = std::fs::remove_dir_all(&d);
        }
    }
    Ok(samples)
}

async fn scenario_overhead(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("overhead");
    let _ = std::fs::remove_dir_all(&dir);
    let corpus = generate_corpus(&dir.join("corpus"), args.scale_mib.min(256), args.seed)?;
    let files = corpus.models[0].files.clone();
    let total: u64 = files
        .iter()
        .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()))
        .sum();
    let img = make_image(&files, &dir)?;
    println!("\ndisk probe before: {}", disk_probe(&args.work_dir)?);
    // `--no-fsync` throughout: this isolates the CPU the two features add from the disk's speed.
    let configs: Vec<(&str, Vec<&str>)> = vec![
        ("scan off, signing off", vec!["--no-fsync", "--no-scan"]),
        (
            "scan on, signing off",
            vec!["--no-fsync", "--scan-block-on", "never"],
        ),
        (
            "scan off, signing on",
            vec!["--no-fsync", "--no-scan", "--sign-auto"],
        ),
        (
            "scan on, signing on (--sign-auto, scan on)",
            vec!["--no-fsync", "--sign-auto", "--scan-block-on", "never"],
        ),
    ];
    let samples = interleaved_push(
        args,
        &dir,
        &img,
        &configs,
        args.runs.max(5),
        args.port_base + 50,
    )
    .await?;
    let base = median_p95(samples[0].iter().map(|s| s.secs).collect()).0;
    let mut rows = Vec::new();
    for (i, (label, _)) in configs.iter().enumerate() {
        let med = median_p95(samples[i].iter().map(|s| s.secs).collect()).0;
        let mut row = summarize(label, &samples[i], total);
        row.push(format!("{:+.0}%", (med / base - 1.0) * 100.0));
        rows.push(row);
    }
    table(
        &format!("What \"automatic\" costs: pushing one {:.0} MiB model (manifest PUT included, scan runs before it is answered), --no-fsync, configurations interleaved", mib(total)),
        &["configuration", "median s", "p95 s", "MiB/s", "wire MiB", "server CPU s", "server peak RSS MiB", "vs scan and signing off"],
        &rows,
    );
    println!("\ndisk probe after: {}", disk_probe(&args.work_dir)?);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

async fn scenario_tuning(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("tuning");
    let _ = std::fs::remove_dir_all(&dir);
    let corpus = generate_corpus(&dir.join("corpus"), args.scale_mib.min(512), args.seed)?;
    let files = vec![corpus.models[0].files[0].clone()];
    let total: u64 = std::fs::metadata(&files[0])?.len();
    let img = make_image(&files, &dir)?;
    println!("\ndisk probe before: {}", disk_probe(&args.work_dir)?);
    let durability: Vec<(&str, Vec<&str>)> = vec![
        ("fsync with write-behind (the default)", vec!["--no-scan"]),
        (
            "fsync, --no-write-behind",
            vec!["--no-scan", "--no-write-behind"],
        ),
        (
            "--no-fsync (implies no write-behind)",
            vec!["--no-scan", "--no-fsync"],
        ),
    ];
    let samples = interleaved_push(
        args,
        &dir,
        &img,
        &durability,
        args.runs.max(5),
        args.port_base + 60,
    )
    .await?;
    let rows: Vec<Vec<String>> = durability
        .iter()
        .enumerate()
        .map(|(i, (l, _))| summarize(l, &samples[i], total))
        .collect();
    table(
        &format!("Durability: cold push of one {:.0} MiB safetensors file with a plain OCI client, configurations interleaved (a slow stretch of the shared disk shows in the p95)", mib(total)),
        &["server options", "median s", "p95 s", "MiB/s", "wire MiB", "server CPU s", "server peak RSS MiB"],
        &rows,
    );
    // The CPU-side options, without the disk in the way.
    let cpu: Vec<(&str, Vec<&str>)> = vec![
        (
            "defaults: format-aware chunking before publish, default hash threads",
            vec!["--no-scan", "--no-fsync"],
        ),
        (
            "--chunking plain",
            vec!["--no-scan", "--no-fsync", "--chunking", "plain"],
        ),
        (
            "--chunking off",
            vec!["--no-scan", "--no-fsync", "--chunking", "off"],
        ),
        (
            "--index-async",
            vec!["--no-scan", "--no-fsync", "--index-async"],
        ),
        (
            "--hash-threads 1",
            vec!["--no-scan", "--no-fsync", "--hash-threads", "1"],
        ),
        (
            "--hash-threads 4",
            vec!["--no-scan", "--no-fsync", "--hash-threads", "4"],
        ),
    ];
    let samples = interleaved_push(
        args,
        &dir,
        &img,
        &cpu,
        args.runs.max(5),
        args.port_base + 62,
    )
    .await?;
    let rows: Vec<Vec<String>> = cpu
        .iter()
        .enumerate()
        .map(|(i, (l, _))| summarize(l, &samples[i], total))
        .collect();
    table(
        &format!("Chunking options, --no-fsync: cold push of one {:.0} MiB safetensors file, configurations interleaved", mib(total)),
        &["server options", "median s", "p95 s", "MiB/s", "wire MiB", "server CPU s", "server peak RSS MiB"],
        &rows,
    );
    // Serving: read block size of a whole-file GET, interleaved over block sizes.
    let digest = file_digest(&files[0])?.0;
    let sizes = [64u32, 256, 1024, 4096];
    let mut samples: Vec<Vec<Sample>> = sizes.iter().map(|_| Vec::new()).collect();
    for round in 0..3 {
        for (i, kib) in sizes.iter().enumerate() {
            let d = dir.join(format!("serve-{round}-{i}"));
            let _ = std::fs::remove_dir_all(&d);
            let env_kib = kib.to_string();
            let server = Proc::hub_env(
                args,
                args.port_base + 61,
                &d,
                &["--no-scan", "--no-fsync"],
                &[("LLMMAN_HUB_SERVE_BLOCK_KIB", &env_kib)],
            )?;
            let plain = Plain::new(&server.base);
            push_image(&plain, "bench/m", "v1", &img, 3).await?;
            for _ in 0..5 {
                let cpu0 = cpu_seconds(server.pid);
                let t = Instant::now();
                let r = plain
                    .http
                    .get(format!("{}/v2/bench/m/blobs/{digest}", server.base))
                    .send()
                    .await?;
                let mut st = r.bytes_stream();
                let mut n = 0u64;
                while let Some(c) = st.next().await {
                    n += c?.len() as u64;
                }
                samples[i].push(Sample {
                    secs: t.elapsed().as_secs_f64(),
                    received: n,
                    cpu: cpu_seconds(server.pid) - cpu0,
                    rss: peak_rss_mib(server.pid),
                    ..Default::default()
                });
            }
            drop(server);
            let _ = std::fs::remove_dir_all(&d);
        }
    }
    let rows: Vec<Vec<String>> = sizes
        .iter()
        .enumerate()
        .map(|(i, k)| summarize(&format!("read block {k} KiB"), &samples[i], total))
        .collect();
    table(
        &format!("Serving: whole-file GET of {:.0} MiB (page cache warm), by read block size, 3 servers x 5 reads each, interleaved", mib(total)),
        &["server read size", "median s", "p95 s", "MiB/s", "wire MiB", "server CPU s", "server peak RSS MiB"],
        &rows,
    );
    println!("\ndisk probe after: {}", disk_probe(&args.work_dir)?);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.work_dir)?;
    println!(
        "# llmman-hub-bench\n\n{}\nruns per measurement: {}, corpus scale: {} MiB, seed {}",
        machine_info(&args.work_dir),
        args.runs,
        args.scale_mib,
        args.seed
    );
    let all = matches!(args.scenario, Scenario::All);
    if all || matches!(args.scenario, Scenario::Chunker) {
        scenario_chunker(&args)?;
    }
    if all || matches!(args.scenario, Scenario::Dedup) {
        scenario_dedup(&args).await?;
    }
    if all || matches!(args.scenario, Scenario::Pushpull) {
        scenario_pushpull(&args).await?;
    }
    if all || matches!(args.scenario, Scenario::Overhead) {
        scenario_overhead(&args).await?;
    }
    if all || matches!(args.scenario, Scenario::Tuning) {
        scenario_tuning(&args).await?;
    }
    if all || matches!(args.scenario, Scenario::Images) {
        scenario_images(&args).await?;
    }
    let _ = BTreeMap::<u8, u8>::new();
    Ok(())
}

// ---------------------------------------------------------------------------
// Scenario: container images
// ---------------------------------------------------------------------------

const MT_LAYER_GZ: &str = "application/vnd.oci.image.layer.v1.tar+gzip";

/// An OCI image manifest over layer files (gzip streams of seeded random bytes).
fn make_oci_image(layers: &[PathBuf], dir: &Path) -> anyhow::Result<Image> {
    std::fs::create_dir_all(dir)?;
    let mut blobs = Vec::new();
    let mut descs = Vec::new();
    let mut diff_ids = Vec::new();
    for f in layers {
        let (d, n) = file_digest(f)?;
        descs.push(json!({ "mediaType": MT_LAYER_GZ, "digest": d, "size": n }));
        diff_ids.push(d.clone());
        blobs.push((f.clone(), d, n));
    }
    let cfg = serde_json::to_vec(&json!({
        "architecture": "amd64", "os": "linux", "config": {},
        "rootfs": { "type": "layers", "diff_ids": diff_ids },
    }))?;
    let cfg_path = dir.join("config.blob");
    std::fs::write(&cfg_path, &cfg)?;
    let (cd, cs) = file_digest(&cfg_path)?;
    blobs.insert(0, (cfg_path, cd.clone(), cs));
    let m = json!({
        "schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": { "mediaType": "application/vnd.oci.image.config.v1+json", "digest": cd, "size": cs },
        "layers": descs,
    });
    Ok(Image {
        manifest: serde_json::to_vec(&m)?,
        blobs,
    })
}

/// A real gzip stream of `len` seeded random bytes (so about `len` bytes on disk, as a compressed layer is).
fn write_gzip(path: &Path, len: u64, seed: u64) -> anyhow::Result<()> {
    let mut z = flate2::write::GzEncoder::new(
        std::io::BufWriter::new(File::create(path)?),
        flate2::Compression::fast(),
    );
    let mut rng = Rng::new(seed);
    let mut left = len;
    let mut buf = vec![0u8; 1 << 20];
    while left > 0 {
        let n = left.min(buf.len() as u64) as usize;
        rng.fill(&mut buf[..n]);
        z.write_all(&buf[..n])?;
        left -= n as u64;
    }
    z.finish()?.flush()?;
    Ok(())
}

fn layer_files(
    dir: &Path,
    n: usize,
    bytes_each: impl Fn(usize) -> u64,
    seed: u64,
) -> anyhow::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut out = Vec::new();
    for i in 0..n {
        let p = dir.join(format!("layer{i:03}.tar.gz"));
        write_gzip(&p, bytes_each(i), seed + i as u64)?;
        out.push(p);
    }
    Ok(out)
}

/// An OCI layout on disk holding `img` under `tag`, for skopeo.
fn write_oci_layout(dir: &Path, img: &Image, tag: &str) -> anyhow::Result<()> {
    let blobs = dir.join("blobs/sha256");
    std::fs::create_dir_all(&blobs)?;
    for (p, d, _) in &img.blobs {
        let dst = blobs.join(d.trim_start_matches("sha256:"));
        if !dst.exists() {
            std::fs::hard_link(p, &dst).or_else(|_| std::fs::copy(p, &dst).map(|_| ()))?;
        }
    }
    let md = format!("sha256:{}", hex::encode(Sha256::digest(&img.manifest)));
    std::fs::write(blobs.join(md.trim_start_matches("sha256:")), &img.manifest)?;
    std::fs::write(dir.join("oci-layout"), r#"{"imageLayoutVersion":"1.0.0"}"#)?;
    std::fs::write(
        dir.join("index.json"),
        serde_json::to_vec(&json!({
            "schemaVersion": 2,
            "manifests": [{ "mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": md,
                "size": img.manifest.len(), "annotations": { "org.opencontainers.image.ref.name": tag } }],
        }))?,
    )?;
    Ok(())
}

fn skopeo(args: &[String]) -> anyhow::Result<()> {
    let out = Command::new("skopeo")
        .args(args)
        .output()
        .context("run skopeo")?;
    if !out.status.success() {
        bail!(
            "skopeo {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(())
}

struct ImgWorkload {
    name: String,
    img: Image,
    payload: u64,
}

fn image_workloads(args: &Args, dir: &Path) -> anyhow::Result<Vec<ImgWorkload>> {
    let mut out = Vec::new();
    let five = layer_files(&dir.join("five"), 5, |_| 40 << 20, args.seed)?;
    out.push((
        "5 layers, 200 MiB".to_string(),
        make_oci_image(&five, &dir.join("five-m"))?,
    ));
    let many = layer_files(
        &dir.join("many"),
        100,
        |i| (16 + (i as u64 % 48)) << 10,
        args.seed + 100,
    )?;
    out.push((
        "100 small layers (16-63 KiB)".to_string(),
        make_oci_image(&many, &dir.join("many-m"))?,
    ));
    let big = layer_files(
        &dir.join("big"),
        1,
        |_| args.image_big_mib << 20,
        args.seed + 200,
    )?;
    out.push((
        format!("one {} MiB layer", args.image_big_mib),
        make_oci_image(&big, &dir.join("big-m"))?,
    ));
    Ok(out
        .into_iter()
        .map(|(name, img)| {
            let payload = img.blobs.iter().map(|b| b.2).sum();
            ImgWorkload { name, img, payload }
        })
        .collect())
}

/// Cold push, warm push (new tag, same blobs), cold pull, warm pull of `w` with one client.
async fn images_run(
    args: &Args,
    dir: &Path,
    w: &ImgWorkload,
    target: &str,
    client: &str,
    run: usize,
) -> anyhow::Result<[Sample; 4]> {
    let data = dir.join(format!("srv-{run}"));
    let _ = std::fs::remove_dir_all(&data);
    let port = args.port_base + 1 + (run % 8) as u16;
    let server = if target == "registry:3" {
        Proc::registry(args, port, &data)?
    } else {
        Proc::hub(args, port, &data, &[])?
    };
    let authority = server.base.trim_start_matches("http://").to_string();
    let plain = Plain::new(&server.base);
    let layout = dir.join(format!("layout-{run}"));
    // skopeo writes what it pulls to an OCI layout: on tmpfs when there is room, so the pull rows
    // measure the registry and not the writeback stalls of the shared disk the servers store on.
    let shm = Path::new("/dev/shm");
    let on_shm = client == "skopeo"
        && shm.is_dir()
        && Command::new("df")
            .args(["-B1", "--output=avail"])
            .arg(shm)
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .nth(1)
                    .and_then(|l| l.trim().parse::<u64>().ok())
            })
            .is_some_and(|a| a > w.payload * 2 + (1 << 30));
    let dest = if on_shm {
        shm.join(format!("llmman-hub-bench-{}-{run}", std::process::id()))
    } else {
        dir.join(format!("pull-{run}"))
    };
    let _ = std::fs::remove_dir_all(&dest);
    let _ = std::fs::remove_dir_all(&layout);
    if client == "skopeo" {
        for tag in ["cold", "warm"] {
            write_oci_layout(&layout.join(tag), &w.img, tag)?;
        }
    }
    let sample = |t: Instant, cpu0: f64, sent: u64, received: u64| Sample {
        secs: t.elapsed().as_secs_f64(),
        sent,
        received,
        cpu: cpu_seconds(server.pid) - cpu0,
        rss: peak_rss_mib(server.pid),
    };
    let mut out = Vec::new();
    for (tag, push) in [
        ("cold", true),
        ("warm", true),
        ("cold", false),
        ("warm", false),
    ] {
        let (t, c) = (Instant::now(), cpu_seconds(server.pid));
        let (sent, received) = if client == "skopeo" {
            if push {
                skopeo(&[
                    "copy".into(),
                    "--dest-tls-verify=false".into(),
                    format!("oci:{}:{tag}", layout.join(tag).display()),
                    format!("docker://{authority}/bench/img:{tag}"),
                ])?;
                (w.payload, 0)
            } else {
                skopeo(&[
                    "copy".into(),
                    "--src-tls-verify=false".into(),
                    format!("docker://{authority}/bench/img:{tag}"),
                    format!("oci:{}:{tag}", dest.display()),
                ])?;
                (0, if tag == "cold" { w.payload } else { 0 })
            }
        } else if push {
            push_image(&plain, "bench/img", tag, &w.img, 3).await?;
            (plain.sent.swap(0, Ordering::Relaxed), 0)
        } else {
            pull_image(&plain, "bench/img", tag, &dest, 3).await?;
            (0, plain.received.swap(0, Ordering::Relaxed))
        };
        out.push(sample(t, c, sent, received));
    }
    drop(server);
    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&layout);
    let _ = std::fs::remove_dir_all(&dest);
    out.try_into().map_err(|_| anyhow!("four samples"))
}

/// Closed-loop requests per second of one operation with `conns` connections for `secs`.
async fn ops_rate(
    c: &reqwest::Client,
    method: reqwest::Method,
    url: String,
    accept: Option<&'static str>,
    conns: usize,
    secs: f64,
) -> anyhow::Result<(f64, f64, f64)> {
    let stop = Instant::now() + Duration::from_secs_f64(secs);
    let mut tasks = Vec::new();
    for _ in 0..conns {
        let (c, m, u) = (c.clone(), method.clone(), url.clone());
        tasks.push(tokio::spawn(async move {
            let mut lat = Vec::new();
            while Instant::now() < stop {
                let t = Instant::now();
                let mut rq = c.request(m.clone(), &u);
                if let Some(a) = accept {
                    rq = rq.header("accept", a);
                }
                let r = rq.send().await?;
                let ok = r.status().is_success();
                let _ = r.bytes().await?;
                if !ok {
                    bail!("{u}: unexpected status");
                }
                lat.push(t.elapsed().as_secs_f64());
            }
            anyhow::Ok(lat)
        }));
    }
    let mut all = Vec::new();
    for t in tasks {
        all.extend(t.await??);
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = all.len() as f64;
    Ok((
        n / secs,
        all[all.len() / 2] * 1000.0,
        all[(all.len() as f64 * 0.99) as usize % all.len()] * 1000.0,
    ))
}

/// Requests per second, p50 and p99 milliseconds of one run.
type OpSample = (f64, f64, f64);

async fn images_ops(args: &Args, dir: &Path) -> anyhow::Result<()> {
    let files = layer_files(&dir.join("ops"), 3, |_| 64 << 10, args.seed + 300)?;
    let img = make_oci_image(&files, &dir.join("ops-m"))?;
    let mut rows = Vec::new();
    let mut per: HashMap<(&str, &str), Vec<OpSample>> = HashMap::new();
    let ops: [(&str, reqwest::Method, &str, Option<&str>); 5] = [
        (
            "tags/list (50 tags)",
            reqwest::Method::GET,
            "/v2/bench/ops/tags/list",
            None,
        ),
        (
            "manifest GET by tag",
            reqwest::Method::GET,
            "/v2/bench/ops/manifests/t25",
            Some("application/vnd.oci.image.manifest.v1+json"),
        ),
        (
            "manifest HEAD by tag",
            reqwest::Method::HEAD,
            "/v2/bench/ops/manifests/t25",
            Some("application/vnd.oci.image.manifest.v1+json"),
        ),
        ("blob HEAD", reqwest::Method::HEAD, "BLOB", None),
        (
            "_catalog (100 repos)",
            reqwest::Method::GET,
            "/v2/_catalog",
            None,
        ),
    ];
    for run in 0..args.runs {
        for target in ["registry:3", "hub"] {
            if target == "registry:3" && args.no_docker {
                continue;
            }
            let data = dir.join(format!("ops-srv-{run}"));
            let _ = std::fs::remove_dir_all(&data);
            let port = args.port_base + 40;
            let server = if target == "hub" {
                Proc::hub(args, port, &data, &[])?
            } else {
                Proc::registry(args, port, &data)?
            };
            let plain = Plain::new(&server.base);
            for (p, d, n) in &img.blobs {
                plain.push_blob("bench/ops", p, d, *n).await?;
            }
            for t in 0..50 {
                plain
                    .push_manifest("bench/ops", &format!("t{t}"), &img.manifest)
                    .await?;
            }
            for r in 0..100 {
                plain
                    .push_manifest(&format!("bench/r{r}"), "v1", &img.manifest)
                    .await
                    .ok();
            }
            let c = reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .build()?;
            for (name, m, path, accept) in &ops {
                let path = if *path == "BLOB" {
                    format!("/v2/bench/ops/blobs/{}", img.blobs[1].1)
                } else {
                    path.to_string()
                };
                let r = ops_rate(
                    &c,
                    m.clone(),
                    format!("{}{path}", server.base),
                    *accept,
                    16,
                    3.0,
                )
                .await?;
                per.entry((target, *name)).or_default().push(r);
            }
        }
    }
    for (name, _, _, _) in &ops {
        let med = |t: &'static str, f: fn(&(f64, f64, f64)) -> f64| {
            median_p95(
                per.get(&(t, *name))
                    .map(|v| v.iter().map(f).collect())
                    .unwrap_or_default(),
            )
            .0
        };
        let (hr, rr) = (med("hub", |x| x.0), med("registry:3", |x| x.0));
        rows.push(vec![
            name.to_string(),
            format!("{rr:.0}"),
            format!("{hr:.0}"),
            format!(
                "{:.2} / {:.2}",
                med("registry:3", |x| x.1),
                med("hub", |x| x.1)
            ),
            format!(
                "{:.2} / {:.2}",
                med("registry:3", |x| x.2),
                med("hub", |x| x.2)
            ),
            if args.no_docker {
                "n/a".into()
            } else {
                verdict(hr, rr, false)
            },
        ]);
    }
    table(
        &format!("Read operations on a 50-tag repository, 16 connections, loopback, median of {} runs of 3 s", args.runs),
        &["operation", "registry:3 req/s", "hub req/s", "p50 ms (registry:3 / hub)", "p99 ms (registry:3 / hub)", "verdict (req/s)"],
        &rows,
    );
    Ok(())
}

async fn images_concurrency(args: &Args, dir: &Path) -> anyhow::Result<()> {
    let mut imgs = Vec::new();
    let max = *args.clients.iter().max().unwrap_or(&1);
    for i in 0..max {
        let files = layer_files(
            &dir.join(format!("cc{i}")),
            5,
            |_| (args.client_mib << 20) / 5,
            args.seed * 1000 + i as u64 * 10,
        )?;
        imgs.push(Arc::new(make_oci_image(
            &files,
            &dir.join(format!("cc{i}-m")),
        )?));
    }
    let mut samples: HashMap<(usize, usize, bool), Vec<Sample>> = HashMap::new();
    let targets = ["registry:3", "hub"];
    for run in 0..args.runs.min(5) {
        for (ti, target) in targets.iter().enumerate() {
            if *target == "registry:3" && args.no_docker {
                continue;
            }
            for (ni, &n) in args.clients.iter().enumerate() {
                let d = dir.join(format!("cc-srv-{run}"));
                let _ = std::fs::remove_dir_all(&d);
                let server = if *target == "hub" {
                    Proc::hub(args, args.port_base + 50, &d, &[])?
                } else {
                    Proc::registry(args, args.port_base + 50, &d)?
                };
                let plain = Plain::new(&server.base);
                for pull in [false, true] {
                    let cpu0 = cpu_seconds(server.pid);
                    let t = Instant::now();
                    let mut tasks = Vec::new();
                    for (i, img) in imgs.iter().take(n).enumerate() {
                        let (c, img) = (plain.clone(), img.clone());
                        let dest = dir.join(format!("cc-pull-{run}-{i}"));
                        tasks.push(tokio::spawn(async move {
                            if pull {
                                pull_image(&c, &format!("bench/c{i}"), "v1", &dest, 3).await
                            } else {
                                push_image(&c, &format!("bench/c{i}"), "v1", &img, 3).await
                            }
                        }));
                    }
                    for t in tasks {
                        t.await??;
                    }
                    let bytes = n as u64 * (args.client_mib << 20);
                    samples.entry((ti, ni, pull)).or_default().push(Sample {
                        secs: t.elapsed().as_secs_f64(),
                        cpu: cpu_seconds(server.pid) - cpu0,
                        rss: peak_rss_mib(server.pid),
                        sent: if pull { 0 } else { bytes },
                        received: if pull { bytes } else { 0 },
                    });
                }
                drop(server);
                let _ = std::fs::remove_dir_all(&d);
                for i in 0..n {
                    let _ = std::fs::remove_dir_all(dir.join(format!("cc-pull-{run}-{i}")));
                }
            }
        }
    }
    let mut rows = Vec::new();
    for (ti, target) in targets.iter().enumerate() {
        for (ni, &n) in args.clients.iter().enumerate() {
            for pull in [false, true] {
                if let Some(s) = samples.get(&(ti, ni, pull)) {
                    rows.push(summarize(
                        &format!(
                            "{target}: {n} clients, cold {}",
                            if pull { "pull" } else { "push" }
                        ),
                        s,
                        n as u64 * (args.client_mib << 20),
                    ));
                }
            }
        }
    }
    table(
        &format!(
            "Concurrent clients, 5-layer {} MiB images, same Rust client code, targets interleaved",
            args.client_mib
        ),
        &[
            "case",
            "median s",
            "p95 s",
            "MiB/s (aggregate)",
            "wire MiB",
            "server CPU s",
            "server peak RSS MiB",
        ],
        &rows,
    );
    Ok(())
}

async fn scenario_images(args: &Args) -> anyhow::Result<()> {
    let dir = args.work_dir.join("images");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let loads = image_workloads(args, &dir.join("corpus"))?;
    let hdr = [
        "case",
        "median s",
        "p95 s",
        "MiB/s (payload)",
        "wire MiB (median)",
        "server CPU s",
        "server peak RSS MiB",
    ];
    let clients: Vec<&str> = if Command::new("skopeo").arg("--version").output().is_ok() {
        vec!["rust client", "skopeo"]
    } else {
        vec!["rust client"]
    };
    for w in loads.iter().filter(|w| {
        args.only
            .as_ref()
            .is_none_or(|o| w.name.contains(o.as_str()))
    }) {
        let targets: Vec<&str> = ["registry:3", "hub"]
            .into_iter()
            .filter(|t| !(*t == "registry:3" && args.no_docker))
            .collect();
        let mut samples: HashMap<(usize, usize, usize), Vec<Sample>> = HashMap::new();
        let runs = if w.payload > (1 << 30) {
            args.runs.min(3)
        } else {
            args.runs
        };
        for run in 0..runs {
            for (ti, t) in targets.iter().enumerate() {
                for (ci, c) in clients.iter().enumerate() {
                    let out = images_run(args, &dir, w, t, c, run).await?;
                    for (k, s) in out.into_iter().enumerate() {
                        samples.entry((ti, ci, k)).or_default().push(s);
                    }
                }
            }
        }
        let mut rows = Vec::new();
        let mut secs: HashMap<(usize, usize, usize), (f64, f64)> = HashMap::new();
        for (ti, t) in targets.iter().enumerate() {
            for (ci, c) in clients.iter().enumerate() {
                for (k, case) in CASES.iter().enumerate() {
                    let s = &samples[&(ti, ci, k)];
                    rows.push(summarize(&format!("{t}, {c}: {case}"), s, w.payload));
                    secs.insert((ti, ci, k), median_p95(s.iter().map(|x| x.secs).collect()));
                }
            }
        }
        table(
            &format!(
                "{} ({:.0} MiB), loopback, {runs} runs, targets and clients interleaved",
                w.name,
                mib(w.payload)
            ),
            &hdr,
            &rows,
        );
        if targets.len() == 2 {
            let mut v = Vec::new();
            for (ci, c) in clients.iter().enumerate() {
                for (k, case) in CASES.iter().enumerate() {
                    v.push(vec![
                        format!("hub vs registry:3, {c}, {case}, wall time"),
                        verdict_spread(secs[&(1, ci, k)], secs[&(0, ci, k)]),
                    ]);
                }
            }
            table(
                "Verdicts (median wall time, lower is better; same client on both servers)",
                &["row", "verdict"],
                &v,
            );
        }
    }
    if args.only.is_none() {
        images_ops(args, &dir).await?;
        images_concurrency(args, &dir).await?;
        resume_scenario(args, &dir).await?;
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
