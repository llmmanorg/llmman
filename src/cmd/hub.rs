//! `llmman hub`: the deduplicating OCI and Hugging Face compatible registry
//! (docs/hub.md), its maintenance commands and its chunk-aware client.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use clap::{Args, Subcommand, ValueEnum};

use crate::hub::registry::{Hub, HubOptions};
use crate::hub::scan::{ScanMode, ScanPolicy};
use crate::hub::server::{Limits, ServeConfig};
use crate::hub::store::{ChunkMode, StoreConfig};
use crate::scan::Severity;

#[derive(Args, Debug)]
pub struct HubArgs {
    #[command(subcommand)]
    pub command: HubCommand,
}

#[derive(Subcommand, Debug)]
pub enum HubCommand {
    /// Serve the registry: OCI Distribution API and Hugging Face Hub API
    Serve(Box<ServeArgs>),
    /// Push a local image to a hub, sending only the chunks it lacks
    Push(TransferArgs),
    /// Pull an image from a hub, fetching only the chunks the local store lacks
    Pull(TransferArgs),
    /// Copy an image from any registry to a hub (every platform), stored uncompressed by default
    Copy(CopyArgs),
    /// Delete blobs no manifest references, with a grace period for uploads in flight
    Gc(GcArgs),
    /// Re-hash every blob and check manifests and the sidecar index against them
    Fsck(FsckArgs),
    /// Rebuild the sidecar (chunk index, repository index) from blobs and manifests
    Reindex(DataArgs),
    /// Logical, allocated and shared bytes, dedup ratio, attribution, reflink support
    Stats(StatsArgs),
    /// Re-scan stored objects whose scan result is from an older scanner version
    Rescan(RescanArgs),
}

#[derive(Args, Debug)]
pub struct CopyArgs {
    /// Source image, written as for `docker pull` (no host means Docker Hub)
    pub source: String,
    /// Destination on a hub: HOST[:PORT]/OWNER/NAME[:TAG] (a missing tag is the source's)
    pub destination: String,
    /// Keep the source's digests: compressed layers and manifests are copied byte for byte
    #[arg(long)]
    pub preserve_digests: bool,
    /// Bearer token for the destination hub
    #[arg(
        long,
        env = "LLMMAN_HUB_TOKEN",
        value_name = "TOKEN",
        hide_env_values = true
    )]
    pub token: Option<String>,
    /// Source registry user (default: the Docker config file)
    #[arg(long, requires = "source_password")]
    pub source_user: Option<String>,
    #[arg(long, env = "LLMMAN_COPY_SOURCE_PASSWORD", hide_env_values = true)]
    pub source_password: Option<String>,
    /// Use http:// for the source even if it is not loopback
    #[arg(long)]
    pub source_plain_http: bool,
    /// Use http:// for the destination even if it is not loopback
    #[arg(long)]
    pub plain_http: bool,
    /// Never use the hub protocol, even if the destination offers it
    #[arg(long)]
    pub no_hub_protocol: bool,
    /// Layers copied at once
    #[arg(long, default_value_t = 4)]
    pub concurrency: usize,
    /// Parallel `Range` requests for one layer of 32 MiB or more (1: a single stream; no gain on loopback)
    #[arg(long, default_value_t = 1)]
    pub parallel_ranges: usize,
}

#[derive(Args, Debug, Clone)]
pub struct DataArgs {
    /// The llmman store to serve and operate on (default: llmman's own store,
    /// `LLMMAN_MODELS` or `<data root>/store`)
    #[arg(long, env = "LLMMAN_HUB_DATA", value_name = "DIR")]
    pub data_dir: Option<PathBuf>,
    /// Chunking mode the hub runs with (only matters for commands that chunk)
    #[arg(long, value_enum, default_value = "format-aware")]
    pub chunking: ChunkingArg,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkingArg {
    /// Whole-blob de-duplication only
    Off,
    /// Content-defined chunking of every file as plain bytes
    Plain,
    /// Chunk boundaries aligned to safetensors and GGUF tensors
    FormatAware,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockOn {
    Never,
    Low,
    Medium,
    High,
    Critical,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanModeArg {
    /// Scan before answering the manifest PUT or commit
    Inline,
    /// Accept at once, publish after the scan; never serve a blocked file
    Async,
}

#[derive(Args, Debug)]
pub struct ServeArgs {
    #[command(flatten)]
    pub data: DataArgs,
    /// Address to listen on
    #[arg(long, default_value = "127.0.0.1:5000", value_name = "ADDR")]
    pub listen: SocketAddr,
    /// PEM certificate chain: serve HTTPS (with --tls-key)
    #[arg(long, value_name = "PEM", requires = "tls_key")]
    pub tls_cert: Option<PathBuf>,
    /// PEM private key for --tls-cert
    #[arg(long, value_name = "PEM", requires = "tls_cert")]
    pub tls_key: Option<PathBuf>,
    /// TOML file of access tokens and per-repository grants; without it (and
    /// without --open) the registry is read-only
    #[arg(long, value_name = "FILE")]
    pub auth_file: Option<PathBuf>,
    /// Let anonymous clients pull (never push). Without --auth-file this is
    /// already the case on a loopback --listen and is required on any other
    #[arg(long)]
    pub anonymous_pull: bool,
    /// Without --auth-file, let anyone who can reach --listen push and delete
    #[arg(long, conflicts_with = "auth_file")]
    pub open: bool,
    /// Host component of the references kept in the store
    #[arg(long, default_value = "hub.local", value_name = "HOST")]
    pub store_host: String,
    /// The name clients reach this hub by, written into signatures (default: each request's Host)
    #[arg(long, value_name = "HOST[:PORT]")]
    pub public_host: Option<String>,
    /// Reject a manifest or commit with a finding at or above this severity
    #[arg(long, value_enum, default_value = "high")]
    pub scan_block_on: BlockOn,
    #[arg(long, value_enum, default_value = "inline")]
    pub scan_mode: ScanModeArg,
    /// Do not scan at all
    #[arg(long)]
    pub no_scan: bool,
    /// Also scan model-like files (gguf, safetensors, pickle) inside container image layers;
    /// by default an image is "not applicable" and its layers are never read
    #[arg(long)]
    pub scan_image_layers: bool,
    /// How many scans run at once (each is bounded in memory, see docs/hub.md)
    #[arg(long, default_value_t = 2)]
    pub scan_concurrency: usize,
    /// PKCS#8 EC P-256 private key (PEM) to sign every manifest with
    #[arg(long, value_name = "PEM")]
    pub sign_key: Option<PathBuf>,
    /// Generate a signing key in the data directory if --sign-key is not given
    #[arg(long)]
    pub sign_auto: bool,
    /// Public key (PEM) whose signatures count as trusted; repeatable
    #[arg(long, value_name = "PEM")]
    pub trust_key: Vec<PathBuf>,
    /// Refuse an OCI manifest unless a --trust-key signature of it exists
    #[arg(long)]
    pub require_signature: bool,
    /// Minimum chunk size in KiB
    #[arg(long, default_value_t = 16)]
    pub chunk_min_kib: u32,
    /// Average chunk size in KiB (a power of two)
    #[arg(long, default_value_t = 64)]
    pub chunk_avg_kib: u32,
    /// Maximum chunk size in KiB
    #[arg(long, default_value_t = 256)]
    pub chunk_max_kib: u32,
    /// Never share ranges with block cloning, even on a filesystem that can
    #[arg(long)]
    pub no_clone: bool,
    /// Do not fsync blobs before acknowledging them: faster, but a power failure can lose an
    /// acknowledged blob (never a half-written one)
    #[arg(long)]
    pub no_fsync: bool,
    /// Do not start writeback while a blob is still arriving
    #[arg(long)]
    pub no_write_behind: bool,
    /// Index chunks after a blob is published instead of before
    #[arg(long)]
    pub index_async: bool,
    /// Largest blob accepted, in GiB
    #[arg(long, value_name = "GIB")]
    pub max_blob_gib: Option<u64>,
    /// A request body that sends nothing for this many seconds is dropped
    #[arg(long, default_value_t = 60)]
    pub body_idle_secs: u64,
    /// Log every request as a JSON line on stderr
    #[arg(long)]
    pub access_log: bool,
    /// Hash worker threads
    #[arg(long, value_name = "N")]
    pub hash_threads: Option<usize>,
}

#[derive(Args, Debug)]
pub struct TransferArgs {
    /// HOST[:PORT]/OWNER/NAME[:TAG], in the local store (push) or on the hub (pull)
    #[arg(value_name = "REFERENCE")]
    pub reference: String,
    /// Bearer token
    #[arg(
        long,
        env = "LLMMAN_HUB_TOKEN",
        value_name = "TOKEN",
        hide_env_values = true
    )]
    pub token: Option<String>,
    /// Use http:// for a host that is not loopback
    #[arg(long)]
    pub plain_http: bool,
    /// Parallel requests
    #[arg(long, default_value_t = 8)]
    pub concurrency: usize,
    /// Use plain OCI even if the hub offers the chunk protocol
    #[arg(long)]
    pub no_hub_protocol: bool,
}

#[derive(Args, Debug)]
pub struct GcArgs {
    #[command(flatten)]
    pub data: DataArgs,
    /// Keep unreferenced blobs younger than this many seconds
    #[arg(long, default_value_t = 3600)]
    pub grace_secs: u64,
    /// Also forget untagged manifests nothing refers to
    #[arg(long)]
    pub prune_untagged: bool,
    /// List what would be removed
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Args, Debug)]
pub struct FsckArgs {
    #[command(flatten)]
    pub data: DataArgs,
    /// Also re-hash every recipe's chunks
    #[arg(long)]
    pub deep: bool,
    /// Remove sidecar entries that disagree with the blobs
    #[arg(long)]
    pub fix_sidecar: bool,
    /// Move blobs that do not hash to their name into hub/corrupt/
    #[arg(long)]
    pub quarantine_corrupt: bool,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct StatsArgs {
    #[command(flatten)]
    pub data: DataArgs,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct RescanArgs {
    #[command(flatten)]
    pub data: DataArgs,
    /// Also scan referenced files that have no result yet
    #[arg(long)]
    pub all: bool,
}

fn data_dir(d: &DataArgs) -> anyhow::Result<PathBuf> {
    match &d.data_dir {
        Some(p) => Ok(p.clone()),
        None => crate::default_store(),
    }
}

fn chunk_mode(c: ChunkingArg) -> ChunkMode {
    match c {
        ChunkingArg::Off => ChunkMode::Off,
        ChunkingArg::Plain => ChunkMode::Plain,
        ChunkingArg::FormatAware => ChunkMode::FormatAware,
    }
}

fn open_for_maintenance(d: &DataArgs) -> anyhow::Result<std::sync::Arc<Hub>> {
    let mut opts = HubOptions::new(data_dir(d)?);
    opts.store.chunking = chunk_mode(d.chunking);
    Hub::open(opts)
}

fn severity(b: BlockOn) -> Option<Severity> {
    match b {
        BlockOn::Never => None,
        BlockOn::Low => Some(Severity::Low),
        BlockOn::Medium => Some(Severity::Medium),
        BlockOn::High => Some(Severity::High),
        BlockOn::Critical => Some(Severity::Critical),
    }
}

pub fn run(args: &HubArgs) -> anyhow::Result<()> {
    match &args.command {
        HubCommand::Serve(a) => serve(a),
        HubCommand::Push(a) => transfer(a, true),
        HubCommand::Pull(a) => transfer(a, false),
        HubCommand::Copy(a) => copy(a),
        HubCommand::Gc(a) => {
            let hub = open_for_maintenance(&a.data)?;
            let r = crate::hub::maint::gc(
                &hub,
                Duration::from_secs(a.grace_secs),
                a.prune_untagged,
                a.dry_run,
            )?;
            if a.dry_run {
                for h in &r.would_remove {
                    println!("would remove sha256:{h}");
                }
                println!("{} blobs would be removed", r.would_remove.len());
            } else if r.transfer_in_flight {
                println!("a llmman pull or push is running on this store: no blobs removed, try again when it is done");
            } else {
                println!(
                    "removed {} blobs ({}), {} stale uploads, {} stale chunks, {} untagged manifests forgotten",
                    r.blobs_removed,
                    crate::fmt::human_size(r.bytes_freed),
                    r.uploads_removed,
                    r.pending_removed,
                    r.untagged_pruned
                );
            }
            Ok(())
        }
        HubCommand::Fsck(a) => {
            let hub = open_for_maintenance(&a.data)?;
            let r = crate::hub::maint::fsck(
                &hub,
                crate::hub::maint::FsckOptions {
                    deep: a.deep,
                    fix_sidecar: a.fix_sidecar,
                    quarantine_corrupt: a.quarantine_corrupt,
                },
            )?;
            if a.json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                println!(
                    "checked {} blobs, {} manifests, {} recipes ({} blobs without a recipe)",
                    r.blobs_checked, r.manifests_checked, r.recipes_checked, r.blobs_without_recipe
                );
                for c in &r.corrupt_blobs {
                    println!("CORRUPT blob sha256:{c}");
                }
                for m in r
                    .unreadable_blobs
                    .iter()
                    .chain(&r.missing_references)
                    .chain(&r.size_mismatches)
                    .chain(&r.recipe_problems)
                {
                    println!("PROBLEM {m}");
                }
                for f in &r.fixed {
                    println!("fixed: {f}");
                }
                println!(
                    "{}",
                    if r.is_clean() {
                        "clean"
                    } else {
                        "problems found"
                    }
                );
            }
            if r.is_clean() {
                Ok(())
            } else {
                std::process::exit(1)
            }
        }
        HubCommand::Reindex(d) => {
            let hub = open_for_maintenance(d)?;
            let r = crate::hub::maint::reindex(&hub, false)?;
            println!(
                "{} recipes ({} before), {} chunks, {} repositories",
                r.recipes_after, r.recipes_before, r.chunks, r.repositories
            );
            Ok(())
        }
        HubCommand::Stats(a) => {
            let hub = open_for_maintenance(&a.data)?;
            let v = crate::hub::maint::stats(&hub);
            if a.json {
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                print_stats(&v);
            }
            Ok(())
        }
        HubCommand::Rescan(a) => {
            let hub = open_for_maintenance(&a.data)?;
            let r = crate::hub::maint::rescan(&hub, a.all)?;
            println!(
                "rescanned {} results, scanned {} new",
                r.rescanned, r.scanned_new
            );
            for b in &r.now_blocked {
                println!("would now be blocked: {b}");
            }
            Ok(())
        }
    }
}

fn print_stats(v: &serde_json::Value) {
    let n = |k: &str| v[k].as_u64().unwrap_or(0);
    let size = |b: u64| crate::fmt::human_size(b);
    println!("blobs                 {}", n("blobs"));
    println!("logical bytes         {}", size(n("logical_bytes")));
    println!("allocated bytes       {}", size(n("allocated_bytes")));
    match v["physical_bytes"].as_u64() {
        Some(p) => println!(
            "physical bytes        {} ({})",
            size(p),
            v["physical_method"].as_str().unwrap_or("")
        ),
        None => println!("physical bytes        unknown (no FIEMAP on this filesystem)"),
    }
    if let Some(s) = v["shared_extent_bytes"].as_u64() {
        println!("shared extent bytes   {}", size(s));
    }
    println!(
        "referenced by repos   {}",
        size(n("referenced_logical_bytes"))
    );
    println!(
        "images                {} in {} repos ({} tags, {} manifests); scan: {}",
        size(v["images"]["logical_bytes"].as_u64().unwrap_or(0)),
        v["images"]["repositories"],
        v["images"]["tags"],
        v["images"]["manifests"],
        v["images"]["scan_status"].as_str().unwrap_or(""),
    );
    println!(
        "models                {}",
        size(v["models"]["logical_bytes"].as_u64().unwrap_or(0))
    );
    println!(
        "dedup ratio           {:.2}",
        v["dedup_ratio"].as_f64().unwrap_or(0.0)
    );
    println!(
        "reflink               {} ({}, block {})",
        if v["reflink"]["supported"].as_bool().unwrap_or(false) {
            "supported"
        } else {
            "not supported: sub-file sharing falls back to whole-blob dedup"
        },
        v["reflink"]["mechanism"].as_str().unwrap_or(""),
        v["reflink"]["block_size"]
    );
    println!("chunk index entries   {}", n("chunk_index_entries"));
    if let Some(p) = v["per_protocol"].as_object() {
        for (k, e) in p {
            println!(
                "protocol {k:<6}       new {} ({} blobs), duplicate {}",
                size(e["new_bytes"].as_u64().unwrap_or(0)),
                e["new_blobs"],
                size(e["duplicate_bytes"].as_u64().unwrap_or(0))
            );
        }
    }
    if let Some(p) = v["per_repo"].as_object() {
        for (k, e) in p {
            println!(
                "repo {k:<24} {} ({} blobs)",
                size(e["logical_bytes"].as_u64().unwrap_or(0)),
                e["blobs"]
            );
        }
    }
}

fn transfer(a: &TransferArgs, push: bool) -> anyhow::Result<()> {
    crate::shortnames::validate_reference(&a.reference)?;
    let store = crate::default_store()?;
    let opts = crate::hub::client::ClientOpts {
        token: a.token.clone(),
        plain_http: a.plain_http,
        concurrency: a.concurrency,
        force_plain: a.no_hub_protocol,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let report = rt.block_on(async {
        if push {
            crate::hub::client::push(&store, &a.reference, &opts).await
        } else {
            crate::hub::client::pull(&store, &a.reference, &opts).await
        }
    })?;
    for notice in &report.notices {
        eprintln!("{notice}");
    }
    println!(
        "{} {} in {:.1}s: {} of {} blobs already there, {} body bytes {}{}",
        match (push, report.scan_pending) {
            (true, true) => "Pushed (scan pending)",
            (true, false) => "Pushed",
            (false, _) => "Pulled",
        },
        a.reference,
        report.seconds,
        report.blobs_present,
        report.blobs_total,
        crate::fmt::human_size(report.bytes_transferred),
        if push { "sent" } else { "received" },
        if report.used_hub_protocol {
            format!(
                " ({} of {} chunks not transferred)",
                report.chunks_skipped, report.chunks_total
            )
        } else {
            " (plain OCI)".to_string()
        }
    );
    Ok(())
}

fn copy_opts(a: &CopyArgs) -> crate::hub::copy::CopyOpts {
    crate::hub::copy::CopyOpts {
        client: crate::hub::client::ClientOpts {
            token: a.token.clone(),
            plain_http: a.plain_http,
            concurrency: a.concurrency,
            force_plain: a.no_hub_protocol,
        },
        source_plain_http: a.source_plain_http,
        preserve_digests: a.preserve_digests,
        source_credentials: a.source_user.clone().zip(a.source_password.clone()),
        scratch: None,
        parallel_ranges: a.parallel_ranges,
    }
}

fn copy(a: &CopyArgs) -> anyhow::Result<()> {
    let opts = copy_opts(a);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let r = rt.block_on(crate::hub::copy::copy(&a.source, &a.destination, &opts))?;
    for (from, to) in &r.digests {
        println!("{from} -> {to}");
    }
    println!(
        "Copied {} to {} in {:.1}s: {} manifests, {} layers copied, {} already there, {} read from the source, {} sent{}",
        a.source,
        a.destination,
        r.transfer.seconds,
        r.manifests,
        r.layers_copied,
        r.layers_present,
        crate::fmt::human_size(r.downloaded),
        crate::fmt::human_size(r.transfer.bytes_transferred),
        if r.transfer.used_hub_protocol {
            format!(
                " ({} of {} chunks not sent)",
                r.transfer.chunks_skipped, r.transfer.chunks_total
            )
        } else {
            " (plain OCI)".to_string()
        }
    );
    Ok(())
}

/// Who may do what when the server starts, decided before anything is opened.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Tokens,
    Open,
    ReadOnly,
}

fn mode_of(a: &ServeArgs) -> anyhow::Result<Mode> {
    if a.auth_file.is_some() {
        Ok(Mode::Tokens)
    } else if a.open {
        Ok(Mode::Open)
    } else if a.listen.ip().is_loopback() || a.anonymous_pull {
        Ok(Mode::ReadOnly)
    } else {
        anyhow::bail!(
            "--listen {} is not a loopback address and there is no --auth-file: pass --auth-file, \
             or --anonymous-pull to serve read-only to anyone, or --open to let anyone push too",
            a.listen
        )
    }
}

fn describe(mode: Mode, anonymous_pull: bool) -> &'static str {
    match (mode, anonymous_pull) {
        (Mode::Open, _) => "open: anyone who can reach it can push and delete",
        (Mode::ReadOnly, _) => "read-only: anonymous pull, push needs --auth-file or --open",
        (Mode::Tokens, true) => "token auth, anonymous pull allowed",
        (Mode::Tokens, false) => "token auth",
    }
}

fn serve(a: &ServeArgs) -> anyhow::Result<()> {
    let mode = mode_of(a)?;
    let mut store = StoreConfig {
        chunking: chunk_mode(a.data.chunking),
        store_host: a.store_host.clone(),
        clone_ranges: !a.no_clone,
        index_inline: !a.index_async,
        fsync: !a.no_fsync,
        write_behind: !a.no_write_behind && !a.no_fsync,
        ..StoreConfig::default()
    };
    store.params = crate::hub::chunker::Params {
        min: a.chunk_min_kib << 10,
        avg: a.chunk_avg_kib << 10,
        max: a.chunk_max_kib << 10,
    };
    store.params.validate().map_err(|e| anyhow::anyhow!(e))?;
    if let Some(n) = a.hash_threads {
        store.hash_threads = n.max(1);
    }
    let mut opts = HubOptions::new(data_dir(&a.data)?);
    opts.store = store;
    opts.scan = ScanPolicy {
        image_layers: a.scan_image_layers,
        enabled: !a.no_scan,
        block_on: severity(a.scan_block_on),
        mode: match a.scan_mode {
            ScanModeArg::Inline => ScanMode::Inline,
            ScanModeArg::Async => ScanMode::Async,
        },
    };
    opts.scan_concurrency = a.scan_concurrency;
    opts.sign_key = a.sign_key.clone();
    opts.sign_auto = a.sign_auto;
    opts.trust_keys = a.trust_key.clone();
    opts.require_signature = a.require_signature;
    opts.public_host = a.public_host.clone();
    opts.auth_file = a.auth_file.clone();
    opts.anonymous_pull = a.anonymous_pull;
    if mode == Mode::ReadOnly {
        opts.auth_toml = Some("anonymous_pull = true\n".into());
    }
    let limits = Limits {
        max_blob_bytes: a.max_blob_gib.map_or(u64::MAX, |g| g << 30),
        body_idle: Duration::from_secs(a.body_idle_secs),
        ..Limits::default()
    };
    let hub = Hub::open(opts).context("open the hub data directory")?;
    hub.metrics.set_access_log(a.access_log);
    if mode == Mode::Open {
        crate::hub::metrics::log_event(
            "warn",
            "open_registry",
            serde_json::json!({ "message": "--open: anyone who can reach the listen address can read and write", "listen": a.listen.to_string() }),
        );
    }
    let census = hub.census();
    let described = describe(mode, hub.auth.anonymous_pull());
    let scheme = if a.tls_cert.is_some() {
        "https"
    } else {
        "http"
    };
    let announce_hub = hub.clone();
    crate::hub::metrics::log_event(
        "info",
        "start",
        serde_json::json!({
            "data": hub.store.root.display().to_string(),
            "reflink": hub.store.cloner.supported(),
            "clone_mechanism": hub.store.cloner.name(),
            "scan": hub.scanner.policy.enabled,
            "signing": hub.signer.is_some(),
            "chunking": format!("{:?}", hub.store.cfg.chunking),
        }),
    );
    let tls = match (&a.tls_cert, &a.tls_key) {
        (Some(c), Some(k)) => Some((c.clone(), k.clone())),
        _ => None,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async {
        let (tx, rx) = tokio::sync::oneshot::channel::<SocketAddr>();
        tokio::spawn(async move {
            if let Ok(addr) = rx.await {
                eprintln!(
                    "llmman hub: serving {} ({} models in {} repositories{}) on {scheme}://{addr}, {described}",
                    announce_hub.store.root.display(),
                    census.tags,
                    census.repos,
                    if census.unserved > 0 {
                        format!("; {} references the hub cannot name are kept but not served", census.unserved)
                    } else {
                        String::new()
                    },
                );
                crate::hub::metrics::log_event(
                    "info",
                    "listening",
                    serde_json::json!({ "addr": addr.to_string() }),
                );
            }
        });
        crate::hub::server::serve(
            hub,
            ServeConfig {
                listen: a.listen,
                tls,
                limits,
            },
            Some(tx),
            shutdown_signal(),
        )
        .await
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCopyCli {
        #[command(flatten)]
        args: CopyArgs,
    }

    #[test]
    fn copy_plain_http_flags_control_source_and_destination_independently() {
        let default = copy_opts(
            &TestCopyCli::try_parse_from([
                "copy",
                "k3d-reg.localhost:5000/o/app:v1",
                "hub.example:5000/o/app:v1",
            ])
            .unwrap()
            .args,
        );
        assert!(!default.source_plain_http);
        assert!(!default.client.plain_http);

        let src_only = copy_opts(
            &TestCopyCli::try_parse_from([
                "copy",
                "--source-plain-http",
                "k3d-reg.localhost:5000/o/app:v1",
                "hub.example:5000/o/app:v1",
            ])
            .unwrap()
            .args,
        );
        assert!(src_only.source_plain_http);
        assert!(!src_only.client.plain_http);

        let dst_only = copy_opts(
            &TestCopyCli::try_parse_from([
                "copy",
                "--plain-http",
                "k3d-reg.localhost:5000/o/app:v1",
                "hub.example:5000/o/app:v1",
            ])
            .unwrap()
            .args,
        );
        assert!(!dst_only.source_plain_http);
        assert!(dst_only.client.plain_http);

        let both = copy_opts(
            &TestCopyCli::try_parse_from([
                "copy",
                "--source-plain-http",
                "--plain-http",
                "k3d-reg.localhost:5000/o/app:v1",
                "hub.example:5000/o/app:v1",
            ])
            .unwrap()
            .args,
        );
        assert!(both.source_plain_http);
        assert!(both.client.plain_http);
    }
}
