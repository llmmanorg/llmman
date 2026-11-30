//! `llmman scan MODEL`: statically inspect a model for supply-chain malware
//! and hidden payloads, with no daemon; the engine is [`crate::scan`]. A model
//! not in the local store is pulled first, as `llmman resolve` does (pulling
//! only fetches bytes into the store; nothing is loaded or run), unless
//! `--no-pull` is set. Scanning itself reads local files only.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Context as _;
use clap::Args;

use crate::modelpack::{extract_model_tree, resolve_model, ModelPath, TreeScope};
use crate::scan::{Options, Report, Severity};
use crate::storage::OciStore;

#[derive(Args, Debug)]
pub struct ScanArgs {
    /// A .gguf or .safetensors file, a model directory (scanned recursively),
    /// or a model reference (as `llmman show` resolves it), pulled first if it
    /// is not in the local store
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// Fail instead of pulling if MODEL is a reference not in the local store
    #[arg(long)]
    pub no_pull: bool,

    /// Print the full report as JSON instead of a human summary
    #[arg(long)]
    pub json: bool,

    /// Exit non-zero when a finding at or above this severity exists
    #[arg(long, value_enum, value_name = "SEVERITY", default_value = "high")]
    pub fail_on: Severity,
}

/// What `MODEL` names on disk.
struct Target {
    path: PathBuf,
    label: String,
    extra: Vec<PathBuf>,
}

/// The files a resolved model is served from.
fn served_files(resolved: &ModelPath) -> Vec<PathBuf> {
    let mut files = vec![resolved.path().to_path_buf()];
    files.extend(resolved.mmproj().map(Path::to_path_buf));
    if let ModelPath::Diffusion(d) = resolved {
        files.extend(d.files.values().cloned());
    }
    files
}

/// An existing path (never pulled), else a reference resolved as `llmman show`
/// does, pulled first when it is not in the local store unless `no_pull`
/// (notices go to stderr). A stored model is scanned as the directory of all
/// its layers plus the files the resolver serves, all of the one manifest the
/// reference named once the pull is done.
fn resolve_target(model: &str, no_pull: bool) -> anyhow::Result<Target> {
    let as_path = Path::new(model);
    if as_path.exists() {
        return Ok(Target {
            path: as_path.to_path_buf(),
            label: model.to_string(),
            extra: Vec::new(),
        });
    }
    let reference = crate::shortnames::resolve_ollama_api(model)?;
    let store_path = crate::default_store()?;
    let refuse = no_pull.then(|| {
        let named = if reference == model {
            model.to_string()
        } else {
            format!("{model} ({reference})")
        };
        format!("{named} is not in the local store and --no-pull was set")
    });
    for notice in crate::cmd::resolve::pull_if_absent(&store_path, &reference, refuse)? {
        eprintln!("[llmman] {notice}");
    }
    let store = OciStore::open(&store_path)?;
    let desc = store
        .find(&reference)
        .with_context(|| format!("model not found in store: {reference}"))?;
    let manifest = store.read_manifest(&desc.digest)?;
    let cache_path = crate::default_cache()?;
    std::fs::create_dir_all(&cache_path).ok();
    let (root, placed) = extract_model_tree(
        &store_path,
        &cache_path,
        &desc.digest,
        &manifest,
        TreeScope::Full,
    )?;
    let pinned = match crate::storage::split_ref_digest(&reference).1 {
        Some(_) => reference.clone(),
        None => format!("{reference}@{}", desc.digest),
    };
    // Resolving also extracts the file the server would load, as `show` does.
    let served = resolve_model(&store_path, &cache_path, &pinned);
    if placed.is_empty() {
        // No ModelPack file layers to lay out as a tree (an Ollama-format
        // GGUF, say): the served files are the model.
        let mut files = served_files(&served?);
        let path = files.remove(0);
        return Ok(Target {
            path,
            label: reference,
            extra: files,
        });
    }
    // A model with no servable layer (an ONNX export) still has its tree.
    let extra = served.map(|r| served_files(&r)).unwrap_or_default();
    Ok(Target {
        path: root,
        label: reference,
        extra,
    })
}

/// Runs the scan and returns the report.
pub fn scan(args: &ScanArgs) -> anyhow::Result<Report> {
    let target = resolve_target(&args.model, args.no_pull)?;
    // Progress goes to stderr, never into --json output on stdout.
    let opts = Options { progress: true };
    crate::scan::scan_path(&target.path, &target.label, &target.extra, &opts)
}

pub fn run(args: &ScanArgs) -> anyhow::Result<()> {
    let report = scan(args)?;
    let mut stdout = std::io::stdout().lock();
    if args.json {
        writeln!(stdout, "{}", report.to_json())?;
    } else {
        write!(stdout, "{}", report.render_human(args.fail_on))?;
    }
    stdout.flush()?;
    drop(stdout);
    if report.fails(args.fail_on) {
        std::process::exit(1);
    }
    Ok(())
}
