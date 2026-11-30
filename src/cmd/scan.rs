//! `llmman scan MODEL`: statically inspect a model for supply-chain malware
//! and hidden payloads, with no daemon or network; the engine is
//! [`crate::scan`].

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::bail;
use clap::Args;

use crate::modelpack::{extract_model_tree, resolve_model, ModelPath, TreeScope};
use crate::scan::{Options, Report, Severity};
use crate::storage::OciStore;

#[derive(Args, Debug)]
pub struct ScanArgs {
    /// A .gguf or .safetensors file, a model directory (scanned recursively),
    /// or a model in the local store (as `llmman show` resolves it)
    #[arg(value_name = "MODEL")]
    pub model: String,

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

/// An existing path, else a reference in the local store, resolved as
/// `llmman show` does (no daemon, no pull). A stored model is scanned as the
/// directory of all its layers plus the files the resolver serves, all of the
/// one manifest the reference named when the scan began.
fn resolve_target(model: &str) -> anyhow::Result<Target> {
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
    // Opening a store creates it; a scan has nothing to create.
    if !store_path.join("oci-layout").exists() {
        bail!("{model} is not a path and the local store at {} is empty: run `llmman pull {model}` first (scan never downloads)", store_path.display());
    }
    let store = OciStore::open(&store_path)?;
    let desc = match store.find(&reference) {
        Ok(desc) => desc,
        Err(e) if e.downcast_ref::<crate::storage::oci::NotFound>().is_some() => {
            let named = if reference == model {
                model.to_string()
            } else {
                format!("{model} ({reference})")
            };
            bail!("{named} is not in the local store: run `llmman pull {model}` first (scan never downloads)");
        }
        Err(e) => return Err(e),
    };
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
    let target = resolve_target(&args.model)?;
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
