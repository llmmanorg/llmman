//! `llmman scan MODEL`: statically inspect a model for supply-chain malware
//! and hidden payloads. Nothing is executed, rendered or loaded, and no
//! daemon or network is involved; the engine is [`crate::scan`].

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::bail;
use clap::Args;

use crate::modelpack::{resolve_model, resolve_model_tree, ModelPath};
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

/// An existing path, else a reference in the local store, resolved exactly as
/// `llmman show` does it (no daemon, no pull). A stored model is scanned as
/// the whole directory of its layers plus whatever file the resolver serves.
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
    if let Err(e) = store.find(&reference) {
        if e.downcast_ref::<crate::storage::oci::NotFound>().is_some() {
            let named = if reference == model {
                model.to_string()
            } else {
                format!("{model} ({reference})")
            };
            bail!("{named} is not in the local store: run `llmman pull {model}` first (scan never downloads)");
        }
        return Err(e);
    }
    let cache_path = crate::default_cache()?;
    std::fs::create_dir_all(&cache_path).ok();
    // Resolving also extracts the file the server would load, as `show` does.
    // A model with no servable layer (an ONNX export, say) still has a tree.
    let resolved = resolve_model(&store_path, &cache_path, &reference);
    let mut extra: Vec<PathBuf> = Vec::new();
    if let Ok(resolved) = &resolved {
        extra.push(resolved.path().to_path_buf());
        extra.extend(resolved.mmproj().map(Path::to_path_buf));
        if let ModelPath::Diffusion(d) = resolved {
            extra.extend(d.files.values().cloned());
        }
    }
    match resolve_model_tree(&store_path, &cache_path, &reference) {
        Ok(tree) => Ok(Target {
            path: tree.root,
            label: reference,
            extra,
        }),
        // No file layers to lay out as a tree: scan what resolving produced.
        Err(tree_error) => {
            if extra.is_empty() {
                return Err(resolved.err().unwrap_or(tree_error));
            }
            let first = extra.remove(0);
            Ok(Target {
                path: first,
                label: reference,
                extra,
            })
        }
    }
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
