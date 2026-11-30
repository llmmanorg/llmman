//! `llmman resolve` — pull (if needed) and extract a model reference to a
//! local path, printing the result as one line of JSON on stdout.
//!
//! Hidden from `--help` (`main.rs`'s `Commands::Resolve`): it's not a
//! user-facing subcommand, just an internal hook for the `vllm-llmman`
//! plugin, which shells out to it so `vllm serve oci://<ref>` can pull a
//! CNCF ModelPack image and hand vLLM the extracted path directly.
//! Unlike `llmman pull` (a client of `llmman serve`'s daemon), this runs
//! in-process and never starts a daemon or backend of its own.
//!
//! Output contract (stdout, on success, exactly one line):
//! ```json
//! {"reference":"ghcr.io/org/model:tag","path":"/abs/path","format":"safetensors"}
//! ```
//! `format` is either `"safetensors"` (a directory containing
//! `config.json`) or `"gguf"` (a single `.gguf` file); a `"gguf"` result
//! additionally carries `"mmproj":"/abs/path"` when a companion
//! multimodal projector file (see `modelpack::ModelPath::mmproj`'s doc
//! comment) was found alongside it, omitted entirely otherwise. Any
//! diagnostic output (pull progress, extraction notes) goes to stderr,
//! same as every other `llmman` subcommand, so stdout stays parseable.
//!
//! With `--dir`, the output is the whole model directory (every layer, docs
//! included), as the Kubernetes CSI driver (`docs/kubernetes.md`) needs:
//! ```json
//! {"reference":"ghcr.io/org/model:tag","dir":"/abs/cache/<manifest hex>","digest":"sha256:...","format":"safetensors"}
//! ```
//! `format` is what [`crate::modelpack::resolve_model`] would serve it as, or
//! `"unknown"`.
//!
//! The pull obeys the `[verify]` policy as `llmman pull` does (see
//! `cmd::serve::pull_checked`). Concurrent `resolve`s take turns pulling, as
//! two writing one `.part` file would corrupt it.
//!
//! On failure, nothing is printed to stdout, an error is printed to
//! stderr, and the process exits non-zero — the same convention `main`
//! already applies to every other subcommand's `Err`.

use std::path::{Path, PathBuf};

use anyhow::Context;
use clap::Args;
use serde::Serialize;

use crate::modelpack::{resolve_model, ModelFormat};
use crate::storage::OciStore;

#[derive(Args, Debug)]
pub struct ResolveArgs {
    /// Model reference to resolve (e.g. ghcr.io/org/model:tag)
    #[arg(value_name = "REFERENCE")]
    pub reference: String,

    /// Directory extracted model files are cached under (defaults to
    /// `<store>/cache`)
    #[arg(long)]
    pub cache: Option<PathBuf>,

    /// Fail instead of pulling if `reference` isn't already in the local
    /// store
    #[arg(long)]
    pub no_pull: bool,

    /// Print the whole model directory (every layer) instead of the servable path
    #[arg(long)]
    pub dir: bool,
}

#[derive(Serialize)]
struct ResolveOutput<'a> {
    reference: &'a str,
    path: String,
    format: &'static str,
    /// A companion `--mmproj` multimodal projector file resolved
    /// alongside a GGUF model (see
    /// `modelpack::ModelPath::mmproj`'s doc comment), if any. Always
    /// absent for `format: "safetensors"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    mmproj: Option<String>,
}

#[derive(Serialize)]
struct TreeOutput<'a> {
    reference: &'a str,
    dir: String,
    digest: String,
    format: &'static str,
}

/// Pulls `reference` into the store under the `[verify]` policy (see
/// `cmd::serve::pull_checked`), in-process and with no daemon. A reference
/// not yet stored is pulled under the store's [`crate::managed::InstallLock`]
/// so concurrent processes take turns; a stored one is only verified. With
/// `refuse` set, a reference not in the store fails with that message instead
/// of being pulled. Returns the pull's notices for the caller to print on
/// stderr.
pub(crate) fn pull_if_absent(
    store_path: &Path,
    reference: &str,
    refuse: Option<String>,
) -> anyhow::Result<Vec<String>> {
    pull_if_absent_with(store_path, reference, refuse, |store, reference| {
        tokio::runtime::Runtime::new()
            .context("start tokio runtime")?
            .block_on(crate::cmd::serve::pull_checked(store, reference))
    })
}

fn pull_if_absent_with(
    store_path: &Path,
    reference: &str,
    refuse: Option<String>,
    pull: impl FnOnce(&Path, &str) -> anyhow::Result<Vec<String>>,
) -> anyhow::Result<Vec<String>> {
    // Opening a store creates it, so only look in one that exists.
    let stored = store_path.join("oci-layout").exists()
        && OciStore::open(store_path)
            .and_then(|s| s.find(reference))
            .is_ok();
    let pull_lock = if stored {
        None
    } else {
        if let Some(message) = refuse {
            anyhow::bail!(message);
        }
        // A waiter finds the model stored by then, and only verifies it.
        Some(crate::managed::InstallLock::acquire_noting(
            store_path,
            "another llmman process is pulling into this store; waiting for it to finish",
        )?)
    };
    let notices = pull(store_path, reference).with_context(|| format!("pulling {reference}"))?;
    drop(pull_lock);
    Ok(notices)
}

pub fn run(args: &ResolveArgs) -> anyhow::Result<()> {
    let reference = crate::shortnames::resolve_ollama_api(&args.reference)?;

    let store_path = crate::default_store()?;
    let cache_path = args
        .cache
        .clone()
        .map(Ok)
        .unwrap_or_else(crate::default_cache)?;
    std::fs::create_dir_all(&store_path)
        .with_context(|| format!("creating store dir {}", store_path.display()))?;
    std::fs::create_dir_all(&cache_path)
        .with_context(|| format!("creating cache dir {}", cache_path.display()))?;

    let refuse = args.no_pull.then(|| {
        format!(
            "{reference} not found in local store ({}) and --no-pull was set",
            store_path.display()
        )
    });
    let mut notices = pull_if_absent(&store_path, &reference, refuse)?;
    // The one resolution of this reference: the layer check and the
    // load below both use `desc`, so a tag repointed in between cannot
    // hand the load a manifest nobody checked. A failed find fails
    // here as `resolve_model` would, which finds by the same reference.
    // `load_ref` is `reference` pinned to that manifest; `reference`
    // stays the spelling printed back. See `verify_layers_found`.
    let desc = OciStore::open(&store_path)?
        .find(&reference)
        .with_context(|| format!("model not found in store: {reference}"))?;
    let (load_ref, layer_notices) =
        crate::cmd::serve::verify_layers_found(&store_path, &reference, &desc)
            .with_context(|| format!("verify layers of {reference}"))?;
    notices.extend(layer_notices);
    for notice in notices {
        eprintln!("[llmman] {notice}");
    }

    if args.dir {
        let tree = crate::modelpack::resolve_model_tree(&store_path, &cache_path, &load_ref)
            .with_context(|| format!("resolving {reference}"))?;
        let out = TreeOutput {
            reference: &reference,
            dir: tree.root.to_string_lossy().into_owned(),
            digest: tree.digest,
            format: tree.format.map_or("unknown", ModelFormat::as_str),
        };
        println!("{}", serde_json::to_string(&out)?);
        return Ok(());
    }

    let resolved = resolve_model(&store_path, &cache_path, &load_ref)
        .with_context(|| format!("resolving {reference}"))?;

    let out = ResolveOutput {
        reference: &reference,
        path: resolved.path().to_string_lossy().into_owned(),
        format: resolved.format(),
        mmproj: resolved.mmproj().map(|p| p.to_string_lossy().into_owned()),
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn stored_model(store_path: &Path, reference: &str) {
        let src = tempfile::tempdir().unwrap();
        std::fs::write(src.path().join("config.json"), "{}").unwrap();
        OciStore::open(store_path)
            .unwrap()
            .build(src.path(), reference, &Default::default(), true)
            .unwrap();
    }

    #[test]
    fn absent_with_refuse_fails_without_pulling_or_creating_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let called = Cell::new(false);
        let err = pull_if_absent_with(&store, "docker.io/a/b:c", Some("nope".into()), |_, _| {
            called.set(true);
            Ok(Vec::new())
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "nope");
        assert!(!called.get());
        assert!(!store.exists());
    }

    #[test]
    fn absent_pulls_under_the_lock_and_returns_the_notices() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let called = Cell::new(false);
        let notices = pull_if_absent_with(&store, "docker.io/a/b:c", None, |s, r| {
            called.set(true);
            assert_eq!((s, r), (store.as_path(), "docker.io/a/b:c"));
            Ok(vec!["note".to_string()])
        })
        .unwrap();
        assert!(called.get());
        assert_eq!(notices, ["note"]);
    }

    #[test]
    fn a_pull_failure_is_reported_with_the_reference() {
        let dir = tempfile::tempdir().unwrap();
        let err = pull_if_absent_with(dir.path(), "docker.io/a/b:c", None, |_, _| {
            anyhow::bail!("offline")
        })
        .unwrap_err();
        assert_eq!(format!("{err:#}"), "pulling docker.io/a/b:c: offline");
    }

    #[test]
    fn stored_is_never_refused_and_still_goes_through_the_verifying_pull() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        stored_model(&store, "docker.io/a/b:c");
        let called = Cell::new(false);
        pull_if_absent_with(&store, "docker.io/a/b:c", Some("nope".into()), |_, _| {
            called.set(true);
            Ok(Vec::new())
        })
        .unwrap();
        assert!(called.get());
    }
}
