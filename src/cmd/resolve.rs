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
//! `format` is `"safetensors"` (a directory containing `config.json`, or
//! `params.json` and consolidated weights: Mistral's native layout),
//! `"gguf"` (a single `.gguf` file), `"diffusion"`, `"omni"`, or
//! `"openvino"` (a directory containing matching `.xml` and `.bin` OpenVINO
//! IR files); a `"gguf"` result
//! additionally carries `"mmproj":"/abs/path"` when a companion
//! multimodal projector file (see `modelpack::ModelPath::mmproj`'s doc
//! comment) was found alongside it, plus `"audio_encoder"` and `"speculative_draft"`
//! paths for a speech-LM decoder's encoder and the draft model stored with a
//! model (a directory for a safetensors one); each is omitted
//! otherwise. Any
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

use crate::modelpack::{resolve_model, ModelFormat, ModelPath};
use crate::storage::oci::{Descriptor, NotFound};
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
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_encoder: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative_draft: Option<String>,
}

#[derive(Serialize)]
struct TreeOutput<'a> {
    reference: &'a str,
    dir: String,
    digest: String,
    format: &'static str,
}

/// What to do with a reference that is already in the store.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Stored {
    /// Check it against the `[verify]` policy (`pull_checked`), as resolve does.
    Verify,
    /// Use it as it is: no check, nothing removed or rewritten.
    Keep,
}

/// Makes `reference` present in the store and returns the pull's notices and
/// the one descriptor it resolves to (found while still holding the pull
/// lock). An absent reference fails with `refuse` if set, else is pulled
/// under the `[verify]` policy and the store's [`crate::managed::InstallLock`].
pub(crate) fn pull_if_absent(
    store_path: &Path,
    reference: &str,
    refuse: Option<String>,
    stored: Stored,
) -> anyhow::Result<(Vec<String>, Descriptor)> {
    pull_if_absent_with(store_path, reference, refuse, stored, |store, reference| {
        tokio::runtime::Runtime::new()
            .context("start tokio runtime")?
            .block_on(crate::cmd::serve::pull_checked(store, reference, None))
    })
}

fn pull_if_absent_with(
    store_path: &Path,
    reference: &str,
    refuse: Option<String>,
    stored: Stored,
    pull: impl FnOnce(&Path, &str) -> anyhow::Result<Vec<String>>,
) -> anyhow::Result<(Vec<String>, Descriptor)> {
    let refuse_if_absent = |found: &Option<Descriptor>| match (found, &refuse) {
        (None, Some(message)) => anyhow::bail!(message.clone()),
        _ => Ok(()),
    };
    let mut found = find_stored(store_path, reference)?;
    refuse_if_absent(&found)?;
    let pull_lock = if found.is_none() {
        let lock = crate::managed::InstallLock::acquire_noting(
            store_path,
            "another llmman process is pulling into this store; waiting for it to finish",
        )?;
        // Another process may have pulled or removed it while we waited.
        found = find_stored(store_path, reference)?;
        refuse_if_absent(&found)?;
        Some(lock)
    } else {
        None
    };
    if let (Some(desc), Stored::Keep) = (&found, stored) {
        return Ok((Vec::new(), desc.clone()));
    }
    let notices = pull(store_path, reference).with_context(|| format!("pulling {reference}"))?;
    let desc = find_stored(store_path, reference)?
        .with_context(|| format!("model not found in store: {reference}"))?;
    drop(pull_lock);
    Ok((notices, desc))
}

/// `None` only when the store or the reference is absent; any other failure
/// is a damaged store and is returned.
fn find_stored(store_path: &Path, reference: &str) -> anyhow::Result<Option<Descriptor>> {
    // Opening a store creates it, so only look in one that exists.
    if !store_path.join("oci-layout").exists() {
        return Ok(None);
    }
    match OciStore::open(store_path)?.find(reference) {
        Ok(desc) => Ok(Some(desc)),
        Err(e) if e.is::<NotFound>() => Ok(None),
        Err(e) => Err(e.context(format!("looking up {reference} in the store"))),
    }
}

pub fn run(args: &ResolveArgs) -> anyhow::Result<()> {
    let reference = crate::cmd::local_model(&args.reference)?;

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
    let (mut notices, desc) = pull_if_absent(&store_path, &reference, refuse, Stored::Verify)?;
    // `desc` is the one resolution of this reference: the layer check and the
    // load below both use it, so a tag repointed in between cannot hand the
    // load a manifest nobody checked. `load_ref` is `reference` pinned to that
    // manifest; `reference` stays the spelling printed back.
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

    let audio_encoder = match resolved {
        ModelPath::Gguf(..) => {
            crate::modelpack::resolve_audio_encoder(&store_path, &cache_path, &load_ref)
                .with_context(|| format!("resolving {reference}"))?
        }
        _ => None,
    };
    let speculative_draft = match (&audio_encoder, &resolved) {
        (Some(_), ModelPath::Gguf(..)) => {
            crate::modelpack::resolve_speculative_draft(&store_path, &cache_path, &load_ref)
                .with_context(|| format!("resolving {reference}"))?
        }
        _ => crate::modelpack::resolve_bundled_draft(&store_path, &cache_path, &desc.digest)
            .with_context(|| format!("resolving {reference}"))?,
    };
    let out = ResolveOutput {
        reference: &reference,
        path: resolved.path().to_string_lossy().into_owned(),
        format: resolved.format(),
        mmproj: resolved.mmproj().map(|p| p.to_string_lossy().into_owned()),
        audio_encoder: audio_encoder.map(|p| p.to_string_lossy().into_owned()),
        speculative_draft: speculative_draft.map(|p| p.to_string_lossy().into_owned()),
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const REF: &str = "docker.io/a/b:c";

    fn stored_model(store_path: &Path) {
        let src = tempfile::tempdir().unwrap();
        std::fs::write(src.path().join("config.json"), "{}").unwrap();
        OciStore::open(store_path)
            .unwrap()
            .build(src.path(), REF, &Default::default(), true)
            .unwrap();
    }

    fn pull_into(
        store: &Path,
        store_it: bool,
    ) -> impl FnOnce(&Path, &str) -> anyhow::Result<Vec<String>> + '_ {
        move |_, _| {
            if store_it {
                stored_model(store);
            }
            Ok(vec!["note".to_string()])
        }
    }

    #[test]
    fn absent_with_refuse_fails_without_pulling_or_creating_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let called = Cell::new(false);
        let err = pull_if_absent_with(&store, REF, Some("nope".into()), Stored::Keep, |_, _| {
            called.set(true);
            Ok(Vec::new())
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "nope");
        assert!(!called.get());
        assert!(!store.exists());
    }

    #[test]
    fn absent_pulls_and_returns_the_notices_and_the_pulled_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let (notices, desc) =
            pull_if_absent_with(&store, REF, None, Stored::Keep, pull_into(&store, true)).unwrap();
        assert_eq!(notices, ["note"]);
        assert_eq!(
            desc.digest,
            OciStore::open(&store).unwrap().find(REF).unwrap().digest
        );
    }

    #[test]
    fn the_pull_runs_while_the_install_lock_is_held() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let held = Cell::new(false);
        pull_if_absent_with(&store, REF, None, Stored::Keep, |s, _| {
            let probe = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(s.join(".lock"))
                .unwrap();
            held.set(matches!(
                probe.try_lock(),
                Err(std::fs::TryLockError::WouldBlock)
            ));
            stored_model(s);
            Ok(Vec::new())
        })
        .unwrap();
        assert!(held.get(), "the pull ran without the install lock");
    }

    #[test]
    fn a_pull_failure_is_reported_with_the_reference() {
        let dir = tempfile::tempdir().unwrap();
        let err = pull_if_absent_with(dir.path(), REF, None, Stored::Keep, |_, _| {
            anyhow::bail!("offline")
        })
        .unwrap_err();
        assert_eq!(format!("{err:#}"), "pulling docker.io/a/b:c: offline");
    }

    #[test]
    fn keep_uses_a_stored_reference_as_it_is_and_never_pulls_or_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        stored_model(&store);
        let (notices, desc) =
            pull_if_absent_with(&store, REF, Some("nope".into()), Stored::Keep, |_, _| {
                panic!("pulled a stored reference")
            })
            .unwrap();
        assert!(notices.is_empty());
        assert_eq!(
            desc.digest,
            OciStore::open(&store).unwrap().find(REF).unwrap().digest
        );
    }

    #[test]
    fn verify_sends_a_stored_reference_through_the_verifying_pull() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        stored_model(&store);
        let called = Cell::new(false);
        let (_, desc) =
            pull_if_absent_with(&store, REF, Some("nope".into()), Stored::Verify, |_, _| {
                called.set(true);
                Ok(Vec::new())
            })
            .unwrap();
        assert!(called.get());
        assert_eq!(
            desc.digest,
            OciStore::open(&store).unwrap().find(REF).unwrap().digest
        );
    }

    #[test]
    fn a_damaged_store_is_an_error_not_an_absent_reference() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        stored_model(&store);
        let refs = walkdir::WalkDir::new(store.join("manifests-v2"));
        for entry in refs
            .into_iter()
            .flatten()
            .filter(|e| e.file_type().is_file())
        {
            std::fs::write(entry.path(), "not json").unwrap();
        }
        let err = pull_if_absent_with(&store, REF, None, Stored::Keep, |_, _| {
            panic!("pulled over a damaged store")
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("looking up"), "{err:#}");
    }
}
