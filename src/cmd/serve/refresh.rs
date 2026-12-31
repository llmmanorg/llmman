//! An explicit pull (`/api/pull`) of a model that is already stored: the
//! source is asked whether the reference moved, and the stored copy is
//! replaced only once a newer one is complete and has passed the checks.
//! A load goes through [`super::pull_serialized`], which asks nothing.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, Context as _};
use tokio::time::{sleep, timeout, Duration};

use super::{metrics, AppState, Fetch, OciStore, UnloadReason};
use crate::hf::ClassifiedRef;
use crate::storage::gc;
use crate::storage::oci::is_source_not_found;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PullResult {
    /// It was not stored before.
    Pulled,
    Updated,
    UpToDate,
    /// Stored, and its source could not say whether it moved.
    Kept,
}

impl PullResult {
    /// The `result` and the `status` that tell a client, if it needs telling.
    pub(super) fn describe(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Pulled => None,
            Self::Updated => Some(("updated", "updated")),
            Self::UpToDate => Some(("up_to_date", "already up to date")),
            Self::Kept => Some(("kept", "kept the stored copy")),
        }
    }
}

#[derive(Debug)]
pub(super) struct PullOutcome {
    pub(super) result: PullResult,
    pub(super) notices: Vec<String>,
    pub(super) replaced: Option<Replaced>,
}

/// What an update took the reference away from.
#[derive(Debug)]
pub(super) struct Replaced {
    digest: String,
    /// The old version as the store held it, to free what no other one holds.
    /// `None` with `LLMMAN_NOPRUNE`.
    before: Option<HashMap<String, gc::Held>>,
}

/// [`super::pull_serialized`] for an explicit pull. Blocking, as that is.
pub(super) fn pull_explicit(
    store_path: &Path,
    model: &str,
    hf_token: Option<&str>,
    fetch: Option<Fetch>,
) -> anyhow::Result<PullOutcome> {
    super::with_model_lock(model, fetch, refresh(store_path, model, hf_token))
}

async fn refresh(
    store_path: &Path,
    model: &str,
    hf_token: Option<&str>,
) -> anyhow::Result<PullOutcome> {
    let done = |result, notices| PullOutcome {
        result,
        notices,
        replaced: None,
    };
    let Some((store, desc)) = super::stored(store_path, model) else {
        let notices = super::pull_checked(store_path, model, hf_token).await?;
        return Ok(done(PullResult::Pulled, notices));
    };
    if is_pinned(model) {
        let notices = super::check_usable(store_path, model, &store, &desc)?;
        return Ok(done(PullResult::UpToDate, notices));
    }
    let source = crate::hf::classify(model).await;
    match moved(store_path, model, &source, &desc.digest, hf_token).await {
        Ok(true) => {
            let before = (!gc::noprune_from_env())
                .then(|| gc::held_by_manifests(&store).ok())
                .flatten()
                .map(|mut held| {
                    held.retain(|manifest, _| *manifest == desc.digest);
                    held
                });
            let replaces = Some(desc.digest.as_str());
            let notices = super::fetch_model(store_path, model, &source, hf_token, replaces)
                .await
                .context("there is a newer version, but the stored one was kept")?;
            // Podman stores one platform's manifest of an index, so the
            // registry's digest differs from the stored one without a move.
            if store.find(model)?.digest == desc.digest {
                return Ok(done(PullResult::UpToDate, notices));
            }
            Ok(PullOutcome {
                result: PullResult::Updated,
                notices,
                replaced: Some(Replaced {
                    digest: desc.digest,
                    before,
                }),
            })
        }
        Ok(false) => {
            let notices = super::check_usable(store_path, model, &store, &desc)?;
            Ok(done(PullResult::UpToDate, notices))
        }
        Err(e) => {
            let mut notices = super::check_usable(store_path, model, &store, &desc)?;
            notices.push(format!(
                "kept the stored copy of {model} without checking for a newer one: {e:#}"
            ));
            Ok(done(PullResult::Kept, notices))
        }
    }
}

/// Whether `model`'s source has something other than `stored`, the digest it
/// is stored with. An error says why that cannot be told.
async fn moved(
    store_path: &Path,
    model: &str,
    source: &ClassifiedRef,
    stored: &str,
    hf_token: Option<&str>,
) -> anyhow::Result<bool> {
    match source {
        ClassifiedRef::Other(reference) => registry_moved(reference, stored),
        // An unknown host that did not answer as a registry lands here too.
        ClassifiedRef::Hf(_) if crate::verify::is_registry_reference(model) => {
            let host = model.split('/').next().unwrap_or(model);
            bail!("{host} did not answer as a registry")
        }
        ClassifiedRef::Hf(reference) => {
            crate::hf::pull::moved(reference, store_path, stored, hf_token).await
        }
        ClassifiedRef::Source(_) => bail!(
            "llmman cannot tell whether a model from this source changed; \
             to fetch it again, remove it with `llmman rm` first"
        ),
    }
}

/// Whether `model` names its content (a digest, a commit, a torrent's info
/// hash), so that it cannot move.
pub(super) fn is_pinned(model: &str) -> bool {
    use crate::sources::torrent::reference::{parse, Parsed};
    if crate::sources::handles(model) {
        return matches!(parse(model), Ok(Some(Parsed::Swarm(_))));
    }
    crate::storage::split_ref_digest(model).1.is_some()
        || model
            .rsplit_once('@')
            .is_some_and(|(_, revision)| crate::hf::api::is_full_commit(revision))
}

/// Nothing stored says whether a model came from its registry or was built,
/// copied or imported under that name here. The registry does: it still has
/// the stored digest if it ever published it, moved tag or not.
fn registry_moved(reference: &str, stored: &str) -> anyhow::Result<bool> {
    let current = crate::ffi::resolved_digest_of(reference).map_err(|e| {
        if is_source_not_found(&e) {
            anyhow!("the registry has no such model")
        } else {
            e
        }
    })?;
    if current.eq_ignore_ascii_case(stored) {
        return Ok(false);
    }
    let published = format!("{}@{stored}", crate::storage::repo_name(reference));
    match crate::ffi::resolved_digest_of(&published) {
        Ok(_) => Ok(true),
        Err(e) if is_source_not_found(&e) => bail!(
            "the registry has a different one and does not know the stored one, which was made \
             here or is gone from the registry; to take the registry's, remove it with \
             `llmman rm` first"
        ),
        Err(e) => Err(e),
    }
}

/// How long a pull's reply waits for [`retire_replaced`], which goes on after.
const RETIRE_WAIT: Duration = Duration::from_secs(5);

/// Runs [`retire_replaced`], so that an idle old version is gone when the
/// pull reports success, without making it wait for a busy one.
pub(super) async fn settle(state: AppState, model: String, replaced: Replaced) {
    let retired = tokio::spawn(retire_replaced(state, model, replaced));
    let _ = timeout(RETIRE_WAIT, retired).await;
}

/// Unloads the version `model` had before an update, once the requests it is
/// serving are done. New ones wait for the new version behind the load lock,
/// as in [`super::retire_for_context`]. Then frees what only the old version
/// held, as `rm` does.
async fn retire_replaced(state: AppState, model: String, replaced: Replaced) {
    // A load that found the old version registers its runner first.
    let load_lock = match super::load_identity(&state.0.store_path, &model) {
        Ok(load_id) => Some(super::acquire_load_lock(&load_id).await),
        Err(_) => None,
    };
    let mut marks = HashMap::new();
    let want = crate::storage::default_tag(&model);
    loop {
        let mut mgr = state.0.manager.lock().await;
        let old: Vec<(String, bool)> = mgr
            .running
            .iter()
            .filter(|(k, m)| m.digest == replaced.digest && crate::storage::default_tag(k) == want)
            .map(|(k, m)| (k.clone(), m.in_flight > 0))
            .collect();
        for (key, _) in old.iter().filter(|(_, busy)| *busy) {
            let flag = &mgr.running[key].retiring;
            marks
                .entry(key.clone())
                .or_insert_with(|| super::RetireMark::new(flag.clone()));
        }
        let mut unloaded = Vec::new();
        for (key, _) in old.iter().filter(|(_, busy)| !busy) {
            unloaded.extend(super::take_reserved(&state, &mut mgr, key));
            metrics::record_model_unload(key, UnloadReason::Requested);
            eprintln!("[llmman] unloading {key}: a newer version was pulled");
        }
        drop(mgr);
        let _ = super::stop_all(&state, unloaded).await;
        if !old.iter().any(|(_, busy)| *busy) {
            break;
        }
        sleep(Duration::from_millis(100)).await;
    }
    drop((marks, load_lock));
    let Some(before) = replaced.before else {
        return;
    };
    let in_use: Vec<String> = {
        let mgr = state.0.manager.lock().await;
        mgr.running.values().map(|m| m.digest.clone()).collect()
    };
    let freed = tokio::task::spawn_blocking(move || {
        let store = OciStore::open(&state.0.store_path)?;
        gc::reclaim_removed(&store, &state.0.cache_path, &before, &in_use)
    })
    .await
    .unwrap_or_else(|e| Err(e.into()));
    match freed {
        Ok(stats) => {
            if let Some((size, counts)) = gc::freed(&stats) {
                eprintln!("[llmman] freed {size} updating {model} {counts}");
            }
        }
        Err(e) => eprintln!("[llmman] not freeing disk space after updating {model}: {e:#}"),
    }
}
