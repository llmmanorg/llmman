//! Top-level HuggingFace pull — originally ported from the Go shim's
//! `pullHF`/`pullHFSafetensors`/`downloadHFBlob` (since deleted), and
//! writing straight into the local OCI layout without ever calling into
//! the Go shim.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt, TryStreamExt};

use super::api::{self, HfFile, PicklePolicy};
use super::download::{self, FetchRequest};
use super::oci::{self, Descriptor, ModelMeta};
use super::progress;
use super::ranged;
use crate::fsutil::HashingWriter;
use crate::xet_fetch::{XetFileRef, XetPull};

/// Pulls `reference` (already stripped of any `hf://`/`huggingface://`
/// scheme prefix) into `layout_dir`. `progress_key` is the exact,
/// original ref the daemon's `/api/pull` handler was given, for
/// `progress::poll` — see that module's own doc comment.
///
/// `token`, when given, is used instead of [`super::token`]. With
/// `replaces`, the digest `reference` is stored with, what the Hub has now is
/// pulled and takes its place.
pub async fn pull(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    token: Option<&str>,
    replaces: Option<&str>,
) -> Result<()> {
    pull_with(
        reference,
        layout_dir,
        progress_key,
        super::hf_endpoint,
        super::pickle_policy,
        token,
        replaces,
    )
    .await
}

/// Whether the Hub has another commit for `reference` than the one its stored
/// manifest, `stored`, was pulled from. An error says why that cannot be told.
pub async fn moved(
    reference: &str,
    layout_dir: &Path,
    stored: &str,
    token: Option<&str>,
) -> Result<bool> {
    moved_at(reference, layout_dir, stored, super::hf_endpoint, token).await
}

/// [`moved`] with the Hub resolved by `endpoint(host)`, as in [`pull_from`].
async fn moved_at(
    reference: &str,
    layout_dir: &Path,
    stored: &str,
    endpoint: impl FnOnce(&str) -> String,
    token: Option<&str>,
) -> Result<bool> {
    let hf = api::parse_hf_ref(reference)?;
    let repo = format!("{}/{}", hf.owner, hf.repo);
    let manifest: oci::Manifest = serde_json::from_slice(&oci::read_blob(layout_dir, stored)?)?;
    let recorded = |key: &str| manifest.annotations.as_ref()?.get(key).cloned();
    let commit = recorded(oci::ANNOTATION_REVISION)
        .filter(|_| recorded(oci::ANNOTATION_REPO).is_some_and(|r| r.eq_ignore_ascii_case(&repo)))
        .with_context(|| {
            format!("it does not say which commit of {repo} it is, so it may have been made here")
        })?;
    let token = super::PullToken::resolve(token);
    let info = hf
        .model_info(&super::api_client()?, &endpoint(&hf.host), token.as_deref())
        .await
        .map_err(|e| token.explain(e))?;
    anyhow::ensure!(
        !info.sha().is_empty(),
        "the Hub did not say which commit of {repo} it has"
    );
    Ok(!info.sha().eq_ignore_ascii_case(&commit))
}

/// What a pull of a Hugging Face reference would store, read off the Hub's
/// file list alone.
#[derive(Debug, PartialEq, Eq)]
pub enum Contents {
    /// GGUF, a diffusion model included.
    Gguf,
    /// Safetensors, and no GGUF.
    Safetensors,
    /// Something whose engine the file list does not tell.
    Other,
}

/// The [`Contents`] of `reference` at the Hub `endpoint(host)`.
pub async fn contents(
    reference: &str,
    endpoint: impl Fn(&str) -> String,
    token: Option<&str>,
) -> Result<Contents> {
    let hf = api::parse_hf_ref(reference)?;
    let files = list(&hf, &endpoint(&hf.host), token).await?;
    let selected = if api::is_diffusion_repo(&files) {
        api::select_diffusion_gguf(&files, &hf.tag)
    } else {
        api::select_gguf(&files, &hf.tag)
    };
    match selected {
        Ok(_) => return Ok(Contents::Gguf),
        Err(e) if !api::can_fall_back_to_weights(&hf.tag, &e) => return Err(e),
        Err(_) => {}
    }
    let weights = api::select_downloadable_hf_files(&files);
    let format = crate::modelpack::weight_format(weights.iter().map(|f| f.path.as_str()));
    // The pull itself explains a NeMo checkpoint.
    if format == Some("safetensors")
        && !api::is_diffusers_repo(&files)
        && !api::may_be_nemo_asr_checkpoint(&files)
    {
        return Ok(Contents::Safetensors);
    }
    Ok(Contents::Other)
}

/// The owner's repository named like `reference`'s with `-GGUF`, if the Hub
/// has it and a pull of it finds a model.
pub async fn gguf_repo(
    reference: &str,
    endpoint: impl Fn(&str) -> String,
    token: Option<&str>,
) -> Option<String> {
    let mut hf = api::parse_hf_ref(reference).ok()?;
    hf.repo.push_str("-GGUF");
    hf.revision = None;
    let files = list(&hf, &endpoint(&hf.host), token).await.ok()?;
    api::select_gguf(&files, "").ok()?;
    let repo = format!("{}/{}", hf.owner, hf.repo);
    Some(match super::is_hf_host(&hf.host) {
        true => repo,
        false => format!("{}/{repo}", hf.host),
    })
}

/// The files of `hf` at its revision.
async fn list(hf: &api::HfRef, endpoint: &str, token: Option<&str>) -> Result<Vec<HfFile>> {
    let token = super::PullToken::resolve(token);
    let token = token.as_deref();
    let client = super::api_client()?;
    let info = hf.model_info(&client, endpoint, token).await?;
    api::fetch_files(&client, endpoint, &hf.owner, &hf.repo, info.commit(), token).await
}

/// [`pull`] with the Hub resolved by `endpoint(host)` instead of the
/// environment, so a test can point a pull at a local mock hub without
/// touching the process-wide `MODEL_ENDPOINT`/`HF_ENDPOINT`.
#[cfg(test)]
async fn pull_from(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    endpoint: impl FnOnce(&str) -> String,
) -> Result<()> {
    pull_with(
        reference,
        layout_dir,
        progress_key,
        endpoint,
        super::pickle_policy,
        None,
        None,
    )
    .await
}

/// [`pull`] with the pickle policy from `pickle`, asked only when a
/// pull falls back to non-GGUF weights.
async fn pull_with(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    endpoint: impl FnOnce(&str) -> String,
    pickle: impl FnOnce() -> Result<PicklePolicy>,
    token: Option<&str>,
    replaces: Option<&str>,
) -> Result<()> {
    let token = super::PullToken::resolve(token);
    let sent = token.as_deref();
    progress::scoped(
        progress_key,
        sent.is_some(),
        pull_from_scoped(
            reference,
            layout_dir,
            progress_key,
            endpoint,
            pickle,
            sent,
            replaces,
        ),
    )
    .await
    .map_err(|e| token.explain(e))
}

/// [`pull_with`]'s body, scoped so rate limits reach `progress_key`.
async fn pull_from_scoped(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    endpoint: impl FnOnce(&str) -> String,
    pickle: impl FnOnce() -> Result<PicklePolicy>,
    token: Option<&str>,
    replaces: Option<&str>,
) -> Result<()> {
    let _guard = progress::DoneGuard(progress_key);
    let hf = api::parse_hf_ref(reference)?;
    let api::HfRef {
        host,
        owner,
        repo,
        tag,
        ..
    } = hf.clone();

    oci::ensure_layout(layout_dir)?;
    if replaces.is_none()
        && !cached_primary_is_skipped(layout_dir, reference)
        && oci::check_cached(layout_dir, reference, None)?
    {
        return Ok(());
    }

    let endpoint = endpoint(&host);
    let api_client = super::api_client()?;
    let dl_client = super::download_client()?;
    let head_client = super::head_client()?;
    let fetcher = Fetcher::new(&dl_client, &head_client, token, layout_dir, progress_key);

    progress::set_status(progress_key, "pulling");
    let info = hf.model_info(&api_client, &endpoint, token).await?;
    let commit = info.commit().to_string();
    fetcher.xet.warm(XetFileRef {
        endpoint: endpoint.clone(),
        repo_type: "models".to_string(),
        owner_repo: format!("{owner}/{repo}"),
        revision: commit.clone(),
        hash: String::new(),
        size: 0,
        sha256: None,
        hf_token: token.map(str::to_string),
    });
    // The recorded revision is the raw sha: "" when the Hub gives none,
    // never the "main" branch name the URLs fall back to.
    let revision = info.sha().to_string();
    let mut meta = ModelMeta {
        licenses: info.license().into_iter().collect(),
        ..Default::default()
    };

    let files = api::fetch_files(&api_client, &endpoint, &owner, &repo, &commit, token).await?;

    let diffusion = api::is_diffusion_repo(&files);
    let selected = if diffusion {
        api::select_diffusion_gguf(&files, &tag)
    } else {
        api::select_gguf(&files, &tag)
    };
    let manifest_desc = match selected {
        Ok(shards) if diffusion && shards.len() != 1 => {
            anyhow::bail!("{owner}/{repo}: split diffusion transformers are not supported");
        }
        Ok(shards) => {
            meta.format = "gguf".to_string();
            let filepath_annotation = if shards.len() == 1 {
                basename(&shards[0].path)
            } else {
                String::new()
            };
            let plan = diffusion.then(|| api::diffusion_plan(&files, &shards[0].path));
            let mmproj = if diffusion || api::draft_quant(&tag).is_some() {
                None
            } else {
                api::select_mmproj(&files)
            };
            let encoder = if diffusion {
                None
            } else {
                api::select_audio_encoder(&files, &shards[0])
            };
            let draft = encoder
                .as_ref()
                .and_then(|enc| api::select_speculative_draft(&files, &shards[0], enc));
            let bundled_draft = if diffusion || encoder.is_some() {
                None
            } else {
                api::select_bundled_draft(&files, &tag)
            };
            let licenses = api::select_license_files(&files);
            // what a diffusion model takes from other repositories, resolved before
            // anything downloads so the space check covers it too
            let mut borrowed: Vec<(&str, super::RepoFile)> = Vec::new();
            if let Some(plan) = &plan {
                for &(role, from, path) in &plan.external {
                    let f = super::resolve_external(&api_client, &host, from, path, role, token)
                        .await?;
                    borrowed.push((role, f));
                }
                if let Some(te_ref) = plan.text_encoder {
                    let f = super::resolve_text_encoder(&api_client, &host, te_ref, token).await?;
                    borrowed.push(("text_encoder", f));
                }
            }
            let wanted: Vec<&HfFile> = shards
                .iter()
                .chain(plan.iter().flat_map(|p| p.sidecars.iter().map(|(_, f)| f)))
                .chain(borrowed.iter().map(|(_, b)| &b.file))
                .chain(mmproj.iter())
                .chain(encoder.iter())
                .chain(bundled_draft.iter())
                .chain(licenses.iter())
                .collect();
            ensure_room(reference, layout_dir, &wanted)?;

            // All files start at once (capped by LLMMAN_MAX_TRANSFER_STREAMS);
            // layers keep the order the files are named here.
            let here = Place {
                endpoint: &endpoint,
                owner: &owner,
                repo: &repo,
                commit: &commit,
            };
            let mut jobs: Vec<Job<'_>> = Vec::new();
            jobs.extend(shards.iter().map(|f| Job::new(here, f, Layer::Shard)));
            if let Some(plan) = &plan {
                meta.diffusion_outputs = plan.outputs.clone();
                jobs.extend(
                    plan.sidecars
                        .iter()
                        .map(|(role, f)| Job::new(here, f, Layer::Sidecar(role))),
                );
                jobs.extend(borrowed.iter().map(|(role, b)| {
                    let at = Place {
                        endpoint: &b.endpoint,
                        owner: &b.owner,
                        repo: &b.repo,
                        commit: &b.commit,
                    };
                    Job::new(at, &b.file, Layer::Borrowed(role))
                }));
            } else if let Some(mmproj) = &mmproj {
                jobs.push(Job::new(here, mmproj, Layer::Shard));
                meta.vision = true;
            }
            if let Some(enc) = &encoder {
                jobs.push(Job::new(
                    here,
                    enc,
                    Layer::Borrowed(oci::ROLE_AUDIO_ENCODER),
                ));
            }
            // optional: a failed download leaves the model without its draft
            if let Some(dft) = &draft {
                jobs.push(Job::new(
                    here,
                    dft,
                    Layer::OptionalBorrowed(oci::ROLE_SPECULATIVE_DRAFT),
                ));
            }
            jobs.extend(
                bundled_draft
                    .iter()
                    .map(|f| Job::new(here, f, Layer::Draft)),
            );
            jobs.extend(licenses.iter().map(|f| Job::new(here, f, Layer::License)));
            let layers = download_jobs(&fetcher, jobs).await?;
            oci::build_cncf_manifest(
                layout_dir,
                &meta,
                &format!("{owner}/{repo}"),
                &filepath_annotation,
                &revision,
                layers,
            )?
        }
        Err(e) if !api::can_fall_back_to_weights(&tag, &e) => return Err(e),
        Err(_) => {
            // refuse a GGUF-less NeMo ASR checkpoint before fetching its unusable weights
            if api::may_be_nemo_asr_checkpoint(&files) {
                if let Some(model_type) = api::fetch_nemo_asr_model_type(
                    &head_client,
                    &endpoint,
                    &owner,
                    &repo,
                    &commit,
                    token,
                )
                .await
                {
                    return Err(api::nemo_asr_without_gguf(&owner, &repo, &model_type));
                }
            }
            let to_download = hf.select_files(&files, pickle()?)?;
            if to_download.is_empty() {
                anyhow::bail!("no model weight files (GGUF or safetensors) found in repository {owner}/{repo}");
            }
            meta.format = api::non_gguf_format(&to_download).to_string();
            ensure_room(
                reference,
                layout_dir,
                &to_download.iter().collect::<Vec<_>>(),
            )?;
            let here = Place {
                endpoint: &endpoint,
                owner: &owner,
                repo: &repo,
                commit: &commit,
            };
            let jobs: Vec<Job<'_>> = to_download
                .iter()
                .map(|f| Job::new(here, f, Layer::Shard))
                .collect();
            let mut layers = Vec::with_capacity(jobs.len());
            for (job, mut d) in jobs.iter().zip(download_all(&fetcher, &jobs).await?) {
                d.media_type = crate::sources::classify_file(&job.file.path).to_string();
                d.annotations = Some(BTreeMap::from([(
                    oci::ANNOTATION_FILEPATH.to_string(),
                    job.file.path.clone(),
                )]));
                layers.push(d);
            }
            // A Diffusers pipeline (served by vLLM-Omni) generates media,
            // not text: say so in the config, as a GGUF diffusion pull does.
            if api::is_diffusers_repo(&files) {
                let class = api::diffusers_pipeline_class(layout_dir, &layers);
                meta.diffusion_outputs = api::diffusers_outputs(class.as_deref());
            }
            oci::build_cncf_manifest(
                layout_dir,
                &meta,
                &format!("{owner}/{repo}"),
                "",
                &revision,
                layers,
            )?
        }
    };

    match replaces {
        Some(replaces) => crate::storage::OciStore::open(layout_dir)?.tag_update(
            manifest_desc.try_into()?,
            reference,
            replaces,
        ),
        None => oci::write_manifest_ref(layout_dir, reference, manifest_desc),
    }
}

/// Whether the manifest's primary GGUF is one [`api::select_gguf`] now skips for `reference`
/// (e.g. a DFlash draft stored by an older selector, unless the tag asks for the draft). Reads
/// only the local layout, so a cached pull stays offline.
fn stored_primary_is_skipped(layout_dir: &Path, reference: &str, manifest_digest: &str) -> bool {
    if api::parse_hf_ref(reference).is_ok_and(|r| api::draft_quant(&r.tag).is_some()) {
        return false;
    }
    let Ok(data) = oci::read_blob(layout_dir, manifest_digest) else {
        return false;
    };
    let Ok(manifest) = serde_json::from_slice::<oci::Manifest>(&data) else {
        return false;
    };
    manifest
        .layers
        .first()
        .and_then(|l| {
            [oci::ANNOTATION_FILEPATH, oci::ANNOTATION_TITLE]
                .into_iter()
                .find_map(|key| l.annotation(key))
        })
        .is_some_and(api::is_skipped_gguf)
}

/// Whether a stored Hugging Face model must be pulled again ([`stored_primary_is_skipped`]);
/// other sources are served as stored.
pub fn is_stale_stored_model(layout_dir: &Path, model: &str, manifest_digest: &str) -> bool {
    super::is_known_hf_host(model.split('/').next().unwrap_or(model))
        && stored_primary_is_skipped(layout_dir, model, manifest_digest)
}

fn cached_primary_is_skipped(layout_dir: &Path, reference: &str) -> bool {
    oci::read_manifest_ref(layout_dir, reference)
        .is_ok_and(|d| stored_primary_is_skipped(layout_dir, reference, &d.digest))
}

/// Fails before anything downloads when `files` won't fit on the store's
/// disk; see [`bytes_missing`].
fn ensure_room(reference: &str, layout_dir: &Path, files: &[&HfFile]) -> Result<()> {
    let needed = bytes_missing(layout_dir, files);
    crate::fsutil::ensure_room(
        reference,
        layout_dir,
        needed,
        crate::fsutil::available_space(layout_dir),
    )
}

/// The bytes `files` still need in `layout_dir`. An LFS file already
/// stored as its blob (its `lfs.oid` is the sha256 that names it, and
/// `download_layer` reuses it) needs none, nor does a second file with
/// the same content. Each download lands in `blobs/tmp` and is renamed
/// into place on the same disk, so this is also the most it ever holds.
fn bytes_missing(layout_dir: &Path, files: &[&HfFile]) -> u64 {
    let blobs = layout_dir.join("blobs").join("sha256");
    let mut seen = std::collections::HashSet::new();
    let mut needed = 0u64;
    for f in files {
        let stored = f.lfs.as_ref().is_some_and(|lfs| {
            !seen.insert(lfs.oid.as_str())
                || std::fs::metadata(blobs.join(&lfs.oid))
                    .is_ok_and(|m| m.is_file() && m.len() as i64 == f.size)
        });
        if !stored {
            needed = needed.saturating_add(f.size.max(0) as u64);
        }
    }
    needed
}

fn basename(path: &str) -> String {
    path.rsplit('/').next().unwrap_or(path).to_string()
}

/// Deletes its `.part` path on drop unless [`disarm`](Self::disarm) was
/// called first — so a concurrent download cancelled mid-flight (a
/// sibling in the same `buffer_unordered` batch failing first) still
/// cleans up its temp file, not just a normal error return.
struct TmpFileGuard<'a>(&'a Path, bool);

impl TmpFileGuard<'_> {
    fn disarm(&mut self) {
        self.1 = false;
    }
}

impl Drop for TmpFileGuard<'_> {
    fn drop(&mut self) {
        if self.1 {
            let _ = std::fs::remove_file(self.0);
        }
    }
}

#[derive(Clone, Copy)]
struct Place<'a> {
    endpoint: &'a str,
    owner: &'a str,
    repo: &'a str,
    commit: &'a str,
}

/// How a downloaded file becomes a layer of the model.
#[derive(Clone, Copy)]
enum Layer<'a> {
    /// A GGUF shard or the vision projector, stored as downloaded.
    Shard,
    Sidecar(&'a str),
    Borrowed(&'a str),
    /// [`Layer::Borrowed`] whose failure is reported, not fatal.
    OptionalBorrowed(&'a str),
    /// The draft model to run the model with.
    Draft,
    License,
}

struct Job<'a> {
    at: Place<'a>,
    file: &'a HfFile,
    layer: Layer<'a>,
}

impl<'a> Job<'a> {
    fn new(at: Place<'a>, file: &'a HfFile, layer: Layer<'a>) -> Self {
        Self { at, file, layer }
    }
}

/// What the downloads of one pull share: clients, Xet session, concurrency limits.
struct Fetcher<'a> {
    client: &'a reqwest::Client,
    head_client: &'a reqwest::Client,
    token: Option<&'a str>,
    layout_dir: &'a Path,
    progress_key: &'a str,
    xet: std::sync::Arc<XetPull>,
    heads: tokio::sync::Semaphore,
    slots: tokio::sync::Semaphore,
}

/// Cap on concurrent `HEAD`s in one pull.
const MAX_HEADS: usize = 16;

impl<'a> Fetcher<'a> {
    fn new(
        client: &'a reqwest::Client,
        head_client: &'a reqwest::Client,
        token: Option<&'a str>,
        layout_dir: &'a Path,
        progress_key: &'a str,
    ) -> Self {
        let key = progress_key.to_string();
        Self {
            client,
            head_client,
            token,
            layout_dir,
            progress_key,
            xet: std::sync::Arc::new(XetPull::new(move |n| progress::add_completed(&key, n))),
            heads: tokio::sync::Semaphore::new(MAX_HEADS),
            slots: tokio::sync::Semaphore::new(super::max_transfer_streams()),
        }
    }
}

/// Downloads every job's file; layers come back in job order. A required
/// file's failure aborts the rest, an optional one is skipped.
async fn download_jobs(fetcher: &Fetcher<'_>, jobs: Vec<Job<'_>>) -> Result<Vec<Descriptor>> {
    let optional = |job: &Job<'_>| matches!(job.layer, Layer::OptionalBorrowed(_));
    let got = download_each(fetcher, &jobs, optional).await?;
    Ok(got
        .into_iter()
        .enumerate()
        .filter_map(|(i, d)| {
            let (job, mut d) = (&jobs[i], d?);
            match job.layer {
                Layer::Shard => {}
                Layer::Sidecar(role) => d = api::sidecar_layer(d, job.file, role),
                Layer::Borrowed(role) | Layer::OptionalBorrowed(role) => {
                    d = api::borrowed_layer(d, job.file, role)
                }
                Layer::Draft => d = api::draft_layer(d, api::basename(&job.file.path)),
                Layer::License => d.media_type = oci::MEDIA_TYPE_MODEL_DOC_RAW.to_string(),
            }
            Some(d)
        })
        .collect())
}

async fn download_all(fetcher: &Fetcher<'_>, jobs: &[Job<'_>]) -> Result<Vec<Descriptor>> {
    Ok(download_each(fetcher, jobs, |_| false)
        .await?
        .into_iter()
        .flatten()
        .collect())
}

/// Starts every job at once, largest first. Results are in `jobs` order;
/// `None` for an optional file that failed.
async fn download_each(
    fetcher: &Fetcher<'_>,
    jobs: &[Job<'_>],
    optional: impl Fn(&Job<'_>) -> bool,
) -> Result<Vec<Option<Descriptor>>> {
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(jobs[i].file.size));
    let optional = &optional;
    let mut downloaded: Vec<(usize, Option<Descriptor>)> = stream::iter(order)
        .map(|i| async move {
            let job = &jobs[i];
            match download_layer(fetcher, job.at, job.file).await {
                Ok(d) => Ok((i, Some(d))),
                Err(e) if optional(job) => {
                    eprintln!(
                        "[llmman] the optional file {} was not stored: {e:#}",
                        job.file.path
                    );
                    Ok((i, None))
                }
                Err(e) => Err(e),
            }
        })
        .buffer_unordered(jobs.len().max(1))
        .try_collect()
        .await?;
    downloaded.sort_by_key(|(i, _)| *i);
    Ok(downloaded.into_iter().map(|(_, d)| d).collect())
}

/// Downloads one file straight into `layout_dir`'s content-addressed
/// blob store, returning its descriptor — mirrors `downloadHFBlob`.
/// Unlike the Go version, a retry always restarts this file from byte
/// zero rather than resuming a local `.part` file; see this migration's
/// own PR description for why that trade-off was accepted.
async fn download_layer(fetcher: &Fetcher<'_>, at: Place<'_>, file: &HfFile) -> Result<Descriptor> {
    let Place {
        endpoint,
        owner,
        repo,
        commit,
    } = at;
    let Fetcher {
        client,
        token,
        layout_dir,
        progress_key,
        ..
    } = *fetcher;
    let url = format!("{endpoint}{owner}/{repo}/resolve/{commit}/{}", file.path);
    let label = format!("Pulling {}", basename(&file.path));

    // A file the listing marks as Xet needs no HEAD. A failed HEAD is tolerated
    // (plain GET, self-hashed while streaming).
    let meta = match listed_xet_metadata(file) {
        Some(meta) => meta,
        None => {
            let _slot = fetcher.heads.acquire().await;
            super::client::probe(&format!("HEAD {}", file.path), || {
                download::head_metadata(fetcher.head_client, url.clone(), token)
            })
            .await
            .unwrap_or_default()
        }
    };
    // One size for both the progress total and the Xet download, so the
    // bytes credited can never exceed what was added.
    let size = if meta.size > 0 { meta.size } else { file.size };
    let xet = meta.xet_hash.map(|hash| XetFileRef {
        endpoint: endpoint.to_string(),
        repo_type: "models".to_string(),
        owner_repo: format!("{owner}/{repo}"),
        revision: commit.to_string(),
        hash,
        size: size as u64,
        sha256: meta.digest.clone(),
        hf_token: token.map(str::to_string),
    });
    progress::add_total(progress_key, size);

    // The blob store is content-addressed and HF's X-Linked-Etag is the
    // file's sha256, so a blob already present (the same text encoder
    // shared by two diffusion models, a re-pull after a manifest change)
    // needs no download at all.
    if let Some(want) = &meta.digest {
        if oci::touch_stored_blob(layout_dir, want, size) {
            progress::add_completed(progress_key, size);
            return Ok(Descriptor {
                media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
                digest: format!("sha256:{want}"),
                size,
                annotations: Some(BTreeMap::from([(
                    oci::ANNOTATION_FILEPATH.to_string(),
                    basename(&file.path),
                )])),
                ..Default::default()
            });
        }
    }
    let _slot = fetcher.slots.acquire().await;

    let tmp_dir = layout_dir.join("blobs").join("tmp");
    std::fs::create_dir_all(&tmp_dir)?;
    // pid + a per-call counter, not just pid: two concurrent pulls of
    // different repos that happen to share a filename (e.g. both have a
    // "model.safetensors") would otherwise share this same path.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = tmp_dir.join(format!(
        "hf-{}-{unique}-{}.part",
        std::process::id(),
        sanitize(&file.path)
    ));
    let mut tmp_guard = TmpFileGuard(&tmp_path, true);

    let req = FetchRequest {
        url,
        token,
        xet,
        label: label.clone(),
    };
    let mut last_err: Option<anyhow::Error> = None;
    let mut next_delay = None;
    let mut ranged_failed = false;
    let mut attempts = 0;
    let digest = 'attempts: {
        for attempt in 0..super::client::MAX_ATTEMPTS {
            if let Some(delay) = next_delay.take() {
                eprintln!(
                    "\n[llmman] retrying {label} (attempt {}/{}, wait {delay:?})",
                    attempt + 1,
                    super::client::MAX_ATTEMPTS
                );
                progress::interrupted(&label, attempt + 1, delay);
                tokio::time::sleep(delay).await;
            }
            // A fresh file each attempt, not a reopen: File::create
            // truncates, so a partial write from an earlier failed
            // attempt can never linger underneath this one's bytes.
            // (Progress reporting isn't undone on a retry — a retried
            // file's bar may briefly look ahead of itself; a cosmetic
            // wrinkle only, not worth this migration's added complexity.)
            attempts = attempt + 1;
            let got = match &req.xet {
                // Xet: written and hashed as it arrives (see XetPull::download).
                Some(xet) => fetcher
                    .xet
                    .download(xet, &tmp_path)
                    .await
                    .map(|hex| format!("sha256:{hex}"))
                    .with_context(|| label.clone()),
                None => {
                    // Large files with a known digest use ranged parallel reads;
                    // hosts without range support fall back to the single stream.
                    let segments = ranged::segments_for(size as u64, ranged::range_streams());
                    let outcome = if segments > 1 && meta.digest.is_some() && !ranged_failed {
                        ranged::download(
                            || {
                                let get = client.get(&req.url);
                                match token {
                                    Some(t) => get.bearer_auth(t),
                                    None => get,
                                }
                            },
                            &tmp_path,
                            size as u64,
                            segments,
                            &label,
                            |n| progress::add_completed(progress_key, n),
                        )
                        .await
                    } else {
                        Ok(ranged::Outcome::Unsupported)
                    };
                    match outcome {
                        Ok(ranged::Outcome::Done(hex)) => Ok(format!("sha256:{hex}")),
                        Ok(ranged::Outcome::Unsupported) => {
                            let f = std::fs::File::create(&tmp_path)?;
                            let mut writer = HashingWriter::with_progress(f, |n| {
                                progress::add_completed(progress_key, n as i64)
                            });
                            download::fetch_once(client, &req, &mut writer)
                                .await
                                .and_then(|_| {
                                    writer.flush()?;
                                    Ok(format!("sha256:{}", writer.finish().1))
                                })
                        }
                        Err(e) => {
                            ranged_failed = true;
                            Err(e)
                        }
                    }
                }
            };
            // meta.digest (from X-Linked-Etag) is a trusted claim about
            // the content ahead of downloading it — worth checking the
            // bytes we actually got still match, in case of transient
            // corruption, same as a failed fetch.
            let result = got.and_then(|got| match &meta.digest {
                Some(want) if format!("sha256:{want}") != got => {
                    anyhow::bail!("digest mismatch: expected sha256:{want}, got {got}")
                }
                _ => Ok(got),
            });
            match result {
                Ok(digest) => break 'attempts digest,
                Err(e) => {
                    eprintln!("[llmman] {label} error: {e:#}");
                    match download::should_retry(&e, attempt + 1) {
                        Some(delay) => next_delay = Some(delay),
                        None => {
                            last_err = Some(e);
                            break;
                        }
                    }
                    last_err = Some(e);
                }
            }
        }
        // tmp_guard's drop removes tmp_path.
        return Err(last_err.unwrap()).with_context(|| download_failed(&file.path, attempts));
    };

    let dest_dir = layout_dir.join("blobs").join("sha256");
    std::fs::create_dir_all(&dest_dir)?;
    let dest = dest_dir.join(digest.trim_start_matches("sha256:"));
    let total = std::fs::metadata(&tmp_path)?.len();
    if oci::publish_staged_blob(&tmp_path, &dest, total)
        .with_context(|| format!("move downloaded blob to {}", dest.display()))?
    {
        tmp_guard.disarm();
    }
    // else: same content already at `dest`; tmp_guard's drop removes the copy.
    Ok(Descriptor {
        media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
        digest,
        size: total as i64,
        annotations: Some(BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            basename(&file.path),
        )])),
        ..Default::default()
    })
}

/// Metadata (Xet hash, size, LFS sha256) taken from the listing for a Xet file.
/// `None` when the listing is not enough, so the caller sends a `HEAD`.
fn listed_xet_metadata(file: &HfFile) -> Option<download::FileMetadata> {
    let hash = |h: &str| Some(h.to_ascii_lowercase()).filter(|h| oci::is_sha256_hex(h));
    let xet_hash = file.xet_hash.as_deref().and_then(hash)?;
    if file.size <= 0 {
        return None;
    }
    Some(download::FileMetadata {
        digest: file.lfs.as_ref().and_then(|lfs| hash(&lfs.oid)),
        size: file.size,
        xet_hash: Some(xet_hash),
    })
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// The context of a download's last error: how often it was tried, unless
/// that was once.
fn download_failed(path: &str, attempts: u32) -> String {
    match attempts {
        1 => format!("download {path} failed"),
        _ => format!("download {path} failed after {attempts} attempts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lfs_file(path: &str, size: i64, oid: Option<&str>) -> HfFile {
        HfFile {
            path: path.to_string(),
            size,
            kind: "file".to_string(),
            lfs: oid.map(|oid| api::HfLfs {
                oid: oid.to_string(),
            }),
            xet_hash: None,
        }
    }

    /// Only what isn't already a blob of the right size counts, and a
    /// file whose content another one already brings counts once.
    #[test]
    fn bytes_missing_skips_stored_blobs_and_repeated_content() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("blobs").join("sha256");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::write(blobs.join("aa"), [0u8; 100]).unwrap();
        std::fs::write(blobs.join("bb"), [0u8; 5]).unwrap();
        let stored = lfs_file("stored.gguf", 100, Some("aa"));
        let truncated = lfs_file("truncated.gguf", 200, Some("bb"));
        let absent = lfs_file("absent.gguf", 300, Some("cc"));
        let again = lfs_file("copy/absent.gguf", 300, Some("cc"));
        let config = lfs_file("config.json", 7, None);
        assert_eq!(
            bytes_missing(dir.path(), &[&stored, &truncated, &absent, &again, &config]),
            200 + 300 + 7
        );
    }

    /// Sizes come from the repository, so a sum that wraps must not read
    /// as small.
    #[test]
    fn bytes_missing_saturates_on_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let files: Vec<HfFile> = ["a", "b", "c"]
            .iter()
            .map(|oid| lfs_file(oid, i64::MAX, Some(oid)))
            .collect();
        let files: Vec<&HfFile> = files.iter().collect();
        assert_eq!(bytes_missing(dir.path(), &files), u64::MAX);
    }

    #[test]
    fn tmp_file_guard_removes_the_file_on_drop_by_default() {
        let dir = std::env::temp_dir().join(format!("llmman-tmpguard-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("armed.part");
        std::fs::write(&path, b"partial").unwrap();

        {
            let _guard = TmpFileGuard(&path, true);
        }
        assert!(
            !path.exists(),
            "an armed guard must remove its file on drop"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tmp_file_guard_leaves_the_file_alone_once_disarmed() {
        let dir = std::env::temp_dir().join(format!(
            "llmman-tmpguard-test-disarm-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disarmed.part");
        std::fs::write(&path, b"done").unwrap();

        {
            let mut guard = TmpFileGuard(&path, true);
            guard.disarm();
        }
        assert!(path.exists(), "a disarmed guard must not remove its file");

        std::fs::remove_dir_all(&dir).ok();
    }

    fn assert_fresh(path: &Path) {
        let age = std::fs::metadata(path).unwrap().modified().unwrap();
        let age = age.elapsed().unwrap();
        assert!(age < std::time::Duration::from_secs(60), "{age:?}");
    }

    const SHA: &str = "7ae557604adf67be50417f59c2c2f167def9a775";
    const WEIGHTS: &[u8] = b"not really a gguf";

    /// A Hub serving one GGUF repository `o/r` at `SHA`: the model info,
    /// the tree at `SHA`, and the one file.
    async fn mock_hub() -> String {
        mock_hub_at(format!("{{\"sha\":\"{SHA}\"}}"), SHA).await
    }

    /// A Hub whose `/api/models/o/r` answers `model`, serving the tree
    /// and the one file at `revision` (the sha, or "main" when the model
    /// info carries none).
    async fn mock_hub_at(model: String, revision: &str) -> String {
        let tree = || async {
            format!(
                "[{{\"type\":\"file\",\"path\":\"model.gguf\",\"size\":{}}}]",
                WEIGHTS.len()
            )
        };
        let app = axum::Router::new()
            .route(
                "/api/models/o/r",
                axum::routing::get(move || async move { model }),
            )
            .route(
                &format!("/api/models/o/r/tree/{revision}"),
                axum::routing::get(tree),
            )
            .route(
                &format!("/o/r/resolve/{revision}/model.gguf"),
                axum::routing::get(|| async { WEIGHTS }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        endpoint
    }

    #[tokio::test]
    async fn a_plain_pull_records_the_hub_sha_as_the_revision() {
        let endpoint = mock_hub().await;
        let dir = tempfile::tempdir().unwrap();
        pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-plain-revision",
            |_| endpoint.clone(),
        )
        .await
        .unwrap();

        let (manifest, config) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert_eq!(
            manifest.annotations.as_ref().unwrap()[oci::ANNOTATION_REVISION],
            SHA
        );
        assert_eq!(config["descriptor"]["revision"], SHA);
    }

    #[tokio::test]
    async fn a_pull_from_a_hub_without_a_sha_records_no_revision() {
        // The URLs fall back to the "main" branch; the recorded revision
        // must not, since a branch name does not identify the weights.
        let endpoint = mock_hub_at("{}".to_string(), "main").await;
        let dir = tempfile::tempdir().unwrap();
        pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-no-sha-revision",
            |_| endpoint.clone(),
        )
        .await
        .unwrap();

        let (manifest, config) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert!(manifest
            .annotations
            .as_ref()
            .is_none_or(|a| !a.contains_key(oci::ANNOTATION_REVISION)));
        assert!(config["descriptor"].get("revision").is_none());
    }

    /// A Hub serving repository `o/r` at `SHA` with exactly `files`.
    async fn mock_repo(files: &'static [(&'static str, &'static [u8])]) -> String {
        mock_repo_owned(
            files
                .iter()
                .map(|(path, body)| ((*path).to_string(), body.to_vec()))
                .collect(),
        )
        .await
    }

    async fn mock_repo_owned(files: Vec<(String, Vec<u8>)>) -> String {
        mock_repo_requiring(files, None).await
    }

    /// [`mock_repo_owned`] that answers 401 to a request without
    /// `Authorization: Bearer <token>`, when `token` is given.
    async fn mock_repo_requiring(files: Vec<(String, Vec<u8>)>, token: Option<&str>) -> String {
        let want = token.map(|t| format!("Bearer {t}"));
        let files = std::sync::Arc::new(files);
        let tree = serde_json::Value::Array(
            files
                .iter()
                .map(|(path, body)| {
                    serde_json::json!({"type": "file", "path": path, "size": body.len()})
                })
                .collect(),
        )
        .to_string();
        let app = axum::Router::new()
            .route(
                "/api/models/o/r",
                axum::routing::get(|| async { format!("{{\"sha\":\"{SHA}\"}}") }),
            )
            .route(
                &format!("/api/models/o/r/tree/{SHA}"),
                axum::routing::get(move || {
                    let tree = tree.clone();
                    async move { tree }
                }),
            )
            .fallback(move |uri: axum::http::Uri| {
                let files = files.clone();
                async move {
                    let served = uri
                        .path()
                        .strip_prefix(&format!("/o/r/resolve/{SHA}/"))
                        .and_then(|path| files.iter().find(|(f, _)| f == path));
                    match served {
                        Some((_, body)) => (axum::http::StatusCode::OK, body.clone()),
                        None => (axum::http::StatusCode::NOT_FOUND, Vec::new()),
                    }
                }
            })
            .layer(axum::middleware::from_fn(
                move |req: axum::extract::Request, next: axum::middleware::Next| {
                    let allowed = want.as_deref().is_none_or(|want| {
                        req.headers()
                            .get("authorization")
                            .is_some_and(|v| v == want)
                    });
                    async move {
                        if allowed {
                            next.run(req).await
                        } else {
                            axum::response::IntoResponse::into_response(
                                axum::http::StatusCode::UNAUTHORIZED,
                            )
                        }
                    }
                },
            ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        endpoint
    }

    /// The request's token gets the tree, model info and file past a Hub that
    /// refuses everything else, and is kept nowhere; a missing or wrong one is
    /// reported without being shown.
    #[tokio::test]
    async fn a_request_token_pulls_from_a_gated_hub_and_is_not_stored() {
        let files = vec![("model.gguf".to_string(), WEIGHTS.to_vec())];
        let endpoint = mock_repo_requiring(files, Some("hf_right")).await;
        let pull = |dir: &tempfile::TempDir, token: Option<&'static str>| {
            let dir = dir.path().to_path_buf();
            let endpoint = endpoint.clone();
            async move {
                pull_with(
                    "hf.co/o/r:latest",
                    &dir,
                    "hf-pull-gated",
                    |_| endpoint,
                    super::super::pickle_policy,
                    token,
                    None,
                )
                .await
            }
        };
        for (token, says) in [
            (None, "no token was sent"),
            (Some("hf_wrong"), "token given with this request"),
        ] {
            let err = pull(&tempfile::tempdir().unwrap(), token).await;
            let shown = format!("{:#}", err.unwrap_err());
            assert!(shown.contains("401") && shown.contains(says), "{shown}");
            assert!(
                !shown.contains("hf_wrong") && !shown.contains("hf_right"),
                "{shown}"
            );
        }
        let dir = tempfile::tempdir().unwrap();
        pull(&dir, Some("  hf_right\n")).await.unwrap();
        for entry in walkdir::WalkDir::new(dir.path()).into_iter().flatten() {
            if entry.file_type().is_file() {
                let bytes = std::fs::read(entry.path()).unwrap();
                let held = String::from_utf8_lossy(&bytes).contains("hf_right");
                assert!(!held, "{} holds the token", entry.path().display());
            }
        }
    }

    #[tokio::test]
    async fn a_default_pull_preserves_split_errors_instead_of_switching_formats() {
        let endpoint = mock_repo(&[
            ("m-Q4_K_M-00001-of-00002.gguf", b"first"),
            ("m-Q4_K_M-00003-of-00002.gguf", b"third"),
            ("model.safetensors", b"weights"),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let err = pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-bad-index", |_| {
            endpoint.clone()
        })
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("m-Q4_K_M-00003-of-00002.gguf"),
            "{err:#}"
        );
        assert!(oci::read_manifest_ref(dir.path(), "hf.co/o/r:latest").is_err());
    }

    #[tokio::test]
    async fn a_pull_rejects_mismatched_split_gguf_shards_before_recording_the_ref() {
        let shard = crate::gguf::test_split_gguf_bytes;
        let endpoint = mock_repo_owned(vec![
            ("m-Q4_K_M-00001-of-00002.gguf".to_string(), shard(1, 2)),
            ("m-Q4_K_M-00002-of-00002.gguf".to_string(), shard(0, 2)),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let err = pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-bad-split", |_| {
            endpoint.clone()
        })
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("m-Q4_K_M-00001-of-00002.gguf"), "{msg}");
        assert!(oci::read_manifest_ref(dir.path(), "hf.co/o/r:latest").is_err());
    }

    const DFLASH: &str = "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf";

    const DFLASH_ONLY: &[(&str, &[u8])] = &[
        (DFLASH, b"draft"),
        ("README.md", b"# card"),
        ("config.json", b"{}"),
        ("LICENSE", b"license"),
    ];

    #[tokio::test]
    async fn a_pull_of_a_repo_with_only_a_dflash_draft_fails_and_stores_nothing() {
        let endpoint = mock_repo(DFLASH_ONLY).await;
        let dir = tempfile::tempdir().unwrap();
        let err = pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-dflash-only",
            |_| endpoint.clone(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("no model weight files"), "{err:#}");
        assert!(oci::read_manifest_ref(dir.path(), "hf.co/o/r:latest").is_err());
    }

    /// The draft is one more layer; without one the manifest is as it was.
    #[tokio::test]
    async fn a_pull_stores_the_draft_beside_shards_and_projector() {
        let shard = crate::gguf::test_split_gguf_bytes;
        let mut files = vec![
            ("m-Q4_K_M-00001-of-00002.gguf".to_string(), shard(0, 2)),
            ("m-Q4_K_M-00002-of-00002.gguf".to_string(), shard(1, 2)),
            (
                "mmproj-F16.gguf".to_string(),
                crate::gguf::test_projector_gguf_bytes(),
            ),
        ];
        let mut stored = Vec::new();
        for key in ["hf-pull-no-draft", "hf-pull-draft"] {
            let endpoint = mock_repo_owned(files.clone()).await;
            let dir = tempfile::tempdir().unwrap();
            pull_from("hf.co/o/r:latest", dir.path(), key, |_| endpoint.clone())
                .await
                .unwrap();
            let (manifest, _) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
            stored.push(serde_json::to_value(&manifest.layers).unwrap());
            files.push((
                "dflash-m-BF16.gguf".to_string(),
                crate::gguf::test_gguf_bytes_with(&[("dflash.block_size", 16)]),
            ));
        }
        let (without, with) = (
            stored[0].as_array().unwrap().clone(),
            stored[1].as_array().unwrap().clone(),
        );
        assert_eq!(without.len(), 3);
        assert_eq!(with[..3], without[..]);
        assert_eq!(with.len(), 4);
        assert_eq!(with[3]["mediaType"], oci::MEDIA_TYPE_MODEL_WEIGHT_RAW);
        assert_eq!(
            with[3]["annotations"],
            serde_json::json!({ (oci::ANNOTATION_DRAFT): "dflash-m-BF16.gguf" })
        );
    }

    const NEMO_ASR_NO_GGUF: &[(&str, &[u8])] = &[
        ("README.md", b"# card"),
        ("config.json", br#"{"model_type": "nemotron3_5_asr"}"#),
        ("processor_config.json", b"{}"),
        ("model.safetensors", b"weights"),
        ("nemotron-3.5-asr-streaming-0.6b.nemo", b"archive"),
    ];

    #[tokio::test]
    async fn a_pull_of_a_nemo_asr_checkpoint_without_a_gguf_says_where_the_gguf_is() {
        let endpoint = mock_repo(NEMO_ASR_NO_GGUF).await;
        let dir = tempfile::tempdir().unwrap();
        let err = pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-nemo-asr", |_| {
            endpoint.clone()
        })
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("model_type nemotron3_5_asr"), "{msg}");
        assert!(msg.contains("convert_model.py o/r"), "{msg}");
        assert!(msg.contains("q8_0.gguf"), "{msg}");
        assert!(oci::read_manifest_ref(dir.path(), "hf.co/o/r:latest").is_err());
    }

    #[tokio::test]
    async fn a_nemo_archive_with_another_model_type_still_pulls_as_safetensors() {
        const FILES: &[(&str, &[u8])] = &[
            ("config.json", br#"{"model_type": "llama"}"#),
            ("processor_config.json", b"{}"),
            ("model.safetensors", b"weights"),
            ("x.nemo", b"archive"),
        ];
        let endpoint = mock_repo(FILES).await;
        let dir = tempfile::tempdir().unwrap();
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-nemo-llama", |_| {
            endpoint.clone()
        })
        .await
        .unwrap();
        let (_, config) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert_eq!(config["config"]["format"], "safetensors");
    }

    #[tokio::test]
    async fn a_pull_of_a_safetensors_repo_still_stores_it() {
        const FILES: &[(&str, &[u8])] = &[
            ("README.md", b"# card"),
            ("config.json", b"{}"),
            ("model.safetensors", b"weights"),
        ];
        let endpoint = mock_repo(FILES).await;
        let dir = tempfile::tempdir().unwrap();
        pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-safetensors",
            |_| endpoint.clone(),
        )
        .await
        .unwrap();
        let (manifest, config) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert_eq!(config["config"]["format"], "safetensors");
        assert_eq!(manifest.layers.len(), 3);
    }

    /// A Hub with one non-Xet LFS GGUF; `ranges` toggles `Range` support.
    /// Returns the endpoint and the file route's requests as `(method, range)`.
    async fn mock_lfs_hub(
        body: Vec<u8>,
        listed_sha: String,
        ranges: bool,
    ) -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<(String, Option<String>)>>>,
    ) {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let tree = serde_json::json!([{
            "type": "file", "path": "m-Q4_K_M.gguf", "size": body.len(),
            "lfs": {"oid": listed_sha, "size": body.len()},
        }])
        .to_string();
        let body = std::sync::Arc::new(body);
        let log = seen.clone();
        let app = axum::Router::new()
            .route(
                "/api/models/o/r",
                axum::routing::get(|| async { format!("{{\"sha\":\"{SHA}\"}}") }),
            )
            .route(
                &format!("/api/models/o/r/tree/{SHA}"),
                axum::routing::get(move || {
                    let tree = tree.clone();
                    async move { tree }
                }),
            )
            .fallback(
                move |method: axum::http::Method, headers: axum::http::HeaderMap| {
                    let (body, log, sha) = (body.clone(), log.clone(), listed_sha.clone());
                    async move {
                        let range = headers
                            .get(axum::http::header::RANGE)
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        log.lock()
                            .unwrap()
                            .push((method.to_string(), range.clone()));
                        let parsed = range
                            .as_deref()
                            .and_then(|r| r.strip_prefix("bytes="))
                            .and_then(|r| r.split_once('-'))
                            .and_then(|(a, b)| {
                                Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
                            })
                            .filter(|_| ranges);
                        let mut served = axum::http::HeaderMap::new();
                        served.insert("x-linked-etag", format!("\"{sha}\"").parse().unwrap());
                        served.insert("x-linked-size", body.len().to_string().parse().unwrap());
                        match parsed {
                            Some((a, b)) => {
                                let mut h = served;
                                h.insert(
                                    axum::http::header::CONTENT_RANGE,
                                    format!("bytes {a}-{b}/{}", body.len()).parse().unwrap(),
                                );
                                (
                                    axum::http::StatusCode::PARTIAL_CONTENT,
                                    h,
                                    body[a..=b].to_vec(),
                                )
                            }
                            None => (axum::http::StatusCode::OK, served, body.to_vec()),
                        }
                    }
                },
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (endpoint, seen)
    }

    async fn layer_of(
        endpoint: &str,
        file: &HfFile,
        layout_dir: &Path,
        progress_key: &str,
    ) -> Result<Descriptor> {
        let (client, head_client) = (
            crate::hf::download_client().unwrap(),
            crate::hf::head_client().unwrap(),
        );
        let fetcher = Fetcher::new(&client, &head_client, None, layout_dir, progress_key);
        let at = Place {
            endpoint,
            owner: "o",
            repo: "r",
            commit: "c",
        };
        download_layer(&fetcher, at, file).await
    }

    fn sha256_hex(data: &[u8]) -> String {
        use sha2::Digest as _;
        hex::encode(sha2::Sha256::digest(data))
    }

    fn big_gguf(len: usize) -> Vec<u8> {
        let mut data = crate::gguf::test_gguf_bytes_with(&[]);
        data.resize(len, 0x5a);
        data
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_large_file_not_on_xet_is_read_over_ranges_after_one_head_and_stored_by_its_hash() {
        let data = big_gguf(66 << 20);
        let sha = sha256_hex(&data);
        let (endpoint, seen) = mock_lfs_hub(data.clone(), sha.clone(), true).await;
        let dir = tempfile::tempdir().unwrap();
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-ranged", |_| {
            endpoint.clone()
        })
        .await
        .unwrap();

        let (manifest, _) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert_eq!(manifest.layers[0].digest, format!("sha256:{sha}"));
        assert_eq!(
            std::fs::metadata(dir.path().join("blobs/sha256").join(&sha))
                .unwrap()
                .len(),
            data.len() as u64
        );
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen.iter().filter(|(m, _)| m == "HEAD").count(),
            1,
            "one HEAD, which is where a file learns it is not on Xet: {seen:?}"
        );
        assert!(
            seen.iter().filter(|(_, r)| r.is_some()).count() >= 2,
            "one request per range: {seen:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_hub_that_ignores_range_is_read_in_one_piece() {
        let data = big_gguf(66 << 20);
        let sha = sha256_hex(&data);
        let (endpoint, _) = mock_lfs_hub(data.clone(), sha.clone(), false).await;
        let dir = tempfile::tempdir().unwrap();
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-no-ranges", |_| {
            endpoint.clone()
        })
        .await
        .unwrap();
        let (manifest, _) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        assert_eq!(manifest.layers[0].digest, format!("sha256:{sha}"));
        assert_eq!(
            std::fs::read(dir.path().join("blobs/sha256").join(&sha)).unwrap(),
            data
        );
    }

    #[tokio::test]
    async fn the_files_of_a_gguf_pull_come_together_but_keep_their_order() {
        let shard = crate::gguf::test_split_gguf_bytes;
        let endpoint = mock_repo_owned(vec![
            ("LICENSE".to_string(), b"license text".to_vec()),
            ("m-Q4_K_M-00002-of-00002.gguf".to_string(), shard(1, 2)),
            ("m-Q4_K_M-00001-of-00002.gguf".to_string(), shard(0, 2)),
        ])
        .await;
        let dir = tempfile::tempdir().unwrap();
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-order", |_| {
            endpoint.clone()
        })
        .await
        .unwrap();
        let (manifest, _) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        let names: Vec<_> = manifest
            .layers
            .iter()
            .map(|l| l.annotation(oci::ANNOTATION_FILEPATH).unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            [
                "m-Q4_K_M-00001-of-00002.gguf",
                "m-Q4_K_M-00002-of-00002.gguf",
                "LICENSE"
            ]
        );
        assert_eq!(manifest.layers[2].media_type, oci::MEDIA_TYPE_MODEL_DOC_RAW);
    }

    /// Stores `primary` as the one GGUF layer of `hf.co/o/r:latest`.
    fn cache_primary(dir: &Path, primary: &str) {
        oci::ensure_layout(dir).unwrap();
        let mut layer = oci::write_blob(dir, oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, b"cached").unwrap();
        layer.annotations = Some(BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            primary.to_string(),
        )]));
        let manifest = oci::build_cncf_manifest(
            dir,
            &ModelMeta {
                format: "gguf".to_string(),
                ..Default::default()
            },
            "o/r",
            primary,
            "",
            vec![layer],
        )
        .unwrap();
        oci::write_manifest_ref(dir, "hf.co/o/r:latest", manifest).unwrap();
    }

    fn first_layer_name(dir: &Path) -> String {
        let (manifest, _) = oci::read_manifest_and_config(dir, "hf.co/o/r:latest");
        manifest.layers[0]
            .annotation(oci::ANNOTATION_FILEPATH)
            .unwrap()
            .to_string()
    }

    #[tokio::test]
    async fn a_cached_dflash_primary_is_refreshed_by_the_next_pull() {
        const FILES: &[(&str, &[u8])] = &[(DFLASH, b"draft"), ("m-IQ4_NL.gguf", b"decoder")];
        let endpoint = mock_repo(FILES).await;
        let dir = tempfile::tempdir().unwrap();
        cache_primary(dir.path(), DFLASH);
        pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-stale-dflash",
            |_| endpoint.clone(),
        )
        .await
        .unwrap();
        assert_eq!(first_layer_name(dir.path()), "m-IQ4_NL.gguf");
    }

    #[tokio::test]
    async fn a_cached_dflash_primary_is_not_reported_cached_when_nothing_replaces_it() {
        let endpoint = mock_repo(DFLASH_ONLY).await;
        let dir = tempfile::tempdir().unwrap();
        cache_primary(dir.path(), DFLASH);
        assert!(
            pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-stale-only", |_| {
                endpoint.clone()
            })
            .await
            .is_err()
        );
    }

    /// What `cmd::serve::pull_checked` asks before serving a stored model.
    #[test]
    fn only_a_stored_hugging_face_dflash_primary_is_stale() {
        let stale = tempfile::tempdir().unwrap();
        cache_primary(stale.path(), DFLASH);
        let digest = oci::read_manifest_ref(stale.path(), "hf.co/o/r:latest")
            .unwrap()
            .digest;
        for model in ["hf.co/o/r:latest", "huggingface.co/o/r:latest"] {
            assert!(
                is_stale_stored_model(stale.path(), model, &digest),
                "{model}"
            );
        }
        for model in [
            "docker.io/ai/r:latest",
            "/models/r",
            "ms://o/r",
            "hf.co/o/r:dflash",
        ] {
            assert!(
                !is_stale_stored_model(stale.path(), model, &digest),
                "{model}"
            );
        }
        assert!(!is_stale_stored_model(
            stale.path(),
            "hf.co/o/r:latest",
            "sha256:absent"
        ));

        let fine = tempfile::tempdir().unwrap();
        cache_primary(fine.path(), "m-IQ4_NL.gguf");
        let digest = oci::read_manifest_ref(fine.path(), "hf.co/o/r:latest")
            .unwrap()
            .digest;
        assert!(!is_stale_stored_model(
            fine.path(),
            "hf.co/o/r:latest",
            &digest
        ));
    }

    #[tokio::test]
    async fn a_cached_pull_of_a_real_model_makes_no_request() {
        let dir = tempfile::tempdir().unwrap();
        cache_primary(dir.path(), "m-IQ4_NL.gguf");
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-cached", |_| {
            panic!("a cached pull resolved the Hub")
        })
        .await
        .unwrap();
        assert_eq!(first_layer_name(dir.path()), "m-IQ4_NL.gguf");
    }

    #[tokio::test]
    async fn a_cached_pull_rejects_an_invalid_stored_split_gguf_without_hitting_the_hub() {
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let s0 = crate::gguf::test_split_gguf_bytes(0, 2);
        let mut layer = oci::write_blob(dir.path(), oci::MEDIA_TYPE_MODEL_WEIGHT_RAW, &s0).unwrap();
        layer.annotations = Some(BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            "m-00001-of-00002.gguf".to_string(),
        )]));
        let mdesc = oci::write_test_manifest_ref(dir.path(), "hf.co/o/r:latest", vec![layer]);

        let err = pull_from(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-cached-bad-split",
            |_| panic!("an invalid cached split must fail locally without hitting the Hub"),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("declares 2 shards"), "{err:#}");
        assert_eq!(
            oci::read_manifest_ref(dir.path(), "hf.co/o/r:latest")
                .unwrap()
                .digest,
            mdesc.digest
        );
    }

    #[tokio::test]
    async fn a_file_served_without_xet_is_hashed_and_counted_as_it_downloads() {
        use sha2::Digest as _;
        let body: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
        let hex = hex::encode(sha2::Sha256::digest(&body));
        // No `x-xet-hash` header, so the file downloads over plain HTTP.
        let headers = [
            ("x-linked-etag", format!("\"{hex}\"")),
            ("x-linked-size", body.len().to_string()),
        ];
        let served = body.clone();
        let app = axum::Router::new().route(
            "/o/r/resolve/c/model.gguf",
            axum::routing::get(move || {
                let (headers, served) = (headers.clone(), served.clone());
                async move { (headers, served) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let progress_key = "hf-pull-plain-http-download";
        progress::reset(progress_key, "pulling");
        let descriptor = layer_of(
            &endpoint,
            &lfs_file("model.gguf", body.len() as i64, None),
            dir.path(),
            progress_key,
        )
        .await
        .unwrap();

        assert_eq!(descriptor.digest, format!("sha256:{hex}"));
        let blob = dir.path().join("blobs").join("sha256").join(&hex);
        assert_eq!(std::fs::read(blob).unwrap(), body);
        let progress = progress::poll(progress_key);
        let size = body.len() as i64;
        assert_eq!((progress.completed, progress.total), (size, size));
    }

    /// A Hub whose `model.gguf` answers GET with `statuses` in turn, then with 200.
    async fn failing_hub(statuses: &'static [u16]) -> String {
        let served = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let app = axum::Router::new().fallback(move |method: axum::http::Method| {
            let nth = match method {
                axum::http::Method::GET => served.fetch_add(1, std::sync::atomic::Ordering::SeqCst),
                _ => usize::MAX,
            };
            let status = statuses.get(nth).copied().unwrap_or(200);
            async move { (axum::http::StatusCode::from_u16(status).unwrap(), "weights") }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        endpoint
    }

    #[tokio::test]
    async fn a_retried_download_tells_the_pull_and_a_refused_one_counts_no_attempts() {
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let key = "hf-pull-retried-download";
        progress::reset(key, "pulling");
        let file = lfs_file("model.gguf", 7, None);

        let hub = failing_hub(&[503]).await;
        progress::scoped(key, true, layer_of(&hub, &file, dir.path(), key))
            .await
            .unwrap();
        let heard = progress::take_notices(key);
        assert_eq!(heard.len(), 1, "{heard:?}");
        assert!(
            heard[0].starts_with("download of model.gguf was interrupted, trying again in ")
                && heard[0].ends_with("s (attempt 2 of 8)"),
            "{heard:?}"
        );

        let hub = failing_hub(&[403]).await;
        let err = progress::scoped(key, true, layer_of(&hub, &file, dir.path(), key))
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "download model.gguf failed");
        assert!(progress::take_notices(key).is_empty());
        progress::done(key);
    }

    #[test]
    fn a_failed_download_names_the_attempts_it_made() {
        assert_eq!(download_failed("m.gguf", 1), "download m.gguf failed");
        assert_eq!(
            download_failed("m.gguf", 8),
            "download m.gguf failed after 8 attempts"
        );
    }

    const XET_HASH: &str = "d684593ed0cf033c7deef1eb122c2ba4302bf77551d8f8481e5ab5174444a642";
    const FILE_SHA: &str = "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500";

    /// A Hub answering HEAD for `o/r`'s `model.gguf` (`size` bytes, sha256
    /// `FILE_SHA`, Xet when `head_xet`) with no body; logs requests as `METHOD path`.
    /// The Xet read token is a 404, so Xet files stop at asking for it.
    async fn routing_hub(
        size: i64,
        head_xet: bool,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        let app = axum::Router::new().fallback(
            move |method: axum::http::Method, uri: axum::http::Uri| {
                let log = log.clone();
                async move {
                    log.lock().unwrap().push(format!("{method} {}", uri.path()));
                    let mut h = axum::http::HeaderMap::new();
                    if method == axum::http::Method::HEAD {
                        h.insert("x-linked-etag", format!("\"{FILE_SHA}\"").parse().unwrap());
                        h.insert("x-linked-size", size.to_string().parse().unwrap());
                        if head_xet {
                            h.insert("x-xet-hash", XET_HASH.parse().unwrap());
                        }
                        return (axum::http::StatusCode::OK, h);
                    }
                    (axum::http::StatusCode::NOT_FOUND, h)
                }
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (endpoint, seen)
    }

    /// Runs `work` until the hub sees a request `wanted` accepts, then drops it
    /// (a fixed time limit would race on a busy host).
    async fn until_seen<T>(
        seen: &std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        work: impl std::future::Future<Output = T>,
        wanted: impl Fn(&[String]) -> bool,
    ) {
        let arrived = async {
            while !wanted(&seen.lock().unwrap()) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        };
        tokio::select! {
            _ = work => {}
            _ = arrived => {}
            _ = tokio::time::sleep(std::time::Duration::from_secs(60)) => {
                panic!("the hub never saw the request: {:?}", seen.lock().unwrap());
            }
        }
    }

    /// The path a file takes depends only on whether it is on Xet, not its size;
    /// a listed Xet hash needs no HEAD.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_on_xet_goes_the_xet_way_at_every_size_and_any_other_does_not() {
        const SIZES: [i64; 3] = [1 << 10, 1 << 30, 100 << 30];
        // (hash in the listing, X-Xet-Hash of the HEAD, goes through Xet)
        const CASES: [(bool, bool, bool); 3] = [
            (true, false, true),
            (false, true, true),
            (false, false, false),
        ];
        for size in SIZES {
            for (listed, headed, xet) in CASES {
                let (endpoint, seen) = routing_hub(size, headed).await;
                let dir = tempfile::tempdir().unwrap();
                oci::ensure_layout(dir.path()).unwrap();
                let mut file = lfs_file("model.gguf", size, Some(FILE_SHA));
                file.xet_hash = listed.then(|| XET_HASH.to_string());
                // A refused Xet read is retried; the first request shows the route.
                let first = if xet {
                    "xet-read-token"
                } else {
                    "GET /o/r/resolve/c/model.gguf"
                };
                until_seen(
                    &seen,
                    layer_of(&endpoint, &file, dir.path(), "hf-pull-routing"),
                    |seen| seen.iter().any(|r| r.contains(first)),
                )
                .await;
                let seen = seen.lock().unwrap().clone();
                let count = |what: &str| seen.iter().filter(|r| r.contains(what)).count();
                let case = format!("{size} bytes, listed {listed}, headed {headed}: {seen:?}");
                assert_eq!(count("xet-read-token") > 0, xet, "{case}");
                assert_eq!(count("GET /o/r/resolve/c/model.gguf") > 0, !xet, "{case}");
                assert_eq!(
                    count("HEAD /o/r/resolve/c/model.gguf"),
                    usize::from(!listed),
                    "{case}"
                );
            }
        }
    }

    /// A Hub for `o/r` holding `files`: those in `plain` are served over
    /// `resolve`, the rest from a local Xet CAS server. Requests are logged as `METHOD path`.
    async fn xet_hub(
        files: Vec<(&'static str, Vec<u8>)>,
        plain: &[&str],
    ) -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        xet_client::cas_client::LocalTestServer,
    ) {
        use xet::xet_session::{Sha256Policy, XetSessionBuilder};
        let cas = xet_client::cas_client::LocalTestServerBuilder::new()
            .start()
            .await;
        let session = XetSessionBuilder::new().build().unwrap();
        let commit = session
            .new_upload_commit()
            .unwrap()
            .with_endpoint(cas.http_endpoint())
            .build()
            .await
            .unwrap();
        let mut uploads = Vec::new();
        for (name, data) in files.iter().filter(|(n, _)| !plain.contains(n)) {
            let up = commit
                .upload_bytes(data.clone(), Sha256Policy::Compute, Some((*name).into()))
                .await
                .unwrap();
            uploads.push((*name, up));
        }
        let mut infos = std::collections::HashMap::new();
        for (name, up) in uploads {
            infos.insert(name, up.finalize_ingestion().await.unwrap().xet_info);
        }
        commit.commit().await.unwrap();

        let tree: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, data)| match infos.get(name) {
                Some(info) => serde_json::json!({
                    "type": "file", "path": name, "size": data.len(),
                    "lfs": {"oid": info.sha256.clone().unwrap()}, "xetHash": info.hash,
                }),
                None => serde_json::json!({"type": "file", "path": name, "size": data.len()}),
            })
            .collect();
        let token = serde_json::json!({
            "casUrl": cas.http_endpoint(), "accessToken": "t", "exp": 4_000_000_000u64,
        })
        .to_string();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (log, served) = (seen.clone(), std::sync::Arc::new(files));
        let app = axum::Router::new()
            .route(
                "/api/models/o/r",
                axum::routing::get(|| async { format!("{{\"sha\":\"{SHA}\"}}") }),
            )
            .route(
                &format!("/api/models/o/r/tree/{SHA}"),
                axum::routing::get(move || {
                    let tree = serde_json::Value::Array(tree.clone()).to_string();
                    async move { tree }
                }),
            )
            .route(
                "/api/models/o/r/xet-read-token/:revision",
                axum::routing::get({
                    let log = log.clone();
                    move || {
                        log.lock().unwrap().push("GET xet-read-token".to_string());
                        let token = token.clone();
                        async move { token }
                    }
                }),
            )
            .fallback(move |method: axum::http::Method, uri: axum::http::Uri| {
                let (log, served) = (log.clone(), served.clone());
                async move {
                    log.lock().unwrap().push(format!("{method} {}", uri.path()));
                    let found = uri
                        .path()
                        .strip_prefix(&format!("/o/r/resolve/{SHA}/"))
                        .and_then(|path| served.iter().find(|(f, _)| *f == path));
                    match found {
                        Some((_, body)) => (axum::http::StatusCode::OK, body.clone()),
                        None => (axum::http::StatusCode::NOT_FOUND, Vec::new()),
                    }
                }
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (endpoint, seen, cas)
    }

    /// Xet files are read through hf-xet whatever their size, with one read
    /// token; only the non-Xet file goes over `resolve`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pull_reads_every_file_on_xet_through_xet_and_the_others_over_resolve() {
        let weights = big_gguf(66 << 20);
        let projector = crate::gguf::test_gguf_bytes_with(&[]);
        let licence = b"licence text".to_vec();
        let (endpoint, seen, _cas) = xet_hub(
            vec![
                ("m-Q4_K_M.gguf", weights.clone()),
                ("mmproj-F16.gguf", projector.clone()),
                ("LICENSE", licence.clone()),
            ],
            &["LICENSE"],
        )
        .await;
        let dir = tempfile::tempdir().unwrap();
        let key = "hf-pull-xet-files";
        let peak = std::sync::Arc::new(std::sync::Mutex::new((0, 0)));
        let watcher = {
            let peak = peak.clone();
            tokio::spawn(async move {
                loop {
                    let p = progress::poll(key);
                    {
                        let mut peak = peak.lock().unwrap();
                        if p.completed >= peak.0 {
                            *peak = (p.completed, p.total);
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            })
        };
        pull_from("hf.co/o/r:latest", dir.path(), key, |_| endpoint.clone())
            .await
            .unwrap();
        watcher.abort();

        let (manifest, _) = oci::read_manifest_and_config(dir.path(), "hf.co/o/r:latest");
        let names: Vec<_> = manifest
            .layers
            .iter()
            .map(|l| l.annotation(oci::ANNOTATION_FILEPATH).unwrap().to_string())
            .collect();
        assert_eq!(names, ["m-Q4_K_M.gguf", "mmproj-F16.gguf", "LICENSE"]);
        for (layer, data) in manifest.layers.iter().zip([&weights, &projector, &licence]) {
            assert_eq!(layer.digest, format!("sha256:{}", sha256_hex(data)));
            let stored = oci::read_blob(dir.path(), &layer.digest).unwrap();
            assert!(stored == *data, "{} differs", layer.digest);
        }
        let seen = seen.lock().unwrap().clone();
        let count = |what: &str| seen.iter().filter(|r| r.contains(what)).count();
        assert_eq!(count("xet-read-token"), 1, "{seen:?}");
        assert_eq!(count("/m-Q4_K_M.gguf"), 0, "{seen:?}");
        assert_eq!(count("/mmproj-F16.gguf"), 0, "{seen:?}");
        assert_eq!(count("GET /o/r/resolve/"), 1, "{seen:?}");
        let (completed, total) = *peak.lock().unwrap();
        let all = (weights.len() + projector.len() + licence.len()) as i64;
        assert_eq!((completed, total), (all, all), "progress reached");
    }

    /// A Xet file that does not hash to its listed sha256 is never stored.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_on_xet_that_does_not_match_its_listed_sha256_is_not_stored() {
        let body = b"weights the listing mis-describes".to_vec();
        let (endpoint, _seen, _cas) = xet_hub(vec![("m.gguf", body.clone())], &[]).await;
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let mut file = lfs_file("m.gguf", body.len() as i64, Some(&"0".repeat(64)));
        let listing: Vec<serde_json::Value> = serde_json::from_str(
            &reqwest::get(format!("{endpoint}api/models/o/r/tree/{SHA}"))
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap();
        file.xet_hash = listing[0]["xetHash"].as_str().map(str::to_string);
        // refused bytes are read again for a while; none is ever kept
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(4),
            layer_of(&endpoint, &file, dir.path(), "hf-pull-xet-mismatch"),
        )
        .await;
        let kept: Vec<_> = std::fs::read_dir(dir.path().join("blobs/sha256"))
            .map(|entries| entries.collect())
            .unwrap_or_default();
        assert!(kept.is_empty(), "{kept:?}");
    }

    /// A stored Xet file (regular, listed size) needs no request; a symlink or
    /// wrong-sized file does not count.
    #[tokio::test]
    async fn a_stored_blob_is_reused_for_a_file_on_xet_without_a_request() {
        let (endpoint, seen) = routing_hub(5, true).await;
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let blob = dir.path().join("blobs/sha256").join(FILE_SHA);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"12345").unwrap();
        let mut file = lfs_file("model.gguf", 5, Some(FILE_SHA));
        file.xet_hash = Some(XET_HASH.to_string());

        let d = layer_of(&endpoint, &file, dir.path(), "hf-pull-xet-reuse")
            .await
            .unwrap();
        assert_eq!(d.digest, format!("sha256:{FILE_SHA}"));
        assert!(
            seen.lock().unwrap().is_empty(),
            "{:?}",
            seen.lock().unwrap()
        );

        std::fs::write(&blob, b"123").unwrap();
        until_seen(
            &seen,
            layer_of(&endpoint, &file, dir.path(), "hf-pull-xet-reuse-short"),
            |seen| seen.iter().any(|r| r.contains("xet-read-token")),
        )
        .await;
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|r| r.contains("xet-read-token")),
            "{:?}",
            seen.lock().unwrap()
        );
    }

    #[test]
    fn the_listing_decides_xet_only_with_a_whole_hash_and_a_size() {
        let mut file = lfs_file("m.gguf", 10, Some(FILE_SHA));
        assert!(listed_xet_metadata(&file).is_none(), "no Xet hash listed");
        file.xet_hash = Some(XET_HASH.to_ascii_uppercase());
        let meta = listed_xet_metadata(&file).unwrap();
        assert_eq!(meta.xet_hash.as_deref(), Some(XET_HASH));
        assert_eq!(meta.digest.as_deref(), Some(FILE_SHA));
        assert_eq!(meta.size, 10);
        file.lfs = None;
        assert_eq!(listed_xet_metadata(&file).unwrap().digest, None);
        file.size = 0;
        assert!(listed_xet_metadata(&file).is_none(), "no size");
        file.size = 10;
        file.xet_hash = Some("not a hash".to_string());
        assert!(listed_xet_metadata(&file).is_none());
    }

    /// A blob already stored is reused without a download, and its age is
    /// refreshed so `rm` and the grace sweep see it as used just now.
    #[tokio::test]
    async fn a_reused_blob_has_its_age_refreshed() {
        use sha2::Digest as _;
        let body = b"a text encoder two models share".to_vec();
        let hex = hex::encode(sha2::Sha256::digest(&body));
        let headers = [
            ("x-linked-etag", format!("\"{hex}\"")),
            ("x-linked-size", body.len().to_string()),
        ];
        let app = axum::Router::new().route(
            "/o/r/resolve/c/model.gguf",
            axum::routing::get(move || {
                let headers = headers.clone();
                async move { (headers, Vec::<u8>::new()) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let blob = dir.path().join("blobs").join("sha256").join(&hex);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, &body).unwrap();
        crate::fsutil::backdate_mtime(&blob);

        // The mock serves no body, so this passes only by reusing the blob.
        let progress_key = "hf-pull-reused-blob";
        progress::reset(progress_key, "pulling");
        let descriptor = layer_of(
            &endpoint,
            &lfs_file("model.gguf", body.len() as i64, None),
            dir.path(),
            progress_key,
        )
        .await
        .unwrap();

        assert_eq!(descriptor.digest, format!("sha256:{hex}"));
        assert_fresh(&blob);
    }

    #[tokio::test]
    async fn an_openvino_ir_repo_pull_downloads_xml_as_weight_and_sets_format() {
        let xml = b"<net name=\"ov\"/>";
        let bin = b"openvino-weights";
        let cfg = b"{\"model_type\":\"qwen2\"}";
        let tree_body = format!(
            "[{{\"type\":\"file\",\"path\":\"openvino_model.xml\",\"size\":{}}},\
              {{\"type\":\"file\",\"path\":\"openvino_model.bin\",\"size\":{}}},\
              {{\"type\":\"file\",\"path\":\"config.json\",\"size\":{}}}]",
            xml.len(),
            bin.len(),
            cfg.len()
        );
        let app = axum::Router::new()
            .route(
                "/api/models/o/ov-repo",
                axum::routing::get(|| async { format!("{{\"sha\":\"{SHA}\"}}") }),
            )
            .route(
                &format!("/api/models/o/ov-repo/tree/{SHA}"),
                axum::routing::get(move || async move { tree_body }),
            )
            .route(
                &format!("/o/ov-repo/resolve/{SHA}/openvino_model.xml"),
                axum::routing::get(move || async move { &xml[..] }),
            )
            .route(
                &format!("/o/ov-repo/resolve/{SHA}/openvino_model.bin"),
                axum::routing::get(move || async move { &bin[..] }),
            )
            .route(
                &format!("/o/ov-repo/resolve/{SHA}/config.json"),
                axum::routing::get(move || async move { &cfg[..] }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let dir = tempfile::tempdir().unwrap();
        pull_from(
            "hf.co/o/ov-repo:latest",
            dir.path(),
            "hf-pull-openvino-xml",
            |_| endpoint.clone(),
        )
        .await
        .unwrap();

        let (manifest, config) =
            oci::read_manifest_and_config(dir.path(), "hf.co/o/ov-repo:latest");
        assert_eq!(config["config"]["format"], "openvino");
        let xml_layer = manifest
            .layers
            .iter()
            .find(|l| {
                l.annotations
                    .as_ref()
                    .and_then(|a| a.get(oci::ANNOTATION_FILEPATH))
                    .map(String::as_str)
                    == Some("openvino_model.xml")
            })
            .expect("openvino_model.xml layer must be downloaded");
        assert_eq!(xml_layer.media_type, oci::MEDIA_TYPE_MODEL_WEIGHT_RAW);
        assert_eq!(oci::read_blob(dir.path(), &xml_layer.digest).unwrap(), xml);
    }

    const OLD: &str = "1111111111111111111111111111111111111111";
    const NEW: &str = "2222222222222222222222222222222222222222";

    /// A Hub whose `o/r` has `OLD` (tagged `v1`) and `NEW` (`main`, what an
    /// unpinned request gets), each with its own `model.gguf`. Revision
    /// `nosha` is answered without a commit and `3333...` with `OLD`.
    async fn mock_two_commit_hub() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let info = |sha: &str| format!("{{\"sha\":\"{sha}\"}}").into_bytes();
        let tree = |sha: &str, body: &str| {
            let tree = serde_json::json!([{
                "type": "file", "path": "model.gguf", "size": body.len()
            }]);
            [
                (
                    format!("/api/models/o/r/tree/{sha}"),
                    tree.to_string().into_bytes(),
                ),
                (
                    format!("/o/r/resolve/{sha}/model.gguf"),
                    body.as_bytes().to_vec(),
                ),
            ]
        };
        let mut routes = vec![
            ("/api/models/o/r".to_string(), info(NEW)),
            ("/api/models/o/r/revision/main".to_string(), info(NEW)),
            ("/api/models/o/r/revision/v1".to_string(), info(OLD)),
            (format!("/api/models/o/r/revision/{OLD}"), info(OLD)),
            (
                format!("/api/models/o/r/revision/{}", "3".repeat(40)),
                info(OLD),
            ),
            ("/api/models/o/r/revision/nosha".to_string(), b"{}".to_vec()),
        ];
        routes.extend(tree(OLD, "old weights"));
        routes.extend(tree(NEW, "new weights"));
        super::super::mock_routes(routes).await
    }

    /// The bytes of the one layer stored for `reference`, and the revision
    /// the manifest and the config record for it.
    fn stored_weights(dir: &Path, reference: &str) -> (Vec<u8>, Option<String>, Option<String>) {
        let (manifest, config) = oci::read_manifest_and_config(dir, reference);
        let annotated = manifest
            .annotations
            .as_ref()
            .and_then(|a| a.get(oci::ANNOTATION_REVISION))
            .cloned();
        let described = config["descriptor"]["revision"].as_str().map(str::to_owned);
        let weights = oci::read_blob(dir, &manifest.layers[0].digest).unwrap();
        (weights, annotated, described)
    }

    #[tokio::test]
    async fn a_pinned_pull_fetches_exactly_that_commit_and_records_it() {
        let by_sha = format!("hf.co/o/r:latest@{OLD}");
        for (reference, weights, commit, other) in [
            ("hf.co/o/r:latest@v1", "old weights", OLD, NEW),
            (by_sha.as_str(), "old weights", OLD, NEW),
            // A branch records the commit it resolved to, not its name.
            ("hf.co/o/r:latest@main", "new weights", NEW, OLD),
        ] {
            let (endpoint, seen) = mock_two_commit_hub().await;
            let dir = tempfile::tempdir().unwrap();
            pull_from(reference, dir.path(), "hf-pull-pinned", |_| {
                endpoint.clone()
            })
            .await
            .unwrap();

            let (bytes, annotated, described) = stored_weights(dir.path(), reference);
            assert_eq!(bytes, weights.as_bytes(), "{reference}");
            assert_eq!(annotated.as_deref(), Some(commit), "{reference}");
            assert_eq!(described.as_deref(), Some(commit), "{reference}");
            let seen = seen.lock().unwrap();
            assert!(seen.iter().all(|p| !p.contains(other)), "{seen:?}");
            assert!(seen.iter().all(|p| p != "/api/models/o/r"), "{seen:?}");
        }
    }

    #[tokio::test]
    async fn a_repository_with_a_newer_commit_has_moved_and_is_updated() {
        let reference = "hf.co/o/r:latest";
        let dir = tempfile::tempdir().unwrap();
        let old_hub = mock_hub().await;
        pull_from(reference, dir.path(), "hf-pull-moved", |_| old_hub.clone())
            .await
            .unwrap();
        let store = crate::storage::OciStore::open(dir.path()).unwrap();
        let moved = async |endpoint: &str| {
            let stored = store.find(reference).unwrap().digest;
            moved_at(
                reference,
                dir.path(),
                &stored,
                |_| endpoint.into(),
                Some("t"),
            )
            .await
        };
        let update = async |endpoint: &str, replaces: &str| {
            let endpoint = |_: &str| endpoint.to_owned();
            let pickle = super::super::pickle_policy;
            let (key, replaces) = ("hf-pull-moved", Some(replaces));
            pull_with(reference, dir.path(), key, endpoint, pickle, None, replaces).await
        };
        let old = store.find(reference).unwrap().digest;
        assert!(!moved(&old_hub).await.unwrap());

        // One that has the commit but not its file leaves the stored model.
        let half = mock_hub_at(format!("{{\"sha\":\"{NEW}\"}}"), OLD).await;
        assert!(moved(&half).await.unwrap());
        update(&half, &old).await.unwrap_err();
        assert_eq!(stored_weights(dir.path(), reference).0, WEIGHTS);

        let (new_hub, seen) = mock_two_commit_hub().await;
        assert!(moved(&new_hub).await.unwrap());
        assert_eq!(*seen.lock().unwrap(), ["/api/models/o/r"]);
        // Nor is one that was changed here meanwhile replaced.
        let err = update(&new_hub, "sha256:another").await.unwrap_err();
        assert!(err.to_string().contains("changed or removed here"), "{err}");
        assert_eq!(stored_weights(dir.path(), reference).0, WEIGHTS);
        update(&new_hub, &old).await.unwrap();
        let (weights, revision, _) = stored_weights(dir.path(), reference);
        assert_eq!(weights, b"new weights");
        assert_eq!(revision.as_deref(), Some(NEW));
        assert!(!moved(&new_hub).await.unwrap());
    }

    /// Made here, or copied from another repository: no commit of `o/r`.
    #[tokio::test]
    async fn a_model_not_pulled_from_the_repository_cannot_have_moved() {
        let dir = tempfile::tempdir().unwrap();
        let hub = mock_hub().await;
        pull_from("hf.co/o/r:latest", dir.path(), "hf-pull-origin", |_| {
            hub.clone()
        })
        .await
        .unwrap();
        let store = crate::storage::OciStore::open(dir.path()).unwrap();
        let stored = store.find("hf.co/o/r:latest").unwrap().digest;
        let unasked = |_: &str| "http://127.0.0.1:1/".to_owned();
        let err = moved_at(
            "hf.co/o/other:latest",
            dir.path(),
            &stored,
            unasked,
            Some("t"),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("which commit of o/other"),
            "{err:#}"
        );
    }

    #[tokio::test]
    async fn pins_and_the_unpinned_reference_are_stored_side_by_side() {
        let (endpoint, _) = mock_two_commit_hub().await;
        let dir = tempfile::tempdir().unwrap();
        for reference in [
            "hf.co/o/r:latest",
            "hf.co/o/r:latest@v1",
            "hf.co/o/r:latest@main",
        ] {
            pull_from(reference, dir.path(), "hf-pull-side", |_| endpoint.clone())
                .await
                .unwrap();
        }
        let revision = |reference| stored_weights(dir.path(), reference).1;
        assert_eq!(revision("hf.co/o/r:latest").as_deref(), Some(NEW));
        assert_eq!(revision("hf.co/o/r:latest@main").as_deref(), Some(NEW));
        assert_eq!(revision("hf.co/o/r:latest@v1").as_deref(), Some(OLD));
        let store = crate::storage::OciStore::open(dir.path()).unwrap();
        assert_eq!(store.list().unwrap().len(), 3);
        // Found by the spelling a user types, without `:latest`, as well.
        assert_ne!(
            store.find("hf.co/o/r@v1").unwrap().digest,
            store.find("hf.co/o/r").unwrap().digest
        );
    }

    #[tokio::test]
    async fn a_pin_the_hub_cannot_resolve_fails_and_stores_nothing() {
        let wrong_sha = format!("hf.co/o/r:latest@{}", "3".repeat(40));
        for (reference, expect) in [
            ("hf.co/o/r:latest@gone", "gone"),
            ("hf.co/o/r:latest@nosha", "which commit"),
            (wrong_sha.as_str(), "answered with"),
        ] {
            let (endpoint, seen) = mock_two_commit_hub().await;
            let dir = tempfile::tempdir().unwrap();
            let err = pull_from(reference, dir.path(), "hf-pull-bad-pin", |_| {
                endpoint.clone()
            })
            .await
            .unwrap_err();
            assert!(format!("{err:#}").contains(expect), "{reference}: {err:#}");
            assert_eq!(
                crate::storage::oci::is_source_not_found(&err),
                expect == "gone"
            );
            assert!(oci::read_manifest_ref(dir.path(), reference).is_err());
            assert!(seen.lock().unwrap().iter().all(|p| !p.contains("/tree/")));
        }
    }

    const PICKLE_AND_SAFE: &[(&str, &[u8])] = &[
        ("config.json", b"{}"),
        ("model.safetensors", b"safe"),
        ("pytorch_model.bin", b"pickle"),
        ("training_args.bin", b"pickle"),
    ];

    const PICKLE_ONLY: &[(&str, &[u8])] =
        &[("config.json", b"{}"), ("pytorch_model.bin", b"pickle")];

    /// Pulls `o/r` serving `files` under `pickle`: the result and the sorted
    /// file paths stored.
    async fn pull_pickle(
        files: &'static [(&'static str, &'static [u8])],
        pickle: PicklePolicy,
    ) -> (Result<()>, Vec<String>) {
        let endpoint = mock_repo(files).await;
        let dir = tempfile::tempdir().unwrap();
        let reference = "hf.co/o/r:latest";
        let pulled = pull_with(
            reference,
            dir.path(),
            "hf-pull-pickle",
            |_| endpoint.clone(),
            || Ok(pickle),
            None,
            None,
        )
        .await;
        let mut paths: Vec<String> = oci::read_manifest_ref(dir.path(), reference)
            .map(|_| oci::read_manifest_and_config(dir.path(), reference).0)
            .map(|m| {
                m.layers
                    .iter()
                    .filter_map(|l| l.annotation(oci::ANNOTATION_FILEPATH).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        paths.sort();
        (pulled, paths)
    }

    #[tokio::test]
    async fn pickle_deny_skips_pickle_that_allow_keeps() {
        let (pulled, paths) = pull_pickle(PICKLE_AND_SAFE, PicklePolicy::Deny).await;
        pulled.unwrap();
        assert_eq!(paths, ["config.json", "model.safetensors"]);
        let (pulled, paths) = pull_pickle(PICKLE_AND_SAFE, PicklePolicy::Allow).await;
        pulled.unwrap();
        assert_eq!(
            paths,
            ["config.json", "model.safetensors", "training_args.bin"]
        );
    }

    #[tokio::test]
    async fn pickle_deny_refuses_a_repository_with_only_pickle_weights() {
        let (pulled, paths) = pull_pickle(PICKLE_ONLY, PicklePolicy::Deny).await;
        let msg = format!("{:#}", pulled.unwrap_err());
        assert!(
            msg.contains("o/r") && msg.contains("pytorch_model.bin"),
            "{msg}"
        );
        assert!(paths.is_empty());
    }

    #[tokio::test]
    async fn pickle_policy_is_not_read_for_a_gguf_pull() {
        let endpoint = mock_hub().await;
        let dir = tempfile::tempdir().unwrap();
        pull_with(
            "hf.co/o/r:latest",
            dir.path(),
            "hf-pull-pickle-gguf",
            |_| endpoint.clone(),
            || anyhow::bail!("the pickle policy was read"),
            None,
            None,
        )
        .await
        .unwrap();
    }
}
