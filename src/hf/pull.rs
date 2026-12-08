//! Top-level HuggingFace pull — originally ported from the Go shim's
//! `pullHF`/`pullHFSafetensors`/`downloadHFBlob` (since deleted), and
//! writing straight into the local OCI layout without ever calling into
//! the Go shim.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt, TryStreamExt};

use super::api::{self, HfFile};
use super::download::{self, FetchRequest};
use super::oci::{self, Descriptor, ModelMeta};
use super::progress;
use crate::fsutil::HashingWriter;
use crate::xet_fetch::{self, XetFileRef};

/// Pulls `reference` (already stripped of any `hf://`/`huggingface://`
/// scheme prefix) into `layout_dir`. `progress_key` is the exact,
/// original ref the daemon's `/api/pull` handler was given, for
/// `progress::poll` — see that module's own doc comment.
pub async fn pull(reference: &str, layout_dir: &Path, progress_key: &str) -> Result<()> {
    pull_from(reference, layout_dir, progress_key, super::hf_endpoint).await
}

/// [`pull`] with the Hub resolved by `endpoint(host)` instead of the
/// environment, so a test can point a pull at a local mock hub without
/// touching the process-wide `MODEL_ENDPOINT`/`HF_ENDPOINT`.
async fn pull_from(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    endpoint: impl FnOnce(&str) -> String,
) -> Result<()> {
    progress::scoped(
        progress_key,
        pull_from_scoped(reference, layout_dir, progress_key, endpoint),
    )
    .await
}

/// [`pull_from`]'s body, scoped so rate limits reach `progress_key`.
async fn pull_from_scoped(
    reference: &str,
    layout_dir: &Path,
    progress_key: &str,
    endpoint: impl FnOnce(&str) -> String,
) -> Result<()> {
    let _guard = progress::DoneGuard(progress_key);
    let (host, owner, repo, tag) = api::parse_hf_ref(reference)?;

    oci::ensure_layout(layout_dir)?;
    if !cached_primary_is_skipped(layout_dir, reference)
        && oci::check_cached(layout_dir, reference, None)?
    {
        return Ok(());
    }

    let endpoint = endpoint(&host);
    let token = super::token();
    let api_client = super::api_client()?;
    let dl_client = super::download_client()?;
    let head_client = super::head_client()?;

    progress::set_status(progress_key, "pulling");
    let info =
        api::fetch_model_info(&api_client, &endpoint, &owner, &repo, token.as_deref()).await?;
    let commit = info.commit().to_string();
    // The recorded revision is the raw sha: "" when the Hub gives none,
    // never the "main" branch name the URLs fall back to.
    let revision = info.sha().to_string();
    let mut meta = ModelMeta {
        licenses: info.license().into_iter().collect(),
        ..Default::default()
    };

    let files = api::fetch_files(
        &api_client,
        &endpoint,
        &owner,
        &repo,
        &commit,
        token.as_deref(),
    )
    .await?;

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
            let mmproj = if diffusion {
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
            let license = api::select_license_file(&files);
            // what a diffusion model takes from other repositories, resolved before
            // anything downloads so the space check covers it too
            let mut borrowed: Vec<(&str, super::RepoFile)> = Vec::new();
            if let Some(plan) = &plan {
                for &(role, from, path) in &plan.external {
                    let f = super::resolve_external(
                        &api_client,
                        &host,
                        from,
                        path,
                        role,
                        token.as_deref(),
                    )
                    .await?;
                    borrowed.push((role, f));
                }
                if let Some(te_ref) = plan.text_encoder {
                    let f =
                        super::resolve_text_encoder(&api_client, &host, te_ref, token.as_deref())
                            .await?;
                    borrowed.push(("text_encoder", f));
                }
            }
            let wanted: Vec<&HfFile> = shards
                .iter()
                .chain(plan.iter().flat_map(|p| p.sidecars.iter().map(|(_, f)| f)))
                .chain(borrowed.iter().map(|(_, b)| &b.file))
                .chain(mmproj.iter())
                .chain(encoder.iter())
                .chain(license.iter())
                .collect();
            ensure_room(reference, layout_dir, &wanted)?;

            let mut layers = Vec::new();
            for f in &shards {
                layers.push(
                    download_layer(
                        &dl_client,
                        &head_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        f,
                        token.as_deref(),
                        layout_dir,
                        progress_key,
                    )
                    .await?,
                );
            }
            if let Some(plan) = plan {
                meta.diffusion_outputs = plan.outputs;
                for (role, file) in &plan.sidecars {
                    let d = download_layer(
                        &dl_client,
                        &head_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        file,
                        token.as_deref(),
                        layout_dir,
                        progress_key,
                    )
                    .await?;
                    layers.push(api::sidecar_layer(d, file, role));
                }
                for (role, b) in &borrowed {
                    let d = download_layer(
                        &dl_client,
                        &head_client,
                        &b.endpoint,
                        &b.owner,
                        &b.repo,
                        &b.commit,
                        &b.file,
                        token.as_deref(),
                        layout_dir,
                        progress_key,
                    )
                    .await?;
                    layers.push(api::borrowed_layer(d, &b.file, role));
                }
            } else if let Some(mmproj) = mmproj {
                layers.push(
                    download_layer(
                        &dl_client,
                        &head_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        &mmproj,
                        token.as_deref(),
                        layout_dir,
                        progress_key,
                    )
                    .await?,
                );
                meta.vision = true;
            }
            if let Some(enc) = encoder {
                let d = download_layer(
                    &dl_client,
                    &head_client,
                    &endpoint,
                    &owner,
                    &repo,
                    &commit,
                    &enc,
                    token.as_deref(),
                    layout_dir,
                    progress_key,
                )
                .await?;
                layers.push(api::borrowed_layer(d, &enc, oci::ROLE_AUDIO_ENCODER));
            }
            // optional: a failed download leaves the model without its draft
            if let Some(dft) = draft {
                match download_layer(
                    &dl_client,
                    &head_client,
                    &endpoint,
                    &owner,
                    &repo,
                    &commit,
                    &dft,
                    token.as_deref(),
                    layout_dir,
                    progress_key,
                )
                .await
                {
                    Ok(d) => layers.push(api::borrowed_layer(d, &dft, oci::ROLE_SPECULATIVE_DRAFT)),
                    Err(e) => eprintln!(
                        "[llmman] the optional draft model {} was not stored: {e:#}",
                        dft.path
                    ),
                }
            }
            if let Some(lic) = license {
                let mut d = download_layer(
                    &dl_client,
                    &head_client,
                    &endpoint,
                    &owner,
                    &repo,
                    &commit,
                    &lic,
                    token.as_deref(),
                    layout_dir,
                    progress_key,
                )
                .await?;
                d.media_type = oci::MEDIA_TYPE_MODEL_DOC_RAW.to_string();
                layers.push(d);
            }
            oci::build_cncf_manifest(
                layout_dir,
                &meta,
                &format!("{owner}/{repo}"),
                &filepath_annotation,
                &revision,
                layers,
            )?
        }
        // Only fall back to safetensors when the repo has no GGUF files
        // at all — a user-requested tag/quant that doesn't exist should
        // be a hard error, not a silent format switch.
        Err(e) if !tag.is_empty() && tag != "latest" => return Err(e),
        Err(_) => {
            // refuse a GGUF-less NeMo ASR checkpoint before fetching its unusable weights
            if api::may_be_nemo_asr_checkpoint(&files) {
                if let Some(model_type) = api::fetch_nemo_asr_model_type(
                    &head_client,
                    &endpoint,
                    &owner,
                    &repo,
                    &commit,
                    token.as_deref(),
                )
                .await
                {
                    return Err(api::nemo_asr_without_gguf(&owner, &repo, &model_type));
                }
            }
            let to_download = api::select_downloadable_hf_files(&files);
            if to_download.is_empty() {
                anyhow::bail!("no model weight files (GGUF or safetensors) found in repository {owner}/{repo}");
            }
            meta.format = api::non_gguf_format(&to_download).to_string();
            ensure_room(
                reference,
                layout_dir,
                &to_download.iter().collect::<Vec<_>>(),
            )?;
            // Concurrent, bounded by LLMMAN_MAX_TRANSFER_STREAMS (the
            // GGUF branch above stays sequential). Indexed so `layers`'
            // order doesn't depend on finish order.
            let max_streams = super::max_transfer_streams();
            let mut indexed_layers: Vec<(usize, Descriptor)> =
                stream::iter(to_download.iter().enumerate())
                    .map(|(i, f)| {
                        let dl_client = &dl_client;
                        let head_client = &head_client;
                        let endpoint = &endpoint;
                        let owner = &owner;
                        let repo = &repo;
                        let commit = &commit;
                        let token = token.as_deref();
                        async move {
                            let mut d = download_layer(
                                dl_client,
                                head_client,
                                endpoint,
                                owner,
                                repo,
                                commit,
                                f,
                                token,
                                layout_dir,
                                progress_key,
                            )
                            .await?;
                            d.media_type = crate::sources::classify_file(&f.path).to_string();
                            d.annotations = Some(BTreeMap::from([(
                                oci::ANNOTATION_FILEPATH.to_string(),
                                f.path.clone(),
                            )]));
                            Ok::<(usize, Descriptor), anyhow::Error>((i, d))
                        }
                    })
                    .buffer_unordered(max_streams)
                    .try_collect()
                    .await?;
            indexed_layers.sort_by_key(|(i, _)| *i);
            let layers: Vec<Descriptor> = indexed_layers.into_iter().map(|(_, d)| d).collect();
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

    oci::write_manifest_ref(layout_dir, reference, manifest_desc)
}

/// Whether the manifest's primary GGUF is one [`api::select_gguf`] now skips (e.g. a DFlash
/// draft stored by an older selector). Reads only the local layout, so a cached pull stays offline.
fn stored_primary_is_skipped(layout_dir: &Path, manifest_digest: &str) -> bool {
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
        && stored_primary_is_skipped(layout_dir, manifest_digest)
}

fn cached_primary_is_skipped(layout_dir: &Path, reference: &str) -> bool {
    oci::read_manifest_ref(layout_dir, reference)
        .is_ok_and(|d| stored_primary_is_skipped(layout_dir, &d.digest))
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

/// Moves `tmp_path` to `dest` in the content-addressed blob store.
/// Returns `false` (not moved) if `dest` already had this content — a
/// concurrent sibling download of identical bytes can win the rename
/// first now that safetensors files download in parallel; POSIX
/// overwrites silently, but Windows can error, so `dest` is rechecked
/// rather than failing the whole pull over that race.
fn move_into_place(tmp_path: &Path, dest: &Path) -> Result<bool> {
    if dest.exists() {
        crate::fsutil::touch(dest);
        return Ok(false);
    }
    match std::fs::rename(tmp_path, dest) {
        Ok(()) => Ok(true),
        Err(_) if dest.exists() => {
            crate::fsutil::touch(dest);
            Ok(false)
        }
        Err(e) => Err(e).with_context(|| format!("move downloaded blob to {}", dest.display())),
    }
}

/// Downloads one file straight into `layout_dir`'s content-addressed
/// blob store, returning its descriptor — mirrors `downloadHFBlob`.
/// Unlike the Go version, a retry always restarts this file from byte
/// zero rather than resuming a local `.part` file; see this migration's
/// own PR description for why that trade-off was accepted.
#[allow(clippy::too_many_arguments)]
async fn download_layer(
    client: &reqwest::Client,
    head_client: &reqwest::Client,
    endpoint: &str,
    owner: &str,
    repo: &str,
    commit: &str,
    file: &HfFile,
    token: Option<&str>,
    layout_dir: &Path,
    progress_key: &str,
) -> Result<Descriptor> {
    let url = format!("{endpoint}{owner}/{repo}/resolve/{commit}/{}", file.path);
    let label = format!("Pulling {}", basename(&file.path));

    // Failure is tolerated (falls back to a plain, un-Xet'd GET
    // self-hashed after download).
    let meta = super::client::probe(&format!("HEAD {}", file.path), || {
        download::head_metadata(head_client, url.clone(), token)
    })
    .await
    .unwrap_or_default();
    // One size for both the progress total and the Xet download, so the
    // bytes download_to_path credits can never exceed what was added.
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
        let dest = layout_dir.join("blobs").join("sha256").join(want);
        if std::fs::metadata(&dest)
            .map(|m| m.is_file() && m.len() as i64 == size)
            .unwrap_or(false)
        {
            crate::fsutil::touch(&dest);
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
    let digest = 'attempts: {
        for attempt in 0..super::client::MAX_ATTEMPTS {
            if let Some(delay) = next_delay.take() {
                eprintln!(
                    "\n[llmman] retrying {label} (attempt {}/{}, wait {delay:?})",
                    attempt + 1,
                    super::client::MAX_ATTEMPTS
                );
                tokio::time::sleep(delay).await;
            }
            // A fresh file each attempt, not a reopen: File::create
            // truncates, so a partial write from an earlier failed
            // attempt can never linger underneath this one's bytes.
            // (Progress reporting isn't undone on a retry — a retried
            // file's bar may briefly look ahead of itself; a cosmetic
            // wrinkle only, not worth this migration's added complexity.)
            let got = match &req.xet {
                // Xet: hf-xet owns the file so progress tracks the wire
                // (see xet_fetch::download_to_path); hash it afterwards.
                Some(xet) => {
                    match xet_fetch::download_to_path(xet, &tmp_path, |n| {
                        progress::add_completed(progress_key, n as i64)
                    })
                    .await
                    .with_context(|| label.clone())
                    {
                        Ok(()) => sha256_of_file(&tmp_path).await,
                        Err(e) => Err(e),
                    }
                }
                None => {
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
        return Err(last_err.unwrap()).with_context(|| {
            format!(
                "download {} failed after {} attempts",
                file.path,
                super::client::MAX_ATTEMPTS
            )
        });
    };

    let dest_dir = layout_dir.join("blobs").join("sha256");
    std::fs::create_dir_all(&dest_dir)?;
    let dest = dest_dir.join(digest.trim_start_matches("sha256:"));
    let total = std::fs::metadata(&tmp_path)?.len() as i64;
    if move_into_place(&tmp_path, &dest)? {
        tmp_guard.disarm(); // already moved away; nothing left to clean up
    }
    // else: same content already at `dest` — tmp_guard's drop removes
    // this now-redundant copy.

    Ok(Descriptor {
        media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
        digest,
        size: total,
        annotations: Some(BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            basename(&file.path),
        )])),
        ..Default::default()
    })
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// `sha256:<hex>` of `path`'s content, for the one download path
/// (`xet_fetch::download_to_path`) that bypasses [`HashingWriter`].
/// Off the async runtime: a full read of a possibly hundreds-of-GB file.
async fn sha256_of_file(path: &Path) -> Result<String> {
    let path = path.to_path_buf();
    let hex = tokio::task::spawn_blocking(move || crate::fsutil::sha256_of_file(&path))
        .await
        .context("sha256 hashing task panicked")??;
    Ok(format!("sha256:{hex}"))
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

    #[test]
    fn move_into_place_moves_the_file_when_dest_is_absent() {
        let dir = std::env::temp_dir().join(format!("llmman-move-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("a.part");
        let dest = dir.join("dest");
        std::fs::write(&tmp, b"content").unwrap();

        assert!(move_into_place(&tmp, &dest).unwrap());
        assert!(!tmp.exists());
        assert!(dest.exists());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Regression test: a concurrent sibling download of identical
    /// content winning the rename first (`dest` already exists) must
    /// not be treated as an error — the caller's own `.part` file is
    /// just redundant, not a failure.
    #[test]
    fn move_into_place_tolerates_a_destination_that_already_exists() {
        let dir =
            std::env::temp_dir().join(format!("llmman-move-test-existing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("a.part");
        let dest = dir.join("dest");
        std::fs::write(&tmp, b"content").unwrap();
        std::fs::write(&dest, b"content").unwrap(); // a sibling already won
        backdate(&dest);

        assert!(!move_into_place(&tmp, &dest).unwrap());
        assert_fresh(&dest);
        assert!(
            tmp.exists(),
            "move_into_place itself must leave the redundant tmp file for the caller's guard to clean up"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    fn backdate(path: &Path) {
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 60 * 60);
        crate::fsutil::set_mtime(path, old).unwrap();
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
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        endpoint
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
        for model in ["docker.io/ai/r:latest", "/models/r", "ms://o/r"] {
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
        let descriptor = download_layer(
            &crate::hf::download_client().unwrap(),
            &crate::hf::head_client().unwrap(),
            &endpoint,
            "o",
            "r",
            "c",
            &lfs_file("model.gguf", body.len() as i64, None),
            None,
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
        backdate(&blob);

        // The mock serves no body, so this passes only by reusing the blob.
        let progress_key = "hf-pull-reused-blob";
        progress::reset(progress_key, "pulling");
        let descriptor = download_layer(
            &crate::hf::download_client().unwrap(),
            &crate::hf::head_client().unwrap(),
            &endpoint,
            "o",
            "r",
            "c",
            &lfs_file("model.gguf", body.len() as i64, None),
            None,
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
}
