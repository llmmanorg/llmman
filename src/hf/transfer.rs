//! Top-level HuggingFace transfer.
//!
//! **`docker` build**: fetches each file (plain HTTP or `hf-xet`, as
//! [`super::pull`] does) and streams it straight into a registry push,
//! never touching local disk. The registry-push protocol itself still
//! runs in Go (only containerd speaks it) — see
//! [`crate::ffi::push_stream_open`]: Go creates the pipe and hands over
//! its write end's raw fd/HANDLE, so only that one integer crosses the
//! FFI boundary per file, not a callback per chunk.
//!
//! **`podman` build**: `copy.Image` works on whole images, not
//! individual blobs, so there's no per-blob streaming primitive to use.
//! Instead this pulls into a throwaway local OCI layout (via
//! [`super::pull`]) and pushes that with the existing `ffi::push`.

use anyhow::{Context, Result};

use super::oci::LicenseFile;
use crate::ffi::TransferOutcome;

/// Transfers `reference` (already stripped of any `hf://`/
/// `huggingface://` scheme prefix) directly to `destination`. Reports
/// what was pushed and the manifest digest that now sits at the
/// destination — mirrors `ffi::transfer`'s own contract.
///
/// `token`, when given, is used instead of [`super::token`]. `licenses` are
/// added to the model, in place of the repo's root files of the same name.
/// `draft`, another HuggingFace reference, is the draft model to store with
/// the model, in place of one the repo has.
pub async fn transfer(
    reference: &str,
    destination: &str,
    token: Option<&str>,
    licenses: &[LicenseFile],
    draft: Option<&str>,
) -> Result<TransferOutcome> {
    #[cfg(feature = "docker")]
    {
        let token = super::PullToken::resolve(token);
        docker::transfer(
            reference,
            destination,
            token.as_deref(),
            licenses,
            draft,
            super::hf_endpoint,
        )
        .await
        .map_err(|e| token.explain(e))
    }
    #[cfg(not(feature = "docker"))]
    {
        anyhow::ensure!(
            draft.is_none(),
            "--draft needs a llmman built with the `docker` feature"
        );
        via_temp_pull(reference, destination, token, licenses).await
    }
}

/// The `podman`-build fallback: pull the whole model into a throwaway
/// local layout, then push that layout the ordinary way. `changed` is
/// always true on success — `ffi::push` (podman's `copy.Image`) doesn't
/// report whether the destination actually changed, unlike the docker
/// path's real per-blob answer.
#[cfg_attr(feature = "docker", allow(dead_code))]
async fn via_temp_pull(
    reference: &str,
    destination: &str,
    token: Option<&str>,
    licenses: &[LicenseFile],
) -> Result<TransferOutcome> {
    let tmp = std::env::temp_dir().join(format!(
        "llmman-hf-transfer-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    // pull() stages the manifest under `reference` itself, but
    // `ffi::push` resolves what to push by an *exact* ref lookup — so
    // the staged model has to also be findable under `destination`
    // before the push can find it at all.
    let result = super::pull::pull(reference, &tmp, "", token, None)
        .await
        .and_then(|()| super::oci::alias_manifest_ref(&tmp, reference, destination))
        .and_then(|()| super::oci::add_license_files(&tmp, destination, licenses))
        .and_then(|()| {
            crate::ffi::push(
                tmp.to_str()
                    .context("temp layout path is not valid UTF-8")?,
                destination,
            )
        })
        // Read back from the staged layout rather than re-resolving the
        // destination tag: this is the manifest that was just pushed, so
        // it is what `--sign-key` must sign.
        .and_then(|()| super::oci::read_manifest_ref(&tmp, destination))
        .map(|desc| TransferOutcome::new(true, desc.digest));
    let _ = std::fs::remove_dir_all(&tmp);
    result
}

fn rand_suffix() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

#[cfg(feature = "docker")]
mod docker {
    use std::io::Write;

    use anyhow::{Context, Result};
    use sha2::Digest as _;

    use super::super::api::{self, HfFile};
    use super::super::download::{self, FetchRequest};
    use super::super::oci::{self, Descriptor, ModelMeta};
    use super::super::progress;
    use crate::xet_fetch::XetFileRef;

    pub async fn transfer(
        reference: &str,
        destination: &str,
        token: Option<&str>,
        licenses: &[oci::LicenseFile],
        draft: Option<&str>,
        endpoint: impl Fn(&str) -> String,
    ) -> Result<super::TransferOutcome> {
        let _guard = progress::DoneGuard(destination);
        let hf = api::parse_hf_ref(reference)?;
        let api::HfRef {
            host,
            owner,
            repo,
            tag,
            ..
        } = hf.clone();
        let endpoint_of = endpoint;
        let endpoint = endpoint_of(&host);
        let api_client = super::super::api_client()?;
        let dl_client = super::super::download_client()?;
        let head_client = super::super::head_client()?;

        // One resolver/pusher for every blob (and the manifest) in this
        // transfer — see push_stream.go's own doc comment for why
        // resolving a destination is too expensive to redo per blob.
        let session = std::sync::Arc::new(crate::ffi::push_session_open(destination)?);

        progress::set_status(destination, "pushing");
        let info = hf.model_info(&api_client, &endpoint, token).await?;
        let commit = info.commit().to_string();
        // The recorded revision is the raw sha: "" when the Hub gives none,
        // never the "main" branch name the URLs fall back to.
        let revision = info.sha().to_string();
        let mut meta = ModelMeta {
            licenses: info.license().into_iter().collect(),
            ..Default::default()
        };

        let mut files =
            api::fetch_files(&api_client, &endpoint, &owner, &repo, &commit, token).await?;
        files.retain(|f| !licenses.iter().any(|l| l.replaces(&f.path)));

        let mut changed = false;
        // Resolved first: a typo in it should not cost the model's transfer.
        let given_draft = match draft {
            Some(reference) => {
                Some(resolve_draft(&api_client, &endpoint_of, reference, token).await?)
            }
            None => None,
        };
        let diffusion = api::is_diffusion_repo(&files);
        let selected = if diffusion {
            api::select_diffusion_gguf(&files, &tag)
        } else {
            api::select_gguf(&files, &tag)
        };
        // Before any blob is sent, like the draft's own errors above.
        if let Some(draft) = &given_draft {
            let format = match &selected {
                Ok(_) => Some("gguf"),
                Err(e) if api::can_fall_back_to_weights(&tag, e) => {
                    let weights = hf.select_files(&files, super::super::pickle_policy()?)?;
                    Some(api::non_gguf_format(&weights))
                }
                // Returned below.
                Err(_) => None,
            };
            anyhow::ensure!(
                format.is_none_or(|f| f == draft.format)
                    && !diffusion
                    && !api::is_diffusers_repo(&files),
                "the draft model is {}, which cannot be used with this model",
                draft.format
            );
        }
        let (mut layers, filepath_annotation) = match selected {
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
                let mut layers = Vec::new();
                for f in &shards {
                    layers.push(
                        transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            f,
                            token,
                            &session,
                            &mut changed,
                        )
                        .await?,
                    );
                }
                if diffusion {
                    let plan = api::diffusion_plan(&files, &shards[0].path);
                    meta.diffusion_outputs = plan.outputs;
                    for (role, file) in &plan.sidecars {
                        let d = transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            file,
                            token,
                            &session,
                            &mut changed,
                        )
                        .await?;
                        layers.push(api::sidecar_layer(d, file, role));
                    }
                    for &(role, from, path) in &plan.external {
                        let b = super::super::resolve_external(
                            &api_client,
                            &host,
                            from,
                            path,
                            role,
                            token,
                        )
                        .await?;
                        layers.push(
                            transfer_borrowed(
                                &dl_client,
                                &head_client,
                                &b,
                                role,
                                token,
                                &session,
                                &mut changed,
                            )
                            .await?,
                        );
                    }
                    if let Some(te_ref) = plan.text_encoder {
                        let b =
                            super::super::resolve_text_encoder(&api_client, &host, te_ref, token)
                                .await?;
                        layers.push(
                            transfer_borrowed(
                                &dl_client,
                                &head_client,
                                &b,
                                "text_encoder",
                                token,
                                &session,
                                &mut changed,
                            )
                            .await?,
                        );
                    }
                } else if let Some(mmproj) = api::select_mmproj(&files) {
                    layers.push(
                        transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            &mmproj,
                            token,
                            &session,
                            &mut changed,
                        )
                        .await?,
                    );
                    meta.vision = true;
                }
                let encoder = (!diffusion)
                    .then(|| api::select_audio_encoder(&files, &shards[0]))
                    .flatten();
                if !diffusion && encoder.is_none() && given_draft.is_none() {
                    if let Some(file) = api::select_bundled_draft(&files, &tag) {
                        let d = transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            &file,
                            token,
                            &session,
                            &mut changed,
                        )
                        .await?;
                        layers.push(api::draft_layer(d, &basename(&file.path)));
                    }
                }
                if let Some(enc) = encoder {
                    let d = transfer_layer(
                        &dl_client,
                        &head_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        &enc,
                        token,
                        &session,
                        &mut changed,
                    )
                    .await?;
                    layers.push(api::borrowed_layer(d, &enc, oci::ROLE_AUDIO_ENCODER));
                    // optional: a failed transfer leaves the model without its draft
                    if let Some(dft) = api::select_speculative_draft(&files, &shards[0], &enc) {
                        match transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            &dft,
                            token,
                            &session,
                            &mut changed,
                        )
                        .await
                        {
                            Ok(d) => layers.push(api::borrowed_layer(
                                d,
                                &dft,
                                oci::ROLE_SPECULATIVE_DRAFT,
                            )),
                            Err(e) => eprintln!(
                                "[llmman] the optional draft model {} was not stored: {e:#}",
                                dft.path
                            ),
                        }
                    }
                }
                for lic in api::select_license_files(&files) {
                    let mut d = transfer_layer(
                        &dl_client,
                        &head_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        &lic,
                        token,
                        &session,
                        &mut changed,
                    )
                    .await?;
                    d.media_type = oci::MEDIA_TYPE_MODEL_DOC_RAW.to_string();
                    layers.push(d);
                }
                (layers, filepath_annotation)
            }
            Err(e) if !api::can_fall_back_to_weights(&tag, &e) => return Err(e),
            Err(_) => {
                // refused as in `pull`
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
                let to_download = hf.select_files(&files, super::super::pickle_policy()?)?;
                if to_download.is_empty() {
                    anyhow::bail!("no model weight files (GGUF or safetensors) found in repository {owner}/{repo}");
                }
                meta.format = api::non_gguf_format(&to_download).to_string();
                // Bounded by LLMMAN_MAX_TRANSFER_STREAMS; each file gets its own
                // task so blocking pipe writes do not stall the others.
                let jobs = to_download.iter().cloned().map(|f| {
                    let (dl_client, head_client) = (dl_client.clone(), head_client.clone());
                    let (endpoint, owner, repo, commit) = (
                        endpoint.clone(),
                        owner.clone(),
                        repo.clone(),
                        commit.clone(),
                    );
                    let (token, session) = (token.map(str::to_string), session.clone());
                    async move {
                        let mut pushed = false;
                        let mut d = transfer_layer(
                            &dl_client,
                            &head_client,
                            &endpoint,
                            &owner,
                            &repo,
                            &commit,
                            &f,
                            token.as_deref(),
                            &session,
                            &mut pushed,
                        )
                        .await?;
                        d.media_type = crate::sources::classify_file(&f.path).to_string();
                        d.annotations = Some(std::collections::BTreeMap::from([(
                            oci::ANNOTATION_FILEPATH.to_string(),
                            f.path.clone(),
                        )]));
                        Ok((d, pushed))
                    }
                });
                let mut layers = Vec::new();
                for (d, pushed) in spawn_bounded(super::super::max_transfer_streams(), jobs).await?
                {
                    changed |= pushed;
                    layers.push(d);
                }
                // See the same step in pull.rs.
                if api::is_diffusers_repo(&files) {
                    let class = api::fetch_diffusers_pipeline_class(
                        &api_client,
                        &endpoint,
                        &owner,
                        &repo,
                        &commit,
                        token,
                    )
                    .await;
                    meta.diffusion_outputs = api::diffusers_outputs(class.as_deref());
                }
                (layers, String::new())
            }
        };

        if let Some(draft) = &given_draft {
            for file in &draft.files {
                let d = transfer_layer(
                    &dl_client,
                    &head_client,
                    &draft.endpoint,
                    &draft.owner,
                    &draft.repo,
                    &draft.commit,
                    file,
                    token,
                    &session,
                    &mut changed,
                )
                .await?;
                layers.push(api::draft_layer(d, &file.path));
            }
        }

        for file in licenses {
            let desc = file.descriptor();
            changed |= push_bytes(&session, &desc, &file.data)
                .await
                .context("push licence file")?;
            layers.push(desc);
        }

        let manifest_digest = push_cncf_manifest(
            &session,
            &meta,
            &format!("{owner}/{repo}"),
            &filepath_annotation,
            &revision,
            layers,
            &mut changed,
        )
        .await?;
        Ok(super::TransferOutcome::new(changed, manifest_digest))
    }

    /// `transfer --draft`'s model: where its files are, and which.
    struct GivenDraft {
        endpoint: String,
        owner: String,
        repo: String,
        commit: String,
        format: String,
        files: Vec<HfFile>,
    }

    async fn resolve_draft(
        client: &reqwest::Client,
        endpoint_of: &impl Fn(&str) -> String,
        reference: &str,
        token: Option<&str>,
    ) -> Result<GivenDraft> {
        let hf = api::parse_hf_ref(reference)?;
        let endpoint = endpoint_of(&hf.host);
        let info = hf.model_info(client, &endpoint, token).await?;
        let commit = info.commit().to_string();
        let listing =
            api::fetch_files(client, &endpoint, &hf.owner, &hf.repo, &commit, token).await?;
        let gguf = api::select_gguf(&listing, &hf.tag).or_else(|e| {
            // A repository of draft models only has no other GGUF to select.
            let only_drafts = api::can_fall_back_to_weights(&hf.tag, &e);
            let draft = only_drafts.then(|| api::select_bundled_draft(&listing, ""));
            draft.flatten().map(|f| vec![f]).ok_or(e)
        });
        let (format, files) = match gguf {
            Ok(shards) => {
                anyhow::ensure!(shards.len() == 1, "{reference}: a split draft model");
                ("gguf".to_string(), shards)
            }
            Err(e) if !api::can_fall_back_to_weights(&hf.tag, &e) => return Err(e),
            Err(_) => {
                let files = hf.select_files(&listing, super::super::pickle_policy()?)?;
                (api::non_gguf_format(&files).to_string(), files)
            }
        };
        anyhow::ensure!(!files.is_empty(), "{reference}: no model weight files");
        Ok(GivenDraft {
            endpoint,
            owner: hf.owner,
            repo: hf.repo,
            commit,
            format,
            files,
        })
    }

    /// Runs jobs on separate tasks, at most `limit` at once; results are in job
    /// order. After the first failure no job starts, running ones finish (no open
    /// push stream is abandoned), and that failure is returned.
    async fn spawn_bounded<T, Fut>(
        limit: usize,
        jobs: impl IntoIterator<Item = Fut>,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        Fut: std::future::Future<Output = Result<T>> + Send + 'static,
    {
        fn take<T>(
            done: Option<std::result::Result<Result<(usize, T)>, tokio::task::JoinError>>,
            out: &mut [Option<T>],
            first_err: &mut Option<anyhow::Error>,
        ) {
            match done {
                Some(Ok(Ok((i, value)))) => out[i] = Some(value),
                Some(Ok(Err(e))) => {
                    first_err.get_or_insert(e);
                }
                Some(Err(e)) => {
                    first_err.get_or_insert(anyhow::Error::new(e).context("transfer task"));
                }
                None => {}
            }
        }

        let mut set = tokio::task::JoinSet::new();
        let mut out: Vec<Option<T>> = Vec::new();
        let mut first_err = None;
        for job in jobs {
            while set.len() >= limit.max(1) {
                take(set.join_next().await, &mut out, &mut first_err);
            }
            if first_err.is_some() {
                break;
            }
            let i = out.len();
            out.push(None);
            set.spawn(async move { job.await.map(|value| (i, value)) });
        }
        while !set.is_empty() {
            take(set.join_next().await, &mut out, &mut first_err);
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(out.into_iter().flatten().collect()),
        }
    }

    /// Runs blocking `f` so the runtime can move other tasks off this worker
    /// (plain call outside a multi-thread runtime).
    fn blocking<R>(f: impl FnOnce() -> R) -> R {
        match tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()) {
            Ok(tokio::runtime::RuntimeFlavor::MultiThread) => tokio::task::block_in_place(f),
            _ => f(),
        }
    }

    struct BlockingPipe(std::fs::File);

    impl Write for BlockingPipe {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            blocking(|| self.0.write(buf))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            blocking(|| self.0.flush())
        }
    }

    type DigestLocks =
        std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>>;

    static PUSHING: std::sync::LazyLock<DigestLocks> = std::sync::LazyLock::new(Default::default);

    /// Held while a blob is pushed so a same-digest file waits instead of
    /// uploading concurrently (a registry shares upload state per digest).
    struct DigestGuard {
        digest: String,
        _held: tokio::sync::OwnedMutexGuard<()>,
    }

    impl DigestGuard {
        async fn acquire(digest: &str) -> Self {
            let lock = PUSHING
                .lock()
                .unwrap()
                .entry(digest.to_string())
                .or_default()
                .clone();
            Self {
                digest: digest.to_string(),
                _held: lock.lock_owned().await,
            }
        }
    }

    impl Drop for DigestGuard {
        fn drop(&mut self) {
            let mut locks = PUSHING.lock().unwrap();
            // 2 = the map's handle plus this guard's: nobody else waits.
            if locks
                .get(&self.digest)
                .is_some_and(|lock| std::sync::Arc::strong_count(lock) == 2)
            {
                locks.remove(&self.digest);
            }
        }
    }

    fn basename(path: &str) -> String {
        path.rsplit('/').next().unwrap_or(path).to_string()
    }

    /// A file taken from another repository (`borrowed` resolved by
    /// [`super::super::resolve_repo_file`]) as a `role` layer.
    async fn transfer_borrowed(
        dl_client: &reqwest::Client,
        head_client: &reqwest::Client,
        b: &super::super::RepoFile,
        role: &str,
        token: Option<&str>,
        session: &crate::ffi::PushSession,
        changed: &mut bool,
    ) -> Result<Descriptor> {
        let d = transfer_layer(
            dl_client,
            head_client,
            &b.endpoint,
            &b.owner,
            &b.repo,
            &b.commit,
            &b.file,
            token,
            session,
            changed,
        )
        .await?;
        Ok(api::borrowed_layer(d, &b.file, role))
    }

    /// Fetches one file and streams it directly into a registry push,
    /// setting `*changed` if anything was actually pushed for it.
    #[allow(clippy::too_many_arguments)]
    async fn transfer_layer(
        client: &reqwest::Client,
        head_client: &reqwest::Client,
        endpoint: &str,
        owner: &str,
        repo: &str,
        commit: &str,
        file: &HfFile,
        token: Option<&str>,
        session: &crate::ffi::PushSession,
        changed: &mut bool,
    ) -> Result<Descriptor> {
        let url = format!("{endpoint}{owner}/{repo}/resolve/{commit}/{}", file.path);
        let label = format!("Transferring {}", basename(&file.path));

        let meta = super::super::client::probe(&format!("HEAD {}", file.path), || {
            download::head_metadata(head_client, url.clone(), token)
        })
        .await
        .context("resolve file metadata")?;
        let size = if meta.size > 0 { meta.size } else { file.size };
        let annotations = Some(std::collections::BTreeMap::from([(
            oci::ANNOTATION_FILEPATH.to_string(),
            basename(&file.path),
        )]));

        let (desc, pushed) = match meta.digest {
            // Known digest ahead of time (LFS/Xet-tracked — effectively
            // every real weight file): stream straight through with no
            // buffering, however large.
            Some(digest) => {
                // A known digest with an unknown (0) size would push a
                // Descriptor claiming 0 bytes while the stream writes
                // the real body — the registry only notices the
                // mismatch after the whole upload finishes.
                if size <= 0 {
                    anyhow::bail!("{}: digest known but size unknown", file.path);
                }
                let xet = meta.xet_hash.map(|hash| XetFileRef {
                    endpoint: endpoint.trim_end_matches('/').to_string(),
                    repo_type: "models".to_string(),
                    owner_repo: format!("{owner}/{repo}"),
                    revision: commit.to_string(),
                    hash,
                    size: size as u64,
                    sha256: Some(digest.clone()),
                    hf_token: token.map(str::to_string),
                });
                // FileMetadata::digest is bare hex — an OCI Descriptor's
                // own digest field must carry the "sha256:" algorithm
                // prefix (see FileMetadata's own doc comment).
                let desc = Descriptor {
                    media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
                    digest: format!("sha256:{digest}"),
                    size,
                    annotations,
                    ..Default::default()
                };
                let req = FetchRequest {
                    url,
                    token,
                    xet,
                    label,
                };
                let _digest = DigestGuard::acquire(&desc.digest).await;
                let pushed = fetch_and_push_stream(client, &req, session, &desc).await?;
                (desc, pushed)
            }
            // No usable digest ahead of time (a small, plain git-blob
            // file — config.json, a tokenizer file, ...; the ETag there
            // is a git blob sha1, not a sha256 of the content): buffer
            // it in memory and hash it ourselves. These are always tiny,
            // so buffering costs nothing.
            None => {
                let req = FetchRequest {
                    url,
                    token,
                    xet: None,
                    label,
                };
                let mut buf = Vec::new();
                download::fetch_once(client, &req, &mut buf)
                    .await
                    .with_context(|| format!("download {}", file.path))?;
                let digest = format!("sha256:{:x}", sha2::Sha256::digest(&buf));
                let desc = Descriptor {
                    media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
                    digest,
                    size: buf.len() as i64,
                    annotations,
                    ..Default::default()
                };
                let _digest = DigestGuard::acquire(&desc.digest).await;
                let pushed = push_bytes(session, &desc, &buf).await?;
                (desc, pushed)
            }
        };
        *changed |= pushed;
        Ok(desc)
    }

    /// Builds the CNCF model-spec config+manifest referencing `layers`
    /// and pushes both directly, without ever writing them to a local
    /// layout — the same JSON `oci::build_cncf_manifest` writes, reached
    /// via a throwaway local layout purely to reuse its exact
    /// construction (config/manifest JSON is at most a few KB, so that
    /// local round trip costs nothing measurable), then pushing those two
    /// blobs via [`push_stream`] instead of leaving them on disk.
    ///
    /// Returns the manifest's digest, which is what `--sign-key` signs.
    async fn push_cncf_manifest(
        session: &crate::ffi::PushSession,
        meta: &ModelMeta,
        model_repo: &str,
        filepath_annotation: &str,
        commit: &str,
        layers: Vec<Descriptor>,
        changed: &mut bool,
    ) -> Result<String> {
        let tmp = std::env::temp_dir().join(format!(
            "llmman-hf-transfer-manifest-{}-{}",
            std::process::id(),
            super::rand_suffix()
        ));
        std::fs::create_dir_all(&tmp)?;
        let manifest_desc =
            oci::build_cncf_manifest(&tmp, meta, model_repo, filepath_annotation, commit, layers)?;
        let manifest_data = oci::read_blob(&tmp, &manifest_desc.digest)?;
        let config_digest = {
            let m: oci::Manifest = serde_json::from_slice(&manifest_data)?;
            m.config.digest
        };
        let config_data = oci::read_blob(&tmp, &config_digest)?;
        let _ = std::fs::remove_dir_all(&tmp);

        let config_desc = Descriptor {
            media_type: oci::MEDIA_TYPE_MODEL_CONFIG.to_string(),
            digest: config_digest,
            size: config_data.len() as i64,
            ..Default::default()
        };
        let pushed = push_bytes(session, &config_desc, &config_data)
            .await
            .context("push CNCF model config")?;
        *changed |= pushed;

        let pushed = push_bytes(session, &manifest_desc, &manifest_data)
            .await
            .context("push CNCF manifest")?;
        *changed |= pushed;
        if *changed {
            eprintln!("Writing manifest to image destination");
        }
        Ok(manifest_desc.digest)
    }

    /// Fetches `req` and streams it directly into a fresh push-stream,
    /// retrying the *whole* open-fetch-close-wait cycle (never reusing a
    /// pipe across attempts — see `download::fetch_once`'s own doc
    /// comment on why that would corrupt rather than actually retry).
    ///
    /// Returns `Ok(false)` without touching the source if the destination
    /// already has the blob.
    async fn fetch_and_push_stream(
        client: &reqwest::Client,
        req: &FetchRequest<'_>,
        session: &crate::ffi::PushSession,
        desc: &Descriptor,
    ) -> Result<bool> {
        retry_push(&req.label, |_| {
            stream_push(session, desc, |mut w| async move {
                download::fetch_once(client, req, &mut w).await.map(drop)
            })
        })
        .await
    }

    /// Pushes an in-memory blob, unless the destination already has it.
    async fn push_bytes(
        session: &crate::ffi::PushSession,
        desc: &Descriptor,
        data: &[u8],
    ) -> Result<bool> {
        retry_push("push blob", |_| {
            stream_push(session, desc, |mut w| async move {
                w.write_all(data).map_err(anyhow::Error::from)
            })
        })
        .await
    }

    /// One open-write-close-wait cycle on a fresh push stream. `write`
    /// gets the pipe and must finish (dropping it) before the wait, or
    /// the wait hangs on an EOF that never comes. `Ok(false)` without
    /// calling `write` if the destination already has the blob.
    async fn stream_push<F, Fut>(
        session: &crate::ffi::PushSession,
        desc: &Descriptor,
        write: F,
    ) -> Result<bool>
    where
        F: FnOnce(BlockingPipe) -> Fut,
        Fut: std::future::Future<Output = Result<()>>,
    {
        let Some((writer, stream)) = blocking(|| open_push_stream(session, desc))? else {
            return Ok(false);
        };
        let write_result = write(BlockingPipe(writer)).await;
        // The goroutine's error is more informative than a local write
        // symptom like "broken pipe", so it takes priority.
        let pushed = blocking(|| crate::ffi::push_stream_wait(stream))?;
        write_result?;
        Ok(pushed)
    }

    /// The push-side retry loop: retries `attempt` (the whole
    /// open-a-fresh-stream-and-push cycle) up to `client::MAX_ATTEMPTS`
    /// times, honoring `Retry-After`/exponential backoff between tries.
    /// It is its own loop rather than a shared helper because `attempt`
    /// needs the attempt number to seed the backoff (see
    /// `download::should_retry`); the metadata path's `client::probe`
    /// retries only a 429 and the blob-download loop lives in
    /// `download.rs`, so there is no shared retry helper to call here.
    async fn retry_push<F, Fut>(label: &str, mut attempt: F) -> Result<bool>
    where
        F: FnMut(u32) -> Fut,
        Fut: std::future::Future<Output = Result<bool>>,
    {
        let mut last_err: Option<anyhow::Error> = None;
        let mut next_delay = None;
        for i in 0..super::super::client::MAX_ATTEMPTS {
            if let Some(delay) = next_delay.take() {
                eprintln!(
                    "\n[llmman] retrying {label} (attempt {}/{}, wait {delay:?})",
                    i + 1,
                    super::super::client::MAX_ATTEMPTS
                );
                tokio::time::sleep(delay).await;
            }
            match attempt(i).await {
                Ok(pushed) => return Ok(pushed),
                Err(e) => {
                    eprintln!("[llmman] {label} error: {e:#}");
                    match download::should_retry(&e, i + 1) {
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
        Err(last_err.unwrap()).with_context(|| {
            format!(
                "{label} failed after {} attempts",
                super::super::client::MAX_ATTEMPTS
            )
        })
    }

    /// Opens a Go-shim pipe for pushing one descriptor within `session`
    /// (see `ffi::push_stream_open`/this module's own top doc comment),
    /// returning its write end wrapped as a `File` to write the blob's
    /// content into. Once done, drop the returned `File` (closing it —
    /// this is what signals EOF to the registry-push goroutine reading
    /// the other end) *before* calling `ffi::push_stream_wait` with the
    /// returned handle, or that call hangs waiting for an EOF that will
    /// never come while this side is still holding its own end open.
    ///
    /// Returns `None` if the destination already has the blob: no pipe,
    /// nothing to wait on, and the caller must not fetch the content.
    fn open_push_stream(
        session: &crate::ffi::PushSession,
        desc: &Descriptor,
    ) -> Result<Option<(std::fs::File, crate::ffi::PushStream)>> {
        let annotations_json = match &desc.annotations {
            Some(a) if !a.is_empty() => serde_json::to_string(a)?,
            _ => String::new(),
        };
        let stream = match crate::ffi::push_stream_open(
            session,
            &desc.media_type,
            &desc.digest,
            desc.size,
            &annotations_json,
        )? {
            crate::ffi::PushStreamOpen::Exists => return Ok(None),
            crate::ffi::PushStreamOpen::Stream(stream) => stream,
        };

        // SAFETY: `stream.fd` is a fresh, valid, write-only fd/HANDLE
        // that Go just created via its own os.Pipe and handed to us as
        // its sole owner from this point on (see push_stream.go's own
        // doc comment) — nothing else in this process holds or will
        // ever touch it.
        #[cfg(unix)]
        let file = unsafe {
            <std::fs::File as std::os::unix::io::FromRawFd>::from_raw_fd(
                stream.fd as std::os::unix::io::RawFd,
            )
        };
        #[cfg(windows)]
        let file = unsafe {
            <std::fs::File as std::os::windows::io::FromRawHandle>::from_raw_handle(
                stream.fd as *mut std::ffi::c_void,
            )
        };

        Ok(Some((file, stream)))
    }

    /// Real Go push via FFI against axum mocks of the registry and HF.
    #[cfg(test)]
    mod tests {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use axum::extract::Request;
        use axum::http::{header, Method, StatusCode};
        use axum::response::{IntoResponse, Response};
        use axum::Router;

        use super::*;

        type Log = Arc<Mutex<Vec<String>>>;

        fn count(log: &Log, method: &str, path_contains: &str) -> usize {
            log.lock()
                .unwrap()
                .iter()
                .filter(|r| r.starts_with(&format!("{method} ")) && r.contains(path_contains))
                .count()
        }

        async fn serve(app: Router) -> String {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            addr.to_string()
        }

        /// What a registry was sent: blobs by digest, manifests by path.
        type Stored = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

        async fn mock_registry(has_blobs: bool) -> (String, Log) {
            let (registry, log, _) = mock_storing_registry(has_blobs).await;
            (registry, log)
        }

        /// A registry that has every blob (`has_blobs`) or only those it was
        /// sent, and accepts any upload.
        async fn mock_storing_registry(has_blobs: bool) -> (String, Log, Stored) {
            let log = Log::default();
            let stored = Stored::default();
            let (seen, store) = (log.clone(), stored.clone());
            let app = Router::new().fallback(move |req: Request| {
                let (seen, store) = (seen.clone(), store.clone());
                async move {
                    let (method, path) = (req.method().clone(), req.uri().path().to_string());
                    seen.lock().unwrap().push(format!("{method} {path}"));
                    let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let name = path.rsplit_once("/blobs/").map_or(&*path, |(_, d)| d);
                    let held = store.lock().unwrap().get(name).map(|b| desc_of(b).digest);
                    match method {
                        Method::HEAD if path.contains("/blobs/") && has_blobs => {
                            StatusCode::OK.into_response()
                        }
                        Method::HEAD if held.is_some() => {
                            [("Docker-Content-Digest", held.unwrap())].into_response()
                        }
                        Method::HEAD => StatusCode::NOT_FOUND.into_response(),
                        Method::POST => Response::builder()
                            .status(StatusCode::ACCEPTED)
                            .header(header::LOCATION, format!("{path}upload-1"))
                            .body(axum::body::Body::empty())
                            .unwrap(),
                        // containerd rejects (and retries) a commit that
                        // doesn't echo the digest back.
                        Method::PUT => {
                            let digest = desc_of(&body).digest;
                            let is_manifest = path.contains("/manifests/");
                            let key = if is_manifest { &path } else { &digest };
                            store.lock().unwrap().insert(key.clone(), body.to_vec());
                            Response::builder()
                                .status(StatusCode::CREATED)
                                .header("Docker-Content-Digest", digest)
                                .body(axum::body::Body::empty())
                                .unwrap()
                        }
                        _ => StatusCode::CREATED.into_response(),
                    }
                }
            });
            (serve(app).await, log, stored)
        }

        /// A stand-in for huggingface.co that answers every request with
        /// `body` and records it.
        async fn mock_source(body: &'static str) -> (String, Log) {
            let log = Log::default();
            let seen = log.clone();
            let app = Router::new().fallback(move |req: Request| {
                let seen = seen.clone();
                async move {
                    seen.lock()
                        .unwrap()
                        .push(format!("{} {}", req.method(), req.uri().path()));
                    body
                }
            });
            (serve(app).await, log)
        }

        /// A stand-in for huggingface.co with one repository, `org/model`.
        async fn mock_repo(files: &'static [(&'static str, &'static str)]) -> String {
            let app = Router::new().fallback(move |req: Request| async move {
                let path = req.uri().path();
                if path == "/api/models/org/model" {
                    return axum::Json(serde_json::json!({ "sha": "a".repeat(40) }))
                        .into_response();
                }
                if path.starts_with("/api/models/org/model/tree/") {
                    let tree = files.iter().map(|(path, body)| {
                        serde_json::json!({ "path": path, "type": "file", "size": body.len() })
                    });
                    return axum::Json(tree.collect::<Vec<_>>()).into_response();
                }
                match files.iter().find(|(name, _)| path.ends_with(name)) {
                    Some((_, body)) => body.into_response(),
                    None => StatusCode::NOT_FOUND.into_response(),
                }
            });
            serve(app).await
        }

        fn license(name: &str, text: &str) -> oci::LicenseFile {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(name);
            std::fs::write(&path, text).unwrap();
            oci::LicenseFile::read(&path).unwrap()
        }

        fn session(registry: &str) -> crate::ffi::PushSession {
            // The test harness skips `main()`; windows-msvc needs this
            // before any Go call or the call hangs.
            crate::ffi::ensure_runtime_init();
            crate::ffi::push_session_open(&format!("{registry}/org/model:v1")).unwrap()
        }

        fn desc_of(data: &[u8]) -> Descriptor {
            Descriptor {
                media_type: oci::MEDIA_TYPE_MODEL_WEIGHT_RAW.to_string(),
                digest: format!("sha256:{:x}", sha2::Sha256::digest(data)),
                size: data.len() as i64,
                ..Default::default()
            }
        }

        fn request(source: &str) -> FetchRequest<'static> {
            FetchRequest {
                url: format!("http://{source}/org/model/resolve/abc/model.gguf"),
                token: None,
                xet: None,
                label: "Transferring model.gguf".to_string(),
            }
        }

        // Multi-thread: a blocking FFI call would starve the mock otherwise.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn open_push_stream_returns_none_for_a_blob_the_registry_has() {
            let (registry, reg_log) = mock_registry(true).await;
            let session = session(&registry);
            let opened = open_push_stream(&session, &desc_of(b"hello")).unwrap();
            assert!(opened.is_none(), "an existing blob must not open a pipe");
            assert_eq!(count(&reg_log, "HEAD", "/blobs/sha256:"), 1);
            assert_eq!(count(&reg_log, "POST", "/blobs/uploads/"), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn an_existing_blob_is_never_fetched_from_the_source() {
            let (registry, reg_log) = mock_registry(true).await;
            let (source, src_log) = mock_source("hello").await;
            let session = session(&registry);

            let pushed = fetch_and_push_stream(
                &reqwest::Client::new(),
                &request(&source),
                &session,
                &desc_of(b"hello"),
            )
            .await
            .unwrap();

            assert!(!pushed, "nothing changed at the destination");
            assert!(
                src_log.lock().unwrap().is_empty(),
                "the source must not be contacted: {:?}",
                src_log.lock().unwrap()
            );
            assert_eq!(count(&reg_log, "POST", "/blobs/uploads/"), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_missing_blob_is_fetched_once_and_uploaded() {
            let (registry, reg_log) = mock_registry(false).await;
            let (source, src_log) = mock_source("hello").await;
            let session = session(&registry);

            let pushed = fetch_and_push_stream(
                &reqwest::Client::new(),
                &request(&source),
                &session,
                &desc_of(b"hello"),
            )
            .await
            .unwrap();

            assert!(pushed);
            assert_eq!(count(&src_log, "GET", "/resolve/"), 1);
            assert_eq!(count(&reg_log, "POST", "/blobs/uploads/"), 1);
            assert!(
                count(&reg_log, "PUT", "/blobs/uploads/")
                    + count(&reg_log, "PATCH", "/blobs/uploads/")
                    >= 1
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn push_bytes_skips_the_upload_for_a_blob_the_registry_has() {
            let (registry, reg_log) = mock_registry(true).await;
            let session = session(&registry);
            let pushed = push_bytes(&session, &desc_of(b"{}"), b"{}").await.unwrap();
            assert!(!pushed);
            assert_eq!(count(&reg_log, "POST", "/blobs/uploads/"), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn push_bytes_uploads_a_missing_blob() {
            let (registry, reg_log) = mock_registry(false).await;
            let session = session(&registry);
            let pushed = push_bytes(&session, &desc_of(b"{}"), b"{}").await.unwrap();
            assert!(pushed);
            assert_eq!(count(&reg_log, "POST", "/blobs/uploads/"), 1);
        }

        /// The `(media type, path, digest)` of every doc or weight layer pushed
        /// to `org/model:v1`.
        fn pushed_layers(stored: &Stored) -> Vec<(String, String, String)> {
            let stored = stored.lock().unwrap();
            let manifest: oci::Manifest =
                serde_json::from_slice(&stored["/v2/org/model/manifests/v1"]).unwrap();
            manifest
                .layers
                .iter()
                .map(|l| {
                    assert!(stored.contains_key(&l.digest), "missing blob {}", l.digest);
                    let path = l.annotation(oci::ANNOTATION_FILEPATH).unwrap();
                    (l.media_type.clone(), path.to_string(), l.digest.clone())
                })
                .collect()
        }

        async fn transfer_to(
            registry: &str,
            repo: &str,
            licenses: &[oci::LicenseFile],
        ) -> super::super::TransferOutcome {
            crate::ffi::ensure_runtime_init();
            transfer(
                "hf.co/org/model:latest",
                &format!("{registry}/org/model:v1"),
                None,
                licenses,
                None,
                |_| format!("http://{repo}/"),
            )
            .await
            .unwrap()
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn an_added_license_is_stored_like_one_from_the_repo() {
            const GGUF: &[(&str, &str)] = &[("model.gguf", "w"), ("LICENSE.md", "terms")];
            const SAFETENSORS: &[(&str, &str)] =
                &[("model.safetensors", "w"), ("LICENSE.md", "terms")];
            for with_license in [GGUF, SAFETENSORS] {
                let (registry, _, stored) = mock_storing_registry(false).await;
                transfer_to(&registry, &mock_repo(with_license).await, &[]).await;
                let found = pushed_layers(&stored);

                let added = [license("LICENSE.md", "terms")];
                transfer_to(&registry, &mock_repo(&with_license[..1]).await, &added).await;
                assert_eq!(pushed_layers(&stored), found);
                assert_eq!(found[1].0, oci::MEDIA_TYPE_MODEL_DOC_RAW);
                assert_eq!(found[1].1, "LICENSE.md");
            }
        }

        /// The `(draft path, digest)` of every draft layer of `org/model:v1`,
        /// and how many other layers it has.
        fn pushed_drafts(stored: &Stored) -> (Vec<(String, String)>, usize) {
            let stored = stored.lock().unwrap();
            let manifest: oci::Manifest =
                serde_json::from_slice(&stored["/v2/org/model/manifests/v1"]).unwrap();
            let drafts: Vec<_> = manifest
                .layers
                .iter()
                .filter_map(|l| {
                    let path = l.annotation(oci::ANNOTATION_DRAFT)?;
                    assert!(stored.contains_key(&l.digest), "missing blob {}", l.digest);
                    assert!(l.annotation(oci::ANNOTATION_FILEPATH).is_none());
                    Some((path.to_string(), l.digest.clone()))
                })
                .collect();
            let others = manifest.layers.len() - drafts.len();
            (drafts, others)
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_repos_draft_model_is_pushed_with_the_model() {
            const REPO: &[(&str, &str)] = &[
                ("model-Q4_K_M.gguf", "w"),
                ("mmproj-F16.gguf", "p"),
                ("dflash-BF16.gguf", "d"),
            ];
            let (registry, _, stored) = mock_storing_registry(false).await;
            transfer_to(&registry, &mock_repo(REPO).await, &[]).await;
            let draft = ("dflash-BF16.gguf".to_string(), desc_of(b"d").digest);
            assert_eq!(pushed_drafts(&stored), (vec![draft], 2));
            transfer_to(&registry, &mock_repo(&REPO[..2]).await, &[]).await;
            assert_eq!(pushed_drafts(&stored), (vec![], 2));
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_given_draft_model_is_pushed_whole_and_apart_from_the_model() {
            const REPO: &[(&str, &str)] = &[("config.json", "{}"), ("model.safetensors", "w")];
            crate::ffi::ensure_runtime_init();
            let (registry, _, stored) = mock_storing_registry(false).await;
            let repo = mock_repo(REPO).await;
            transfer(
                "hf.co/org/model:latest",
                &format!("{registry}/org/model:v1"),
                None,
                &[],
                Some("hf.co/org/model"),
                |_| format!("http://{repo}/"),
            )
            .await
            .unwrap();
            let (mut drafts, others) = pushed_drafts(&stored);
            drafts.sort();
            let file = |name: &str, body: &[u8]| (name.to_string(), desc_of(body).digest);
            assert_eq!(
                drafts,
                [file("config.json", b"{}"), file("model.safetensors", b"w")]
            );
            assert_eq!(others, 2);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_draft_model_of_another_format_is_refused_before_anything_is_sent() {
            const GGUF: &[(&str, &str)] = &[("model.gguf", "w")];
            const SAFETENSORS: &[(&str, &str)] =
                &[("config.json", "{}"), ("model.safetensors", "w")];
            crate::ffi::ensure_runtime_init();
            for (model, draft) in [(GGUF, SAFETENSORS), (SAFETENSORS, GGUF)] {
                let (registry, _, stored) = mock_storing_registry(false).await;
                let (model, draft) = (mock_repo(model).await, mock_repo(draft).await);
                let err = transfer(
                    "hf.co/org/model:latest",
                    &format!("{registry}/org/model:v1"),
                    None,
                    &[],
                    Some("huggingface.co/org/model"),
                    |host| match host {
                        "hf.co" => format!("http://{model}/"),
                        _ => format!("http://{draft}/"),
                    },
                )
                .await
                .unwrap_err()
                .to_string();
                assert!(err.contains("cannot be used with this model"), "{err}");
                assert!(stored.lock().unwrap().is_empty());
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn only_a_changed_license_causes_a_new_push() {
            let (registry, _, stored) = mock_storing_registry(false).await;
            let repo = mock_repo(&[("model.gguf", "w"), ("license", "old terms")]).await;

            let first = transfer_to(&registry, &repo, &[license("LICENSE", "terms")]).await;
            assert!(first.changed);
            let layers = pushed_layers(&stored);
            assert_eq!(layers.len(), 2, "the repo's own file is replaced");
            assert_eq!(layers[1].2, desc_of(b"terms").digest);

            let again = transfer_to(&registry, &repo, &[license("LICENSE", "terms")]).await;
            assert!(!again.changed);
            assert_eq!(again.digest, first.digest);

            let edited = transfer_to(&registry, &repo, &[license("LICENSE", "new terms")]).await;
            assert!(edited.changed);
            assert_ne!(edited.digest, first.digest);
            assert_eq!(pushed_layers(&stored)[1].2, desc_of(b"new terms").digest);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn spawn_bounded_overlaps_jobs_up_to_the_limit_and_keeps_their_order() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let (now, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let together = crate::testserver::Rendezvous::new(3);
            let jobs = (0..8usize).map(|i| {
                let (now, peak, together) = (now.clone(), peak.clone(), together.clone());
                async move {
                    peak.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    together.meet().await;
                    let ms = if i == 0 { 150 } else { 30 };
                    tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
                    now.fetch_sub(1, Ordering::SeqCst);
                    Ok(i)
                }
            });
            let got = spawn_bounded(3, jobs).await.unwrap();
            assert_eq!(got, (0..8).collect::<Vec<_>>());
            assert_eq!(peak.load(Ordering::SeqCst), 3);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn spawn_bounded_returns_the_first_failure() {
            let jobs = (0..4usize).map(|i| async move {
                if i == 1 {
                    anyhow::bail!("job {i} failed")
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                Ok(i)
            });
            let err = spawn_bounded(2, jobs).await.unwrap_err();
            assert!(err.to_string().contains("job 1 failed"), "{err:#}");
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn spawn_bounded_lets_started_jobs_finish_and_starts_no_more() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let (started, finished) =
                (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let jobs = (0..6usize).map(|i| {
                let (started, finished) = (started.clone(), finished.clone());
                async move {
                    started.fetch_add(1, Ordering::SeqCst);
                    if i == 0 {
                        anyhow::bail!("job 0 failed")
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    finished.fetch_add(1, Ordering::SeqCst);
                    Ok(i)
                }
            });
            let err = spawn_bounded(2, jobs).await.unwrap_err();
            assert!(err.to_string().contains("job 0 failed"), "{err:#}");
            assert_eq!(
                started.load(Ordering::SeqCst) - 1,
                finished.load(Ordering::SeqCst),
                "every job that started besides the failed one ran to the end"
            );
            assert!(
                started.load(Ordering::SeqCst) < 6,
                "no job starts after the failure"
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn digest_guard_serializes_one_digest_and_forgets_it_afterwards() {
            let first = DigestGuard::acquire("sha256:aa").await;
            let other = DigestGuard::acquire("sha256:bb").await;
            let waiter = tokio::spawn(DigestGuard::acquire("sha256:aa"));
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            assert!(
                !waiter.is_finished(),
                "a second push of the digest must wait"
            );
            drop(first);
            drop(waiter.await.unwrap());
            drop(other);
            assert!(!PUSHING.lock().unwrap().contains_key("sha256:aa"));
            assert!(!PUSHING.lock().unwrap().contains_key("sha256:bb"));
        }
    }
}
