//! Real Xet-protocol downloads for HuggingFace files, via `hf-xet`
//! (huggingface/xet-core, Apache-2.0). `huggingface_hub`'s own client
//! refuses to fetch any file over 50GB through a plain HTTP GET at all
//! (`file_download.py`: "Install `hf_xet` ... for xet-powered
//! downloads."), requiring this protocol instead.
//!
//! This crate's own plain-HTTP path (`crate::hf::download::fetch_once`)
//! has no such limit and, since it always sends a `Range` header, works
//! in practice past that threshold too — but it leans on a
//! CloudFront/S3-fronted CAS bridge `huggingface_hub` doesn't trust at
//! that scale, with none of this protocol's real advantages: no
//! chunk-level dedup or resume.
//!
//! This module reconstructs a Xet-backed file the way `hf_xet` itself
//! would and streams it to a writer — no local disk, no full-file
//! buffering — via `hf-xet`'s `xet_session::XetDownloadStreamGroup`
//! streaming API. Called directly from `crate::hf`'s fetch path (a
//! normal function call, no subprocess/FFI, since the caller is
//! already Rust).
//!
//! A pull reads every Xet-stored file this way ([`XetPull`]); only a file
//! not on Xet goes over plain HTTP.
//!
//! `hf-xet`'s `xet_session` module is the only dependency needed: it
//! re-exports `XetFileInfo`/`HeaderMap` directly, no need to depend on
//! `xet-client`/`xet-data`/`xet-runtime` separately.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use xet::xet_session::{
    header, HeaderMap, XetConfig, XetDownloadStreamGroup, XetFileInfo, XetSession,
    XetSessionBuilder,
};

/// Identifies and authenticates one Xet-backed HuggingFace file — just
/// the fields the Go shim's own header-parsing already extracts
/// (`X-Xet-Hash`, `X-Linked-Size`, `X-Linked-Etag`) plus the repo/revision
/// it already knows.
pub struct XetFileRef {
    /// HuggingFace endpoint, e.g. "https://huggingface.co" (see `hf::endpoint()`).
    pub endpoint: String,
    /// Repo type as used in the Hub API path: "models", "datasets", or "spaces".
    pub repo_type: String,
    /// "owner/repo".
    pub owner_repo: String,
    /// Commit this file's hash/size were resolved against — used only to
    /// build the xet-read-token URL; the download itself is addressed by
    /// content hash alone.
    pub revision: String,
    /// The Xet Merkle hash of the file's content (`X-Xet-Hash`).
    pub hash: String,
    /// The file's real size in bytes (`X-Linked-Size`).
    pub size: u64,
    /// The file's SHA-256, if known (`X-Linked-Etag`, unquoted) — lets
    /// `hf-xet` verify the reconstructed content.
    pub sha256: Option<String>,
    /// Bearer token for the Hub API, used only to fetch/refresh the
    /// short-lived Xet CAS token (never sent to CAS itself). `None` for
    /// an anonymous request.
    pub hf_token: Option<String>,
}

impl XetFileRef {
    /// The Hub API URL that hands out (and, via `with_token_refresh_url`,
    /// later refreshes) a short-lived Xet CAS access token — mirrors
    /// `huggingface_hub`'s `xet_connection_info_refresh_url`, and matches
    /// the resolve response's own `Link: <...>; rel="xet-auth"` header.
    fn refresh_route(&self) -> String {
        format!(
            "{}/api/{}/{}/xet-read-token/{}",
            self.endpoint.trim_end_matches('/'),
            self.repo_type,
            self.owner_repo,
            self.revision
        )
    }

    /// Auth headers for the CAS token fetch/refresh (never sent to CAS
    /// itself). Empty for an anonymous request.
    fn refresh_headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        if let Some(token) = &self.hf_token {
            let value = format!("Bearer {token}")
                .parse()
                .context("build Authorization header")?;
            headers.insert(header::AUTHORIZATION, value);
        }
        Ok(headers)
    }

    /// hf-xet's own description of the file to reconstruct.
    fn file_info(&self) -> XetFileInfo {
        match &self.sha256 {
            Some(sha256) => {
                XetFileInfo::new_with_sha256(self.hash.clone(), self.size, sha256.clone())
            }
            None => XetFileInfo::new(self.hash.clone(), self.size),
        }
    }
}

/// A session on the ambient tokio runtime.
fn new_session() -> Result<XetSession> {
    XetSessionBuilder::new_with_config(config())
        .build()
        .context("create xet session")
}

/// hf-xet's configuration, except: no wait for the telemetry flush at the
/// end of a transfer, and eight initial concurrent range requests. Any set
/// `HF_XET_*` variable, or `HF_XET_HIGH_PERFORMANCE`/`HF_XET_HP`, wins.
fn config() -> XetConfig {
    tuned(XetConfig::new(), |var| std::env::var_os(var).is_some())
}

/// [`config`] with the environment given as `is_set`.
fn tuned(config: XetConfig, is_set: impl Fn(&str) -> bool) -> XetConfig {
    let high_performance = is_set("HF_XET_HIGH_PERFORMANCE") || is_set("HF_XET_HP");
    let changes = [
        (
            "HF_XET_TELEMETRY_FINAL_FLUSH_TIMEOUT",
            "telemetry.final_flush_timeout",
            "0s",
            false,
        ),
        (
            "HF_XET_CLIENT_AC_INITIAL_DOWNLOAD_CONCURRENCY",
            "client.ac_initial_download_concurrency",
            "8",
            high_performance,
        ),
    ];
    changes
        .into_iter()
        .filter(|(var, _, _, skip)| !skip && !is_set(var))
        .fold(config, |config, (_, path, value, _)| {
            config.clone().with_config(path, value).unwrap_or(config)
        })
}

/// Streams `file`'s reconstructed content to `w`, chunk by chunk, with no
/// local disk touched and no full-file buffering — suitable for a
/// multi-hundred-GB file. `with_token_refresh_url` handles both the
/// initial CAS token fetch and any later refresh a long-running stream
/// needs, so this needs no upfront token round trip of its own.
///
/// Chunks arrive in file order while hf-xet fetches many ~64 MiB terms
/// in parallel, so `w` sees long pauses then bursts. Fine for a pipe; a
/// caller writing local files should use [`XetPull`].
pub async fn stream_to_writer(file: &XetFileRef, w: &mut impl Write) -> Result<()> {
    let session = new_session()?;

    let group = session
        .new_download_stream_group()
        .context("create xet download stream group")?
        .with_token_refresh_url(file.refresh_route(), file.refresh_headers()?)
        .build()
        .await
        .context("authenticate xet download")?;

    let mut stream = group
        .download_stream(file.file_info(), None)
        .await
        .context("start xet download stream")?;

    while let Some(chunk) = stream.next().await.context("read xet download stream")? {
        w.write_all(&chunk).context("write downloaded chunk")?;
    }

    Ok(())
}

/// The Xet downloads of one pull: one hf-xet session, and one connection
/// pool and read token per repository revision, shared by all its files.
pub struct XetPull {
    session: tokio::sync::OnceCell<XetSession>,
    groups: tokio::sync::Mutex<HashMap<String, XetDownloadStreamGroup>>,
    on_progress: Box<dyn Fn(i64) + Send + Sync>,
}

/// Chunks the writer and the hasher may each lag by; bounds memory on a slow disk.
const CHUNKS_IN_FLIGHT: usize = 4;

impl XetPull {
    /// `on_progress(delta)` gets bytes as they are handed over; a failed
    /// download reports back a negative delta for what it had reported.
    pub fn new(on_progress: impl Fn(i64) + Send + Sync + 'static) -> Self {
        Self {
            session: tokio::sync::OnceCell::new(),
            groups: Default::default(),
            on_progress: Box::new(on_progress),
        }
    }

    /// Prefetches the session and read token for `like`'s revision in the
    /// background; an error is left for the download that needs them.
    pub fn warm(self: &Arc<Self>, like: XetFileRef) {
        let pull = self.clone();
        tokio::spawn(async move {
            let _ = pull.group(&like).await;
        });
    }

    async fn session(&self) -> Result<&XetSession> {
        self.session
            .get_or_try_init(|| async { new_session() })
            .await
    }

    async fn group(&self, file: &XetFileRef) -> Result<XetDownloadStreamGroup> {
        let key = format!("{}\n{:?}", file.refresh_route(), file.hf_token);
        let mut groups = self.groups.lock().await;
        if let Some(group) = groups.get(&key) {
            return Ok(group.clone());
        }
        let group = self
            .session()
            .await?
            .new_download_stream_group()
            .context("create xet download stream group")?
            .with_token_refresh_url(file.refresh_route(), file.refresh_headers()?)
            .build()
            .await
            .context("authenticate xet download")?;
        groups.insert(key, group.clone());
        Ok(group)
    }

    /// Downloads `file` to `dest` (created or truncated) through hf-xet's
    /// ordered stream, writing and hashing each chunk on its own thread.
    /// Returns the lowercase hex sha256 of the `file.size` bytes written.
    pub async fn download(&self, file: &XetFileRef, dest: &Path) -> Result<String> {
        let group = self.group(file).await?;
        let mut stream = group
            .download_stream(file.file_info(), None)
            .await
            .context("start xet download stream")?;

        let (to_disk, mut for_disk) = tokio::sync::mpsc::channel::<bytes::Bytes>(CHUNKS_IN_FLIGHT);
        let (to_hash, mut for_hash) = tokio::sync::mpsc::channel::<bytes::Bytes>(CHUNKS_IN_FLIGHT);
        let path = dest.to_path_buf();
        let writer = tokio::task::spawn_blocking(move || -> Result<()> {
            let mut out = std::fs::File::create(&path)
                .with_context(|| format!("create {}", path.display()))?;
            while let Some(chunk) = for_disk.blocking_recv() {
                out.write_all(&chunk).context("write downloaded chunk")?;
            }
            out.flush().context("write downloaded chunk")
        });
        let hasher = tokio::task::spawn_blocking(move || {
            use sha2::Digest as _;
            let mut hasher = sha2::Sha256::new();
            while let Some(chunk) = for_hash.blocking_recv() {
                hasher.update(&chunk);
            }
            hex::encode(hasher.finalize())
        });

        let mut credited = 0u64;
        let pumped: Result<()> = async {
            while let Some(chunk) = stream.next().await.context("read xet download stream")? {
                let len = chunk.len() as u64;
                // A closed channel means the writer or hasher failed; reported below.
                if to_hash.send(chunk.clone()).await.is_err() || to_disk.send(chunk).await.is_err()
                {
                    break;
                }
                credited += len;
                (self.on_progress)(len as i64);
            }
            Ok(())
        }
        .await;
        drop((to_disk, to_hash));
        let written = writer.await.context("xet writer task panicked")?;
        let hashed = hasher.await.context("sha256 hashing task panicked")?;
        let result = pumped.and(written).and_then(|()| {
            anyhow::ensure!(
                credited == file.size,
                "xet download delivered {credited} of {} bytes",
                file.size
            );
            Ok(hashed)
        });
        if result.is_err() {
            (self.on_progress)(-(credited as i64));
        }
        result
    }
}

/// Strips the surrounding quotes an `ETag`/`X-Linked-Etag` value
/// normally carries. A no-op if unquoted.
pub fn strip_etag_quotes(etag: &str) -> String {
    etag.trim_matches('"').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, Ordering};

    #[test]
    fn the_tuned_config_changes_what_is_not_set_and_leaves_the_rest() {
        let get = |c: &XetConfig, key: &str| c.get(key).unwrap();
        let unset = tuned(XetConfig::default(), |_| false);
        assert_eq!(get(&unset, "telemetry.final_flush_timeout"), "0s");
        assert_eq!(get(&unset, "client.ac_initial_download_concurrency"), "8");
        let base = XetConfig::default();
        let set = tuned(XetConfig::default(), |var| var.starts_with("HF_XET_"));
        for key in [
            "telemetry.final_flush_timeout",
            "client.ac_initial_download_concurrency",
        ] {
            assert_eq!(get(&set, key), get(&base, key), "{key} is the user's");
        }
        let hp = tuned(XetConfig::default(), |var| var == "HF_XET_HP");
        assert_eq!(
            get(&hp, "client.ac_initial_download_concurrency"),
            get(&base, "client.ac_initial_download_concurrency")
        );
        assert_eq!(get(&hp, "telemetry.final_flush_timeout"), "0s");
    }

    #[test]
    fn refresh_route_matches_huggingface_hub_xet_read_token_url_shape() {
        let file = XetFileRef {
            endpoint: "https://huggingface.co".to_string(),
            repo_type: "models".to_string(),
            owner_repo: "ornith-ai/Ornith-1.5-397B-GGUF".to_string(),
            revision: "771a73943cafcf88d496c423ea5dd3a1622b1c10".to_string(),
            hash: "d684593ed0cf033c7deef1eb122c2ba4302bf77551d8f8481e5ab5174444a642".to_string(),
            size: 244_309_803_808,
            sha256: None,
            hf_token: None,
        };
        assert_eq!(
            file.refresh_route(),
            "https://huggingface.co/api/models/ornith-ai/Ornith-1.5-397B-GGUF/xet-read-token/771a73943cafcf88d496c423ea5dd3a1622b1c10"
        );
    }

    #[test]
    fn refresh_route_tolerates_a_trailing_slash_on_endpoint() {
        let file = XetFileRef {
            endpoint: "https://huggingface.co/".to_string(),
            repo_type: "models".to_string(),
            owner_repo: "owner/repo".to_string(),
            revision: "main".to_string(),
            hash: "h".to_string(),
            size: 1,
            sha256: None,
            hf_token: None,
        };
        assert_eq!(
            file.refresh_route(),
            "https://huggingface.co/api/models/owner/repo/xet-read-token/main"
        );
    }

    #[test]
    fn strip_etag_quotes_removes_surrounding_quotes() {
        assert_eq!(
            strip_etag_quotes("\"c7775e6fae1a47619c199c81b865df9\""),
            "c7775e6fae1a47619c199c81b865df9"
        );
        assert_eq!(strip_etag_quotes("unquoted"), "unquoted");
    }

    /// A failed download takes back the progress it reported.
    #[tokio::test]
    async fn a_download_that_fails_takes_back_the_progress_it_reported() {
        let file = XetFileRef {
            endpoint: "http://127.0.0.1:9".to_string(),
            repo_type: "models".to_string(),
            owner_repo: "o/r".to_string(),
            revision: "c".to_string(),
            hash: "f8accece953fd366d4ce30597b97acc1ccedc3c785187a5ef6ecb4a8e1755122".to_string(),
            size: 10,
            sha256: None,
            hf_token: None,
        };
        let reported = std::sync::Arc::new(AtomicI64::new(0));
        let pull = {
            let reported = reported.clone();
            XetPull::new(move |n| {
                reported.fetch_add(n, Ordering::SeqCst);
            })
        };
        let dest = std::env::temp_dir().join(format!("llmman-xet-refused-{}", std::process::id()));
        pull.download(&file, &dest)
            .await
            .expect_err("no Hub is listening");
        assert_eq!(reported.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_file(&dest);
    }

    /// Real streaming download of a small (~450KB), genuinely Xet-backed
    /// file — hf-internal-testing/tiny-random-gpt2's model.safetensors.
    /// Needs real network access (same convention as hf.rs's Go-side
    /// equivalent, hfheadmetadata_test.go). hash/size/sha256 came from:
    ///   curl -sI -H 'Accept-Encoding: identity' <resolve URL>
    #[tokio::test]
    async fn stream_to_writer_downloads_a_real_small_xet_backed_file() {
        let file = XetFileRef {
            endpoint: crate::hf::endpoint(),
            repo_type: "models".to_string(),
            owner_repo: "hf-internal-testing/tiny-random-gpt2".to_string(),
            revision: "71034c5d8bde858ff824298bdedc65515b97d2b9".to_string(),
            hash: "f8accece953fd366d4ce30597b97acc1ccedc3c785187a5ef6ecb4a8e1755122".to_string(),
            size: 453_864,
            sha256: Some(
                "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500".to_string(),
            ),
            hf_token: crate::hf::token(),
        };

        let mut data = Vec::new();
        stream_to_writer(&file, &mut data)
            .await
            .expect("stream_to_writer");
        assert_eq!(data.len(), 453_864);

        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        hasher.update(&data);
        let got_sha256 = hex::encode(hasher.finalize());
        assert_eq!(
            got_sha256, "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500",
            "downloaded content doesn't match the expected sha256"
        );
    }

    /// Same file via the to-path API: content must match, and progress
    /// deltas must sum to exactly the file size.
    #[tokio::test]
    async fn download_writes_and_hashes_a_real_small_xet_backed_file_and_reports_its_size() {
        let file = XetFileRef {
            endpoint: crate::hf::endpoint(),
            repo_type: "models".to_string(),
            owner_repo: "hf-internal-testing/tiny-random-gpt2".to_string(),
            revision: "71034c5d8bde858ff824298bdedc65515b97d2b9".to_string(),
            hash: "f8accece953fd366d4ce30597b97acc1ccedc3c785187a5ef6ecb4a8e1755122".to_string(),
            size: 453_864,
            sha256: Some(
                "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500".to_string(),
            ),
            hf_token: crate::hf::token(),
        };

        let dest = std::env::temp_dir().join(format!(
            "llmman-xet-download-to-path-{}.safetensors",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&dest);
        let reported = std::sync::Arc::new(AtomicI64::new(0));
        let pull = {
            let reported = reported.clone();
            XetPull::new(move |n| {
                reported.fetch_add(n, Ordering::SeqCst);
            })
        };
        let sha256 = pull.download(&file, &dest).await.expect("download");
        assert_eq!(
            sha256,
            "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500"
        );
        assert_eq!(
            reported.load(Ordering::SeqCst),
            453_864,
            "progress deltas must sum to the file size"
        );

        let data = std::fs::read(&dest).expect("read downloaded file");
        let _ = std::fs::remove_file(&dest);
        assert_eq!(data.len(), 453_864);
        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        hasher.update(&data);
        assert_eq!(
            hex::encode(hasher.finalize()),
            "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500",
            "downloaded content doesn't match the expected sha256"
        );
    }

    /// A malformed hash must fail cleanly, not panic. Uses a real
    /// repo/revision so the xet-read-token exchange succeeds and it's
    /// hf-xet's own local hash validation being tested — still needs
    /// network access for that token exchange.
    #[tokio::test]
    async fn stream_to_writer_rejects_an_invalid_hash_cleanly() {
        let file = XetFileRef {
            endpoint: crate::hf::endpoint(),
            repo_type: "models".to_string(),
            owner_repo: "hf-internal-testing/tiny-random-gpt2".to_string(),
            revision: "71034c5d8bde858ff824298bdedc65515b97d2b9".to_string(),
            hash: "not-a-valid-hex-hash".to_string(),
            size: 1,
            sha256: None,
            hf_token: crate::hf::token(),
        };

        let mut sink = Vec::new();
        let err = stream_to_writer(&file, &mut sink)
            .await
            .expect_err("an invalid hash must not succeed");
        assert!(
            format!("{err:#}").contains("hash"),
            "expected the error to mention the bad hash, got: {err:#}"
        );
    }
}
