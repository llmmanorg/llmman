//! ModelScope Hub (`ms://owner/repo[:revision]`).
//!
//! ModelScope's own repo-files API, not the HuggingFace-compatible
//! surface it also exposes — the same model reached as a bare
//! `modelscope.cn/owner/repo` host goes through [`crate::hf`] instead.

use anyhow::{Context, Result};
use serde::Deserialize;

use super::{HttpDownload, PackFile, Target};
use crate::hf::oci;
use crate::hf::progress;

/// One entry from the ModelScope tree API. The field names are
/// capitalized in the wire format, unlike almost every other JSON API
/// llmman talks to.
#[derive(Deserialize)]
struct MsFile {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "Size")]
    #[serde(default)]
    size: i64,
    /// `"blob"` for a file, `"tree"` for a directory. Note the value:
    /// the Go version matched on `"file"`, which this API never returns,
    /// so every entry was filtered out and every `ms://` pull failed
    /// with "no model files found". Matching on "not a directory" also
    /// survives a third spelling appearing.
    #[serde(rename = "Type")]
    #[serde(default)]
    kind: String,
    /// The listing's sha256, used only to recognise content the layout already holds.
    #[serde(rename = "Sha256")]
    #[serde(default)]
    sha256: Option<String>,
}

impl MsFile {
    fn is_dir(&self) -> bool {
        self.kind == "tree"
    }

    /// Whether the content-addressed blob store already holds this file (by sha256 and size).
    fn is_stored(&self, target: &Target<'_>) -> bool {
        self.sha256.as_deref().is_some_and(|hex| {
            oci::touch_stored_blob(target.layout_dir, &hex.to_ascii_lowercase(), self.size)
        })
    }
}

#[derive(Deserialize)]
struct MsListing {
    #[serde(rename = "Data")]
    data: MsData,
}

#[derive(Deserialize)]
struct MsData {
    #[serde(rename = "Files")]
    #[serde(default)]
    files: Vec<MsFile>,
}

/// `reference` is the full `ms://`/`modelscope://` reference; `ms_ref`
/// is it with the scheme stripped, i.e. `owner/repo[:revision]`.
/// Revision defaults to ModelScope's own default branch name, `master`
/// (not `main`).
pub(crate) async fn pull(reference: &str, ms_ref: &str, target: &Target<'_>) -> Result<()> {
    let (owner, repo, revision) = parse_ref(ms_ref)?;

    let endpoint = std::env::var("MODELSCOPE_ENDPOINT")
        .ok()
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "https://modelscope.cn".to_string());
    let endpoint = endpoint.trim_end_matches('/');
    let token = token_for(endpoint, std::env::var("MODELSCOPE_API_TOKEN").ok());

    // Stored under the reference exactly as given, like every other
    // source. The Go version stored a rebuilt "ms://owner/repo:<rev>",
    // so a successful pull left an entry no later `llmman run
    // ms://owner/repo` could look up — it resolves the tag to "latest",
    // never "master".
    if target.report_cached(reference, &format!("{owner}/{repo}"))? {
        return Ok(());
    }

    let api = crate::hf::api_client()?;
    let list_url = format!(
        "{endpoint}/api/v1/models/{owner}/{repo}/repo/files?Revision={revision}&Recursive=true"
    );
    let mut req = api.get(&list_url);
    if let Some(t) = &token {
        req = req.header(reqwest::header::AUTHORIZATION, format!("Token {t}"));
    }
    let resp = req.send().await.context("ModelScope list")?;
    let status = resp.status();
    if !status.is_success() {
        let err = anyhow::anyhow!("ModelScope list: HTTP {}", status.as_u16());
        return Err(if status == reqwest::StatusCode::NOT_FOUND {
            crate::storage::oci::source_not_found(err)
        } else {
            err
        });
    }
    let listing: MsListing = resp.json().await.context("ModelScope list decode")?;
    let packable = super::packable_paths(
        listing
            .data
            .files
            .iter()
            .filter(|f| !f.is_dir())
            .map(|f| f.path.as_str()),
    );
    let files: Vec<&MsFile> = listing
        .data
        .files
        .iter()
        .filter(|f| !f.is_dir() && packable.contains(f.path.as_str()))
        .collect();
    super::ensure_room(
        reference,
        target,
        files
            .iter()
            .filter(|f| !f.is_stored(target))
            .map(|f| f.size),
    )?;

    let dl = &crate::hf::download_client()?;
    let token = &token;
    // Bounded by LLMMAN_MAX_TRANSFER_STREAMS; the manifest keeps the listing's order.
    let packed = super::download_all(files, |f| async move {
        if f.is_stored(target) {
            eprintln!("Cached   {}", f.path.rsplit('/').next().unwrap_or(&f.path));
            progress::add_total(target.progress_key, f.size);
            progress::add_completed(target.progress_key, f.size);
            let hex = f.sha256.as_deref().unwrap_or_default().to_ascii_lowercase();
            return Ok(PackFile::already_stored(&f.path, &hex, f.size));
        }
        let url = format!("{endpoint}/{owner}/{repo}/resolve/{revision}/{}", f.path);
        let request = || {
            let req = dl.get(&url);
            match token {
                Some(t) => req.header(reqwest::header::AUTHORIZATION, format!("Token {t}")),
                None => req,
            }
        };
        let download = HttpDownload::new(format!("ModelScope download {}", f.path), request);
        // A large file with a listed sha256 is read over several connections.
        if let Some(pack) = super::download_ranged_to_pack_file(
            target,
            "ms",
            "ModelScope",
            &f.path,
            f.size,
            f.sha256.as_deref(),
            request,
        )
        .await
        {
            return Ok(pack);
        }
        super::download_to_pack_file(target, "ms", "ModelScope", &f.path, f.size, |offset| {
            download.open(offset)
        })
        .await
    })
    .await?;

    super::pack_as_model_pack(
        target,
        reference,
        &format!("{owner}/{repo}"),
        packed,
        format!("no model files found in ModelScope repo {owner}/{repo}"),
    )
}

/// `token`, but only for an HTTPS endpoint: a `MODELSCOPE_ENDPOINT`
/// override pointed at plain HTTP would otherwise put the bearer token
/// on the wire in cleartext. Anonymous access to such an endpoint still
/// works, so this warns rather than failing.
fn token_for(endpoint: &str, token: Option<String>) -> Option<String> {
    let token = token.filter(|t| !t.is_empty())?;
    if !endpoint.starts_with("https://") {
        eprintln!(
            "[llmman] warning: MODELSCOPE_ENDPOINT is not HTTPS; \
             continuing anonymously rather than sending MODELSCOPE_API_TOKEN in cleartext"
        );
        return None;
    }
    Some(token)
}

/// Splits `owner/repo[:revision]`. A `:` only starts a revision when it
/// comes after the last `/`, so a revision that itself contains a slash
/// can't be mistaken for one.
fn parse_ref(ms_ref: &str) -> Result<(&str, &str, &str)> {
    let (owner, repo_rev) = ms_ref.split_once('/').with_context(|| {
        format!("invalid ModelScope ref {ms_ref:?}: expected owner/repo[:revision]")
    })?;
    if owner.is_empty() || repo_rev.is_empty() {
        anyhow::bail!("invalid ModelScope ref {ms_ref:?}: expected owner/repo[:revision]");
    }
    Ok(match repo_rev.rsplit_once(':') {
        Some((repo, rev)) if !repo.is_empty() && !rev.is_empty() => (owner, repo, rev),
        _ => (owner, repo_rev, "master"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test for the bug this port inherited and fixed:
    /// ModelScope labels files `"blob"`, not `"file"`, so filtering on
    /// `"file"` dropped every entry in the repository.
    #[test]
    fn listing_entries_are_files_unless_they_are_trees() {
        let listing: MsListing = serde_json::from_str(
            r#"{"Code":200,"Data":{"Files":[
                 {"Path":"config.json","Size":659,"Type":"blob"},
                 {"Path":"coreml","Size":0,"Type":"tree"}
               ]}}"#,
        )
        .unwrap();
        let files = &listing.data.files;
        assert!(!files[0].is_dir(), "a \"blob\" entry is a file to fetch");
        assert!(files[1].is_dir(), "a \"tree\" entry is a directory to skip");
        assert_eq!(files[0].size, 659);
    }

    #[test]
    fn parse_ref_defaults_the_revision_to_modelscopes_own_master() {
        assert_eq!(
            parse_ref("owner/repo").unwrap(),
            ("owner", "repo", "master")
        );
    }

    #[test]
    fn parse_ref_reads_an_explicit_revision() {
        assert_eq!(
            parse_ref("owner/repo:v1.2").unwrap(),
            ("owner", "repo", "v1.2")
        );
    }

    /// A plain-HTTP endpoint override must not receive the bearer
    /// token — the pull falls back to anonymous instead.
    #[test]
    fn token_for_only_trusts_an_https_endpoint() {
        let secret = || Some("secret".to_string());
        assert_eq!(
            token_for("https://modelscope.cn", secret()).as_deref(),
            Some("secret")
        );
        assert_eq!(token_for("http://127.0.0.1:8731", secret()), None);
        assert_eq!(token_for("https://modelscope.cn", None), None);
    }

    #[test]
    fn parse_ref_rejects_a_reference_with_no_owner_or_repo() {
        assert!(parse_ref("repo").is_err());
        assert!(parse_ref("owner/").is_err());
    }

    /// No download is answered until two run together; the already-stored file is never requested.
    #[tokio::test(flavor = "multi_thread")]
    async fn pull_runs_downloads_together_skips_stored_files_and_keeps_listing_order() {
        use axum::extract::Request;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let stored = oci::write_blob(dir.path(), "x", b"config already here").unwrap();
        let stored_hex = stored.digest.trim_start_matches("sha256:").to_string();

        let listing = serde_json::json!({"Code": 200, "Data": {"Files": [
            {"Path": "b.safetensors", "Size": 6, "Type": "blob"},
            {"Path": "config.json", "Size": 19, "Type": "blob", "Sha256": stored_hex.to_uppercase()},
            {"Path": "a.safetensors", "Size": 6, "Type": "blob"},
            {"Path": "c.safetensors", "Size": 6, "Type": "blob"},
            {"Path": "weights", "Size": 0, "Type": "tree"},
        ]}})
        .to_string();
        let asked = Arc::new(Mutex::new(Vec::<String>::new()));
        let (now, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let together = crate::testserver::Rendezvous::new(2);
        let (log, running, high) = (asked.clone(), now.clone(), peak.clone());
        let app = axum::Router::new().fallback(move |req: Request| {
            let (listing, log, running, high, together) = (
                listing.clone(),
                log.clone(),
                running.clone(),
                high.clone(),
                together.clone(),
            );
            async move {
                let path = req.uri().path().to_string();
                if path.ends_with("/repo/files") {
                    return listing.into_response();
                }
                log.lock().unwrap().push(path.clone());
                let n = running.fetch_add(1, Ordering::SeqCst) + 1;
                high.fetch_max(n, Ordering::SeqCst);
                together.meet().await;
                running.fetch_sub(1, Ordering::SeqCst);
                match path.rsplit('/').next().unwrap() {
                    "a.safetensors" => "aaaaaa".into_response(),
                    "b.safetensors" => "bbbbbb".into_response(),
                    "c.safetensors" => "cccccc".into_response(),
                    _ => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        std::env::set_var("MODELSCOPE_ENDPOINT", format!("http://{addr}"));

        crate::sources::pull("ms://o/r", dir.path(), "")
            .await
            .unwrap();

        let requested = asked.lock().unwrap().clone();
        assert_eq!(
            requested.len(),
            3,
            "{requested:?}: config.json was already stored"
        );
        assert!(requested.iter().all(|p| !p.ends_with("config.json")));
        assert!(
            peak.load(Ordering::SeqCst) >= 2,
            "downloads should overlap by default"
        );
        let top = oci::read_manifest_ref(dir.path(), "ms://o/r").unwrap();
        let manifest: oci::Manifest =
            serde_json::from_slice(&oci::read_blob(dir.path(), &top.digest).unwrap()).unwrap();
        let paths: Vec<_> = manifest
            .layers
            .iter()
            .map(|l| l.annotation(oci::ANNOTATION_FILEPATH).unwrap().to_string())
            .collect();
        assert_eq!(
            paths,
            [
                "b.safetensors",
                "config.json",
                "a.safetensors",
                "c.safetensors"
            ],
            "layers follow the listing, not the order downloads finished in"
        );
        assert_eq!(manifest.layers[1].digest, stored.digest);
        assert_eq!(manifest.layers[1].size, 19);
    }

    #[test]
    fn a_listing_hash_that_is_not_a_sha256_never_names_a_stored_file() {
        let dir = tempfile::tempdir().unwrap();
        oci::ensure_layout(dir.path()).unwrap();
        let target = Target {
            layout_dir: dir.path(),
            progress_key: "",
            store_as: None,
        };
        let file = |sha: Option<&str>| MsFile {
            path: "f".into(),
            size: 3,
            kind: "blob".into(),
            sha256: sha.map(str::to_string),
        };
        let stored = oci::write_blob(dir.path(), "x", b"abc").unwrap();
        let hex = stored.digest.trim_start_matches("sha256:").to_string();
        assert!(file(Some(&hex)).is_stored(&target));
        assert!(!file(None).is_stored(&target));
        // A git sha1, a path, and the right hash with the wrong size.
        assert!(!file(Some(&"a".repeat(40))).is_stored(&target));
        assert!(!file(Some("../../etc/passwd")).is_stored(&target));
        let mut wrong_size = file(Some(&hex));
        wrong_size.size = 4;
        assert!(!wrong_size.is_stored(&target));
    }
}
