//! The Hugging Face Hub API over the ModelPack store, as `huggingface_hub` calls it. Model
//! repositories only. A Xet upload is staged by `super::xet` and ingested at commit; downloads are plain HTTP.

// The helpers that authorise a request return the finished error response as their `Err`.
#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, Response};
use base64::Engine as _;
use bytes::Bytes;
use serde_json::{json, Value};

use super::auth::{Access, AuthFailure, Principal};
use super::hf_store::{git_oid_of_bytes, lfs_pointer, RepoMeta};
use super::hf_view::{commit_sha, files_of, is_lfs, is_lossless, parents_of, FileEntry, Revision};
use super::http::{
    empty, header_str, hv, json_response, pump, read_limited, serve_file, ResponseExt,
};
use super::names::{self, Reference};
use super::oci_api::{host_of, scheme_of};
use super::registry::{Hub, OciError, Protocol, PublishCtx, MT_OCI_MANIFEST};
use super::server::AppState;
use super::store::{digest_hex, sha256_digest, Staged};

const PAGE: usize = 1000;
const API_MARKERS: &[&str] = &[
    "revision",
    "tree",
    "paths-info",
    "refs",
    "branch",
    "tag",
    "settings",
    "preupload",
    "commit",
    "signatures",
    "xet-write-token",
    "xet-read-token",
    "security",
    "lfs-files",
    "commits",
];

fn pct(s: &str) -> String {
    percent_decode(s)
}

fn percent_decode(s: &str) -> String {
    url::form_urlencoded::parse(format!("x={}", s.replace('+', "%2B")).as_bytes())
        .next()
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default()
}

fn hf_error(status: u16, code: Option<&str>, message: &str) -> Response<Body> {
    let mut r = json_response(status, &json!({ "error": message }))
        .with("x-error-message", &message.replace(['\n', '\r'], " "));
    if let Some(c) = code {
        r = r.with("x-error-code", c);
    }
    r
}

fn repo_not_found() -> Response<Body> {
    hf_error(404, Some("RepoNotFound"), "Repository not found")
}

fn rev_not_found(rev: &str) -> Response<Body> {
    hf_error(
        404,
        Some("RevisionNotFound"),
        &format!("Invalid rev id: {rev}"),
    )
}

fn oci_to_hf(e: &OciError) -> Response<Body> {
    let status = match e.code {
        "DENIED" => 403,
        "MANIFEST_BLOB_UNKNOWN" => 400,
        _ => e.status,
    };
    hf_error(status, None, &e.message)
}

/// `2026-01-02T03:04:05.678Z`, the one date form the client parses.
fn hf_time(rfc3339: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(rfc3339)
        .map(|t| t.with_timezone(&chrono::Utc))
        .unwrap_or_else(|_| chrono::Utc::now())
        .format("%Y-%m-%dT%H:%M:%S%.3fZ")
        .to_string()
}

fn query_param(q: &str, key: &str) -> Option<String> {
    url::form_urlencoded::parse(q.as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

fn truthy(q: &str, key: &str) -> bool {
    query_param(q, key).is_some_and(|v| matches!(v.as_str(), "true" | "1" | "yes"))
}

fn lowercase_repo(id: &str) -> Option<String> {
    let lower = id.to_ascii_lowercase();
    names::valid_repo(&lower).then_some(lower)
}

/// The OCI repository name for a Hugging Face repo id. `owner/name` also names
/// `hf.co/owner/name` when only that exists, which is where `llmman pull hf.co/owner/name` keeps it.
fn oci_repo(hub: &Hub, id: &str) -> Option<String> {
    let lower = lowercase_repo(id)?;
    let pulled = ["hf.co", lower.as_str()].join("/");
    Some(if !hub.repos.exists(&lower) && hub.repos.exists(&pulled) {
        pulled
    } else {
        lower
    })
}

fn auth(
    state: &AppState,
    headers: &HeaderMap,
    repo: Option<&str>,
    need: Access,
) -> Result<Principal, Response<Body>> {
    let a = header_str(headers, "authorization");
    let res = match repo {
        Some(r) => state.hub.auth.authorize(a, r, need),
        None => state.hub.auth.authenticate(a),
    };
    res.map_err(|e| match e {
        AuthFailure::Unauthenticated => {
            hf_error(401, None, "Invalid credentials in Authorization header")
                .with("www-authenticate", "Bearer realm=\"llmman-hub\"")
        }
        AuthFailure::Forbidden => hf_error(
            403,
            None,
            "You don't have the rights to access this repository",
        ),
    })
}

fn base_url(state: &AppState, headers: &HeaderMap) -> String {
    format!("{}://{}", scheme_of(state, headers), host_of(headers))
}

#[derive(Debug)]
enum Route {
    Whoami,
    Nothing,
    ValidateYaml,
    Create,
    Delete,
    Move,
    List,
    Model(String, Api),
    Resolve {
        repo: String,
        rev: String,
        path: String,
    },
    LfsBatch(String),
}

#[derive(Debug)]
enum Api {
    Info,
    Revision(String),
    Tree(String, String),
    PathsInfo(String),
    Refs,
    Branch(String),
    TagCreate(String),
    TagDelete(String),
    Settings,
    Preupload(String),
    Commit(String),
    XetToken,
    Signatures(String),
    Unsupported,
}

impl Api {
    /// Whether the route changes the repository, whatever the HTTP method.
    fn mutates(&self) -> bool {
        matches!(
            self,
            Api::Branch(_)
                | Api::TagCreate(_)
                | Api::TagDelete(_)
                | Api::Settings
                | Api::Preupload(_)
                | Api::XetToken
                | Api::Commit(_)
        )
    }
}

fn route(path: &str, method: &Method) -> Option<Route> {
    match path {
        "/api/whoami-v2" | "/api/whoami" => return Some(Route::Whoami),
        "/api/agent-harnesses" => return Some(Route::Nothing),
        "/api/validate-yaml" => return Some(Route::ValidateYaml),
        "/api/repos/create" => return Some(Route::Create),
        "/api/repos/delete" => return Some(Route::Delete),
        "/api/repos/move" => return Some(Route::Move),
        "/api/models" | "/api/models/" => return Some(Route::List),
        _ => {}
    }
    let segs: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    if segs.len() >= 3 && segs[0] == "api" && segs[1] == "models" {
        let rest = &segs[2..];
        let i = (1..=2.min(rest.len()))
            .find(|i| rest.get(*i).is_some_and(|s| API_MARKERS.contains(s)))
            .unwrap_or(rest.len());
        let (repo_segs, tail) = rest.split_at(i.min(2).min(rest.len()));
        if repo_segs.len() > 2 {
            return None;
        }
        let repo = repo_segs
            .iter()
            .map(|s| pct(s))
            .collect::<Vec<_>>()
            .join("/");
        let tail: Vec<String> = tail.iter().map(|s| pct(s)).collect();
        let api = match tail
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice()
        {
            [] => Api::Info,
            ["revision", rev] => Api::Revision((*rev).to_string()),
            ["tree", rev] => Api::Tree((*rev).to_string(), String::new()),
            ["tree", rev, p @ ..] => Api::Tree((*rev).to_string(), p.join("/")),
            ["paths-info", rev] => Api::PathsInfo((*rev).to_string()),
            ["refs"] => Api::Refs,
            ["branch", b @ ..] if !b.is_empty() => Api::Branch(b.join("/")),
            ["tag", t @ ..] if !t.is_empty() => {
                if *method == Method::DELETE {
                    Api::TagDelete(t.join("/"))
                } else {
                    Api::TagCreate(t.join("/"))
                }
            }
            ["settings"] => Api::Settings,
            ["preupload", rev] => Api::Preupload((*rev).to_string()),
            ["xet-write-token", _] => Api::XetToken,
            ["commit", rev] => Api::Commit((*rev).to_string()),
            ["signatures", rev] => Api::Signatures((*rev).to_string()),
            _ => Api::Unsupported,
        };
        return Some(Route::Model(repo, api));
    }
    if segs
        .first()
        .is_some_and(|s| matches!(*s, "api" | "datasets" | "spaces"))
    {
        return None;
    }
    // {repo}.git/info/lfs/objects/batch
    if let Some(i) = segs.iter().position(|s| s.ends_with(".git")) {
        if i <= 1 && segs.len() == i + 5 && segs[i + 1..] == ["info", "lfs", "objects", "batch"] {
            let mut r: Vec<String> = segs[..=i].iter().map(|s| pct(s)).collect();
            if let Some(last) = r.last_mut() {
                *last = last.trim_end_matches(".git").to_string();
            }
            return Some(Route::LfsBatch(r.join("/")));
        }
    }
    // {repo}/resolve/{rev}/{path...}
    if let Some(i) = segs.iter().position(|s| *s == "resolve") {
        if (1..=2).contains(&i) && segs.len() >= i + 3 {
            let repo = segs[..i]
                .iter()
                .map(|s| pct(s))
                .collect::<Vec<_>>()
                .join("/");
            let rev = pct(segs[i + 1]);
            let path = segs[i + 2..]
                .iter()
                .map(|s| pct(s))
                .collect::<Vec<_>>()
                .join("/");
            return Some(Route::Resolve { repo, rev, path });
        }
    }
    None
}

pub async fn handle(State(state): State<Arc<AppState>>, req: Request) -> Response<Body> {
    let start = std::time::Instant::now();
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let query = parts.uri.query().unwrap_or("").to_string();
    let res = match route(&path, &parts.method) {
        None => hf_error(404, None, "Not Found"),
        Some(r) => {
            let label = match &r {
                Route::Whoami => "whoami",
                Route::Nothing => "other",
                Route::ValidateYaml => "validate_yaml",
                Route::Create | Route::Delete | Route::Move => "repos",
                Route::List => "list",
                Route::Model(_, Api::Commit(_)) => "commit",
                Route::Model(_, Api::Preupload(_)) => "preupload",
                Route::Model(_, Api::Tree(..)) => "tree",
                Route::Model(..) => "model",
                Route::Resolve { .. } => "resolve",
                Route::LfsBatch(_) => "lfs_batch",
            };
            let res = run(
                &state,
                r,
                parts.method.clone(),
                parts.headers.clone(),
                query,
                body,
            )
            .await;
            state
                .hub
                .metrics
                .request("hf", label, res.status().as_u16(), start.elapsed());
            return res;
        }
    };
    state
        .hub
        .metrics
        .request("hf", "unknown", res.status().as_u16(), start.elapsed());
    res
}

async fn run(
    state: &Arc<AppState>,
    route: Route,
    method: Method,
    headers: HeaderMap,
    query: String,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    match route {
        Route::Nothing => hf_error(404, None, "not found"),
        Route::Whoami => {
            let p = match auth(state, &headers, None, Access::Read) {
                Ok(p) => p,
                Err(r) => return r,
            };
            json_response(
                200,
                &json!({
                    "type": "user", "id": names::new_id(), "name": p.name, "fullname": p.name, "email": null,
                    "emailVerified": true, "canPay": false, "isPro": false, "avatarUrl": "", "orgs": [],
                    "auth": { "type": "access_token", "accessToken": { "displayName": p.name, "role": if p.admin { "write" } else { "read" } } },
                }),
            )
        }
        Route::ValidateYaml => json_response(200, &json!({ "errors": [], "warnings": [] })),
        Route::List => {
            let p = match auth(state, &headers, None, Access::Read) {
                Ok(p) => p,
                Err(r) => return r,
            };
            let mut out = Vec::new();
            for r in hub.repos.names() {
                if p.allows(&r, Access::Read) && !hub.hf_hidden(&r) {
                    let id = hub.hf.meta(&r).map_or(r.clone(), |m| m.id);
                    out.push(json!({ "id": id, "modelId": id, "private": false }));
                }
            }
            json_response(200, &Value::Array(out))
        }
        Route::Create => repo_create(state, &headers, body).await,
        Route::Delete => repo_delete(state, &headers, body).await,
        Route::Move => repo_move(state, &headers, body).await,
        Route::LfsBatch(id) => lfs_batch(state, &headers, &id, body).await,
        Route::Resolve { repo, rev, path } => {
            resolve(state, &method, &headers, &repo, &rev, &path).await
        }
        Route::Model(id, api) => {
            let Some(repo) = oci_repo(&state.hub, &id) else {
                return repo_not_found();
            };
            model(state, &method, &headers, &query, id, repo, api, body).await
        }
    }
}

async fn read_json(state: &AppState, body: Body) -> Result<Value, Response<Body>> {
    let bytes = read_limited(body, 16 << 20, state.limits.body_idle)
        .await
        .map_err(|_| hf_error(400, None, "could not read the request body"))?;
    if bytes.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(&bytes).map_err(|_| hf_error(400, None, "the request body is not JSON"))
}

const RESERVED_NAMES: &[&str] = API_MARKERS;

async fn repo_create(state: &Arc<AppState>, headers: &HeaderMap, body: Body) -> Response<Body> {
    let hub = &state.hub;
    let v = match read_json(state, body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let principal = match auth(state, headers, None, Access::Write) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if v["type"].as_str().is_some_and(|t| t != "model") {
        return hf_error(
            400,
            None,
            "this hub serves model repositories only (no datasets or spaces)",
        );
    }
    let name = v["name"].as_str().unwrap_or("");
    let owner = v["organization"]
        .as_str()
        .filter(|o| !o.is_empty())
        .unwrap_or(&principal.name)
        .to_string();
    let id = if name.contains('/') {
        name.to_string()
    } else {
        format!("{owner}/{name}")
    };
    let Some(repo) = oci_repo(&state.hub, &id) else {
        return hf_error(400, None, "repository names must be lowercase-able OCI names: letters, digits, `.`, `_` and `-` separated by single separators");
    };
    if RESERVED_NAMES.contains(&repo.rsplit('/').next().unwrap_or("")) {
        return hf_error(400, None, "that repository name collides with an API path");
    }
    if let Err(r) = auth(state, headers, Some(&repo), Access::Write) {
        return r;
    }
    let url = format!("{}/{id}", base_url(state, headers));
    if hub.repos.exists(&repo) && !hub.tag_digests(&repo).is_empty() {
        return json_response(
            409,
            &json!({ "error": "You already created this model repo", "url": url }),
        );
    }
    let h = hub.clone();
    let (r2, id2, who, host) = (
        repo.clone(),
        id.clone(),
        principal.name.clone(),
        host_of(headers),
    );
    let private = v["visibility"] == "private" || v["private"] == true;
    let res = tokio::task::spawn_blocking(move || -> Result<(), OciError> {
        h.repos.ensure(&r2);
        h.hf
            .save_meta(
                &r2,
                &RepoMeta {
                    id: id2.clone(),
                    created: chrono::Utc::now().to_rfc3339(),
                    private,
                    gated: false,
                    tags: vec![],
                    branches: vec![],
                },
            )
            .map_err(OciError::internal)?;
        let content = b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n*.gguf filter=lfs diff=lfs merge=lfs -text\n*.bin filter=lfs diff=lfs merge=lfs -text\n";
        let blob = h.store.put_small(content)?;
        h.link_blob(&r2, digest_hex(&blob.digest).unwrap())?;
        let mut files = BTreeMap::new();
        files.insert(
            ".gitattributes".to_string(),
            FileEntry { path: ".gitattributes".into(), size: blob.size, sha256: digest_hex(&blob.digest).unwrap().into(), media_type: String::new() },
        );
        publish_revision(&h, &r2, &id2, "main", &files, None, "initial commit", &who, &host).map(|_| ())
    })
    .await;
    match res {
        Ok(Ok(())) => json_response(200, &json!({ "url": url, "name": id, "id": id })),
        Ok(Err(e)) => oci_to_hf(&e),
        Err(e) => hf_error(500, None, &e.to_string()),
    }
}

/// Builds and publishes a revision of `files` to the branch `branch`; returns the commit sha.
#[allow(clippy::too_many_arguments)]
fn publish_revision(
    hub: &Arc<Hub>,
    repo: &str,
    id: &str,
    branch: &str,
    files: &BTreeMap<String, FileEntry>,
    parent: Option<&Revision>,
    message: &str,
    author: &str,
    host: &str,
) -> Result<(String, bool), OciError> {
    let (_cfg, manifest) = hub
        .hf_build_manifest(repo, id, files, parent, message, author)
        .map_err(OciError::internal)?;
    let ctx = PublishCtx {
        host,
        principal: author,
        protocol: Protocol::Hf,
    };
    let published = hub.put_manifest(
        repo,
        &Reference::Tag(branch),
        Bytes::from(manifest),
        Some(MT_OCI_MANIFEST),
        &ctx,
    )?;
    Ok((commit_sha(&published.digest), published.quarantined))
}

async fn repo_delete(state: &Arc<AppState>, headers: &HeaderMap, body: Body) -> Response<Body> {
    let v = match read_json(state, body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let id = format!(
        "{}{}",
        v["organization"]
            .as_str()
            .map(|o| format!("{o}/"))
            .unwrap_or_default(),
        v["name"].as_str().unwrap_or("")
    );
    let Some(repo) = oci_repo(&state.hub, &id) else {
        return repo_not_found();
    };
    if let Err(r) = auth(state, headers, Some(&repo), Access::Write) {
        return r;
    }
    if !state.hub.repos.exists(&repo) {
        return repo_not_found();
    }
    let h = state.hub.clone();
    match tokio::task::spawn_blocking(move || h.delete_repo(&repo)).await {
        Ok(Ok(())) => {
            state.hub.schedule_gc();
            empty(200)
        }
        Ok(Err(e)) => {
            // A partial delete may still have removed references.
            state.hub.schedule_gc();
            oci_to_hf(&e)
        }
        Err(e) => hf_error(500, None, &e.to_string()),
    }
}

async fn repo_move(state: &Arc<AppState>, headers: &HeaderMap, body: Body) -> Response<Body> {
    let v = match read_json(state, body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (Some(from), Some(to)) = (
        v["fromRepo"]
            .as_str()
            .and_then(|id| oci_repo(&state.hub, id)),
        v["toRepo"].as_str().and_then(|id| oci_repo(&state.hub, id)),
    ) else {
        return hf_error(400, None, "fromRepo and toRepo are required");
    };
    if RESERVED_NAMES.contains(&to.rsplit('/').next().unwrap_or("")) {
        return hf_error(400, None, "that repository name collides with an API path");
    }
    for r in [&from, &to] {
        if let Err(resp) = auth(state, headers, Some(r), Access::Write) {
            return resp;
        }
    }
    if !state.hub.repos.exists(&from) {
        return repo_not_found();
    }
    let h = state.hub.clone();
    let new_id = v["toRepo"].as_str().unwrap_or("").to_string();
    match tokio::task::spawn_blocking(move || {
        h.rename_repo(&from, &to)?;
        if let Some(mut m) = h.hf.meta(&to) {
            m.id = new_id;
            let _ = h.hf.save_meta(&to, &m);
        }
        Ok::<_, OciError>(())
    })
    .await
    {
        Ok(Ok(())) => empty(200),
        Ok(Err(e)) => oci_to_hf(&e),
        Err(e) => hf_error(500, None, &e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn model(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    query: &str,
    id: String,
    repo: String,
    api: Api,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    let reads = matches!(*method, Method::GET | Method::HEAD) || matches!(api, Api::PathsInfo(_));
    let need = if reads && !api.mutates() {
        Access::Read
    } else {
        Access::Write
    };
    let principal = match auth(state, headers, Some(&repo), need) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if !hub.repos.exists(&repo)
        || hub.tag_digests(&repo).is_empty() && !matches!(api, Api::Settings)
    {
        return repo_not_found();
    }
    if !matches!(api, Api::Settings) && hub.hf_hidden(&repo) {
        return hf_error(
            404,
            Some("RepoNotFound"),
            "Repository not found: this repository holds container images, which the OCI API serves (/v2/)",
        );
    }
    let display = hub.hf.meta(&repo).map_or(id.clone(), |m| m.id);
    let base = base_url(state, headers);
    let h = hub.clone();
    let host = host_of(headers);
    match api {
        Api::Unsupported => hf_error(404, None, "this endpoint is not implemented by llmman-hub"),
        Api::Info | Api::Revision(_) => {
            let rev = match &api {
                Api::Revision(r) => r.clone(),
                _ => "main".into(),
            };
            let q = query.to_string();
            let res = tokio::task::spawn_blocking(move || {
                let Some(r) = h.hf_revision(&repo, &rev) else {
                    return rev_not_found(&rev);
                };
                json_response(200, &model_json(&h, &repo, &display, &r, &q, &host))
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::Tree(rev, path) => {
            let (q, base2) = (query.to_string(), base.clone());
            // The next-page link names the repository as the client did, not its stored name.
            let res =
                tokio::task::spawn_blocking(move || tree(&h, &repo, &id, &rev, &path, &q, &base2))
                    .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::PathsInfo(rev) => {
            let bytes = match read_limited(body, 8 << 20, state.limits.body_idle).await {
                Ok(b) => b,
                Err(_) => return hf_error(400, None, "could not read the request body"),
            };
            let paths: Vec<String> = url::form_urlencoded::parse(&bytes)
                .filter(|(k, _)| k == "paths")
                .map(|(_, v)| v.into_owned())
                .collect();
            let expand =
                url::form_urlencoded::parse(&bytes).any(|(k, v)| k == "expand" && v == "true");
            let res = tokio::task::spawn_blocking(move || {
                let Some(r) = h.hf_revision(&repo, &rev) else {
                    return rev_not_found(&rev);
                };
                let files = files_of(&r.info);
                let by_path: std::collections::HashMap<&str, &FileEntry> =
                    files.iter().map(|f| (f.path.as_str(), f)).collect();
                let dirs: std::collections::HashSet<&str> = files
                    .iter()
                    .flat_map(|f| f.path.match_indices('/').map(|(i, _)| &f.path[..i]))
                    .collect();
                let mut out = Vec::new();
                for p in paths {
                    let p = p.trim_matches('/');
                    if let Some(f) = by_path.get(p) {
                        out.push(file_json(&h, f, expand, &r.sha));
                    } else if dirs.contains(p) {
                        out.push(dir_json(p, &r.sha));
                    }
                }
                json_response(200, &Value::Array(out))
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::Refs => {
            let res = tokio::task::spawn_blocking(move || {
                let (b, t) = h.hf_refs(&repo);
                let j = |kind: &str, v: Vec<(String, Revision)>| -> Vec<Value> {
                    v.into_iter().map(|(n, r)| json!({ "name": n, "ref": format!("refs/{kind}/{n}"), "targetCommit": r.sha })).collect()
                };
                json_response(200, &json!({ "branches": j("heads", b), "converts": [], "tags": j("tags", t), "pullRequests": [] }))
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::Branch(name) => branch(state, method, &repo, &name, body, h).await,
        Api::TagCreate(rev) => {
            let v = match read_json(state, body).await {
                Ok(v) => v,
                Err(r) => return r,
            };
            let Some(tag) = v["tag"].as_str().map(str::to_string) else {
                return hf_error(400, None, "tag is required");
            };
            let res = tokio::task::spawn_blocking(move || {
                if !branch_name_ok(&tag) {
                    return hf_error(400, None, "invalid tag name");
                }
                let _publishing = h.publication.read().unwrap_or_else(|e| e.into_inner());
                let Some(r) = h.hf_revision(&repo, &rev) else {
                    return rev_not_found(&rev);
                };
                if h.resolve_tag(&repo, &tag).is_some() {
                    return hf_error(409, None, "tag already exists");
                }
                let desc = Descriptor_of(&r);
                if let Err(e) = h.store.oci.tag_durable(desc, &h.tag_ref(&repo, &tag)) {
                    return hf_error(500, None, &e.to_string());
                }
                let mut meta = h.hf.meta(&repo).unwrap_or_else(|| default_meta(&repo));
                meta.tags.push(tag.clone());
                if let Err(e) = h.hf.save_meta(&repo, &meta) {
                    let _ = h.store.oci.remove_exact(&h.tag_ref(&repo, &tag));
                    return hf_error(500, None, &e.to_string());
                }
                h.reload_repo(&repo);
                empty(200)
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::TagDelete(tag) => {
            let res = tokio::task::spawn_blocking(move || {
                let _publishing = h.publication.read().unwrap_or_else(|e| e.into_inner());
                let mut meta = h.hf.meta(&repo).unwrap_or_else(|| default_meta(&repo));
                if !meta.tags.contains(&tag) {
                    return hf_error(404, Some("RevisionNotFound"), "tag not found");
                }
                meta.tags.retain(|t| t != &tag);
                h.cancel_pending(&repo, &format!("tag-{tag}"));
                if let Err(e) = h.store.oci.remove_exact(&h.tag_ref(&repo, &tag)) {
                    return hf_error(500, None, &e.to_string());
                }
                // The reference is gone even if saving the sidecar meta fails.
                h.schedule_gc();
                let saved = h.hf.save_meta(&repo, &meta);
                h.reload_repo(&repo);
                match saved {
                    Ok(()) => empty(200),
                    Err(e) => hf_error(500, None, &e.to_string()),
                }
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::Settings => {
            let v = match read_json(state, body).await {
                Ok(v) => v,
                Err(r) => return r,
            };
            let mut meta = h.hf.meta(&repo).unwrap_or_else(|| default_meta(&repo));
            if let Some(vis) = v["visibility"].as_str() {
                meta.private = vis == "private";
            }
            if let Some(p) = v["private"].as_bool() {
                meta.private = p;
            }
            if !v["gated"].is_null() {
                meta.gated = v["gated"] != false;
            }
            match h.hf.save_meta(&repo, &meta) {
                Ok(()) => empty(200),
                Err(e) => hf_error(500, None, &e.to_string()),
            }
        }
        Api::Preupload(rev) => {
            let v = match read_json(state, body).await {
                Ok(v) => v,
                Err(r) => return r,
            };
            let res = tokio::task::spawn_blocking(move || {
                let Some(r) = h.hf_revision(&repo, &rev) else { return rev_not_found(&rev) };
                let existing: BTreeMap<String, FileEntry> = files_of(&r.info).into_iter().map(|f| (f.path.clone(), f)).collect();
                let mut out = Vec::new();
                for f in v["files"].as_array().into_iter().flatten() {
                    let path = f["path"].as_str().unwrap_or("");
                    let size = f["size"].as_u64().unwrap_or(0);
                    let lfs = is_lfs(path, size);
                    let mut e = json!({ "path": path, "uploadMode": if lfs { "lfs" } else { "regular" }, "shouldIgnore": false });
                    if let Some(old) = existing.get(path) {
                        if old.lfs() == lfs {
                            e["oid"] = json!(if lfs { old.sha256.clone() } else { git_oid(&h, old) });
                        }
                    }
                    out.push(e);
                }
                json_response(200, &json!({ "files": out, "commitOid": r.sha }))
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
        Api::XetToken => {
            let cas = match h.xet_cas().await {
                Ok(c) => c,
                Err(e) => {
                    return hf_error(
                        500,
                        None,
                        &format!("the Xet staging area did not start: {e}"),
                    )
                }
            };
            let (token, exp) = super::xet::issue_token(&h, &repo);
            let cas_url = format!("{base}/xet-cas/{}", cas.epoch());
            json_response(
                200,
                &json!({ "accessToken": token, "exp": exp, "casUrl": cas_url }),
            )
            .with("x-xet-cas-url", &cas_url)
            .with("x-xet-access-token", &token)
            .with("x-xet-token-expiration", &exp.to_string())
        }
        Api::Commit(rev) => {
            if truthy(query, "create_pr") {
                return hf_error(400, None, "pull requests are not supported by llmman-hub");
            }
            commit(state, &principal, &repo, &display, &rev, &base, &host, body).await
        }
        Api::Signatures(rev) => {
            let res = tokio::task::spawn_blocking(move || {
                let Some(r) = h.hf_revision(&repo, &rev) else {
                    return rev_not_found(&rev);
                };
                let sigs = h.signatures(&repo, &r.digest, &host);
                json_response(
                    200,
                    &json!({
                        "revision": r.sha, "manifestDigest": r.digest, "signed": !sigs.is_empty(),
                        "verified": sigs.iter().any(|s| s.verified), "signatures": sigs,
                        "signatureTag": super::sign::signature_tag(&r.digest),
                    }),
                )
            })
            .await;
            res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
        }
    }
}

#[allow(non_snake_case)]
fn Descriptor_of(r: &Revision) -> crate::storage::oci::Descriptor {
    crate::storage::oci::Descriptor {
        media_type: r.info.media_type.clone(),
        digest: r.digest.clone(),
        size: r.info.size,
        annotations: None,
    }
}

fn default_meta(repo: &str) -> RepoMeta {
    RepoMeta {
        id: repo.to_string(),
        created: chrono::Utc::now().to_rfc3339(),
        private: false,
        gated: false,
        tags: vec![],
        branches: vec![],
    }
}

async fn branch(
    state: &Arc<AppState>,
    method: &Method,
    repo: &str,
    name: &str,
    body: Body,
    h: Arc<Hub>,
) -> Response<Body> {
    let repo = repo.to_string();
    let name = name.to_string();
    if *method == Method::DELETE {
        return tokio::task::spawn_blocking(move || {
            if name == "main" {
                return hf_error(403, None, "the main branch cannot be deleted");
            }
            if !branch_name_ok(&name) {
                return hf_error(400, None, "invalid branch name");
            }
            match h.remove_tag(&repo, &name) {
                Ok(true) => {
                    h.schedule_gc();
                    empty(200)
                }
                Ok(false) => hf_error(404, Some("RevisionNotFound"), "branch not found"),
                Err(e) => hf_error(500, None, &e.message),
            }
        })
        .await
        .unwrap_or_else(|e| hf_error(500, None, &e.to_string()));
    }
    let v = match read_json(state, body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let start = v["startingPoint"].as_str().unwrap_or("main").to_string();
    tokio::task::spawn_blocking(move || {
        if !branch_name_ok(&name) {
            return hf_error(
                400,
                None,
                "branch names are limited to OCI tag characters (no `/`)",
            );
        }
        if h.resolve_tag(&repo, &name).is_some() {
            return hf_error(409, None, "branch already exists");
        }
        let Some(r) = h.hf_revision(&repo, &start) else {
            return rev_not_found(&start);
        };
        match h
            .store
            .oci
            .tag_durable(Descriptor_of(&r), &h.tag_ref(&repo, &name))
        {
            Ok(()) => {
                h.reload_repo(&repo);
                empty(200)
            }
            Err(e) => hf_error(500, None, &e.to_string()),
        }
    })
    .await
    .unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
}

fn git_oid(hub: &Hub, f: &FileEntry) -> String {
    if f.lfs() {
        return git_oid_of_bytes(lfs_pointer(&f.sha256, f.size).as_bytes());
    }
    match hub.store.open_blob(&f.sha256) {
        Ok(mut file) => hub
            .hf
            .git_oid(&f.sha256, &mut file, f.size)
            .unwrap_or_else(|_| "0".repeat(40)),
        Err(_) => "0".repeat(40),
    }
}

fn file_json(hub: &Hub, f: &FileEntry, expand: bool, commit: &str) -> Value {
    let mut v = json!({ "type": "file", "oid": git_oid(hub, f), "size": f.size, "path": f.path });
    if f.lfs() {
        v["lfs"] = json!({ "oid": f.sha256, "size": f.size, "pointerSize": lfs_pointer(&f.sha256, f.size).len() });
    }
    if expand {
        v["lastCommit"] =
            json!({ "id": commit, "title": "", "date": hf_time(&chrono::Utc::now().to_rfc3339()) });
        v["securityFileStatus"] = security_file_status(hub, f);
    }
    v
}

fn dir_json(path: &str, commit: &str) -> Value {
    json!({ "type": "directory", "oid": git_oid_of_bytes(format!("tree {commit} {path}").as_bytes()), "size": 0, "path": path })
}

fn level_of(sev: crate::scan::Severity) -> &'static str {
    match sev {
        crate::scan::Severity::Critical | crate::scan::Severity::High => "unsafe",
        _ => "caution",
    }
}

fn security_file_status(hub: &Hub, f: &FileEntry) -> Value {
    let recs: Vec<super::scan::ScanRecord> = hub.scanner.lookup(&f.sha256);
    let worst = recs.iter().filter_map(|r| r.highest()).max();
    json!({
        "status": match worst { None => "safe", Some(s) => level_of(s) },
        "scanned": !recs.is_empty(),
        "findings": recs.iter().flat_map(|r| r.findings.iter().map(|x| json!({ "id": x.id, "severity": x.severity, "title": x.title }))).collect::<Vec<_>>(),
    })
}

fn model_json(
    hub: &Hub,
    repo: &str,
    display: &str,
    r: &Revision,
    query: &str,
    host: &str,
) -> Value {
    let files = files_of(&r.info);
    let blobs = truthy(query, "blobs");
    let siblings: Vec<Value> = files
        .iter()
        .map(|f| {
            let mut s = json!({ "rfilename": f.path });
            if blobs {
                s["size"] = json!(f.size);
                s["blobId"] = json!(git_oid(hub, f));
                if f.lfs() {
                    s["lfs"] = json!({ "sha256": f.sha256, "size": f.size, "pointerSize": lfs_pointer(&f.sha256, f.size).len() });
                }
            }
            s
        })
        .collect();
    let meta = hub.hf.meta(repo);
    let created = r
        .info
        .annotations
        .get("org.opencontainers.image.created")
        .cloned()
        .unwrap_or_else(|| chrono::Utc::now().to_rfc3339());
    let mut tags: Vec<String> = vec!["llmman-hub".into()];
    if files.iter().any(|f| f.path.ends_with(".safetensors")) {
        tags.push("safetensors".into());
    }
    if files
        .iter()
        .any(|f| f.path.to_ascii_lowercase().ends_with(".gguf"))
    {
        tags.push("gguf".into());
    }
    let sigs = hub.signatures(repo, &r.digest, host);
    let mut out = json!({
        "_id": r.sha, "id": display, "modelId": display, "author": display.split('/').next().unwrap_or(""),
        "sha": r.sha, "lastModified": hf_time(&created), "createdAt": hf_time(&meta.as_ref().map_or(created.clone(), |m| m.created.clone())),
        "private": meta.as_ref().is_some_and(|m| m.private), "disabled": false, "gated": meta.as_ref().is_some_and(|m| m.gated),
        "downloads": 0, "likes": 0, "tags": tags, "library_name": null, "pipeline_tag": null,
        "usedStorage": files.iter().map(|f| f.size).sum::<u64>(), "siblings": siblings,
        "manifestDigest": r.digest,
        "signatureStatus": { "signed": !sigs.is_empty(), "verified": sigs.iter().any(|s| s.verified), "signatures": sigs.len() },
    });
    if let Some(st) = safetensors_info(hub, &files) {
        out["safetensors"] = st;
    }
    if let Some(g) = gguf_info(hub, &files) {
        out["gguf"] = g;
    }
    if truthy(query, "securityStatus") {
        let mut issues = Vec::new();
        let mut done = true;
        for f in &files {
            let recs = hub.scanner.lookup(&f.sha256);
            if recs.is_empty() {
                done = done && !hub.scanner.policy.enabled;
            }
            for rec in recs {
                if let Some(worst) = rec.highest() {
                    let top = rec.findings.iter().find(|x| x.severity == worst).unwrap();
                    issues.push(json!({
                        "path": f.path, "level": level_of(worst), "type": "llmman-scan",
                        "message": format!("{}: {}", top.id, top.title),
                        "findings": rec.findings.iter().map(|x| x.id.clone()).collect::<Vec<_>>(),
                    }));
                }
            }
        }
        out["securityRepoStatus"] = json!({ "scansDone": done, "filesWithIssues": issues });
    }
    out
}

fn safetensors_info(hub: &Hub, files: &[FileEntry]) -> Option<Value> {
    let mut params: BTreeMap<String, u64> = BTreeMap::new();
    let mut total = 0u64;
    let mut any = false;
    for f in files
        .iter()
        .filter(|f| f.path.ends_with(".safetensors"))
        .take(64)
    {
        let file = hub.store.open_blob(&f.sha256).ok()?;
        let mut len = [0u8; 8];
        super::chunker::read_full_at(&file, &mut len, 0).ok()?;
        let n = u64::from_le_bytes(len);
        if n == 0 || n > 100 << 20 || n + 8 > f.size {
            continue;
        }
        let mut header = vec![0u8; n as usize];
        super::chunker::read_full_at(&file, &mut header, 8).ok()?;
        let v: Value = serde_json::from_slice(&header).ok()?;
        for (k, t) in v.as_object()? {
            if k == "__metadata__" {
                continue;
            }
            let count = t["shape"]
                .as_array()?
                .iter()
                .try_fold(1u64, |n, d| n.checked_mul(d.as_u64()?))?;
            let dtype = t["dtype"].as_str()?.to_string();
            let per_dtype = params.entry(dtype).or_default();
            *per_dtype = per_dtype.checked_add(count)?;
            total = total.checked_add(count)?;
            any = true;
        }
    }
    any.then(|| json!({ "parameters": params, "total": total }))
}

fn gguf_info(hub: &Hub, files: &[FileEntry]) -> Option<Value> {
    let f = files.iter().find(|f| {
        f.path.to_ascii_lowercase().ends_with(".gguf")
            && !f.path.to_ascii_lowercase().contains("mmproj")
    })?;
    let info = crate::gguf::read_info(&hub.store.blob_path(&f.sha256)).ok()?;
    Some(json!({
        "total": info.reported_parameter_count(),
        "architecture": info.architecture(),
        "context_length": info.context_length(),
    }))
}

fn tree(
    hub: &Arc<Hub>,
    repo: &str,
    display: &str,
    rev: &str,
    path: &str,
    query: &str,
    base: &str,
) -> Response<Body> {
    let Some(r) = hub.hf_revision(repo, rev) else {
        return rev_not_found(rev);
    };
    let recursive = truthy(query, "recursive");
    let expand = truthy(query, "expand");
    let path = path.trim_matches('/');
    let files = files_of(&r.info);
    let under: Vec<&FileEntry> = files
        .iter()
        .filter(|f| path.is_empty() || f.path.starts_with(&format!("{path}/")))
        .collect();
    if !path.is_empty() && under.is_empty() {
        // A path that is a file is listed as itself.
        if let Some(f) = files.iter().find(|f| f.path == path) {
            return json_response(200, &json!([file_json(hub, f, expand, &r.sha)]));
        }
        return hf_error(
            404,
            Some("EntryNotFound"),
            &format!("{path} does not exist on \"{rev}\""),
        )
        .with("x-repo-commit", &r.sha);
    }
    let mut entries: BTreeMap<String, Value> = BTreeMap::new();
    let mut dirs: BTreeSet<String> = BTreeSet::new();
    for f in under {
        let rel = if path.is_empty() {
            f.path.as_str()
        } else {
            &f.path[path.len() + 1..]
        };
        if recursive || !rel.contains('/') {
            entries.insert(f.path.clone(), file_json(hub, f, expand, &r.sha));
            if recursive {
                dirs.extend(
                    parents_of(&f.path)
                        .into_iter()
                        .filter(|d| path.is_empty() || d.len() > path.len()),
                );
            }
        } else {
            let first = rel.split('/').next().unwrap();
            dirs.insert(if path.is_empty() {
                first.to_string()
            } else {
                format!("{path}/{first}")
            });
        }
    }
    for d in dirs {
        entries
            .entry(d.clone())
            .or_insert_with(|| dir_json(&d, &r.sha));
    }
    let all: Vec<Value> = entries.into_values().collect();
    let limit = query_param(query, "limit")
        .and_then(|l| l.parse().ok())
        .unwrap_or(PAGE)
        .clamp(1, PAGE);
    let offset: usize = query_param(query, "offset")
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let page: Vec<Value> = all.iter().skip(offset).take(limit).cloned().collect();
    let mut resp = json_response(200, &Value::Array(page));
    if offset.saturating_add(limit) < all.len() {
        let enc = |s: &str| url::form_urlencoded::byte_serialize(s.as_bytes()).collect::<String>();
        let tail = if path.is_empty() {
            String::new()
        } else {
            format!(
                "/{}",
                path.split('/').map(enc).collect::<Vec<_>>().join("%2F")
            )
        };
        let next = format!(
            "{base}/api/models/{display}/tree/{}{tail}?recursive={recursive}&expand={expand}&limit={limit}&offset={}",
            enc(rev),
            offset + limit
        );
        resp = resp.with("link", &format!("<{next}>; rel=\"next\""));
    }
    resp
}

#[derive(Debug, Clone)]
enum Op {
    Put(FileEntry),
    Lfs {
        path: String,
        oid: String,
        size: Option<u64>,
    },
    Delete(String),
    DeleteDir(String),
}

type PartSink = Box<dyn FnMut(&[u8]) -> std::io::Result<()> + Send>;

/// A branch or tag name, not one of the registry's signature tags.
fn branch_name_ok(name: &str) -> bool {
    names::valid_tag(name) && super::sign::signed_digest(name).is_none()
}

const MAX_COMMIT_OPS: usize = 100_000;

#[derive(Default)]
struct CommitDraft {
    summary: String,
    parent: Option<String>,
    ops: Vec<Op>,
    error: Option<(u16, String)>,
    /// Bytes of paths and ids the operations keep in memory until the commit is applied.
    retained: usize,
}

/// A path longer than this is no path of a repository.
const MAX_COMMIT_PATH: usize = 4096;
/// What the operations of one commit may keep in memory (their file contents go to disk at once).
const MAX_COMMIT_DRAFT_BYTES: usize = 16 << 20;

impl CommitDraft {
    /// Keeps `bytes` of an operation's text, or records why the commit is refused.
    fn keep(&mut self, bytes: usize) -> bool {
        self.retained += bytes;
        if bytes > MAX_COMMIT_PATH {
            self.error = Some((400, "a path or id in the commit is too long".into()));
        } else if self.retained > MAX_COMMIT_DRAFT_BYTES {
            self.error = Some((413, "the commit names too much".into()));
        }
        self.error.is_none()
    }
}

#[allow(clippy::too_many_arguments)]
async fn commit(
    state: &Arc<AppState>,
    principal: &Principal,
    repo: &str,
    display: &str,
    rev: &str,
    base: &str,
    host: &str,
    body: Body,
) -> Response<Body> {
    let hub = state.hub.clone();
    if !branch_name_ok(rev) {
        return hf_error(
            400,
            None,
            "commits go to a branch (names limited to OCI tag characters)",
        );
    }
    let draft = Arc::new(std::sync::Mutex::new(CommitDraft::default()));
    let line_buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let max_line = state.limits.max_commit_line;
    let sink = {
        let (draft, line_buf, hub, repo) = (
            draft.clone(),
            line_buf.clone(),
            hub.clone(),
            repo.to_string(),
        );
        move |block: &[u8]| -> std::io::Result<()> {
            let mut buf = line_buf.lock().unwrap();
            buf.extend_from_slice(block);
            let mut start = 0;
            while let Some(len) = buf[start..].iter().position(|b| *b == b'\n') {
                if len as u64 > max_line {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::FileTooLarge,
                        "a commit line is larger than this hub accepts",
                    ));
                }
                apply_line(
                    &hub,
                    &repo,
                    &mut draft.lock().unwrap(),
                    &buf[start..start + len],
                );
                start += len + 1;
            }
            buf.drain(..start);
            if buf.len() as u64 > max_line {
                return Err(std::io::Error::other(
                    "a commit line is larger than this hub accepts",
                ));
            }
            Ok(())
        }
    };
    let pumped = pump(body, state.limits.body_idle, None, sink).await;
    if let Err(e) = pumped {
        return hf_error(e.status(), None, &e.message());
    }
    {
        let rest = std::mem::take(&mut *line_buf.lock().unwrap());
        if !rest.iter().all(|b| b.is_ascii_whitespace()) {
            apply_line(&hub, repo, &mut draft.lock().unwrap(), &rest);
        }
    }
    let draft = std::mem::take(&mut *draft.lock().unwrap());
    if let Some((status, msg)) = draft.error {
        return hf_error(
            status,
            if status == 404 {
                Some("EntryNotFound")
            } else {
                None
            },
            &msg,
        );
    }
    let (repo, display, rev, who, host, base) = (
        repo.to_string(),
        display.to_string(),
        rev.to_string(),
        principal.name.clone(),
        host.to_string(),
        base.to_string(),
    );
    let res = tokio::task::spawn_blocking(move || {
        let lock = hub.ref_lock(&repo, &rev);
        let _guard = lock.lock().unwrap();
        if hub.quarantined(&repo, &rev) {
            return hf_error(409, None, "a scan of this branch is still pending");
        }
        let parent = hub.hf_revision(&repo, &rev);
        if parent.is_none() && rev != "main" {
            return rev_not_found(&rev);
        }
        if parent.as_ref().is_some_and(|p| !is_lossless(&p.info)) {
            return hf_error(409, None, "this revision has layers that share a path: edit it through the OCI API");
        }
        if let (Some(want), Some(p)) = (&draft.parent, &parent) {
            if want != &p.sha {
                return hf_error(412, None, "the parent commit is not the head of the branch");
            }
        }
        let mut files: BTreeMap<String, FileEntry> = parent.as_ref().map(|p| files_of(&p.info).into_iter().map(|f| (f.path.clone(), f)).collect()).unwrap_or_default();
        let before = files.clone();
        for op in draft.ops {
            match op {
                Op::Put(f) => {
                    files.insert(f.path.clone(), f);
                }
                Op::Lfs { path, oid, size } => {
                    if !names::valid_file_path(&path) {
                        return hf_error(400, None, &format!("invalid path {path:?}"));
                    }
                    let mut have = hub.store.blob_size(&oid).filter(|_| hub.repos.blob_visible(&repo, &oid));
                    if have.is_none() {
                        match ingest_xet(&hub, &repo, &oid, size) {
                            Ok(true) => have = hub.store.blob_size(&oid),
                            Ok(false) => {}
                            Err(e) => {
                                let hint = if e.contains("not found") {
                                    " (the client left out data it holds from an earlier upload of the same bytes, which this hub no longer stages; remove its Xet cache, ~/.cache/huggingface/xet, and upload again)"
                                } else {
                                    ""
                                };
                                return hf_error(400, None, &format!("the Xet upload of {path} could not be stored: {e}{hint}"));
                            }
                        }
                    }
                    let Some(have) = have else {
                        return hf_error(400, None, &format!("LFS object {oid} for {path} was not uploaded to this repository"));
                    };
                    if size.is_some_and(|s| s != have) {
                        return hf_error(400, None, &format!("LFS object {oid} is {have} bytes, the commit says {}", size.unwrap()));
                    }
                    files.insert(path.clone(), FileEntry { path, size: have, sha256: oid, media_type: String::new() });
                }
                Op::Delete(p) => {
                    if files.remove(&p).is_none() {
                        return hf_error(404, Some("EntryNotFound"), &format!("A file with this name doesn't exist: {p}"));
                    }
                }
                Op::DeleteDir(d) => {
                    // The keys under `d/` are the range from "d/" to "d0" ('0' follows '/').
                    let d = d.trim_end_matches('/');
                    let doomed: Vec<String> = files
                        .range(format!("{d}/")..format!("{d}0"))
                        .map(|(k, _)| k.clone())
                        .collect();
                    for k in doomed {
                        files.remove(&k);
                    }
                }
            }
        }
        for path in files.keys() {
            if let Some(dir) = path.match_indices('/').find_map(|(i, _)| files.get(&path[..i]).map(|_| &path[..i])) {
                return hf_error(400, None, &format!("{dir} is a file and also a directory of {path}"));
            }
        }
        if let Some(p) = &parent {
            if files.len() == before.len() && files.iter().all(|(k, v)| before.get(k).is_some_and(|o| o.sha256 == v.sha256)) {
                let sha = p.sha.clone();
                return json_response(200, &json!({ "success": true, "commitOid": sha, "commitUrl": format!("{base}/{display}/commit/{sha}"), "hookOutput": "" }));
            }
        }
        match publish_revision(&hub, &repo, &display, &rev, &files, parent.as_ref(), &draft.summary, &who, &host) {
            Ok((sha, _q)) => json_response(
                200,
                &json!({ "success": true, "commitOid": sha, "commitUrl": format!("{base}/{display}/commit/{sha}"), "hookOutput": "" }),
            ),
            Err(e) => oci_to_hf(&e),
        }
    })
    .await;
    res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
}

fn apply_line(hub: &Arc<Hub>, repo: &str, draft: &mut CommitDraft, line: &[u8]) {
    if draft.error.is_some() || line.iter().all(|b| b.is_ascii_whitespace()) {
        return;
    }
    let Ok(v) = serde_json::from_slice::<Value>(line) else {
        draft.error = Some((400, "a commit line is not JSON".into()));
        return;
    };
    if draft.ops.len() >= MAX_COMMIT_OPS {
        draft.error = Some((413, "the commit has too many operations".into()));
        return;
    }
    let val = &v["value"];
    match v["key"].as_str().unwrap_or("") {
        "header" => {
            draft.summary = val["summary"].as_str().unwrap_or("").to_string();
            draft.parent = val["parentCommit"].as_str().map(str::to_string);
        }
        "file" => {
            let path = val["path"].as_str().unwrap_or("").to_string();
            if !names::valid_file_path(&path) || !draft.keep(path.len()) {
                draft
                    .error
                    .get_or_insert((400, format!("invalid path {path:?}")));
                return;
            }
            let Ok(data) = base64::engine::general_purpose::STANDARD
                .decode(val["content"].as_str().unwrap_or(""))
            else {
                draft.error = Some((400, format!("the content of {path} is not base64")));
                return;
            };
            match hub.store.put_small(&data) {
                Ok(info) => {
                    let hex = digest_hex(&info.digest).unwrap().to_string();
                    let _ = hub.link_blob(repo, &hex);
                    hub.record_ingest(Protocol::Hf, repo, &info.digest, info.size, info.existed);
                    draft.ops.push(Op::Put(FileEntry {
                        path,
                        size: info.size,
                        sha256: hex,
                        media_type: String::new(),
                    }));
                }
                Err(e) => draft.error = Some((500, e.to_string())),
            }
        }
        "lfsFile" => {
            let path = val["path"].as_str().unwrap_or("");
            let oid = val["oid"].as_str().unwrap_or("");
            if draft.keep(path.len() + oid.len()) {
                draft.ops.push(Op::Lfs {
                    path: path.to_string(),
                    oid: oid.to_string(),
                    size: val["size"].as_u64(),
                });
            }
        }
        "deletedFile" | "deletedFolder" => {
            let path = val["path"].as_str().unwrap_or("").trim_matches('/');
            if draft.keep(path.len()) {
                let path = path.to_string();
                draft.ops.push(if v["key"] == "deletedFile" {
                    Op::Delete(path)
                } else {
                    Op::DeleteDir(path)
                });
            }
        }
        other => draft.error = Some((400, format!("unknown commit operation {other:?}"))),
    }
}

async fn resolve(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    id: &str,
    rev: &str,
    path: &str,
) -> Response<Body> {
    let hub = state.hub.clone();
    let Some(repo) = oci_repo(&state.hub, id) else {
        return repo_not_found();
    };
    if let Err(r) = auth(state, headers, Some(&repo), Access::Read) {
        return r;
    }
    if !hub.repos.exists(&repo) {
        return repo_not_found();
    }
    let (rev, path) = (rev.to_string(), path.to_string());
    let headers = headers.clone();
    let head = *method == Method::HEAD;
    let h2 = hub.clone();
    let res = tokio::task::spawn_blocking(move || {
        let Some(r) = h2.hf_revision(&repo, &rev) else {
            return rev_not_found(&rev);
        };
        let files = files_of(&r.info);
        let Some(f) = files.into_iter().find(|f| f.path == path) else {
            return hf_error(
                404,
                Some("EntryNotFound"),
                &format!("Entry Not Found for url: {path}"),
            )
            .with("x-repo-commit", &r.sha);
        };
        let Ok(file) = h2.store.open_blob(&f.sha256) else {
            return hf_error(500, None, "the blob of this file is missing from the store")
                .with("x-repo-commit", &r.sha);
        };
        let etag = if f.lfs() {
            f.sha256.clone()
        } else {
            git_oid(&h2, &f)
        };
        let name = path.rsplit('/').next().unwrap_or(&path).replace('"', "");
        let mut extra = vec![
            ("etag", format!("\"{etag}\"")),
            ("x-repo-commit", r.sha.clone()),
            ("content-type", "application/octet-stream".to_string()),
            (
                "content-disposition",
                format!(
                    "inline; filename*=UTF-8''{}; filename=\"{name}\";",
                    url::form_urlencoded::byte_serialize(name.as_bytes()).collect::<String>()
                ),
            ),
            ("cache-control", "no-cache".to_string()),
            ("x-llmman-sha256", f.sha256.clone()),
        ];
        if f.lfs() {
            extra.push(("x-linked-size", f.size.to_string()));
            extra.push(("x-linked-etag", format!("\"{etag}\"")));
        }
        let counter = h2.clone();
        serve_file(
            file,
            f.size,
            &headers,
            head,
            &extra,
            Arc::new(move |n| {
                counter
                    .store
                    .counters
                    .bytes_served
                    .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }),
        )
    })
    .await;
    res.unwrap_or_else(|e| hf_error(500, None, &e.to_string()))
}

/// The OCI-style manifest `llama.cpp -hf` and `ollama hf.co/...` read at
/// `/v2/{owner}/{repo}/manifests/{quant}`: `ggufFile` and `mmprojFile` name
/// the files, `layers` are the blobs by digest.
pub fn gguf_manifest(hub: &Hub, repo: &str, quant: &str) -> Option<(Vec<u8>, String)> {
    let r = hub.hf_revision(repo, "main")?;
    let files = files_of(&r.info);
    let ggufs: Vec<&FileEntry> = files
        .iter()
        .filter(|f| {
            f.path.to_ascii_lowercase().ends_with(".gguf")
                && !f.path.to_ascii_lowercase().contains("mmproj")
        })
        .collect();
    let find = |quant: &str| crate::hf::api::find_quant(&ggufs, |f| &f.path, quant);
    let chosen = if quant.eq_ignore_ascii_case("latest") {
        find("Q4_K_M").or_else(|| ggufs.first())
    } else {
        find(quant)
    }?;
    let mmproj = files.iter().find(|f| {
        f.path.to_ascii_lowercase().contains("mmproj")
            && f.path.to_ascii_lowercase().ends_with(".gguf")
    });
    let config = hub.store.put_small(b"{}").ok()?;
    let mut layers = vec![
        json!({ "mediaType": "application/vnd.ollama.image.model", "digest": chosen.digest(), "size": chosen.size }),
    ];
    if let Some(m) = mmproj {
        layers.push(json!({ "mediaType": "application/vnd.ollama.image.projector", "digest": m.digest(), "size": m.size }));
    }
    let entry =
        |f: &FileEntry| json!({ "blobId": git_oid(hub, f), "rfilename": f.path, "size": f.size });
    let mut doc = json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": { "mediaType": "application/vnd.docker.container.image.v1+json", "digest": config.digest, "size": config.size },
        "layers": layers,
        "ggufFile": entry(chosen),
    });
    if let Some(m) = mmproj {
        doc["mmprojFile"] = entry(m);
    }
    let bytes = crate::storage::oci::sorted_json(doc).ok()?;
    let digest = sha256_digest(&bytes);
    let _ = hub.link_blob(repo, digest_hex(&config.digest)?);
    Some((bytes, digest))
}

/// Objects one LFS batch request may name.
const MAX_LFS_BATCH: usize = 1000;
const MULTIPART_THRESHOLD: u64 = 100 << 20;
const PART_SIZE: u64 = 16 << 20;
const URL_TTL: u64 = 6 * 3600;

pub struct LfsUpload {
    pub oid: String,
    pub repo: String,
    pub size: u64,
    pub chunk: u64,
    staged: Option<Staged>,
    next: u64,
    inflight: std::collections::BTreeSet<u64>,
    etags: BTreeMap<u64, String>,
    spill: BTreeMap<u64, std::path::PathBuf>,
}

impl LfsUpload {
    /// The byte length of part `n`, or None for a part the upload does not have.
    fn part_len(&self, n: u64) -> Option<u64> {
        let parts = self.size.div_ceil(self.chunk);
        (1..=parts).contains(&n).then(|| {
            if n == parts {
                self.size - (parts - 1) * self.chunk
            } else {
                self.chunk
            }
        })
    }

    /// Ends the upload: the client has to start it again. Frees the staging file and spilled parts.
    fn kill(&mut self) {
        self.staged = None;
        for (_, path) in std::mem::take(&mut self.spill) {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Drops the bytes of a failed part, which is the staging file past `len`. If they cannot be
    /// dropped the staging file no longer matches the parts acknowledged, and the upload ends.
    fn truncate_to(&mut self, len: u64) {
        let Some(s) = self.staged.take() else {
            return;
        };
        let path = s.keep();
        let cut = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|f| f.set_len(len));
        match cut.and_then(|()| Staged::reopen(&path)) {
            Ok(staged) => self.staged = Some(staged),
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                self.kill();
            }
        }
    }

    /// Appends the spilled parts that now follow the staged ones. A failed
    /// append ends the upload: the client has to start it again.
    fn drain(&mut self) -> std::io::Result<()> {
        use std::io::Read as _;
        while let Some(path) = self.spill.get(&self.next).cloned() {
            let res = (|| {
                let mut f = std::fs::File::open(&path)?;
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        return Ok(());
                    }
                    self.staged
                        .as_mut()
                        .ok_or_else(|| std::io::Error::other("upload finished"))?
                        .write(&buf[..n])?;
                }
            })();
            if let Err(e) = res {
                self.kill();
                return Err(e);
            }
            let _ = std::fs::remove_file(path);
            self.spill.remove(&self.next);
            self.next += 1;
        }
        Ok(())
    }
}

/// A part being received. Dropped without `done` (an error, or the client's stream reset), it
/// releases the part number and takes back what the part wrote.
struct PartInFlight {
    up: Arc<std::sync::Mutex<LfsUpload>>,
    n: u64,
    /// The staged size the part started at, for a part written straight to the staging file.
    before: Option<u64>,
    spill: std::path::PathBuf,
    done: bool,
}

impl Drop for PartInFlight {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut g = self.up.lock().unwrap_or_else(|e| e.into_inner());
        g.inflight.remove(&self.n);
        match self.before {
            Some(before) => g.truncate_to(before),
            None => {
                let _ = std::fs::remove_file(&self.spill);
            }
        }
    }
}

static LFS_UPLOADS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, Arc<std::sync::Mutex<LfsUpload>>>>,
> = std::sync::LazyLock::new(Default::default);

/// Forgets multipart uploads whose staging file a sweep removed.
pub fn forget_swept_lfs_uploads() {
    LFS_UPLOADS.lock().unwrap().retain(|_, up| {
        up.lock()
            .unwrap()
            .staged
            .as_ref()
            .is_none_or(|s| s.path.exists())
    });
}

fn lfs_url(
    state: &AppState,
    headers: &HeaderMap,
    kind: &str,
    oid: &str,
    repo: &str,
    extra: &str,
) -> String {
    let exp = Auth_now() + URL_TTL;
    let msg = format!("{kind}|{oid}|{repo}|{extra}|{exp}");
    let sig = state.hub.auth.url_sig(&msg);
    let enc = |s: &str| url::form_urlencoded::byte_serialize(s.as_bytes()).collect::<String>();
    format!(
        "{}/hub/v1/lfs/{kind}/{oid}?repo={}&extra={}&exp={exp}&sig={sig}",
        base_url(state, headers),
        enc(repo),
        enc(extra)
    )
}

#[allow(non_snake_case)]
fn Auth_now() -> u64 {
    super::auth::Auth::now_secs()
}

async fn lfs_batch(
    state: &Arc<AppState>,
    headers: &HeaderMap,
    id: &str,
    body: Body,
) -> Response<Body> {
    let hub = state.hub.clone();
    let Some(repo) = oci_repo(&state.hub, id) else {
        return repo_not_found();
    };
    let v = match read_json(state, body).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let upload = v["operation"] != "download";
    if let Err(r) = auth(
        state,
        headers,
        Some(&repo),
        if upload { Access::Write } else { Access::Read },
    ) {
        return r;
    }
    if !hub.repos.exists(&repo) {
        return repo_not_found();
    }
    let mut objects = Vec::new();
    if v["objects"]
        .as_array()
        .is_some_and(|o| o.len() > MAX_LFS_BATCH)
    {
        return hf_error(413, None, "too many objects in one batch");
    }
    for o in v["objects"].as_array().into_iter().flatten() {
        let (Some(oid), Some(size)) = (o["oid"].as_str(), o["size"].as_u64()) else {
            continue;
        };
        if !super::store::is_hex_digest(oid) {
            objects.push(json!({ "oid": oid, "size": size, "error": { "code": 422, "message": "oid is not a sha256" } }));
            continue;
        }
        let present = hub.store.blob_size(oid) == Some(size);
        if !upload {
            if present && hub.repos.blob_visible(&repo, oid) {
                objects.push(json!({ "oid": oid, "size": size, "authenticated": true, "actions": { "download": {
                    "href": format!("{}/v2/{repo}/blobs/sha256:{oid}", base_url(state, headers)), "header": {} } } }));
            } else {
                objects.push(json!({ "oid": oid, "size": size, "error": { "code": 404, "message": "object not found" } }));
            }
            continue;
        }
        if present {
            match hub.link_blob(&repo, oid) {
                Ok(()) => objects.push(json!({ "oid": oid, "size": size })),
                Err(e) => objects.push(json!({ "oid": oid, "size": size, "error": { "code": 500, "message": e.message } })),
            }
            continue;
        }
        if size > state.limits.max_blob_bytes {
            objects.push(json!({ "oid": oid, "size": size, "error": { "code": 413, "message": "object is too large for this hub" } }));
            continue;
        }
        let verify = lfs_url(state, headers, "verify", oid, &repo, &size.to_string());
        let actions = if size > MULTIPART_THRESHOLD {
            let chunk = PART_SIZE.max(size.div_ceil(1000));
            let parts = size.div_ceil(chunk);
            let upload_id = names::new_id();
            let mut header = serde_json::Map::new();
            header.insert("chunk_size".into(), json!(chunk.to_string()));
            for n in 1..=parts {
                header.insert(
                    format!("{n:05}"),
                    json!(lfs_url(
                        state,
                        headers,
                        "part",
                        oid,
                        &repo,
                        &format!("{upload_id}:{n}")
                    )),
                );
            }
            let staged = match hub.store.staged_at(
                hub.store
                    .dir
                    .join("uploads")
                    .join(format!("lfs-{upload_id}")),
            ) {
                Ok(s) => s,
                Err(e) => return hf_error(500, None, &e.to_string()),
            };
            LFS_UPLOADS.lock().unwrap().insert(
                upload_id.clone(),
                Arc::new(std::sync::Mutex::new(LfsUpload {
                    oid: oid.into(),
                    repo: repo.clone(),
                    size,
                    chunk,
                    staged: Some(staged),
                    next: 1,
                    inflight: Default::default(),
                    etags: BTreeMap::new(),
                    spill: BTreeMap::new(),
                })),
            );
            json!({ "upload": { "href": lfs_url(state, headers, "complete", oid, &repo, &upload_id), "header": header }, "verify": { "href": verify, "header": {} } })
        } else {
            json!({ "upload": { "href": lfs_url(state, headers, "object", oid, &repo, &size.to_string()), "header": {} }, "verify": { "href": verify, "header": {} } })
        };
        objects
            .push(json!({ "oid": oid, "size": size, "authenticated": true, "actions": actions }));
    }
    json_response(
        200,
        &json!({ "transfer": if objects.iter().any(|o| o["actions"]["upload"]["header"]["chunk_size"].is_string()) { "multipart" } else { "basic" },
                 "hash_algo": "sha256", "objects": objects }),
    )
    .with("content-type", "application/vnd.git-lfs+json")
}

/// `/hub/v1/lfs/{kind}/{oid}`: the signed upload, part, completion and verify endpoints.
pub async fn lfs_endpoint(
    state: &Arc<AppState>,
    method: &Method,
    _headers: &HeaderMap,
    kind: &str,
    oid: &str,
    query: &str,
    body: Body,
) -> Response<Body> {
    let hub = state.hub.clone();
    let (repo, extra) = (
        query_param(query, "repo").unwrap_or_default(),
        query_param(query, "extra").unwrap_or_default(),
    );
    let (exp, sig) = (
        query_param(query, "exp")
            .and_then(|e| e.parse::<u64>().ok())
            .unwrap_or(0),
        query_param(query, "sig").unwrap_or_default(),
    );
    let msg = format!("{kind}|{oid}|{repo}|{extra}|{exp}");
    if exp < Auth_now()
        || !hub.auth.url_sig_ok(&msg, &sig)
        || !names::valid_repo(&repo)
        || !super::store::is_hex_digest(oid)
    {
        return hf_error(403, None, "the upload URL is invalid or expired");
    }
    let max = state.limits.max_blob_bytes;
    match (kind, method.clone()) {
        ("verify", Method::POST) => {
            let (size,): (u64,) = (extra.parse().unwrap_or(0),);
            if hub.store.blob_size(oid) == Some(size) {
                match hub.link_blob(&repo, oid) {
                    Ok(()) => empty(200),
                    Err(e) => hf_error(500, None, &e.message),
                }
            } else {
                hf_error(404, None, "the object is not stored")
            }
        }
        ("object", Method::PUT) => {
            let staged = match hub.store.new_staged() {
                Ok(s) => Arc::new(std::sync::Mutex::new(Some(s))),
                Err(e) => return hf_error(500, None, &e.to_string()),
            };
            let st = staged.clone();
            let sink = move |b: &[u8]| -> std::io::Result<()> {
                let mut g = st.lock().unwrap();
                let s = g.as_mut().unwrap();
                if s.size + b.len() as u64 > max {
                    return Err(std::io::ErrorKind::FileTooLarge.into());
                }
                s.write(b)
            };
            if let Err(e) = pump(body, state.limits.body_idle, None, sink).await {
                return hf_error(e.status(), None, &e.message());
            }
            let Some(s) = staged.lock().unwrap().take() else {
                return hf_error(500, None, "no staged file");
            };
            finish_lfs(&hub, &repo, oid, s, Protocol::Hf).await
        }
        ("part", Method::PUT) => {
            let Some((uid, n)) = extra
                .split_once(':')
                .and_then(|(u, n)| Some((u.to_string(), n.parse::<u64>().ok()?)))
            else {
                return hf_error(400, None, "bad part");
            };
            let Some(up) = LFS_UPLOADS.lock().unwrap().get(&uid).cloned() else {
                return hf_error(404, None, "unknown upload");
            };
            let (expect, before) = {
                let mut g = up.lock().unwrap();
                if g.oid != oid || g.repo != repo {
                    return hf_error(403, None, "upload mismatch");
                }
                if g.staged.is_none() {
                    return hf_error(409, None, "this upload failed: start it again");
                }
                if let Some(etag) = g.etags.get(&n) {
                    // A retried part that already landed: acknowledge it again.
                    return empty(200).with("etag", etag);
                }
                let Some(expect) = g.part_len(n) else {
                    return hf_error(400, None, "the part number is out of range");
                };
                if !g.inflight.insert(n) {
                    return hf_error(409, None, "this part is already uploading");
                }
                let direct = n == g.next;
                (
                    expect,
                    direct.then(|| g.staged.as_ref().map_or(0, |s| s.size)),
                )
            };
            let spill_path = hub.store.tmp_path("part");
            let mut part = PartInFlight {
                up: up.clone(),
                n,
                before,
                spill: spill_path.clone(),
                done: false,
            };
            let sink: PartSink = if before.is_some() {
                let up2 = up.clone();
                Box::new(move |b| {
                    up2.lock()
                        .unwrap()
                        .staged
                        .as_mut()
                        .ok_or_else(|| std::io::Error::other("upload finished"))?
                        .write(b)
                })
            } else {
                let file = std::fs::File::create(&spill_path);
                Box::new(move |b| {
                    use std::io::Write as _;
                    file.as_ref()
                        .map_err(|e| std::io::Error::other(e.to_string()))?
                        .write_all(b)
                })
            };
            let pumped = pump(body, state.limits.body_idle, Some(expect), sink).await;
            match pumped {
                Ok((_, got)) if got == expect => {}
                Ok(_) => return hf_error(400, None, "the part is shorter than announced"),
                Err(e) => return hf_error(e.status(), None, &e.message()),
            }
            let mut g = up.lock().unwrap();
            // An upload that ended while this part streamed has nothing to take it: the part
            // guard, dropped after `g`, removes the spill.
            if g.staged.is_none() {
                return hf_error(409, None, "this upload failed: start it again");
            }
            part.done = true;
            g.inflight.remove(&n);
            let etag = if before.is_some() {
                let Some(staged) = g.staged.as_ref() else {
                    return hf_error(409, None, "this upload failed: start it again");
                };
                format!("\"{}\"", &staged.hex_so_far()[..32])
            } else {
                let name = spill_path.to_string_lossy();
                let id = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(name.as_bytes()));
                g.spill.insert(n, spill_path);
                format!("\"{}\"", &id[..32])
            };
            g.etags.insert(n, etag.clone());
            if before.is_some() {
                g.next += 1;
            }
            match g.drain() {
                Ok(()) => empty(200).with("etag", &etag),
                Err(e) => hf_error(500, None, &format!("could not append the parts: {e}")),
            }
        }
        ("complete", Method::POST) => {
            let uid = extra;
            let staged = {
                let mut uploads = LFS_UPLOADS.lock().unwrap();
                let Some(up) = uploads.get(&uid).cloned() else {
                    return hf_error(404, None, "unknown upload");
                };
                let mut g = up.lock().unwrap();
                if g.oid != oid || g.repo != repo {
                    return hf_error(403, None, "upload mismatch");
                }
                let staged_size = g.staged.as_ref().map(|s| s.size);
                if !g.inflight.is_empty() || !g.spill.is_empty() {
                    return hf_error(
                        409,
                        None,
                        "parts are still uploading: complete after every part answered",
                    );
                }
                if staged_size != Some(g.size) {
                    return hf_error(
                        400,
                        None,
                        &format!(
                            "the parts add up to {} bytes, not {}",
                            staged_size.unwrap_or(0),
                            g.size
                        ),
                    );
                }
                uploads.remove(&uid);
                g.staged.take()
            };
            let Some(s) = staged else {
                return hf_error(500, None, "no staged file");
            };
            finish_lfs(&hub, &repo, oid, s, Protocol::Hf).await
        }
        _ => hf_error(405, None, "method not allowed"),
    }
}

async fn finish_lfs(
    hub: &Arc<Hub>,
    repo: &str,
    oid: &str,
    staged: Staged,
    protocol: Protocol,
) -> Response<Body> {
    let h = hub.clone();
    let (repo, expect) = (repo.to_string(), format!("sha256:{oid}"));
    let res = tokio::task::spawn_blocking(move || {
        let info = h
            .store
            .publish(staged, Some(&expect))
            .map_err(OciError::from)?;
        h.link_blob(&repo, oid_hex(&info.digest))?;
        h.record_ingest(protocol, &repo, &info.digest, info.size, info.existed);
        Ok::<_, OciError>(info)
    })
    .await;
    match res {
        Ok(Ok(_)) => json_response(200, &json!({})),
        Ok(Err(e)) => hf_error(
            if e.code == "DIGEST_INVALID" { 400 } else { 500 },
            None,
            &e.message,
        ),
        Err(e) => hf_error(500, None, &e.to_string()),
    }
}

/// Stores a file a Xet client uploaded, found by its SHA-256, as the blob a commit names.
fn ingest_xet(hub: &Arc<Hub>, repo: &str, oid: &str, size: Option<u64>) -> Result<bool, String> {
    let Some(cas) = hub.xet.get().cloned() else {
        return Ok(false);
    };
    if !super::store::is_hex_digest(oid) {
        return Ok(false);
    }
    let staged = hub.store.new_staged().map_err(|e| e.to_string())?;
    let staged = std::sync::Mutex::new(Some(staged));
    let found = tokio::runtime::Handle::current()
        .block_on(cas.read_file(oid, size, |b| {
            staged.lock().unwrap().as_mut().unwrap().write(b)
        }))
        .map_err(|e| format!("{e:#}"))?;
    if !found {
        return Ok(false);
    }
    let staged = staged.lock().unwrap().take().unwrap();
    let info = hub
        .store
        .publish(staged, Some(&format!("sha256:{oid}")))
        .map_err(|e| e.to_string())?;
    hub.link_blob(repo, oid_hex(&info.digest))
        .map_err(|e| e.message)?;
    hub.record_ingest(Protocol::Hf, repo, &info.digest, info.size, info.existed);
    cas.committed(oid);
    Ok(true)
}

fn oid_hex(d: &str) -> &str {
    d.trim_start_matches("sha256:")
}

#[allow(unused_imports)]
use hv as _hv;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_split_repo_ids_from_api_paths() {
        let g = Method::GET;
        match route("/api/models/owner/name", &g) {
            Some(Route::Model(r, Api::Info)) => assert_eq!(r, "owner/name"),
            other => panic!("{other:?}"),
        }
        match route("/api/models/gpt2/revision/main", &g) {
            Some(Route::Model(r, Api::Revision(rev))) => {
                assert_eq!((r.as_str(), rev.as_str()), ("gpt2", "main"))
            }
            other => panic!("{other:?}"),
        }
        match route("/api/models/o/n/tree/main/sub%2Fdir", &g) {
            Some(Route::Model(r, Api::Tree(rev, p))) => assert_eq!(
                (r.as_str(), rev.as_str(), p.as_str()),
                ("o/n", "main", "sub/dir")
            ),
            other => panic!("{other:?}"),
        }
        match route("/api/models/o/n/preupload/refs%2Fpr%2F1", &Method::POST) {
            Some(Route::Model(_, Api::Preupload(rev))) => assert_eq!(rev, "refs/pr/1"),
            other => panic!("{other:?}"),
        }
        match route("/o/n/resolve/main/a/b%20c.txt", &g) {
            Some(Route::Resolve { repo, rev, path }) => assert_eq!(
                (repo.as_str(), rev.as_str(), path.as_str()),
                ("o/n", "main", "a/b c.txt")
            ),
            other => panic!("{other:?}"),
        }
        match route("/gpt2/resolve/main/config.json", &g) {
            Some(Route::Resolve { repo, .. }) => assert_eq!(repo, "gpt2"),
            other => panic!("{other:?}"),
        }
        match route("/o/n.git/info/lfs/objects/batch", &Method::POST) {
            Some(Route::LfsBatch(r)) => assert_eq!(r, "o/n"),
            other => panic!("{other:?}"),
        }
        assert!(route("/api/datasets/o/n", &g).is_none());
        assert!(route("/random", &g).is_none());
    }

    #[test]
    fn repo_ids_map_to_oci_names() {
        assert_eq!(
            lowercase_repo("TheBloke/Llama-2-7B-GGUF").as_deref(),
            Some("thebloke/llama-2-7b-gguf")
        );
        assert!(lowercase_repo("a/../b").is_none());
        assert!(lowercase_repo("a b/c").is_none());
        let _ = commit_sha;
    }
}
