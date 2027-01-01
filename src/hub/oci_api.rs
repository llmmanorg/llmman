//! The OCI Distribution Spec v1.1 API under `/v2/`.

// The helpers that authorise a request return the finished error response as their `Err`.
#![allow(clippy::result_large_err)]

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Method, Response, StatusCode};
use axum::response::IntoResponse;

use super::auth::{Access, AuthFailure, Principal};
use super::http::{
    empty, header_str, hv, json_response, oci_error_response, pump, read_limited, serve_file,
    PumpError, ResponseExt,
};
use super::names::{self, Reference};
use super::registry::{OciError, Protocol, PublishCtx, Session};
use super::server::AppState;
use super::store::digest_hex;

pub const API_VERSION: &str = "registry/2.0";

#[derive(Debug, PartialEq, Eq)]
enum Route<'a> {
    Base,
    Catalog,
    Token,
    Tags(&'a str),
    Manifest(&'a str, &'a str),
    Referrers(&'a str, &'a str),
    Blob(&'a str, &'a str),
    UploadStart(&'a str),
    Upload(&'a str, &'a str),
}

fn parse(rest: &str) -> Option<Route<'_>> {
    let rest = rest.trim_start_matches('/');
    match rest {
        "" => return Some(Route::Base),
        "_catalog" => return Some(Route::Catalog),
        "token" => return Some(Route::Token),
        _ => {}
    }
    if let Some(name) = rest.strip_suffix("/tags/list") {
        return Some(Route::Tags(name));
    }
    if let Some(i) = rest.rfind("/manifests/") {
        let r = &rest[i + 11..];
        if !r.contains('/') {
            return Some(Route::Manifest(&rest[..i], r));
        }
    }
    if let Some(i) = rest.rfind("/referrers/") {
        let r = &rest[i + 11..];
        if !r.contains('/') {
            return Some(Route::Referrers(&rest[..i], r));
        }
    }
    if let Some(i) = rest.rfind("/blobs/uploads") {
        let tail = &rest[i + 14..];
        if tail.is_empty() || tail == "/" {
            return Some(Route::UploadStart(&rest[..i]));
        }
        if let Some(id) = tail.strip_prefix('/') {
            if !id.contains('/') {
                return Some(Route::Upload(&rest[..i], id));
            }
        }
    }
    if let Some(i) = rest.rfind("/blobs/") {
        let d = &rest[i + 7..];
        if !d.contains('/') {
            return Some(Route::Blob(&rest[..i], d));
        }
    }
    None
}

pub fn host_of(headers: &HeaderMap) -> String {
    header_str(headers, "host")
        .unwrap_or("localhost")
        .to_string()
}

pub fn scheme_of(state: &AppState, headers: &HeaderMap) -> &'static str {
    if state.tls || header_str(headers, "x-forwarded-proto") == Some("https") {
        "https"
    } else {
        "http"
    }
}

fn challenge(state: &AppState, headers: &HeaderMap, scope: Option<&str>) -> String {
    let realm = format!(
        "{}://{}/v2/token",
        scheme_of(state, headers),
        host_of(headers)
    );
    match scope {
        Some(s) => format!("Bearer realm=\"{realm}\",service=\"llmman-hub\",scope=\"{s}\""),
        None => format!("Bearer realm=\"{realm}\",service=\"llmman-hub\""),
    }
}

fn unauthorized(state: &AppState, headers: &HeaderMap, scope: Option<&str>) -> Response<Body> {
    let e = OciError::new(401, "UNAUTHORIZED", "authentication required");
    oci_error_response(&e).with("www-authenticate", &challenge(state, headers, scope))
}

fn authorize(
    state: &AppState,
    headers: &HeaderMap,
    repo: &str,
    need: Access,
) -> Result<Principal, Response<Body>> {
    let auth = header_str(headers, "authorization");
    match state.hub.auth.authorize(auth, repo, need) {
        Ok(p) => Ok(p),
        Err(AuthFailure::Unauthenticated) => {
            let actions = if need == Access::Write {
                "pull,push"
            } else {
                "pull"
            };
            Err(unauthorized(
                state,
                headers,
                Some(&format!("repository:{repo}:{actions}")),
            ))
        }
        Err(AuthFailure::Forbidden) => Err(oci_error_response(&OciError::denied(
            "the token does not grant access to this repository",
        ))),
    }
}

fn digest_header(r: Response<Body>, d: &str) -> Response<Body> {
    r.with("docker-content-digest", d)
}

fn finish(mut r: Response<Body>) -> Response<Body> {
    r.headers_mut()
        .insert("docker-distribution-api-version", hv(API_VERSION));
    r
}

pub async fn handle(State(state): State<Arc<AppState>>, req: Request) -> Response<Body> {
    let start = std::time::Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let rest = path.strip_prefix("/v2").unwrap_or(&path).to_string();
    let route = parse(&rest);
    let label = match &route {
        Some(Route::Base) => "base",
        Some(Route::Catalog) => "catalog",
        Some(Route::Token) => "token",
        Some(Route::Tags(_)) => "tags",
        Some(Route::Manifest(..)) => "manifest",
        Some(Route::Referrers(..)) => "referrers",
        Some(Route::Blob(..)) => "blob",
        Some(Route::UploadStart(_)) => "upload_start",
        Some(Route::Upload(..)) => "upload",
        None => "unknown",
    };
    let res = match route {
        None => oci_error_response(&OciError::new(404, "NAME_UNKNOWN", "no such endpoint")),
        Some(route) => dispatch(&state, route, req).await,
    };
    let res = finish(res);
    state
        .hub
        .metrics
        .request("oci", label, res.status().as_u16(), start.elapsed());
    let _ = method;
    res
}

async fn dispatch(state: &Arc<AppState>, route: Route<'_>, req: Request) -> Response<Body> {
    let hub = &state.hub;
    let method = req.method().clone();
    let headers = req.headers().clone();
    let query = req.uri().query().unwrap_or("").to_string();
    match route {
        Route::Base => match hub.auth.authenticate(header_str(&headers, "authorization")) {
            Ok(_) => json_response(200, &serde_json::json!({})),
            Err(_) => unauthorized(state, &headers, None),
        },
        Route::Token => token(state, &headers, &query),
        Route::Catalog => {
            let principal = match hub.auth.authenticate(header_str(&headers, "authorization")) {
                Ok(p) => p,
                Err(_) => return unauthorized(state, &headers, Some("registry:catalog:*")),
            };
            let mut repos: Vec<String> = hub
                .repos
                .names()
                .into_iter()
                .filter(|r| principal.allows(r, Access::Read))
                .collect();
            repos.sort();
            let (page, link) = paginate(&repos, &query, "/v2/_catalog");
            let mut r = json_response(200, &serde_json::json!({ "repositories": page }));
            if let Some(l) = link {
                r = r.with("link", &l);
            }
            r
        }
        Route::Tags(name) => {
            if !names::valid_repo(name) {
                return oci_error_response(&OciError::name_invalid(name));
            }
            if let Err(r) = authorize(state, &headers, name, Access::Read) {
                return r;
            }
            if !hub.repos.exists(name) {
                return oci_error_response(&OciError::name_unknown(name));
            }
            let h = hub.clone();
            let n = name.to_string();
            let tags: Vec<String> = tokio::task::spawn_blocking(move || {
                h.tag_digests(&n).into_iter().map(|t| t.0).collect()
            })
            .await
            .unwrap_or_default();
            let (page, link) = paginate(&tags, &query, &format!("/v2/{name}/tags/list"));
            let mut r = json_response(200, &serde_json::json!({ "name": name, "tags": page }));
            if let Some(l) = link {
                r = r.with("link", &l);
            }
            r
        }
        Route::Referrers(name, digest) => {
            if !names::valid_repo(name) {
                return oci_error_response(&OciError::name_invalid(name));
            }
            if let Err(r) = authorize(state, &headers, name, Access::Read) {
                return r;
            }
            if digest_hex(digest).is_none() {
                return oci_error_response(&OciError::digest_invalid("invalid digest"));
            }
            if !hub.repos.exists(name) {
                return oci_error_response(&OciError::name_unknown(name));
            }
            let filter = query_param(&query, "artifactType");
            let h = hub.clone();
            let (n, d, f) = (name.to_string(), digest.to_string(), filter.clone());
            let list = tokio::task::spawn_blocking(move || h.referrers(&n, &d, f.as_deref()))
                .await
                .unwrap_or_default();
            let body = serde_json::json!({
                "schemaVersion": 2,
                "mediaType": super::registry::MT_OCI_INDEX,
                "manifests": list,
            });
            let mut r =
                json_response(200, &body).with("content-type", super::registry::MT_OCI_INDEX);
            if filter.is_some() {
                r = r.with("oci-filters-applied", "artifactType");
            }
            r
        }
        Route::Blob(name, digest) => blob(state, &method, &headers, name, digest).await,
        Route::UploadStart(name) => {
            upload_start(state, &method, &headers, &query, name, req.into_body()).await
        }
        Route::Upload(name, id) => {
            upload(state, &method, &headers, &query, name, id, req.into_body()).await
        }
        Route::Manifest(name, reference) => {
            manifest(state, &method, &headers, name, reference, req.into_body()).await
        }
    }
}

fn query_param(query: &str, key: &str) -> Option<String> {
    url::form_urlencoded::parse(query.as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

fn query_params(query: &str, key: &str) -> Vec<String> {
    url::form_urlencoded::parse(query.as_bytes())
        .filter(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
        .collect()
}

/// `n` and `last` pagination over a sorted list, with the `Link` of the next page.
fn paginate(items: &[String], query: &str, base: &str) -> (Vec<String>, Option<String>) {
    let last = query_param(query, "last");
    let n: Option<usize> = query_param(query, "n").and_then(|n| n.parse().ok());
    let start = match &last {
        Some(l) => items.partition_point(|i| i.as_str() <= l.as_str()),
        None => 0,
    };
    let rest = &items[start..];
    match n {
        Some(0) => (Vec::new(), None),
        Some(n) if n < rest.len() => {
            let page = rest[..n].to_vec();
            let next = format!(
                "<{base}?n={n}&last={}>; rel=\"next\"",
                url::form_urlencoded::byte_serialize(
                    page.last().map_or("", |s| s.as_str()).as_bytes()
                )
                .collect::<String>()
            );
            (page, Some(next))
        }
        _ => (rest.to_vec(), None),
    }
}

fn token(state: &Arc<AppState>, headers: &HeaderMap, query: &str) -> Response<Body> {
    let scopes = query_params(query, "scope");
    match state
        .hub
        .auth
        .issue(header_str(headers, "authorization"), &scopes)
    {
        Ok((tok, ttl)) => json_response(
            200,
            &serde_json::json!({
                "token": tok, "access_token": tok, "expires_in": ttl,
                "issued_at": chrono::Utc::now().to_rfc3339(),
            }),
        ),
        Err(_) => unauthorized(state, headers, None),
    }
}

async fn blob(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    name: &str,
    digest: &str,
) -> Response<Body> {
    let hub = &state.hub;
    if !names::valid_repo(name) {
        return oci_error_response(&OciError::name_invalid(name));
    }
    let need = if method == Method::DELETE {
        Access::Write
    } else {
        Access::Read
    };
    if let Err(r) = authorize(state, headers, name, need) {
        return r;
    }
    let Some(hex) = digest_hex(digest) else {
        return oci_error_response(&OciError::digest_invalid(format!(
            "invalid digest {digest:?}"
        )));
    };
    let Some(size) = hub.blob_in_repo(name, digest) else {
        return oci_error_response(&OciError::blob_unknown(digest));
    };
    match *method {
        Method::GET | Method::HEAD => {
            // ollama downloads a layer from wherever its first blob request is redirected to, and
            // insists that this is a different origin: send it to the hub's own other spelling.
            if *method == Method::GET && is_ollama(headers) {
                if let Some(other) = header_str(headers, "host").and_then(other_spelling) {
                    let loc = format!(
                        "{}://{other}/v2/{name}/blobs/{digest}",
                        scheme_of(state, headers)
                    );
                    return empty(307).with("location", &loc);
                }
            }
            let Ok(file) = hub.store.open_blob(hex) else {
                return oci_error_response(&OciError::blob_unknown(digest));
            };
            let h = hub.clone();
            let counter: Arc<dyn Fn(u64) + Send + Sync> = Arc::new(move |n| {
                h.store
                    .counters
                    .bytes_served
                    .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            });
            let r = serve_file(
                file,
                size,
                headers,
                *method == Method::HEAD,
                &[
                    ("content-type", "application/octet-stream".into()),
                    ("etag", format!("\"{digest}\"")),
                    ("docker-content-digest", digest.to_string()),
                ],
                counter,
            );
            r
        }
        Method::DELETE => match hub.delete_blob_link(name, digest) {
            Ok(()) => {
                state.hub.schedule_gc();
                empty(202)
            }
            Err(e) => oci_error_response(&e),
        },
        _ => method_not_allowed(),
    }
}

fn is_ollama(headers: &HeaderMap) -> bool {
    header_str(headers, "user-agent").is_some_and(|u| u.starts_with("ollama"))
}

/// The same server under a second origin: the IPv4-mapped IPv6 form of an IPv4 address, and a
/// DNS name with its root dot. `None` when the request already used the second spelling, or
/// no second one exists (an IPv6 literal, `localhost`).
fn other_spelling(host: &str) -> Option<String> {
    let (name, port) = match host.rsplit_once(':') {
        Some((n, p)) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => (n, Some(p)),
        _ => (host, None),
    };
    let alias = if name.parse::<std::net::Ipv4Addr>().is_ok() {
        format!("[::ffff:{name}]")
    } else if name.starts_with('[') || name.ends_with('.') || name == "localhost" || name.is_empty()
    {
        return None;
    } else {
        format!("{name}.")
    };
    Some(match port {
        Some(p) => format!("{alias}:{p}"),
        None => alias,
    })
}

fn method_not_allowed() -> Response<Body> {
    oci_error_response(&OciError::new(405, "UNSUPPORTED", "method not allowed"))
}

fn upload_location(name: &str, id: &str) -> String {
    format!("/v2/{name}/blobs/uploads/{id}")
}

fn range_of(size: u64) -> String {
    format!("0-{}", size.max(1) - 1)
}

fn accepted(name: &str, session: &Session, size: u64) -> Response<Body> {
    empty(202)
        .with("location", &upload_location(name, &session.id))
        .with("range", &range_of(size))
        .with("docker-upload-uuid", &session.id)
        .with("content-length", "0")
}

fn created(name: &str, digest: &str) -> Response<Body> {
    empty(201)
        .with("location", &format!("/v2/{name}/blobs/{digest}"))
        .with("docker-content-digest", digest)
        .with("content-length", "0")
}

fn pump_error(e: PumpError) -> Response<Body> {
    let code = match e.status() {
        413 => "SIZE_INVALID",
        404 => "BLOB_UPLOAD_UNKNOWN",
        400 => "BLOB_UPLOAD_INVALID",
        _ => return oci_error_response(&OciError::internal(e.message())),
    };
    oci_error_response(&OciError::new(e.status(), code, e.message()))
}

/// Appends a request body to a session. `expect` is the offset a `Content-Range` named.
async fn append(
    state: &Arc<AppState>,
    session: &Arc<Session>,
    body: Body,
    expect: Option<u64>,
) -> Result<u64, Response<Body>> {
    if let Some(off) = expect {
        let size = session
            .staged
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |s| s.size);
        if off != size {
            return Err(oci_error_response(&OciError::new(
                416,
                "BLOB_UPLOAD_INVALID",
                format!("the upload is at {size}, not {off}"),
            ))
            .with("range", &range_of(size))
            .with("location", &upload_location(&session.repo, &session.id))
            .with("docker-upload-uuid", &session.id));
        }
    }
    let sess = session.clone();
    let max = state.limits.max_blob_bytes;
    let sink = move |block: &[u8]| -> std::io::Result<()> {
        let mut g = sess.staged.lock().unwrap();
        let staged = g
            .as_mut()
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
        if staged.size + block.len() as u64 > max {
            return Err(std::io::Error::from(std::io::ErrorKind::FileTooLarge));
        }
        staged.write(block)
    };
    match pump(body, state.limits.body_idle, None, sink).await {
        Ok(_) => {
            let size = session.staged.lock().unwrap().as_ref().map(|s| s.size);
            size.ok_or_else(|| pump_error(PumpError::Sink(std::io::ErrorKind::NotFound.into())))
        }
        Err(e) => Err(pump_error(e)),
    }
}

fn parse_content_range(headers: &HeaderMap) -> Option<u64> {
    let v = header_str(headers, "content-range")?;
    let v = v.trim().trim_start_matches("bytes ");
    v.split(['-', '/']).next()?.trim().parse().ok()
}

async fn upload_start(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    query: &str,
    name: &str,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    if *method != Method::POST {
        return method_not_allowed();
    }
    if !names::valid_repo(name) {
        return oci_error_response(&OciError::name_invalid(name));
    }
    let principal = match authorize(state, headers, name, Access::Write) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if let (Some(mount), Some(from)) = (query_param(query, "mount"), query_param(query, "from")) {
        if let Some(hex) = digest_hex(&mount) {
            let allowed = names::valid_repo(&from) && principal.allows(&from, Access::Read);
            if allowed && hub.repos.blob_visible(&from, hex) && hub.store.has_blob(hex) {
                return match hub.link_blob(name, hex) {
                    Ok(()) => {
                        hub.store
                            .counters
                            .whole_blob_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        created(name, &mount)
                    }
                    Err(e) => oci_error_response(&e),
                };
            }
        }
    }
    hub.repos.ensure(name);
    let session = match hub.uploads.create(&hub.store, name) {
        Ok(s) => s,
        Err(e) => return oci_error_response(&e),
    };
    // HTTP/2 bodies carry no framing header: read to the end either way.
    if let Err(r) = append(state, &session, body, None).await {
        hub.uploads.remove(&session.id);
        return r;
    }
    if let Some(digest) = query_param(query, "digest") {
        return complete(state, name, &session, &digest).await;
    }
    let size = session
        .staged
        .lock()
        .unwrap()
        .as_ref()
        .map_or(0, |s| s.size);
    accepted(name, &session, size)
}

async fn complete(
    state: &Arc<AppState>,
    name: &str,
    session: &Arc<Session>,
    digest: &str,
) -> Response<Body> {
    if digest_hex(digest).is_none() {
        state.hub.uploads.remove(&session.id);
        return oci_error_response(&OciError::digest_invalid(format!(
            "invalid digest {digest:?}"
        )));
    }
    let h = state.hub.clone();
    let (n, s, d) = (name.to_string(), session.clone(), digest.to_string());
    match tokio::task::spawn_blocking(move || h.finish_upload(&n, &s, Some(&d))).await {
        Ok(Ok(info)) => {
            state.hub.metrics.add(
                "blob_bytes_ingested_total",
                if info.existed { 0 } else { info.size },
            );
            created(name, &info.digest)
        }
        Ok(Err(e)) => {
            state.hub.uploads.remove(&session.id);
            oci_error_response(&e)
        }
        Err(e) => oci_error_response(&OciError::internal(e)),
    }
}

async fn upload(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    query: &str,
    name: &str,
    id: &str,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    if !names::valid_repo(name) {
        return oci_error_response(&OciError::name_invalid(name));
    }
    if let Err(r) = authorize(state, headers, name, Access::Write) {
        return r;
    }
    // After a restart the first lookup reopens and rehashes the partial blob.
    let h = hub.clone();
    let (name_owned, id_owned) = (name.to_string(), id.to_string());
    let session =
        match tokio::task::spawn_blocking(move || h.uploads.get(&id_owned, &name_owned)).await {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => return oci_error_response(&e),
            Err(e) => return oci_error_response(&OciError::internal(e)),
        };
    let size = || {
        session
            .staged
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |s| s.size)
    };
    match *method {
        Method::GET => empty(204)
            .with("location", &upload_location(name, id))
            .with("range", &range_of(size()))
            .with("docker-upload-uuid", id),
        Method::DELETE => {
            hub.uploads.remove(id);
            empty(204)
        }
        Method::PATCH => match append(state, &session, body, parse_content_range(headers)).await {
            Ok(n) => accepted(name, &session, n),
            Err(r) => r,
        },
        Method::PUT => {
            let Some(digest) = query_param(query, "digest") else {
                return oci_error_response(&OciError::new(
                    400,
                    "DIGEST_INVALID",
                    "the digest query parameter is required",
                ));
            };
            if let Err(r) = append(state, &session, body, parse_content_range(headers)).await {
                return r;
            }
            complete(state, name, &session, &digest).await
        }
        _ => method_not_allowed(),
    }
}

async fn manifest(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    name: &str,
    reference: &str,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    if !names::valid_repo(name) {
        return oci_error_response(&OciError::name_invalid(name));
    }
    let need = if matches!(*method, Method::GET | Method::HEAD) {
        Access::Read
    } else {
        Access::Write
    };
    let principal = match authorize(state, headers, name, need) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let Some(reference) = names::parse_reference(reference) else {
        // A reference no manifest can have is simply unknown; only a write says why.
        return oci_error_response(&if *method == Method::PUT {
            OciError::new(
                400,
                "MANIFEST_INVALID",
                format!("invalid reference {reference:?}"),
            )
        } else {
            OciError::manifest_unknown(reference)
        });
    };
    match *method {
        Method::GET | Method::HEAD => {
            if !hub.repos.exists(name) {
                return oci_error_response(&OciError::name_unknown(name));
            }
            let h = hub.clone();
            let (n, r) = (
                name.to_string(),
                match &reference {
                    Reference::Tag(t) => (*t).to_string(),
                    Reference::Digest(d) => d.to_string(),
                },
            );
            let res = tokio::task::spawn_blocking(move || {
                let reference = names::parse_reference(&r).unwrap();
                h.get_manifest(&n, &reference)
            })
            .await;
            match res {
                Ok(Ok((desc, raw))) => {
                    let len = raw.len();
                    let mut r = Response::new(if *method == Method::HEAD {
                        Body::empty()
                    } else {
                        Body::from(raw)
                    });
                    *r.status_mut() = StatusCode::OK;
                    r.headers_mut()
                        .insert(header::CONTENT_TYPE, hv(&desc.media_type));
                    r.headers_mut()
                        .insert(header::CONTENT_LENGTH, hv(&len.to_string()));
                    r.headers_mut()
                        .insert(header::ETAG, hv(&format!("\"{}\"", desc.digest)));
                    digest_header(r, &desc.digest)
                }
                Ok(Err(e)) => {
                    // `llama.cpp -hf` and `ollama hf.co/...` ask for a quant name no tag has.
                    if let Reference::Tag(t) = &reference {
                        if e.code == "MANIFEST_UNKNOWN" {
                            let h = hub.clone();
                            let (n, t) = (name.to_string(), (*t).to_string());
                            if let Ok(Some((bytes, digest))) =
                                tokio::task::spawn_blocking(move || {
                                    super::hf_api::gguf_manifest(&h, &n, &t)
                                })
                                .await
                            {
                                let mut r = Response::new(if *method == Method::HEAD {
                                    Body::empty()
                                } else {
                                    Body::from(bytes.clone())
                                });
                                r.headers_mut().insert(
                                    header::CONTENT_TYPE,
                                    hv("application/vnd.docker.distribution.manifest.v2+json"),
                                );
                                r.headers_mut()
                                    .insert(header::CONTENT_LENGTH, hv(&bytes.len().to_string()));
                                return digest_header(r, &digest);
                            }
                        }
                    }
                    oci_error_response(&e)
                }
                Err(e) => oci_error_response(&OciError::internal(e)),
            }
        }
        Method::PUT => {
            let bytes =
                match read_limited(body, hub.opts.max_manifest_bytes, state.limits.body_idle).await
                {
                    Ok(b) => b,
                    Err(PumpError::TooLarge) => {
                        return oci_error_response(&OciError::new(
                            413,
                            "SIZE_INVALID",
                            "manifest is too large",
                        ))
                    }
                    Err(e) => return pump_error(e),
                };
            let ct = header_str(headers, "content-type").map(str::to_string);
            let h = hub.clone();
            let n = name.to_string();
            let host = host_of(headers);
            let who = principal.name.clone();
            let r = match &reference {
                Reference::Tag(t) => (*t).to_string(),
                Reference::Digest(d) => d.to_string(),
            };
            let res = tokio::task::spawn_blocking(move || {
                let reference = names::parse_reference(&r).unwrap();
                let ctx = PublishCtx {
                    host: &host,
                    principal: &who,
                    protocol: Protocol::Oci,
                };
                h.put_manifest(&n, &reference, bytes, ct.as_deref(), &ctx)
            })
            .await;
            match res {
                Ok(Ok(p)) => {
                    let mut r = empty(201)
                        .with("location", &format!("/v2/{name}/manifests/{}", p.digest))
                        .with("docker-content-digest", &p.digest)
                        .with("content-length", "0");
                    if let Some(s) = p.subject {
                        r = r.with("oci-subject", &s);
                    }
                    if p.quarantined {
                        r = r.with("x-llmman-hub-scan", "pending");
                    } else if let Some(s) = p.scan_status {
                        r = r.with("x-llmman-hub-scan", s);
                    }
                    r
                }
                Ok(Err(e)) => oci_error_response(&e),
                Err(e) => oci_error_response(&OciError::internal(e)),
            }
        }
        Method::DELETE => {
            let h = hub.clone();
            let (n, r) = (
                name.to_string(),
                match &reference {
                    Reference::Tag(t) => (*t).to_string(),
                    Reference::Digest(d) => d.to_string(),
                },
            );
            let res = tokio::task::spawn_blocking(move || {
                let reference = names::parse_reference(&r).unwrap();
                h.delete_manifest(&n, &reference)
            })
            .await;
            match res {
                Ok(Ok(())) => {
                    state.hub.schedule_gc();
                    empty(202)
                }
                Ok(Err(e)) => {
                    // A partial delete may still have removed references.
                    state.hub.schedule_gc();
                    oci_error_response(&e)
                }
                Err(e) => oci_error_response(&OciError::internal(e)),
            }
        }
        _ => method_not_allowed(),
    }
}

impl IntoResponse for OciError {
    fn into_response(self) -> axum::response::Response {
        oci_error_response(&self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_is_sent_to_the_other_spelling_of_the_host() {
        assert_eq!(
            other_spelling("127.0.0.1:5000").as_deref(),
            Some("[::ffff:127.0.0.1]:5000")
        );
        assert_eq!(
            other_spelling("10.1.2.3").as_deref(),
            Some("[::ffff:10.1.2.3]")
        );
        assert_eq!(
            other_spelling("hub.example.com:5000").as_deref(),
            Some("hub.example.com.:5000")
        );
        assert_eq!(
            other_spelling("hub.example.com").as_deref(),
            Some("hub.example.com.")
        );
        assert_eq!(other_spelling("hub.example.com.:5000"), None);
        assert_eq!(other_spelling("localhost:5000"), None);
        assert_eq!(other_spelling("[::1]:5000"), None);
    }

    #[test]
    fn routes_parse_names_with_slashes_and_blob_like_components() {
        let d = format!("sha256:{}", "a".repeat(64));
        assert_eq!(parse(""), Some(Route::Base));
        assert_eq!(parse("/"), Some(Route::Base));
        assert_eq!(parse("/_catalog"), Some(Route::Catalog));
        assert_eq!(parse("/a/b/c/tags/list"), Some(Route::Tags("a/b/c")));
        assert_eq!(parse("/a/manifests/v1"), Some(Route::Manifest("a", "v1")));
        assert_eq!(
            parse(&format!("/a/b/manifests/{d}")),
            Some(Route::Manifest("a/b", &d))
        );
        assert_eq!(parse(&format!("/a/blobs/{d}")), Some(Route::Blob("a", &d)));
        assert_eq!(parse("/a/blobs/uploads/"), Some(Route::UploadStart("a")));
        assert_eq!(parse("/a/blobs/uploads"), Some(Route::UploadStart("a")));
        assert_eq!(
            parse("/a/blobs/uploads/abc"),
            Some(Route::Upload("a", "abc"))
        );
        assert_eq!(
            parse("/blobs/blobs/uploads/abc"),
            Some(Route::Upload("blobs", "abc"))
        );
        assert_eq!(
            parse(&format!("/a/referrers/{d}")),
            Some(Route::Referrers("a", &d))
        );
        assert_eq!(parse("/a/unknown/x"), None);
        assert_eq!(parse("/a/manifests/x/y"), None);
    }

    #[test]
    fn pagination_follows_n_and_last() {
        let items: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let (p, l) = paginate(&items, "n=2", "/x");
        assert_eq!(p, ["a", "b"]);
        assert_eq!(l.as_deref(), Some("</x?n=2&last=b>; rel=\"next\""));
        let (p, l) = paginate(&items, "n=2&last=b", "/x");
        assert_eq!(p, ["c", "d"]);
        assert!(l.is_none());
        let (p, _) = paginate(&items, "last=c", "/x");
        assert_eq!(p, ["d"]);
        let (p, l) = paginate(&items, "n=0", "/x");
        assert!(p.is_empty() && l.is_none());
    }
}
