//! The hub protocol (`/hub/v1`): chunk de-duplication for clients that speak it. Push is
//! `POST chunks/missing`, `PUT chunks/{id}`, `PUT recipes/{sha256}`; pull is `GET recipes/{sha256}`
//! then `Range` reads of the blob.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, Response};
use bytes::Bytes;

use super::auth::{Access, AuthFailure};
use super::chunker::{ChunkId, CHUNKER_ID};
use super::http::{empty, header_str, json_response, pump, read_limited, PumpError, ResponseExt};
use super::names;
use super::recipe::Recipe;
use super::registry::OciError;
use super::server::AppState;
use super::store::{digest_hex, StoreError};

pub const PROTOCOL_VERSION: u32 = 1;
pub const RECIPE_MEDIA_TYPE: &str = "application/vnd.llmman.hub.recipe.v1";
/// Largest chunk a client may send in one request.
pub const MAX_CHUNK: usize = 8 << 20;
const MAX_MISSING_IDS: usize = 1 << 16;

fn query_param(query: &str, key: &str) -> Option<String> {
    url::form_urlencoded::parse(query.as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

fn deny(state: &AppState, headers: &HeaderMap, e: AuthFailure) -> Response<Body> {
    match e {
        AuthFailure::Unauthenticated => {
            let _ = headers;
            json_response(
                401,
                &serde_json::json!({ "error": "authentication required" }),
            )
            .with("www-authenticate", "Bearer service=\"llmman-hub\"")
        }
        AuthFailure::Forbidden => {
            let _ = state;
            json_response(403, &serde_json::json!({ "error": "forbidden" }))
        }
    }
}

fn capabilities(state: &AppState) -> serde_json::Value {
    let p = state.hub.store.cfg.params;
    serde_json::json!({
        "protocol": "llmman-hub",
        "version": PROTOCOL_VERSION,
        "chunker": { "id": CHUNKER_ID, "min": p.min, "avg": p.avg, "max": p.max,
                     "format_aware": state.hub.store.cfg.chunking == super::store::ChunkMode::FormatAware },
        "endpoints": {
            "chunks_missing": "/hub/v1/chunks/missing",
            "chunk_put": "/hub/v1/chunks/{id}",
            "chunks_batch": "/hub/v1/chunks",
            "recipe": "/hub/v1/recipes/{sha256}",
            "scan": "/hub/v1/scans/{sha256}",
            "keys": "/hub/v1/keys",
            "stats": "/hub/v1/stats",
        },
        "recipe_media_type": RECIPE_MEDIA_TYPE,
        "max_chunk_bytes": MAX_CHUNK,
        "block_clone": { "supported": state.hub.store.cloner.supported(), "mechanism": state.hub.store.cloner.name(),
                         "block_size": state.hub.store.cloner.block_size() },
        "scan": { "enabled": state.hub.scanner.policy.enabled, "rules_version": crate::scan::RULES_VERSION },
        "signing": state.hub.signer.is_some(),
    })
}

pub async fn handle(State(state): State<Arc<AppState>>, req: Request) -> Response<Body> {
    let start = std::time::Instant::now();
    let (parts, body) = req.into_parts();
    let rest = parts
        .uri
        .path()
        .strip_prefix("/hub/v1")
        .unwrap_or("")
        .trim_matches('/')
        .to_string();
    let query = parts.uri.query().unwrap_or("").to_string();
    // Only routes that exist become labels, so clients cannot grow the metrics.
    let label = match rest.split('/').next().unwrap_or("") {
        "" => "capabilities",
        l @ ("keys" | "scans" | "stats" | "chunks" | "recipes" | "lfs") => l,
        _ => "unknown",
    };
    let res = route(&state, &parts.method, &parts.headers, &rest, &query, body).await;
    state
        .hub
        .metrics
        .request("hub", label, res.status().as_u16(), start.elapsed());
    res
}

async fn route(
    state: &Arc<AppState>,
    method: &Method,
    headers: &HeaderMap,
    rest: &str,
    query: &str,
    body: Body,
) -> Response<Body> {
    let hub = &state.hub;
    let auth = header_str(headers, "authorization");
    let parts: Vec<&str> = rest.split('/').collect();
    if let ["lfs", kind, oid] = parts.as_slice() {
        return super::hf_api::lfs_endpoint(state, method, headers, kind, oid, query, body).await;
    }
    match (method.clone(), parts.as_slice()) {
        (Method::GET, [""]) => json_response(200, &capabilities(state)),
        (Method::GET, ["keys"]) => {
            let keys: Vec<serde_json::Value> = hub
                .signer
                .iter()
                .map(|s| serde_json::json!({ "id": s.key_id(), "alg": "ecdsa-p256-sha256", "public_key_pem": s.public_pem() }))
                .collect();
            json_response(200, &serde_json::json!({ "keys": keys }))
        }
        (Method::GET, ["scans", hex]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "the repo query parameter names a valid repository" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Read) {
                return deny(state, headers, e);
            }
            let recs = if hub.repos.blob_visible(&repo, hex) {
                hub.scanner.lookup(hex)
            } else {
                Vec::new()
            };
            if recs.is_empty() {
                return json_response(
                    404,
                    &serde_json::json!({ "error": "no scan result for this digest" }),
                );
            }
            json_response(200, &serde_json::json!({ "sha256": hex, "results": recs }))
        }
        (Method::GET, ["stats"]) => {
            match hub.auth.authenticate(auth) {
                Ok(p) if p.admin => {}
                Ok(_) => return json_response(403, &serde_json::json!({ "error": "admin only" })),
                Err(e) => return deny(state, headers, e),
            }
            let h = hub.clone();
            let v = tokio::task::spawn_blocking(move || super::maint::stats(&h))
                .await
                .unwrap_or_default();
            json_response(200, &v)
        }
        (Method::POST, ["chunks", "missing"]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "the repo query parameter names a valid repository" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Write) {
                return deny(state, headers, e);
            }
            let bytes =
                match read_limited(body, (MAX_MISSING_IDS * 70) as u64, state.limits.body_idle)
                    .await
                {
                    Ok(b) => b,
                    Err(_) => {
                        return json_response(
                            413,
                            &serde_json::json!({ "error": "request too large" }),
                        )
                    }
                };
            let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                return json_response(400, &serde_json::json!({ "error": "body is not JSON" }));
            };
            let Some(ids) = v["ids"]
                .as_array()
                .and_then(|a| a.iter().map(|x| x.as_str()).collect::<Option<Vec<&str>>>())
            else {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "ids is a list of chunk id strings" }),
                );
            };
            if ids.len() > MAX_MISSING_IDS {
                return json_response(413, &serde_json::json!({ "error": "too many ids" }));
            }
            let mut parsed = Vec::with_capacity(ids.len());
            for id in ids {
                match ChunkId::from_hex(id) {
                    Some(c) => parsed.push((id.to_string(), c)),
                    None => {
                        return json_response(
                            400,
                            &serde_json::json!({ "error": format!("{id:?} is not a chunk id") }),
                        )
                    }
                }
            }
            // Each absent id stats the pending file: keep the batch off the async workers.
            let h = hub.clone();
            let missing: Vec<String> = match tokio::task::spawn_blocking(move || {
                parsed
                    .into_iter()
                    .filter(|(_, c)| !h.store.has_chunk(c))
                    .map(|(id, _)| id)
                    .collect()
            })
            .await
            {
                Ok(m) => m,
                Err(e) => {
                    return json_response(500, &serde_json::json!({ "error": e.to_string() }))
                }
            };
            json_response(200, &serde_json::json!({ "missing": missing }))
        }
        (Method::POST, ["chunks"]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "the repo query parameter names a valid repository" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Write) {
                return deny(state, headers, e);
            }
            let stored = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let carry = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
            let sink = {
                let (h, stored, carry) = (hub.clone(), stored.clone(), carry.clone());
                move |block: &[u8]| -> std::io::Result<()> {
                    let invalid = |m: &str| {
                        std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string())
                    };
                    let mut buf = carry.lock().unwrap();
                    buf.extend_from_slice(block);
                    let mut at = 0usize;
                    while buf.len() - at >= 36 {
                        let id = ChunkId(buf[at..at + 32].try_into().unwrap());
                        let len =
                            u32::from_le_bytes(buf[at + 32..at + 36].try_into().unwrap()) as usize;
                        if len > MAX_CHUNK {
                            return Err(invalid("bad chunk length"));
                        }
                        if buf.len() - at - 36 < len {
                            break;
                        }
                        h.store
                            .put_pending(&id, &buf[at + 36..at + 36 + len])
                            .map_err(|e| match e {
                                StoreError::Invalid(m) => invalid(&m),
                                other => std::io::Error::other(other.to_string()),
                            })?;
                        at += 36 + len;
                        stored.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    buf.drain(..at);
                    Ok(())
                }
            };
            let limit = 2 * MAX_CHUNK as u64 + (16 << 20);
            match pump(body, state.limits.body_idle, Some(limit), sink).await {
                Ok(_) if carry.lock().unwrap().is_empty() => json_response(
                    201,
                    &serde_json::json!({ "stored": stored.load(std::sync::atomic::Ordering::Relaxed) }),
                ),
                Ok(_) => json_response(
                    400,
                    &serde_json::json!({ "error": "truncated chunk frame" }),
                ),
                Err(e) => json_response(e.status(), &serde_json::json!({ "error": e.message() })),
            }
        }
        (Method::PUT, ["chunks", id]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "the repo query parameter names a valid repository" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Write) {
                return deny(state, headers, e);
            }
            let Some(cid) = ChunkId::from_hex(id) else {
                return json_response(400, &serde_json::json!({ "error": "not a chunk id" }));
            };
            let bytes = match read_limited(body, MAX_CHUNK as u64, state.limits.body_idle).await {
                Ok(b) => b,
                Err(PumpError::TooLarge) => {
                    return json_response(413, &serde_json::json!({ "error": "chunk too large" }))
                }
                Err(_) => {
                    return json_response(
                        400,
                        &serde_json::json!({ "error": "could not read the body" }),
                    )
                }
            };
            let h = hub.clone();
            match tokio::task::spawn_blocking(move || h.store.put_pending(&cid, &bytes)).await {
                Ok(Ok(())) => empty(201),
                Ok(Err(StoreError::Invalid(m))) => {
                    json_response(400, &serde_json::json!({ "error": m }))
                }
                Ok(Err(e)) => json_response(500, &serde_json::json!({ "error": e.to_string() })),
                Err(e) => json_response(500, &serde_json::json!({ "error": e.to_string() })),
            }
        }
        (Method::PUT, ["recipes", hex]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) || !super::store::is_hex_digest(hex) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "a valid repo and sha256 are required" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Write) {
                return deny(state, headers, e);
            }
            let bytes = match read_limited(body, 64 << 20, state.limits.body_idle).await {
                Ok(b) => b,
                Err(_) => {
                    return json_response(413, &serde_json::json!({ "error": "recipe too large" }))
                }
            };
            let recipe = match Recipe::decode(&bytes) {
                Ok(r) => r,
                Err(m) => return json_response(400, &serde_json::json!({ "error": m })),
            };
            if recipe.size > state.limits.max_blob_bytes {
                return json_response(
                    413,
                    &serde_json::json!({ "error": "the blob is larger than this hub accepts" }),
                );
            }
            let h = hub.clone();
            let digest = format!("sha256:{hex}");
            let repo2 = repo.clone();
            let res = tokio::task::spawn_blocking(move || {
                let info = h.store.commit_recipe(&digest, &recipe)?;
                h.link_blob(&repo2, digest_hex(&info.digest).unwrap())
                    .map_err(|e| StoreError::Corrupt(e.message))?;
                h.record_ingest(
                    super::registry::Protocol::Hub,
                    &repo2,
                    &info.digest,
                    info.size,
                    info.existed,
                );
                Ok::<_, StoreError>(info)
            })
            .await;
            match res {
                Ok(Ok(info)) => {
                    hub.metrics.add("recipe_commits_total", 1);
                    empty(if info.existed { 200 } else { 201 })
                        .with("docker-content-digest", &info.digest)
                }
                Ok(Err(StoreError::Missing(ids))) => json_response(
                    409,
                    &serde_json::json!({ "error": "chunks are missing", "missing": ids.iter().map(|i| i.to_hex()).collect::<Vec<_>>() }),
                ),
                Ok(Err(StoreError::DigestMismatch { expected, actual })) => json_response(
                    400,
                    &OciError::digest_invalid(format!(
                        "the recipe assembles {actual}, not {expected}"
                    ))
                    .to_json(),
                ),
                Ok(Err(e)) => json_response(400, &serde_json::json!({ "error": e.to_string() })),
                Err(e) => json_response(500, &serde_json::json!({ "error": e.to_string() })),
            }
        }
        (Method::GET, ["recipes", hex]) => {
            let repo = query_param(query, "repo").unwrap_or_default();
            if !names::valid_repo(&repo) || !super::store::is_hex_digest(hex) {
                return json_response(
                    400,
                    &serde_json::json!({ "error": "a valid repo and sha256 are required" }),
                );
            }
            if let Err(e) = hub.auth.authorize(auth, &repo, Access::Read) {
                return deny(state, headers, e);
            }
            if !hub.repos.blob_visible(&repo, hex) {
                return json_response(
                    404,
                    &serde_json::json!({ "error": "blob unknown to this repository" }),
                );
            }
            let h = hub.clone();
            let hex = hex.to_string();
            match tokio::task::spawn_blocking(move || h.store.ensure_recipe(&hex)).await {
                Ok(Ok(r)) => {
                    let mut resp = Response::new(Body::from(Bytes::from(r.encode())));
                    resp.headers_mut()
                        .insert("content-type", super::http::hv(RECIPE_MEDIA_TYPE));
                    resp
                }
                Ok(Err(e)) => json_response(500, &serde_json::json!({ "error": e.to_string() })),
                Err(e) => json_response(500, &serde_json::json!({ "error": e.to_string() })),
            }
        }
        _ => json_response(404, &serde_json::json!({ "error": "no such hub endpoint" })),
    }
}
