//! The HTTP server: routes both protocols and the hub's own endpoints over
//! one [`Hub`], serves plain HTTP or TLS, shuts down gracefully.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use axum::body::{Body, HttpBody};
use axum::extract::{Request, State};
use axum::http::Response;
use axum::routing::{any, get};
use axum::Router;
use bytes::Bytes;
use futures::{Stream, StreamExt};

use super::registry::Hub;

/// How much of a refused request's body is read and thrown away so the
/// connection can be reused; past it the connection is closed instead.
const DRAIN_MAX: u64 = 16 << 20;
const DRAIN_TIME: Duration = Duration::from_secs(10);

/// The request body as the handler sees it. If the handler drops it unread,
/// the rest is parked in `shared` for [`timeout_wrap`] to drain.
struct Tracked {
    inner: Option<axum::body::BodyDataStream>,
    shared: Arc<Shared>,
}

#[derive(Default)]
struct Shared {
    ended: std::sync::atomic::AtomicBool,
    rest: std::sync::Mutex<Option<axum::body::BodyDataStream>>,
}

impl Stream for Tracked {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let Some(inner) = self.inner.as_mut() else {
            return std::task::Poll::Ready(None);
        };
        let r = inner.poll_next_unpin(cx);
        if let std::task::Poll::Ready(None) = r {
            self.shared
                .ended
                .store(true, std::sync::atomic::Ordering::Release);
        }
        r
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        if !self.shared.ended.load(std::sync::atomic::Ordering::Acquire) {
            *self.shared.rest.lock().unwrap() = self.inner.take();
        }
    }
}

/// Reads and discards what is left of a refused request's body; false when
/// it is too long, too slow or broken, so the connection cannot be kept.
async fn drain(mut rest: axum::body::BodyDataStream) -> bool {
    let read = async {
        let mut n = 0u64;
        while let Some(chunk) = rest.next().await {
            match chunk {
                Ok(b) => n += b.len() as u64,
                Err(_) => return false,
            }
            if n > DRAIN_MAX {
                return false;
            }
        }
        true
    };
    tokio::time::timeout(DRAIN_TIME, read)
        .await
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub struct Limits {
    pub max_blob_bytes: u64,
    /// A request body that sends nothing for this long is dropped.
    pub body_idle: Duration,
    /// Time allowed for a request that is not a bulk transfer.
    pub request_timeout: Duration,
    pub max_commit_line: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_blob_bytes: u64::MAX,
            body_idle: Duration::from_secs(60),
            request_timeout: Duration::from_secs(120),
            max_commit_line: 64 << 20,
        }
    }
}

pub struct AppState {
    pub hub: Arc<Hub>,
    pub tls: bool,
    pub limits: Limits,
}

async fn healthz() -> &'static str {
    "ok\n"
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response<Body> {
    let hub = &state.hub;
    let c = &hub.store.counters;
    let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64;
    let body = hub.metrics.render(&[
        ("blobs_ingested", ld(&c.blobs_ingested)),
        ("bytes_ingested", ld(&c.bytes_ingested)),
        ("whole_blob_dedup_hits", ld(&c.whole_blob_hits)),
        ("whole_blob_dedup_bytes", ld(&c.whole_blob_hit_bytes)),
        ("chunk_matched_bytes", ld(&c.chunk_matched_bytes)),
        ("cloned_bytes", ld(&c.cloned_bytes)),
        (
            "clone_lost_to_alignment_bytes",
            ld(&c.clone_lost_to_alignment_bytes),
        ),
        ("bytes_served", ld(&c.bytes_served)),
        ("chunks_received_bytes", ld(&c.chunks_received_bytes)),
        ("chunk_index_entries", hub.store.chunk_count() as f64),
        ("repositories", hub.repos.names().len() as f64),
        ("uploads_in_progress", hub.uploads.count() as f64),
    ]);
    let mut r = Response::new(Body::from(body));
    r.headers_mut()
        .insert("content-type", super::http::hv("text/plain; version=0.0.4"));
    r
}

async fn timeout_wrap(
    State(state): State<Arc<AppState>>,
    mut req: Request,
    next: axum::middleware::Next,
) -> Response<Body> {
    // An HTTP/2 request names its host in `:authority`, which hyper leaves in the URI.
    if !req.headers().contains_key(axum::http::header::HOST) {
        let host = req
            .uri()
            .authority()
            .and_then(|a| axum::http::HeaderValue::from_str(a.as_str()).ok());
        if let Some(h) = host {
            req.headers_mut().insert(axum::http::header::HOST, h);
        }
    }
    // A refused request whose body was not read would leave unread bytes on
    // the connection, which a client then resets or reuses and fails on.
    let tracked = if req.body().is_end_stream() {
        None
    } else {
        let shared = Arc::new(Shared::default());
        let (parts, body) = req.into_parts();
        let body = Body::from_stream(Tracked {
            inner: Some(body.into_data_stream()),
            shared: shared.clone(),
        });
        req = Request::from_parts(parts, body);
        Some(shared)
    };
    let http1 = req.version() < axum::http::Version::HTTP_2;
    // Bulk transfers stream for as long as they make progress (the body
    // idle timeout covers them); every other request has a time budget.
    let bulk = matches!(
        req.method(),
        &axum::http::Method::PUT | &axum::http::Method::PATCH | &axum::http::Method::POST
    ) || (req.uri().path().contains("/blobs/")
        && !req.uri().path().contains("/blobs/uploads/"))
        || req.uri().path().contains("/resolve/");
    let mut resp = if bulk {
        next.run(req).await
    } else {
        match tokio::time::timeout(state.limits.request_timeout, next.run(req)).await {
            Ok(r) => r,
            Err(_) => super::http::empty(504),
        }
    };
    if let Some(shared) = tracked {
        if resp.status().as_u16() >= 400
            && http1
            && !shared.ended.load(std::sync::atomic::Ordering::Acquire)
        {
            let rest = shared.rest.lock().unwrap().take();
            let kept = match rest {
                Some(rest) => drain(rest).await,
                None => false,
            };
            if !kept {
                resp.headers_mut().insert(
                    axum::http::header::CONNECTION,
                    axum::http::HeaderValue::from_static("close"),
                );
            }
        }
    }
    resp
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/v2", any(super::oci_api::handle))
        .route("/v2/", any(super::oci_api::handle))
        .route("/v2/*rest", any(super::oci_api::handle))
        .route("/xet-cas/*rest", any(super::xet::handle))
        .route("/hub/v1", any(super::hub_proto::handle))
        .route("/hub/v1/*rest", any(super::hub_proto::handle))
        .fallback(super::hf_api::handle)
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            timeout_wrap,
        ))
        .with_state(state)
}

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub listen: SocketAddr,
    pub tls: Option<(std::path::PathBuf, std::path::PathBuf)>,
    pub limits: Limits,
}

/// Starts the periodic maintenance a long-running hub needs.
pub fn spawn_maintenance(hub: Arc<Hub>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(600));
        loop {
            tick.tick().await;
            let h = hub.clone();
            let _ = tokio::task::spawn_blocking(move || {
                h.uploads.sweep(h.opts.upload_ttl);
                super::hf_api::forget_swept_lfs_uploads();
                h.store
                    .sweep_pending(std::time::Duration::from_secs(24 * 3600));
            })
            .await;
        }
    });
}

/// Binds and serves until `shutdown` resolves; returns the bound address through `bound`.
pub async fn serve(
    hub: Arc<Hub>,
    cfg: ServeConfig,
    bound: Option<tokio::sync::oneshot::Sender<SocketAddr>>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let state = Arc::new(AppState {
        hub: hub.clone(),
        tls: cfg.tls.is_some(),
        limits: cfg.limits,
    });
    {
        let h = hub.clone();
        let _ = tokio::task::spawn_blocking(move || {
            h.uploads.sweep(h.opts.upload_ttl);
            super::hf_api::forget_swept_lfs_uploads();
            h.store
                .sweep_pending(std::time::Duration::from_secs(24 * 3600));
        })
        .await;
    }
    hub.drop_interrupted_scans();
    // Results made by an older scanner rules version are re-scanned in the background.
    {
        let h = hub.clone();
        tokio::task::spawn_blocking(move || match super::maint::rescan(&h, false) {
            Ok(r) if r.rescanned > 0 => super::metrics::log_event(
                "info",
                "rescan",
                serde_json::json!({ "rescanned": r.rescanned, "now_blocked": r.now_blocked }),
            ),
            Ok(_) => {}
            Err(e) => super::metrics::log_event(
                "error",
                "rescan_failed",
                serde_json::json!({ "error": format!("{e:#}") }),
            ),
        });
    }
    spawn_maintenance(hub);
    let app = router(state).into_make_service_with_connect_info::<SocketAddr>();
    let listener = tokio::net::TcpListener::bind(cfg.listen)
        .await
        .with_context(|| format!("listen on {}", cfg.listen))?;
    let addr = listener.local_addr()?;
    if let Some(b) = bound {
        let _ = b.send(addr);
    }
    match cfg.tls {
        None => {
            // Small replies (headers, then body) must not wait for a delayed ACK.
            axum::serve(listener, app)
                .tcp_nodelay(true)
                .with_graceful_shutdown(shutdown)
                .await?;
        }
        Some((cert, key)) => {
            let _ = rustls::crypto::ring::default_provider().install_default();
            let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(&cert, &key)
                .await
                .with_context(|| {
                    format!(
                        "load TLS certificate {} and key {}",
                        cert.display(),
                        key.display()
                    )
                })?;
            let handle = axum_server::Handle::new();
            tokio::spawn({
                let handle = handle.clone();
                async move {
                    shutdown.await;
                    handle.graceful_shutdown(Some(Duration::from_secs(30)));
                }
            });
            axum_server::from_tcp_rustls(listener.into_std()?, config)
                .map(|tls| tls.acceptor(axum_server::accept::NoDelayAcceptor::new()))
                .handle(handle)
                .serve(app)
                .await?;
        }
    }
    Ok(())
}
