//! Staging for Xet uploads. `huggingface_hub` 2.x with `hf_xet` installed sends every
//! LFS-sized file through the Xet protocol and has no fallback, so the hub runs the reference
//! CAS server of xet-core on a loopback port behind `/xet-cas`, takes the xorbs and the shard a
//! client uploads, and rebuilds each file into the ordinary blob store when a commit names it by
//! SHA-256. Nothing is served back over Xet: downloads are plain HTTP.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Response, StatusCode};
use futures::TryStreamExt;
use xet_client::cas_client::DirectAccessClient;
use xet_core_structures::merklehash::MerkleHash;
use xet_core_structures::metadata_shard::file_structs::MDBFileInfo;
use xet_core_structures::metadata_shard::streaming_shard::MDBMinimalShard;

use super::http::empty;

/// How long a token from `xet-write-token` is good for.
const TOKEN_TTL_SECS: u64 = 3600;
/// Staged data goes this long after the last upload request once every file was committed.
const QUIET: Duration = Duration::from_secs(120);
/// An upload nobody commits is dropped after this long.
const ABANDONED: Duration = Duration::from_secs(24 * 3600);

/// One file of an uploaded shard: where its bytes are, in order.
type Segments = Vec<(MerkleHash, u32, u32)>;

struct Running {
    addr: std::net::SocketAddr,
    client: Arc<dyn DirectAccessClient>,
    _stop: tokio::sync::oneshot::Sender<()>,
}

#[derive(Default)]
struct State {
    /// Shard files already read.
    scanned: HashSet<PathBuf>,
    /// SHA-256 (hex) to the segments of the file that has it.
    files: HashMap<String, (u64, Segments)>,
    committed: HashSet<String>,
    last_activity: Option<Instant>,
    first_staged: Option<Instant>,
}

pub struct XetCas {
    dir: PathBuf,
    /// Names the staging area in the URL clients are given. A client keeps a cache of what it
    /// uploaded per CAS URL and leaves it out of later uploads, so a new area (a restart, or the
    /// staged data dropped) must be a new URL or the client would skip data this hub no longer has.
    epoch: Mutex<String>,
    http: reqwest::Client,
    running: tokio::sync::Mutex<Option<Arc<Running>>>,
    state: Mutex<State>,
}

fn new_epoch() -> String {
    let mut b = [0u8; 8];
    getrandom::fill(&mut b).expect("the system has random bytes");
    hex::encode(b)
}

/// The requests the hub passes to the staging server: the ones an upload makes.
/// Global de-duplication, presigned xorb grants, reconstructions and the server's own
/// simulation controls are not offered, so a client takes the plain upload path.
fn allowed(method: &Method, rest: &str) -> bool {
    let parts: Vec<&str> = rest.split('/').collect();
    matches!(
        (method.as_str(), parts.as_slice()),
        ("HEAD" | "POST", ["v1", "xorbs", _, _]) | ("POST", ["v1" | "v2", "shards"])
    )
}

impl XetCas {
    /// Starts the staging server on a loopback port; whatever an earlier run left in `dir` goes.
    pub async fn start(dir: &Path) -> anyhow::Result<Arc<XetCas>> {
        let _ = std::fs::remove_dir_all(dir);
        let cas = Arc::new(XetCas {
            dir: dir.to_path_buf(),
            epoch: Mutex::new(new_epoch()),
            http: reqwest::Client::builder().no_proxy().build()?,
            running: tokio::sync::Mutex::new(None),
            state: Mutex::new(State::default()),
        });
        cas.running().await?;
        let weak = Arc::downgrade(&cas);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(60));
            loop {
                tick.tick().await;
                let Some(cas) = weak.upgrade() else { break };
                cas.sweep().await;
            }
        });
        Ok(cas)
    }

    async fn running(&self) -> anyhow::Result<Arc<Running>> {
        let mut slot = self.running.lock().await;
        if let Some(r) = slot.as_ref() {
            return Ok(r.clone());
        }
        std::fs::create_dir_all(&self.dir)?;
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
        let addr = listener.local_addr()?;
        let ctx = xet_runtime::core::XetContext::default().map_err(|e| anyhow::anyhow!("{e}"))?;
        let server = xet_client::cas_client::LocalServer::new(
            ctx,
            xet_client::cas_client::LocalServerConfig {
                data_directory: self.dir.clone(),
                host: addr.ip().to_string(),
                port: addr.port(),
                in_memory: false,
            },
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let client = server.client();
        let (stop, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let _ = server.serve_until_stopped(listener, rx).await;
        });
        let r = Arc::new(Running {
            addr,
            client,
            _stop: stop,
        });
        *slot = Some(r.clone());
        Ok(r)
    }

    /// The path segment after `/xet-cas/` that this staging area answers to.
    pub fn epoch(&self) -> String {
        self.epoch.lock().unwrap().clone()
    }

    fn touch(&self) {
        let mut st = self.state.lock().unwrap();
        let now = Instant::now();
        st.last_activity = Some(now);
        st.first_staged.get_or_insert(now);
    }

    /// Passes an upload request to the staging server and streams its answer back.
    pub async fn forward(
        &self,
        method: &Method,
        rest: &str,
        query: Option<&str>,
        headers: &HeaderMap,
        body: Body,
    ) -> Response<Body> {
        if !allowed(method, rest) {
            return empty(404);
        }
        let Ok(running) = self.running().await else {
            return empty(503);
        };
        self.touch();
        let mut url = format!("http://{}/{rest}", running.addr);
        if let Some(q) = query {
            url.push('?');
            url.push_str(q);
        }
        let mut rq = self.http.request(
            reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::GET),
            url,
        );
        for (k, v) in headers {
            if !matches!(
                k.as_str(),
                "host" | "authorization" | "connection" | "transfer-encoding" | "content-length"
            ) {
                rq = rq.header(k.as_str(), v.as_bytes());
            }
        }
        if *method == Method::POST {
            rq = rq.body(reqwest::Body::wrap_stream(
                body.into_data_stream().map_err(std::io::Error::other),
            ));
        }
        match rq.send().await {
            Ok(r) => {
                let status =
                    StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let heads = r.headers().clone();
                let mut out = Response::new(Body::from_stream(r.bytes_stream()));
                *out.status_mut() = status;
                for (k, v) in &heads {
                    if !matches!(
                        k.as_str(),
                        "connection" | "transfer-encoding" | "content-length"
                    ) {
                        out.headers_mut().append(k.clone(), v.clone());
                    }
                }
                self.touch();
                out
            }
            Err(_) => empty(502),
        }
    }

    /// Reads the shards uploaded since the last call: each file's SHA-256 is in its metadata.
    fn scan_shards(&self) {
        let Ok(entries) = std::fs::read_dir(self.dir.join("shards")) else {
            return;
        };
        for e in entries.flatten() {
            let path = e.path();
            if path.extension().is_none_or(|x| x != "mdb")
                || self.state.lock().unwrap().scanned.contains(&path)
            {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(shard) =
                MDBMinimalShard::from_reader(&mut std::io::Cursor::new(bytes), true, false)
            else {
                continue;
            };
            let mut st = self.state.lock().unwrap();
            for i in 0..shard.num_files() {
                let Some(view) = shard.file(i) else { continue };
                let info = MDBFileInfo::from(view);
                let Some(ext) = &info.metadata_ext else {
                    continue;
                };
                let segments: Segments = info
                    .segments
                    .iter()
                    .map(|s| (s.xorb_hash, s.chunk_index_start, s.chunk_index_end))
                    .collect();
                st.files
                    .insert(ext.sha256.hex(), (info.file_size(), segments));
            }
            st.scanned.insert(path);
        }
    }

    /// Writes the file with SHA-256 `oid` to `sink`, in order, a segment at a time.
    /// `Ok(false)` when no uploaded shard names it, or its size is not `size`.
    pub async fn read_file(
        &self,
        oid: &str,
        size: Option<u64>,
        mut sink: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> anyhow::Result<bool> {
        self.scan_shards();
        let found = self.state.lock().unwrap().files.get(oid).cloned();
        let Some((len, segments)) = found else {
            return Ok(false);
        };
        if size.is_some_and(|s| s != len) {
            return Ok(false);
        }
        let running = self.running().await?;
        let mut written = 0u64;
        for (xorb, start, end) in segments {
            let parts = running
                .client
                .get_xorb_ranges(&xorb, vec![(start, end)])
                .await
                .map_err(|e| anyhow::anyhow!("read an uploaded xorb: {e}"))?;
            for part in parts {
                written += part.len() as u64;
                sink(&part)?;
            }
        }
        anyhow::ensure!(
            written == len,
            "the uploaded file has {written} bytes, its shard says {len}"
        );
        self.touch();
        Ok(true)
    }

    /// A commit stored the file with SHA-256 `oid`.
    pub fn committed(&self, oid: &str) {
        self.state.lock().unwrap().committed.insert(oid.to_string());
    }

    /// Drops the staged data once every uploaded file was committed and the server was quiet,
    /// or an upload was abandoned.
    async fn sweep(&self) {
        self.scan_shards();
        let drop_now = {
            let st = self.state.lock().unwrap();
            let Some(first) = st.first_staged else {
                return;
            };
            let quiet = st.last_activity.is_some_and(|t| t.elapsed() > QUIET);
            let all_committed =
                !st.files.is_empty() && st.files.keys().all(|k| st.committed.contains(k));
            (all_committed && quiet) || first.elapsed() > ABANDONED
        };
        if !drop_now {
            return;
        }
        let mut slot = self.running.lock().await;
        *slot = None;
        *self.epoch.lock().unwrap() = new_epoch();
        let _ = std::fs::remove_dir_all(&self.dir);
        *self.state.lock().unwrap() = State::default();
    }
}

/// The bearer token the hub gives out for `repo`: `exp:signature:repo`.
pub fn issue_token(hub: &super::registry::Hub, repo: &str) -> (String, u64) {
    let exp = super::auth::Auth::now_secs() + TOKEN_TTL_SECS;
    let sig = hub.auth.url_sig(&format!("xet|{repo}|{exp}"));
    (format!("{exp}:{sig}:{repo}"), exp)
}

fn token_ok(hub: &super::registry::Hub, headers: &HeaderMap) -> bool {
    let Some(tok) = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    else {
        return false;
    };
    let mut p = tok.splitn(3, ':');
    let (Some(exp), Some(sig), Some(repo)) = (p.next(), p.next(), p.next()) else {
        return false;
    };
    exp.parse::<u64>()
        .is_ok_and(|e| e >= super::auth::Auth::now_secs())
        && hub.auth.url_sig_ok(&format!("xet|{repo}|{exp}"), sig)
}

/// `/xet-cas/...`: the staging server behind a token the hub issued.
pub async fn handle(
    axum::extract::State(state): axum::extract::State<Arc<super::server::AppState>>,
    req: axum::extract::Request,
) -> Response<Body> {
    let hub = &state.hub;
    if !token_ok(hub, req.headers()) {
        return empty(401);
    }
    let Some(cas) = hub.xet.get().cloned() else {
        return empty(404);
    };
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().strip_prefix("/xet-cas/").unwrap_or("");
    let Some((epoch, rest)) = path.split_once('/') else {
        return empty(404);
    };
    if epoch != cas.epoch() {
        return empty(404);
    }
    cas.forward(&parts.method, rest, parts.uri.query(), &parts.headers, body)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_requests_of_an_upload_reach_the_staging_server() {
        let h = Method::HEAD;
        let p = Method::POST;
        let g = Method::GET;
        assert!(allowed(&h, "v1/xorbs/default/ab"));
        assert!(allowed(&p, "v1/xorbs/default/ab"));
        assert!(allowed(&p, "v1/shards"));
        assert!(allowed(&p, "v2/shards"));
        for (m, path) in [
            (&g, "v1/chunks/default/ab"),
            (&p, "v1/xorb-grants/default/ab"),
            (&g, "v1/reconstructions/ab"),
            (&g, "v2/reconstructions/ab"),
            (&g, "simulation/ping"),
            (&p, "simulation/set_config"),
            (&g, "v1/get_xorb/default/ab/"),
            (&g, "v1/xorbs/default/ab"),
            (&p, "v1/shards/extra"),
        ] {
            assert!(!allowed(m, path), "{m} {path}");
        }
    }

    #[test]
    fn a_token_names_its_expiry_and_repository() {
        let dir = tempfile::tempdir().unwrap();
        let hub =
            super::super::registry::Hub::open(super::super::registry::HubOptions::new(dir.path()))
                .unwrap();
        let (tok, exp) = issue_token(&hub, "o/r");
        assert!(tok.starts_with(&format!("{exp}:")) && tok.ends_with(":o/r"));
        let mut h = HeaderMap::new();
        h.insert("authorization", format!("Bearer {tok}").parse().unwrap());
        assert!(token_ok(&hub, &h));
        h.insert(
            "authorization",
            format!("Bearer {}", tok.replace(":o/r", ":o/other"))
                .parse()
                .unwrap(),
        );
        assert!(!token_ok(&hub, &h));
        h.insert("authorization", "Bearer 1:x:o/r".parse().unwrap());
        assert!(!token_ok(&hub, &h));
    }
}
