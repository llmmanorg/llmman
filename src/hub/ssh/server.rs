//! The remote end, `llmman store-serve --stdio`, run by the client through ssh. It treats the
//! client as untrusted (names validated, every size and count bounded) and touches only the store
//! of the user it runs as.

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};

use super::engine::{self, Lazy, Progress, RecvCtx, Replies, SendCtx, Stats, Wire};
use super::graph;
use super::proto::{self, kind, Frame, Hello, RemoteError, CAP_CHUNKS, CAP_SIGS};
use crate::storage::oci::OciStore;

/// What a remote-supplied model name must be to be stored: a registry-style
/// reference, never a path, a URI, a digest pin or anything with a `..`.
pub fn check_name(resolved: &str) -> Result<()> {
    if resolved.len() > super::remote::MAX_NAME_LEN {
        bail!("the model name is too long");
    }
    if resolved.starts_with('/')
        || resolved.contains("://")
        || resolved.contains('\\')
        || resolved.contains('@')
        || resolved.chars().any(|c| c.is_control())
        || resolved
            .split('/')
            .any(|p| p == ".." || p == "." || p.is_empty())
    {
        bail!(
            "{resolved:?} is not a model name that can be transferred \
             (a local path, a URI, a digest pin or a name with empty or dot segments)"
        );
    }
    Ok(())
}

/// A name from the other end as the reference to store it under: resolved by
/// the shortname rules, checked, with the default tag filled in.
pub fn stored_name(raw: &str) -> Result<String> {
    let resolved = crate::shortnames::resolve(raw)?;
    check_name(&resolved)?;
    Ok(crate::storage::default_tag(&resolved))
}

fn report(wire: &Wire, e: &anyhow::Error) {
    let code = e
        .chain()
        .find_map(|c| c.downcast_ref::<RemoteError>())
        .map_or("error", |r| r.code.as_str())
        .to_string();
    let _ = wire.send(&proto::error_frame(&code, format!("{e:#}")));
}

/// Runs one session on `r` and `w`. Errors are reported to the client as an
/// ERROR frame; the return value is an error only when even that failed.
pub fn serve(r: Box<dyn Read + Send>, w: Box<dyn Write + Send>, store_root: &Path) -> Result<()> {
    serve_with(r, w, store_root, &ServeOpts::default())
}

/// What a test may change about a session.
#[derive(Default, Clone)]
pub struct ServeOpts {
    /// Free disk space to assume instead of asking the filesystem.
    pub free_space: Option<u64>,
    /// A cache directory other than the user's.
    pub cache: Option<std::path::PathBuf>,
}

pub fn serve_with(
    mut r: Box<dyn Read + Send>,
    w: Box<dyn Write + Send>,
    store_root: &Path,
    opts: &ServeOpts,
) -> Result<()> {
    let wire = Wire::new(w);
    wire.raw(proto::MARKER)?;
    let hello = Hello::local(&[CAP_CHUNKS, CAP_SIGS]);
    wire.send(&Frame::json(kind::HELLO, &hello))?;
    let client: Hello = match proto::read_frame(&mut r)? {
        Some(f) if f.kind == kind::HELLO => f.parse()?,
        Some(_) => bail!("the client did not start with HELLO"),
        None => return Ok(()),
    };
    if client.protocol != proto::PROTOCOL {
        let _ = wire.send(&proto::error_frame(
            "version",
            format!(
                "llmman {} here speaks ssh transfer protocol {}, but the client (llmman {}) speaks {}",
                hello.version, hello.protocol, client.version, client.protocol
            ),
        ));
        return Ok(());
    }
    let Some(req) = proto::read_frame(&mut r)? else {
        return Ok(());
    };
    let outcome = handle(req, r, &wire, store_root, client.has(CAP_CHUNKS), opts);
    if let Err(e) = outcome {
        report(&wire, &e);
    }
    Ok(())
}

fn handle(
    req: Frame,
    mut r: Box<dyn Read + Send>,
    wire: &Arc<Wire>,
    root: &Path,
    chunks: bool,
    opts: &ServeOpts,
) -> Result<()> {
    match req.kind {
        kind::PUSH => {
            let p: proto::PushReq = req.parse()?;
            let reference = stored_name(&p.name)?;
            let offer = proto::expect_frame(&mut r, kind::OFFER)?;
            let ctx = RecvCtx {
                oci: OciStore::open(root)?,
                hub: Arc::new(Lazy::new(root)),
                wire: wire.clone(),
                chunks,
                stats: Arc::new(Stats::default()),
                progress: Progress::silent(),
                force: p.force,
                what: format!("{reference} (received over ssh)"),
                cache: match &opts.cache {
                    Some(c) => c.clone(),
                    None => crate::default_cache()?,
                },
                free_space: opts.free_space,
                dry_run: false,
            };
            engine::receive_model(&ctx, &mut r, &offer, &reference)?;
            Ok(())
        }
        kind::PULL => {
            let p: proto::PullReq = req.parse()?;
            let store = OciStore::open(root)?;
            let name = crate::cmd::local_model_with(&p.name, &|| Ok(root.to_path_buf()))?;
            let desc = store.find(&name).map_err(|e| {
                let e = if e.is::<crate::storage::oci::NotFound>() {
                    anyhow!(crate::shortnames::not_found_message(&name)
                        .unwrap_or_else(|| format!("model not found: {name}")))
                } else {
                    e
                };
                anyhow!(RemoteError {
                    code: "not_found".into(),
                    message: format!("{e:#}")
                })
            })?;
            let stored = desc
                .annotations
                .as_ref()
                .and_then(|a| a.get("org.opencontainers.image.ref.name"))
                .cloned()
                .unwrap_or(name);
            check_name(&stored).with_context(|| format!("{stored} cannot be sent"))?;
            let built = graph::build_offer(&store, &stored, &stored)?;
            let ctx = SendCtx {
                oci: store,
                hub: Arc::new(Lazy::new(root)),
                wire: wire.clone(),
                chunks,
                stats: Arc::new(Stats::default()),
                progress: Progress::silent(),
                dry_run: false,
            };
            let replies = Replies::spawn(r);
            engine::send_model(&ctx, &replies, &built)?;
            Ok(())
        }
        kind::LIST => {
            let p: proto::ListReq = req.parse()?;
            let store = OciStore::open(root)?;
            let mut images = store.list()?;
            if let Some(filter) = &p.filter {
                let filter = crate::shortnames::resolve(filter)?;
                images.retain(|i| crate::cmd::list::matches_filter(&i.reference, &filter));
            }
            let entries = images
                .into_iter()
                .map(|i| proto::ListEntry {
                    reference: i.reference,
                    digest: i.digest,
                    media_type: i.media_type,
                    size: i.size,
                    modified: i
                        .modified_at
                        .map(|t| chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339()),
                })
                .collect();
            wire.send(&Frame::json(kind::LISTING, &proto::Listing { entries }))?;
            Ok(())
        }
        k => bail!("unknown request {}", proto::kind_name(k)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_could_escape_or_confuse_are_refused() {
        for bad in [
            "../../etc/passwd",
            "/etc/passwd",
            "docker.io/ai/../../x:v1",
            "docker.io/ai/m@sha256:00",
            "s3://bucket/key",
            "a\\b",
            "docker.io//m",
            "docker.io/./m",
            "m\0x",
        ] {
            let r = stored_name(bad);
            assert!(r.is_err(), "{bad:?} must be refused, got {r:?}");
        }
        assert_eq!(stored_name("gemma4").unwrap(), "docker.io/ai/gemma4:latest");
        assert_eq!(stored_name("gemma4:q4").unwrap(), "docker.io/ai/gemma4:q4");
        assert_eq!(
            stored_name("owner/repo").unwrap(),
            "hf.co/owner/repo:latest"
        );
        assert!(stored_name(&"a".repeat(600)).is_err());
    }
}
