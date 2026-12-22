//! BitTorrent: `magnet:?xt=urn:btih:…`, `torrent://<hash>`, an `https://…/x.torrent`
//! URL, or an absolute path to a `.torrent` file.
//!
//! The pull names the torrent (a magnet becomes `torrent://<hash>/<name>`,
//! see [`reference`]; a stored name is a cache hit with no network), learns
//! its file list from the `.torrent` or the swarm (a torrent with an unsafe
//! path, a link, or too many files is refused whole, see [`files`]), picks
//! the files [`super::packable_paths`] keeps, downloads them into
//! `blobs/tmp/torrent-<hash>/data/` (beside the blob store, so the move is a
//! rename) and stores them with [`super::pack_as_model_pack`].
//!
//! A pull that stops keeps that directory; the next pull re-checks it
//! against the piece hashes and fetches the rest.
//!
//! Peers and trackers see this machine's IP address. By default llmman
//! accepts no inbound connections and stops sharing when the download ends;
//! see `[torrent]` in docs/configuration.md.

mod files;
pub(crate) mod reference;
mod swarm;
#[cfg(test)]
pub(crate) mod tests;

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use bytes::Bytes;

pub(crate) use reference::{is_metainfo_path, is_ref};

use super::{ensure_room, pack_as_model_pack, PackFile, Target};
use crate::hf::oci;
use reference::{InfoHash, Metainfo, Parsed, Swarm};
use swarm::{Client, Metadata, Settings};

const STAGING_PREFIX: &str = "torrent-";
const SAVED_METAINFO: &str = "metainfo.torrent";

pub(crate) async fn pull(reference: &str, target: &Target<'_>) -> Result<()> {
    pull_with(reference, target, Settings::from_config()?).await
}

/// The lock file of staging directory `dir`. It sits beside the directory so
/// removing the directory never replaces the file other pulls wait on.
pub(crate) fn staging_lock_path(dir: &Path) -> PathBuf {
    let mut name = dir.as_os_str().to_owned();
    name.push(".lock");
    PathBuf::from(name)
}

/// The staging directory of one torrent, locked so two pulls do not share it.
struct Staging {
    dir: PathBuf,
    lock: Option<crate::managed::InstallLock>,
    /// Files may be there that a later pull can reuse.
    keep: bool,
}

impl Staging {
    fn open(layout: &Path, hash: &InfoHash) -> Result<Self> {
        let tmp = layout.join("blobs").join("tmp");
        std::fs::create_dir_all(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let dir = tmp.join(format!("{STAGING_PREFIX}{}", hash.hex()));
        let lock = crate::managed::InstallLock::acquire_file(
            &staging_lock_path(&dir),
            "another llmman process is pulling this torrent; waiting for it to finish",
        )?;
        Ok(Self {
            // Keep what an earlier pull left if this one fails early.
            keep: dir.join("data").is_dir(),
            dir,
            lock: Some(lock),
        })
    }

    fn data(&self) -> PathBuf {
        self.dir.join("data")
    }

    fn saved_metainfo(&self) -> PathBuf {
        self.dir.join(SAVED_METAINFO)
    }

    fn finish(mut self) {
        self.keep = false;
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
        // Released last: a waiting pull must not see a half-removed directory.
        self.lock.take();
    }
}

async fn pull_with(reference: &str, target: &Target<'_>, settings: Settings) -> Result<()> {
    let parsed = reference::parse(reference)?.context("not a torrent reference")?;
    let (canonical, swarm, from_file) = match parsed {
        Parsed::Swarm(swarm) => {
            let swarm = reference::with_hints(swarm);
            (reference::canonical(&swarm), swarm, None)
        }
        Parsed::Metainfo(source) => {
            let meta = read_metainfo_source(&source).await?;
            let swarm = reference::with_hints(Swarm {
                hash: meta.hash,
                name: Some(meta.name.clone()),
                trackers: swarm::trackers_of(&meta.torrent),
                peers: Vec::new(),
            });
            let canonical = match &source {
                Metainfo::Url(url) => reference::redact(url),
                Metainfo::Path(path) => path.clone(),
            };
            (canonical, swarm, Some(meta))
        }
    };
    let label = if swarm.name.is_some() {
        reference::display(&canonical)
    } else {
        canonical.clone()
    };

    if cached(target, &canonical, &swarm.hash, &label)? {
        return Ok(());
    }

    let mut staging = Staging::open(target.layout_dir, &swarm.hash)?;
    // Another pull may have stored it while this one waited for the lock.
    if cached(target, &canonical, &swarm.hash, &label)? {
        return Ok(());
    }
    let mut client: Option<Client> = None;
    let result = fetch(
        &label,
        target,
        &settings,
        &mut staging,
        &mut client,
        &swarm,
        from_file,
    )
    .await;
    if let Some(client) = client {
        client.stop().await;
    }
    let (meta, plan) = result?;

    let data = staging.data();
    let mut packed = Vec::with_capacity(plan.files.len());
    for (_, rel, len) in &plan.files {
        let path = staged_path(&data, rel);
        let found = std::fs::symlink_metadata(&path)
            .with_context(|| format!("the download left no file {rel}"))?;
        if !found.file_type().is_file() || found.len() != *len {
            bail!("the download left {rel} with the wrong type or size");
        }
        packed.push(PackFile {
            local_path: path,
            relative_path: rel.clone(),
            owned: true,
            stored: None,
            hashed: None,
        });
    }
    progress_status(target, "storing");
    pack_as_model_pack(
        target,
        &canonical,
        &reference::clean_name(&meta.name),
        packed,
        "no model files found in the torrent".to_string(),
    )?;
    staging.finish();
    Ok(())
}

fn staged_path(data: &Path, rel: &str) -> PathBuf {
    rel.split('/')
        .fold(data.to_path_buf(), |p, part| p.join(part))
}

/// The bytes a file of `len` still needs on disk. Counts allocated space, not
/// length, because the client may preallocate a sparse file.
fn bytes_needed(path: &Path, len: u64) -> u64 {
    len.saturating_sub(allocated(path).unwrap_or(0))
}

#[cfg(unix)]
fn allocated(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt as _;
    let found = std::fs::symlink_metadata(path).ok()?;
    Some(found.blocks().saturating_mul(512))
}

#[cfg(windows)]
fn allocated(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt as _;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCompressedFileSizeW(name: *const u16, high: *mut u32) -> u32;
    }
    const INVALID: u32 = u32::MAX;
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut high = 0u32;
    // SAFETY: `name` is NUL-terminated and `high` is a plain u32.
    let low = unsafe { GetCompressedFileSizeW(name.as_ptr(), &mut high) };
    if low == INVALID && std::io::Error::last_os_error().raw_os_error() != Some(0) {
        return None;
    }
    Some(u64::from(high) << 32 | u64::from(low))
}

#[cfg(not(any(unix, windows)))]
fn allocated(_: &Path) -> Option<u64> {
    None
}

fn progress_status(target: &Target<'_>, status: &str) {
    crate::hf::progress::set_status(target.progress_key, status);
}

/// Whether the torrent is already stored, with no network, under `canonical`
/// or another name of the same torrent (which then gets this name too).
fn cached(target: &Target<'_>, canonical: &str, hash: &InfoHash, label: &str) -> Result<bool> {
    if target.store_as.is_some() {
        return Ok(false);
    }
    if target.report_cached(canonical, label)? {
        return Ok(true);
    }
    let prefix = format!("{}{}", reference::SCHEME, hash.hex());
    // Best effort: a failed alias lookup falls back to a normal pull.
    let Ok(store) = crate::storage::OciStore::open(target.layout_dir) else {
        return Ok(false);
    };
    let Ok(images) = store.list() else {
        return Ok(false);
    };
    let names = images
        .into_iter()
        .map(|image| image.reference)
        .filter(|name| name.starts_with(&prefix) && name != canonical);
    for name in names {
        if oci::check_cached(target.layout_dir, &name, Some(label)).unwrap_or(false)
            && oci::alias_manifest_ref(target.layout_dir, &name, canonical).is_ok()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Gets the metadata and downloads the chosen files into staging.
async fn fetch(
    reference: &str,
    target: &Target<'_>,
    settings: &Settings,
    staging: &mut Staging,
    client: &mut Option<Client>,
    swarm: &Swarm,
    from_file: Option<Metadata>,
) -> Result<(Metadata, files::Plan)> {
    let key = target.progress_key;
    let meta = match from_file {
        Some(meta) => meta,
        None => match saved_metainfo(staging, &swarm.hash) {
            Some(meta) => meta,
            None => {
                progress_status(target, "fetching torrent metadata");
                eprintln!("Looking  for peers of {}", swarm.hash.hex());
                let started = Client::start(settings.clone()).await?;
                let meta = client.insert(started).resolve(swarm).await?;
                meta
            }
        },
    };
    let plan = files::plan(&meta.entries)?;
    eprintln!(
        "Pulling  {} ({} of {} files, {} of {}, {} KiB pieces{})",
        reference::clean_name(&meta.name),
        plan.files.len(),
        meta.entries.iter().filter(|e| !e.padding).count(),
        crate::fmt::human_size(plan.bytes),
        crate::fmt::human_size(meta.total_bytes),
        meta.piece_length / 1024,
        if meta.private {
            ", private torrent"
        } else {
            ""
        },
    );
    let data = staging.data();
    let only: Vec<usize> = plan.files.iter().map(|(i, _, _)| *i).collect();
    ensure_room(
        reference,
        target,
        files::disk_spans(&meta.entries, &only, meta.piece_length)
            .iter()
            .map(|(rel, len)| bytes_needed(&staged_path(&data, rel), *len) as i64),
    )?;

    std::fs::create_dir_all(&data).with_context(|| format!("create {}", data.display()))?;
    write_saved_metainfo(staging, &meta.torrent)?;
    // A later pull can reuse what the client writes from here on.
    staging.keep = true;

    let started = match client.take() {
        Some(client) => client,
        None => Client::start(settings.clone()).await?,
    };
    let client = client.insert(started);
    client
        .download(&meta, &only, plan.bytes, &data, swarm, key)
        .await?;
    Ok((meta, plan))
}

/// The metainfo an earlier pull saved, if it still passes the checks and has
/// this hash.
fn saved_metainfo(staging: &Staging, hash: &InfoHash) -> Option<Metadata> {
    let bytes = std::fs::read(staging.saved_metainfo()).ok()?;
    let meta = swarm::read_metainfo(Bytes::from(bytes), "").ok()?;
    (meta.hash == *hash).then_some(meta)
}

fn write_saved_metainfo(staging: &Staging, torrent: &Bytes) -> Result<()> {
    // The metainfo can hold a private tracker's passkey.
    let path = staging.saved_metainfo();
    crate::fsutil::write_private(&path, torrent)
        .with_context(|| format!("write {}", path.display()))
}

/// The metainfo a `.torrent` URL or path names, read up to
/// [`files::MAX_METAINFO_BYTES`].
async fn read_metainfo_source(source: &Metainfo) -> Result<Metadata> {
    let (bytes, name) = match source {
        Metainfo::Path(path) => (
            read_bounded_file(Path::new(path))?,
            reference::metainfo_path_stem(path),
        ),
        Metainfo::Url(url) => (
            fetch_bounded(&reference::fetch_url(url)).await?,
            url_stem(url),
        ),
    };
    swarm::read_metainfo(Bytes::from(bytes), name)
}

fn url_stem(url: &str) -> &str {
    url.rsplit('/')
        .next()
        .and_then(|f| f.strip_suffix(".torrent"))
        .unwrap_or("")
}

fn too_large(what: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{what} is larger than {} bytes", files::MAX_METAINFO_BYTES)
}

fn read_bounded_file(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read as _;

    let meta =
        std::fs::metadata(path).with_context(|| format!("torrent file {}", path.display()))?;
    if !meta.is_file() {
        bail!("{} is not a file", path.display());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .take(files::MAX_METAINFO_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {}", path.display()))?;
    if bytes.len() > files::MAX_METAINFO_BYTES {
        return Err(too_large(path.display()));
    }
    Ok(bytes)
}

async fn fetch_bounded(url: &str) -> Result<Vec<u8>> {
    use futures::StreamExt as _;

    let shown = reference::display(url);
    // No redirect hop may downgrade an https reference to http.
    let response = crate::hf::api_client_builder()?
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.url().scheme() != "https" {
                attempt.error("redirected to a URL that is not https")
            } else if attempt.previous().len() >= 10 {
                attempt.error("too many redirects")
            } else {
                attempt.follow()
            }
        }))
        .build()
        .context("build the metainfo client")?
        .get(url)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("fetch {shown}"))?;
    let status = response.status();
    if !status.is_success() {
        let err = anyhow::anyhow!("fetch {shown}: HTTP {}", status.as_u16());
        return Err(if status == reqwest::StatusCode::NOT_FOUND {
            crate::storage::oci::source_not_found(err)
        } else {
            err
        });
    }
    if response
        .content_length()
        .is_some_and(|n| n > files::MAX_METAINFO_BYTES as u64)
    {
        return Err(too_large(&shown));
    }
    let mut bytes = Vec::new();
    let mut body = response.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(reqwest::Error::without_url);
        bytes.extend_from_slice(&chunk.with_context(|| format!("read {shown}"))?);
        if bytes.len() > files::MAX_METAINFO_BYTES {
            return Err(too_large(&shown));
        }
    }
    Ok(bytes)
}
