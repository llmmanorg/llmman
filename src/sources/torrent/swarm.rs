//! The BitTorrent client: the only file that touches `librqbit`.
//!
//! One [`Client`] per pull. It listens for nothing unless
//! [`Settings::listen`] says so, keeps no state outside the staging
//! directory it is given, and never executes or opens anything it
//! downloads.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use librqbit::{
    AddTorrent, AddTorrentOptions, AddTorrentResponse, DhtSessionConfig, ListenerMode,
    ListenerOptions, Session, SessionOptions, TorrentStatsState, ValidatedTorrentMetaV1Info,
};

use super::files::{Entry, MAX_FILES, MAX_METAINFO_BYTES};
use super::reference::{InfoHash, Swarm};
use crate::hf::progress;

/// Largest piece, and so the most one bad peer can make us hold per piece.
const MAX_PIECE_LENGTH: u32 = 256 * 1024 * 1024;
/// Most bytes of payload one torrent may claim (64 TiB).
const MAX_TOTAL_BYTES: u64 = 64 << 40;
/// How many pieces' worth of bytes may arrive without one passing its hash
/// before they stop counting as a peer still sending data.
const UNCHECKED_PIECES: u64 = 16;
const POLL: Duration = Duration::from_millis(250);

/// How a pull talks to the network. [`Settings::from_config`] is what
/// users get; tests set the fields directly.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    /// The TCP port to accept peers on, `0` for any free one. `None`: no
    /// inbound connections at all.
    pub(crate) listen: Option<u16>,
    /// How long to keep sharing after the download, if `listen` is set.
    pub(crate) seed: Duration,
    /// Look peers up in the distributed hash table.
    pub(crate) dht: bool,
    /// Give up on a magnet link's metadata after this long.
    pub(crate) metadata_timeout: Duration,
    /// Give up when no byte arrives for this long.
    pub(crate) stall_timeout: Duration,
}

impl Settings {
    pub(crate) fn from_config() -> Result<Self> {
        Ok(Self::from_policy(
            crate::config::torrent().map_err(anyhow::Error::msg)?,
        ))
    }

    pub(crate) fn from_policy(policy: crate::config::TorrentPolicy) -> Self {
        Self {
            listen: policy.listen,
            seed: Duration::from_secs(policy.seed_seconds),
            dht: policy.dht,
            metadata_timeout: Duration::from_secs(300),
            stall_timeout: Duration::from_secs(300),
        }
    }
}

/// What a torrent says about itself, once it is known and has been checked.
#[derive(Clone, Debug)]
pub(crate) struct Metadata {
    pub(crate) hash: InfoHash,
    /// `info.name`, or what the reference called it.
    pub(crate) name: String,
    pub(crate) entries: Vec<Entry>,
    /// The whole `.torrent`, as a client can be started from.
    pub(crate) torrent: Bytes,
    pub(crate) piece_length: u32,
    pub(crate) total_bytes: u64,
    pub(crate) private: bool,
}

/// Checks the numbers of a parsed `info` dictionary that the client library
/// trusts: a zero piece length divides, a short `pieces` string is read
/// past, and lengths that overflow wrap.
fn check_numbers(piece_length: u32, pieces_len: usize, lengths: &[u64]) -> Result<u64> {
    if piece_length == 0 || piece_length > MAX_PIECE_LENGTH {
        bail!("the torrent's piece length {piece_length} is not usable");
    }
    let total = lengths
        .iter()
        .try_fold(0u64, |sum, len| sum.checked_add(*len))
        .filter(|total| *total <= MAX_TOTAL_BYTES)
        .context("the torrent's total size is not plausible")?;
    if total == 0 {
        bail!("the torrent has no data");
    }
    let pieces = total.div_ceil(u64::from(piece_length));
    if pieces_len as u64 != pieces.saturating_mul(20) {
        bail!(
            "the torrent has {} piece hashes but its size needs {pieces}",
            pieces_len / 20
        );
    }
    Ok(total)
}

fn entries_of<B: AsRef<[u8]>>(info: &ValidatedTorrentMetaV1Info<B>) -> Vec<Entry> {
    info.iter_file_details()
        .map(|file| {
            let attrs = file.attrs();
            Entry {
                components: file.filename.to_vec(),
                len: file.len,
                padding: attrs.padding,
                symlink: attrs.symlink || file.symlink_path.is_some(),
            }
        })
        .collect()
}

fn metadata_of<B: AsRef<[u8]>>(
    hash: [u8; 20],
    info: &ValidatedTorrentMetaV1Info<B>,
    torrent: Bytes,
    fallback_name: &str,
) -> Result<Metadata> {
    let entries = entries_of(info);
    let lengths: Vec<u64> = entries.iter().map(|e| e.len).collect();
    let raw = info.info();
    let total_bytes = check_numbers(raw.piece_length, raw.pieces.as_ref().len(), &lengths)?;
    Ok(Metadata {
        hash: InfoHash(hash),
        name: info
            .name()
            .map(|n| n.into_owned())
            .unwrap_or_else(|| fallback_name.to_string()),
        entries,
        torrent,
        piece_length: raw.piece_length,
        total_bytes,
        private: raw.private,
    })
}

/// Reads a `.torrent` file's bytes, with no network and no session.
pub(crate) fn read_metainfo(bytes: Bytes, fallback_name: &str) -> Result<Metadata> {
    if bytes.len() > MAX_METAINFO_BYTES {
        bail!("the .torrent file is larger than {MAX_METAINFO_BYTES} bytes");
    }
    let meta = librqbit::torrent_from_bytes(&bytes).context("not a valid .torrent file")?;
    // Before `validate`, which divides by the piece length and adds the
    // lengths up without checking.
    let info = &meta.info.data;
    let lengths: Vec<u64> = match (&info.files, info.length) {
        (Some(files), None) => {
            if files.len() > MAX_FILES {
                bail!(
                    "the torrent lists {} files; llmman accepts at most {MAX_FILES}",
                    files.len()
                );
            }
            files.iter().map(|f| f.length).collect()
        }
        (None, Some(length)) => vec![length],
        _ => bail!("the torrent is neither a single file nor a list of files"),
    };
    check_numbers(info.piece_length, info.pieces.as_ref().len(), &lengths)?;
    let validated = meta
        .info
        .data
        .clone()
        .validate()
        .context("the .torrent file's file list is not valid")?;
    metadata_of(meta.info_hash.0, &validated, bytes.clone(), fallback_name)
}

/// Trackers a `.torrent` names, for display and for the progress line.
pub(crate) fn trackers_of(torrent: &[u8]) -> Vec<String> {
    librqbit::torrent_from_bytes(torrent)
        .map(|meta| {
            meta.iter_announce()
                .filter_map(|t| std::str::from_utf8(t.as_ref()).ok().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn magnet_uri(swarm: &Swarm) -> String {
    let mut uri = format!("magnet:?xt=urn:btih:{}", swarm.hash.hex());
    for tracker in &swarm.trackers {
        uri.push_str("&tr=");
        uri.extend(url::form_urlencoded::byte_serialize(tracker.as_bytes()));
    }
    uri
}

/// The session `settings` ask for: no inbound port unless `listen` is set, no
/// local-network multicast, no state kept on disk.
fn session_options(settings: &Settings, ipv4_only: bool) -> SessionOptions {
    let listen = settings.listen.map(|port| ListenerOptions {
        mode: ListenerMode::TcpOnly,
        listen_addr: SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 0], port)),
        enable_upnp_port_forwarding: false,
        ipv4_only,
        ..Default::default()
    });
    SessionOptions {
        dht: settings.dht.then_some(DhtSessionConfig {
            bootstrap_addrs: None,
            port: None,
            persistence: None,
        }),
        persistence: None,
        fastresume: false,
        listen,
        disable_local_service_discovery: true,
        ipv4_only,
        client_name_and_version: Some(format!("llmman {}", env!("CARGO_PKG_VERSION"))),
        ..Default::default()
    }
}

/// A running BitTorrent session.
pub(crate) struct Client {
    session: Arc<Session>,
    settings: Settings,
}

impl Client {
    pub(crate) async fn start(settings: Settings) -> Result<Self> {
        // Dual-stack sockets first; a host without IPv6 cannot bind them, so
        // it gets IPv4 ones.
        let session =
            match Session::new_with_opts(std::env::temp_dir(), session_options(&settings, false))
                .await
            {
                Ok(session) => session,
                Err(first) => {
                    Session::new_with_opts(std::env::temp_dir(), session_options(&settings, true))
                        .await
                        .map_err(|_| first)
                        .context("start the BitTorrent session")?
                }
            };
        Ok(Self { session, settings })
    }

    /// The metadata of a magnet link, from the peers that have it.
    pub(crate) async fn resolve(&self, swarm: &Swarm) -> Result<Metadata> {
        let options = AddTorrentOptions {
            list_only: true,
            initial_peers: (!swarm.peers.is_empty()).then(|| swarm.peers.clone()),
            ..Default::default()
        };
        // The library validates a peer's metadata inside `add_torrent` and
        // divides by its piece length there, before `metadata_of` can refuse
        // it. A task turns that panic into an error.
        let session = self.session.clone();
        let uri = magnet_uri(swarm);
        let adding = tokio::spawn(async move {
            session
                .add_torrent(AddTorrent::from_url(uri), Some(options))
                .await
        });
        let abort = adding.abort_handle();
        let response = tokio::time::timeout(self.settings.metadata_timeout, adding)
            .await
            .map_err(|_| {
                abort.abort();
                anyhow::anyhow!(
                    "no peer sent the torrent's metadata within {}s{}",
                    self.settings.metadata_timeout.as_secs(),
                    if swarm.trackers.is_empty() && swarm.peers.is_empty() && !self.settings.dht {
                        " (the link names no tracker and the DHT is off)"
                    } else {
                        ""
                    }
                )
            })?
            .map_err(|_| anyhow::anyhow!("a peer sent metadata the BitTorrent client cannot read"))?
            .context("fetch the torrent's metadata")?;
        match response {
            AddTorrentResponse::ListOnly(listed) => {
                if listed.torrent_bytes.len() > MAX_METAINFO_BYTES {
                    bail!("the torrent's metadata is larger than {MAX_METAINFO_BYTES} bytes");
                }
                if listed.info_hash.0 != swarm.hash.0 {
                    bail!("a peer sent metadata for a different info hash");
                }
                metadata_of(
                    listed.info_hash.0,
                    &listed.info,
                    listed.torrent_bytes,
                    &swarm.name.clone().unwrap_or_default(),
                )
            }
            _ => bail!("the BitTorrent client did not list the torrent"),
        }
    }

    /// Downloads the files at `only` (indexes into the torrent's list) into
    /// `dir`, where a file earlier downloaded and still valid is kept.
    /// Returns once every one of them is whole and has passed its piece
    /// hashes, and any seeding time is over.
    pub(crate) async fn download(
        &self,
        meta: &Metadata,
        only: &[usize],
        wanted_bytes: u64,
        dir: &Path,
        swarm: &Swarm,
        progress_key: &str,
    ) -> Result<()> {
        let dir_text = dir
            .to_str()
            .context("the staging directory is not valid UTF-8")?
            .to_string();
        let options = AddTorrentOptions {
            // The files may be there already, from a pull that was cut short.
            overwrite: true,
            only_files: Some(only.to_vec()),
            output_folder: Some(dir_text),
            initial_peers: (!swarm.peers.is_empty()).then(|| swarm.peers.clone()),
            trackers: (!swarm.trackers.is_empty()).then(|| swarm.trackers.clone()),
            ..Default::default()
        };
        let response = self
            .session
            .add_torrent(AddTorrent::from_bytes(meta.torrent.clone()), Some(options))
            .await
            .context("start the download")?;
        let (id, handle) = match response {
            AddTorrentResponse::Added(id, handle)
            | AddTorrentResponse::AlreadyManaged(id, handle) => (id, handle),
            AddTorrentResponse::ListOnly(_) => bail!("the BitTorrent client did not start"),
        };

        progress::add_total(progress_key, wanted_bytes as i64);
        let mut reported = 0u64;
        let mut last_data = Instant::now();
        // Bytes received, checked or not. A piece only counts as progress once
        // it passes its hash, so a large piece on a slow link needs this to
        // show that data is arriving.
        let mut last_fetched = 0u64;
        let mut fetched_at_progress = 0u64;
        let unchecked_limit = u64::from(meta.piece_length).saturating_mul(UNCHECKED_PIECES);
        let mut ticker = tokio::time::interval(POLL);
        let outcome: Result<()> = loop {
            ticker.tick().await;
            let stats = handle.stats();
            if let Some(error) = &stats.error {
                break Err(anyhow::anyhow!("the download failed: {error}"));
            }
            let have: u64 = only
                .iter()
                .map(|i| stats.file_progress.get(*i).copied().unwrap_or(0))
                .sum::<u64>()
                .min(wanted_bytes);
            match stats.state {
                TorrentStatsState::Live => {
                    progress::set_status(progress_key, "pulling");
                }
                TorrentStatsState::Initializing { .. } => {
                    // Reading what is on disk is not the network stalling.
                    progress::set_status(progress_key, "checking files");
                    last_data = Instant::now();
                }
                TorrentStatsState::Paused | TorrentStatsState::Error => {
                    break Err(anyhow::anyhow!("the download stopped ({})", stats.state));
                }
            }
            let fetched = stats
                .live
                .as_ref()
                .map_or(0, |live| live.snapshot.fetched_bytes);
            if have > reported {
                progress::add_completed(progress_key, (have - reported) as i64);
                reported = have;
                fetched_at_progress = fetched;
                last_data = Instant::now();
            } else if fetched > last_fetched
                && fetched.saturating_sub(fetched_at_progress) <= unchecked_limit
            {
                last_data = Instant::now();
            }
            last_fetched = fetched;
            if have >= wanted_bytes {
                break Ok(());
            }
            if last_data.elapsed() > self.settings.stall_timeout {
                break Err(anyhow::anyhow!(
                    "no data for {}s: no peer has what is missing (the next pull continues from \
                     what is already here)",
                    self.settings.stall_timeout.as_secs()
                ));
            }
        };
        outcome?;

        if self.settings.listen.is_some() && !self.settings.seed.is_zero() {
            progress::set_status(progress_key, "seeding");
            eprintln!(
                "Seeding  for {}s (peers can connect to this machine)",
                self.settings.seed.as_secs()
            );
            tokio::time::sleep(self.settings.seed).await;
        }
        // Closes the files before the caller moves them.
        let _ = self
            .session
            .delete(librqbit::api::TorrentIdOrHash::Id(id), false)
            .await;
        Ok(())
    }

    /// Where this session accepts peers, if it does.
    #[cfg(test)]
    pub(crate) fn listen_addr(&self) -> Option<SocketAddr> {
        self.session.listen_addr()
    }

    /// Stops the session and every connection it holds.
    pub(crate) async fn stop(self) {
        self.session.stop().await;
    }
}

impl Drop for Client {
    /// A pull that is cancelled never reaches [`Client::stop`], and the
    /// listener task keeps the session alive after this last handle is gone.
    fn drop(&mut self) {
        self.session.cancellation_token().cancel();
    }
}
