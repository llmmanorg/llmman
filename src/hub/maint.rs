//! Operations: `stats`, `gc`, `fsck`, `reindex` and `rescan`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use serde::Serialize;
use serde_json::{json, Value};

use super::registry::{Hub, Protocol};
use super::store::{digest_hex, verify_file};
use crate::fsutil::is_older_than;
use crate::storage::gc::{self, GC_GRACE_PERIOD};

impl Hub {
    /// Records where a blob came from, for `hub stats`' per-protocol attribution.
    pub fn record_ingest(
        &self,
        protocol: Protocol,
        repo: &str,
        digest: &str,
        size: u64,
        existed: bool,
    ) {
        use std::io::Write as _;
        let line = json!({
            "t": chrono::Utc::now().to_rfc3339(), "protocol": protocol.as_str(),
            "repo": repo, "digest": digest, "size": size, "new": !existed,
        });
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.store.dir.join("ledger.jsonl"))
        {
            let _ = writeln!(f, "{line}");
        }
    }

    /// The blobs `repo` holds for container images: each image manifest, its config and layers
    /// (and everything under an index of images, attestations included), and the signatures and
    /// other artifacts that name an image as their subject.
    pub fn image_blobs_of(&self, repo: &str) -> HashSet<String> {
        use super::image::Kind;
        let mut out = HashSet::new();
        for d in self.repos.manifests(repo) {
            let Ok(raw) = self.store.oci.read_blob(&d) else {
                continue;
            };
            let Ok(info) = super::registry::parse_manifest(&raw, None) else {
                continue;
            };
            let is_image = self.kind_of_digest(&d) == Kind::Image
                || info
                    .subject
                    .as_deref()
                    .is_some_and(|s| self.kind_of_digest(s) == Kind::Image);
            if is_image {
                self.add_manifest_blobs(&d, &info, &mut out);
            }
        }
        out
    }

    fn add_manifest_blobs(
        &self,
        digest: &str,
        info: &super::registry::ManifestInfo,
        out: &mut HashSet<String>,
    ) {
        out.extend(digest_hex(digest).map(str::to_string));
        for x in info.config.iter().chain(&info.layers) {
            out.extend(digest_hex(&x.digest).map(str::to_string));
        }
        for c in &info.children {
            if let Some(child) = self
                .store
                .oci
                .read_blob(&c.digest)
                .ok()
                .and_then(|raw| super::registry::parse_manifest(&raw, None).ok())
            {
                self.add_manifest_blobs(&c.digest, &child, out);
            }
        }
    }

    /// Every blob hex each repository references or holds a link to.
    pub fn repo_blobs(&self, repo: &str) -> Vec<String> {
        self.repos.blobs_of(repo)
    }
}

/// Logical, allocated and shared bytes, with attribution.
pub fn stats(hub: &Hub) -> Value {
    let usage = hub.store.usage();
    let mut per_repo = BTreeMap::new();
    let mut referenced = 0u64;
    let (mut image_blobs, mut model_blobs): (HashSet<String>, HashSet<String>) = Default::default();
    let (mut image_repos, mut image_manifests, mut image_tags) = (0usize, 0usize, 0usize);
    for repo in hub.repos.names() {
        let blobs = hub.repo_blobs(&repo);
        let logical: u64 = blobs.iter().filter_map(|h| hub.store.blob_size(h)).sum();
        referenced += logical;
        let images = hub.image_blobs_of(&repo);
        let image_bytes: u64 = images.iter().filter_map(|h| hub.store.blob_size(h)).sum();
        let has_models = blobs.iter().any(|b| !images.contains(b));
        if !images.is_empty() {
            image_repos += 1;
            image_manifests += hub
                .repos
                .manifests(&repo)
                .iter()
                .filter(|d| hub.kind_of_digest(d) == super::image::Kind::Image)
                .count();
            image_tags += hub
                .tag_digests(&repo)
                .iter()
                .filter(|(_, d)| hub.kind_of_digest(&d.digest) == super::image::Kind::Image)
                .count();
        }
        for b in &blobs {
            if images.contains(b) {
                image_blobs.insert(b.clone());
            } else {
                model_blobs.insert(b.clone());
            }
        }
        per_repo.insert(
            repo.clone(),
            json!({
                "logical_bytes": logical, "blobs": blobs.len(),
                "kind": match (images.is_empty(), has_models) {
                    (true, _) => "model",
                    (false, false) => "image",
                    (false, true) => "mixed",
                },
                "image_logical_bytes": image_bytes,
            }),
        );
    }
    let sum =
        |set: &HashSet<String>| -> u64 { set.iter().filter_map(|h| hub.store.blob_size(h)).sum() };
    let both = image_blobs.intersection(&model_blobs).count();
    let mut per_protocol: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    if let Ok(text) = std::fs::read_to_string(hub.store.dir.join("ledger.jsonl")) {
        for line in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let e = per_protocol
                .entry(v["protocol"].as_str().unwrap_or("?").to_string())
                .or_default();
            let size = v["size"].as_u64().unwrap_or(0);
            if v["new"].as_bool().unwrap_or(false) {
                e.0 += size;
                e.1 += 1;
            } else {
                e.2 += size;
            }
        }
    }
    let stored = usage.stored_bytes();
    let c = &hub.store.counters;
    let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
    json!({
        "format_version": super::store::FORMAT_VERSION,
        "blobs": usage.files,
        "logical_bytes": usage.logical_bytes,
        "allocated_bytes": usage.allocated_bytes,
        "physical_bytes": usage.physical_bytes,
        "physical_method": if usage.physical_bytes.is_some() { "fiemap" } else { "st_blocks" },
        "shared_extent_bytes": usage.shared_extent_bytes,
        "referenced_logical_bytes": referenced,
        "images": {
            "repositories": image_repos, "manifests": image_manifests, "tags": image_tags,
            "blobs": image_blobs.len(), "logical_bytes": sum(&image_blobs),
            "scan_status": super::image::SCAN_NOT_APPLICABLE,
        },
        "models": { "blobs": model_blobs.len(), "logical_bytes": sum(&model_blobs) },
        "shared_between_images_and_models_blobs": both,
        "dedup_ratio": if stored > 0 { referenced as f64 / stored as f64 } else { 0.0 },
        "reflink": {
            "supported": hub.store.cloner.supported(),
            "mechanism": hub.store.cloner.name(),
            "block_size": hub.store.cloner.block_size(),
        },
        "chunk_index_entries": hub.store.chunk_count(),
        "session": {
            "chunk_matched_bytes": ld(&c.chunk_matched_bytes),
            "cloned_bytes": ld(&c.cloned_bytes),
            "lost_to_block_alignment_bytes": ld(&c.clone_lost_to_alignment_bytes),
            "whole_blob_dedup_bytes": ld(&c.whole_blob_hit_bytes),
        },
        "per_protocol": per_protocol.iter().map(|(k, (new, n, dup))| (k.clone(), json!({
            "new_bytes": new, "new_blobs": n, "duplicate_bytes": dup }))).collect::<BTreeMap<_, _>>(),
        "per_repo": per_repo,
    })
}

#[derive(Debug, Default, Serialize)]
pub struct GcReport {
    pub blobs_removed: usize,
    pub bytes_freed: u64,
    pub would_remove: Vec<String>,
    pub uploads_removed: usize,
    pub pending_removed: usize,
    pub untagged_pruned: usize,
    /// A pull or push of llmman's own was running, so no blob was removed.
    pub transfer_in_flight: bool,
}

/// Mark-and-sweep over the store: what no surviving tag, untagged-manifest
/// marker or history chain references and that is older than `grace`.
/// Fails closed: if any reference cannot be read nothing is deleted.
pub fn gc(
    hub: &Hub,
    grace: Duration,
    prune_untagged: bool,
    dry_run: bool,
) -> anyhow::Result<GcReport> {
    let mut report = GcReport::default();
    // Hold through reload, mark and unlink. A quarantined publish hands off
    // to a scan worker before releasing its read lock.
    let _exclusive = hub.publication.write().unwrap_or_else(|e| e.into_inner());
    if !dry_run && hub.scans_running() != 0 {
        report.transfer_in_flight = true;
        return Ok(report);
    }
    if !dry_run {
        report.uploads_removed = hub.uploads.sweep(hub.opts.upload_ttl);
        super::hf_api::forget_swept_lfs_uploads();
        report.pending_removed = hub.store.sweep_pending(grace.max(Duration::from_secs(60)));
    }
    if prune_untagged && !dry_run {
        report.untagged_pruned = hub.prune_untagged()?;
    }
    hub.reload_all()?;
    if !dry_run
        && crate::storage::repair::transfer_in_flight(&hub.store.root)
            .context("check for a transfer in flight")?
    {
        report.transfer_in_flight = true;
        return Ok(report);
    }
    let tags_held = crate::storage::oci::lock_refs(&hub.store.root)?;
    let mut roots: BTreeSet<String> = BTreeSet::new();
    for repo in hub.repos.names() {
        roots.extend(hub.repos.manifests(&repo));
    }
    let roots: Vec<String> = roots.into_iter().collect();
    let live = gc::referenced_digests_with(&hub.store.oci, &roots)?;
    hub.store
        .faults
        .point("gc.after_mark")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if dry_run {
        for (hex, path) in hub.store.list_blobs() {
            if !live.contains(&format!("sha256:{hex}")) && is_older_than(&path, grace) {
                report.would_remove.push(hex);
            }
        }
        return Ok(report);
    }
    let (blobs, _) = gc::prune_blobs_and_cache_named(
        &hub.store.root,
        &hub.store.dir.join("no-cache"),
        &live,
        grace,
        &super::store::is_hex_digest,
    )?;
    report.blobs_removed = blobs.count;
    report.bytes_freed = blobs.bytes;
    drop(tags_held);
    hub.store.rebuild_index()?;
    hub.drop_dangling_sidecar();
    Ok(report)
}

impl Hub {
    /// Removes untagged-manifest markers nothing refers to.
    pub fn prune_untagged(&self) -> anyhow::Result<usize> {
        let mut n = 0;
        for repo in self.repos.names() {
            let tagged: HashSet<String> = self
                .tag_digests(&repo)
                .into_iter()
                .map(|(_, d)| d.digest)
                .collect();
            let referenced = self.repos.referenced_by_others(&repo, &tagged);
            let Some(dir) = self.marker_dir_pub(&repo, "manifests") else {
                continue;
            };
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in entries.flatten() {
                let Some(hex) = e.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                let digest = format!("sha256:{hex}");
                if !tagged.contains(&digest)
                    && !referenced.contains(&digest)
                    && std::fs::remove_file(e.path()).is_ok()
                {
                    n += 1;
                }
            }
        }
        Ok(n)
    }

    /// Scan results, recipes and links whose blob is gone.
    pub fn drop_dangling_sidecar(&self) {
        if let Ok(es) = std::fs::read_dir(self.store.dir.join("scans")) {
            for e in es.flatten() {
                let hex = e
                    .file_name()
                    .to_str()
                    .and_then(|n| n.strip_suffix(".json"))
                    .map(str::to_string);
                if hex.is_some_and(|h| !self.store.has_blob(&h)) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        for repo in self.repos.names() {
            if let Some(dir) = self.marker_dir_pub(&repo, "links") {
                if let Ok(es) = std::fs::read_dir(dir) {
                    for e in es.flatten() {
                        if e.file_name()
                            .to_str()
                            .is_some_and(|h| !self.store.has_blob(h))
                        {
                            let _ = std::fs::remove_file(e.path());
                        }
                    }
                }
            }
        }
        let _ = self.reload_all();
    }
}

#[derive(Debug, Default, Serialize)]
pub struct FsckReport {
    pub blobs_checked: usize,
    pub corrupt_blobs: Vec<String>,
    /// Blobs that could not be read at all: reported, never quarantined.
    pub unreadable_blobs: Vec<String>,
    pub manifests_checked: usize,
    pub missing_references: Vec<String>,
    /// Platforms an image index names that nobody pulled: normal for a store `llmman pull` filled.
    pub absent_index_children: Vec<String>,
    pub size_mismatches: Vec<String>,
    pub recipes_checked: usize,
    pub recipe_problems: Vec<String>,
    pub blobs_without_recipe: usize,
    pub stale_tmp_files: usize,
    pub fixed: Vec<String>,
}

impl FsckReport {
    pub fn is_clean(&self) -> bool {
        self.corrupt_blobs.is_empty()
            && self.unreadable_blobs.is_empty()
            && self.missing_references.is_empty()
            && self.size_mismatches.is_empty()
            && self.recipe_problems.is_empty()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FsckOptions {
    /// Re-hash every recipe's chunks, not only check its size.
    pub deep: bool,
    /// Remove sidecar entries that disagree with the blobs.
    pub fix_sidecar: bool,
    /// Move blobs whose bytes do not hash to their name into `hub/corrupt/`.
    pub quarantine_corrupt: bool,
}

/// Re-hashes every blob, checks every manifest's references and the sidecar
/// index against `blobs/`. Never deletes without an option saying so.
pub fn fsck(hub: &Hub, opts: FsckOptions) -> anyhow::Result<FsckReport> {
    let mut r = FsckReport::default();
    let blobs = hub.store.list_blobs();
    let threads = hub.store.cfg.hash_threads.max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let corrupt = std::sync::Mutex::new(Vec::new());
    let unreadable = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((hex, path)) = blobs.get(i) else {
                    return;
                };
                match std::fs::File::open(path).and_then(|f| verify_file(&f, None)) {
                    Ok((actual, _)) if &actual == hex => {}
                    Ok(_) => corrupt.lock().unwrap().push(hex.clone()),
                    // Removed since the listing (llmman rm): nothing to check.
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => unreadable
                        .lock()
                        .unwrap()
                        .push(format!("blob sha256:{hex}: {e}")),
                }
            });
        }
    });
    r.blobs_checked = blobs.len();
    r.corrupt_blobs = corrupt.into_inner().unwrap();
    r.corrupt_blobs.sort();
    r.unreadable_blobs = unreadable.into_inner().unwrap();
    r.unreadable_blobs.sort();

    let mut manifests: BTreeSet<String> = hub
        .store
        .oci
        .list_refs_strict()?
        .into_iter()
        .map(|d| d.digest)
        .collect();
    for repo in hub.repos.names() {
        manifests.extend(hub.repos.manifests(&repo));
    }
    for m in &manifests {
        r.manifests_checked += 1;
        let Some(hex) = digest_hex(m) else { continue };
        if !hub.store.has_blob(hex) {
            r.missing_references
                .push(format!("manifest {m} is not stored"));
            continue;
        }
        let Ok(raw) = hub.store.oci.read_blob(m) else {
            r.missing_references
                .push(format!("manifest {m} cannot be read"));
            continue;
        };
        let Ok(info) = super::registry::parse_manifest(&raw, None) else {
            r.missing_references
                .push(format!("manifest {m} cannot be parsed"));
            continue;
        };
        for d in info.config.iter().chain(info.layers.iter()) {
            match digest_hex(&d.digest).and_then(|h| hub.store.blob_size(h)) {
                None => r
                    .missing_references
                    .push(format!("{m} references {}, which is not stored", d.digest)),
                Some(size) if size != d.size => r.size_mismatches.push(format!(
                    "{m}: {} is {size} bytes, the manifest says {}",
                    d.digest, d.size
                )),
                Some(_) => {}
            }
        }
        for c in &info.children {
            match digest_hex(&c.digest).and_then(|h| hub.store.blob_size(h)) {
                None => r.absent_index_children.push(format!(
                    "{m} lists the manifest {}, which is not stored",
                    c.digest
                )),
                Some(size) if size != c.size => r.size_mismatches.push(format!(
                    "{m}: the manifest {} is {size} bytes, the index says {}",
                    c.digest, c.size
                )),
                Some(_) => {}
            }
        }
    }

    let recipes = hub.store.dir.join("recipes");
    let mut with_recipe = 0usize;
    if let Ok(shards) = std::fs::read_dir(&recipes) {
        for shard in shards.flatten() {
            let Ok(files) = std::fs::read_dir(shard.path()) else {
                continue;
            };
            for f in files.flatten() {
                let Some(hex) = f.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                r.recipes_checked += 1;
                let problem = match std::fs::read(f.path())
                    .ok()
                    .and_then(|b| super::recipe::Recipe::decode(&b).ok())
                {
                    None => Some(format!("recipe {hex} is unreadable or fails its checksum")),
                    Some(rec) => match hub.store.blob_size(&hex) {
                        None => Some(format!("recipe {hex} has no blob")),
                        Some(size) if size != rec.size => Some(format!(
                            "recipe {hex} says {} bytes, the blob has {size}",
                            rec.size
                        )),
                        Some(_) if opts.deep => {
                            let ok = hub.store.open_blob(&hex).and_then(|file| {
                                verify_file(&file, Some(&rec.refs()))
                                    .map(|(sha, ids)| sha == hex && ids)
                            });
                            if ok.unwrap_or(false) {
                                with_recipe += 1;
                                None
                            } else {
                                Some(format!("recipe {hex} chunk ids do not match the blob"))
                            }
                        }
                        Some(_) => {
                            with_recipe += 1;
                            None
                        }
                    },
                };
                if let Some(p) = problem {
                    if opts.fix_sidecar && std::fs::remove_file(f.path()).is_ok() {
                        r.fixed.push(format!("removed {p}"));
                    } else {
                        r.recipe_problems.push(p);
                    }
                }
            }
        }
    }
    r.blobs_without_recipe = blobs.len().saturating_sub(with_recipe);
    if let Ok(es) = std::fs::read_dir(hub.store.dir.join("tmp")) {
        r.stale_tmp_files = es.flatten().count();
    }
    if opts.quarantine_corrupt && !r.corrupt_blobs.is_empty() {
        let dir = hub.store.dir.join("corrupt");
        std::fs::create_dir_all(&dir)?;
        for hex in &r.corrupt_blobs {
            if std::fs::rename(hub.store.blob_path(hex), dir.join(hex)).is_ok() {
                r.fixed
                    .push(format!("moved corrupt blob {hex} to hub/corrupt/"));
            }
        }
    }
    if opts.fix_sidecar {
        hub.store.rebuild_index()?;
    }
    Ok(r)
}

#[derive(Debug, Default, Serialize)]
pub struct ReindexReport {
    pub recipes_before: usize,
    pub recipes_after: usize,
    pub chunks: usize,
    pub repositories: usize,
}

/// Rebuilds everything derived from `blobs/` and `manifests-v2/`: the chunk
/// index and recipes, the repository index and dangling sidecar entries.
/// With `full`, every recipe is recomputed from the blob bytes.
pub fn reindex(hub: &Hub, full: bool) -> anyhow::Result<ReindexReport> {
    let before = hub.store.rebuild_index()?.recipes;
    if full {
        let _ = std::fs::remove_dir_all(hub.store.dir.join("recipes"));
        std::fs::create_dir_all(hub.store.dir.join("recipes"))?;
        hub.store.rebuild_index()?;
    }
    hub.store.index_missing_recipes()?;
    hub.drop_dangling_sidecar();
    hub.reload_all()?;
    Ok(ReindexReport {
        recipes_before: before,
        recipes_after: hub.store.rebuild_index()?.recipes,
        chunks: hub.store.chunk_count(),
        repositories: hub.repos.names().len(),
    })
}

#[derive(Debug, Default, Serialize)]
pub struct RescanReport {
    pub rescanned: usize,
    pub scanned_new: usize,
    pub now_blocked: Vec<String>,
}

/// Re-scans results made by an older rules version; with `all`, also every
/// referenced file that has no result yet.
pub fn rescan(hub: &Hub, all: bool) -> anyhow::Result<RescanReport> {
    let mut r = RescanReport::default();
    for hex in hub.scanner.stale() {
        r.rescanned += hub.scanner.rescan(&hub.store, &hex)?;
    }
    if all {
        let mut manifests: BTreeSet<String> = BTreeSet::new();
        for repo in hub.repos.names() {
            manifests.extend(hub.repos.manifests(&repo));
        }
        for m in manifests {
            let Ok(raw) = hub.store.oci.read_blob(&m) else {
                continue;
            };
            let Ok(info) = super::registry::parse_manifest(&raw, None) else {
                continue;
            };
            for res in hub.scan_manifest_files(&info) {
                let (digest, name) = res;
                let hex = digest.trim_start_matches("sha256:");
                if hub.scanner.cached(hex, &name).is_none() && hub.store.has_blob(hex) {
                    hub.scanner.scan_blob(&hub.store, hex, &name)?;
                    r.scanned_new += 1;
                }
            }
        }
    }
    // Report what the policy would refuse now.
    let mut seen = HashSet::new();
    for repo in hub.repos.names() {
        for m in hub.repos.manifests(&repo) {
            let Ok(raw) = hub.store.oci.read_blob(&m) else {
                continue;
            };
            let Ok(info) = super::registry::parse_manifest(&raw, None) else {
                continue;
            };
            for rec in hub.scan_results(&info) {
                if rec.blocking(hub.scanner.policy.block_on).is_some()
                    && seen.insert(rec.sha256.clone())
                {
                    r.now_blocked.push(format!("{repo}@{m}: {}", rec.sha256));
                }
            }
        }
    }
    Ok(r)
}

impl Hub {
    /// HTTP handlers request one pass. A full channel already promises
    /// another pass, even if the worker is currently sweeping.
    pub(crate) fn schedule_gc(self: &Arc<Self>) {
        if crate::storage::gc::noprune_from_env() {
            return;
        }
        self.request_gc(DEFAULT_GRACE, Duration::from_secs(30));
    }

    fn request_gc(self: &Arc<Self>, grace: Duration, retry: Duration) {
        let mut requests = self.gc_requests.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = requests.as_ref() {
            if !matches!(
                tx.try_send(()),
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_))
            ) {
                return;
            }
        }
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        *requests = Some(tx);
        tokio::spawn(Self::run_scheduled_gc(
            Arc::downgrade(self),
            rx,
            grace,
            retry,
        ));
    }

    // Only the running pass owns a strong reference. Dropping the Hub closes
    // the channel and cancels even a long grace-period wait.
    async fn run_scheduled_gc(
        hub: std::sync::Weak<Self>,
        mut requests: tokio::sync::mpsc::Receiver<()>,
        grace: Duration,
        retry: Duration,
    ) {
        use tokio::time::{timeout_at, Instant};
        let mut follow_up = Instant::now() + grace;
        loop {
            let Some(owner) = hub.upgrade() else { return };
            let started = Instant::now();
            let pass = tokio::task::spawn_blocking(move || gc(&owner, grace, false, false)).await;
            let result = pass.context("background GC task failed").and_then(|r| r);
            let skipped = matches!(&result, Ok(r) if r.transfer_in_flight);
            match result {
                Ok(report) if report.transfer_in_flight => super::metrics::log_event(
                    "info",
                    "gc_after_delete_skipped",
                    json!({ "reason": "transfer in flight", "retry_ms": retry.as_millis() }),
                ),
                Ok(report) => super::metrics::log_event(
                    "info",
                    "gc_after_delete",
                    json!({
                        "blobs_removed": report.blobs_removed,
                        "bytes_freed": report.bytes_freed,
                        "uploads_removed": report.uploads_removed,
                        "pending_removed": report.pending_removed,
                        "untagged_pruned": report.untagged_pruned,
                        "ms": started.elapsed().as_millis() as u64,
                    }),
                ),
                Err(e) => super::metrics::log_event(
                    "error",
                    "gc_after_delete_failed",
                    json!({ "error": format!("{e:#}") }),
                ),
            }
            // A successful immediate pass can still leave young blobs. Mark
            // again from scratch after the last delete's grace period. Each
            // new request interrupts either wait and sweeps immediately.
            let request = if skipped {
                timeout_at(Instant::now() + retry, requests.recv()).await
            } else if started < follow_up {
                timeout_at(follow_up, requests.recv()).await
            } else {
                Ok(requests.recv().await)
            };
            match request {
                Ok(None) => return,
                Ok(Some(())) => follow_up = Instant::now() + grace,
                Err(_) => {}
            }
        }
    }
}

pub const DEFAULT_GRACE: Duration = GC_GRACE_PERIOD;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::registry::HubOptions;

    async fn wait_removed(path: &std::path::Path) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while path.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("no follow-up sweep");
    }

    #[tokio::test]
    async fn scheduled_gc_revisits_young_blobs_without_a_second_delete() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::open(HubOptions::new(dir.path())).unwrap();
        let blob = |data| {
            let info = hub.store.put_small(data).unwrap();
            hub.store.blob_path(digest_hex(&info.digest).unwrap())
        };
        let old = blob(b"old");
        crate::fsutil::set_mtime(&old, std::time::SystemTime::UNIX_EPOCH).unwrap();
        let young = blob(b"young");
        hub.request_gc(Duration::from_secs(1), Duration::from_millis(20));
        wait_removed(&old).await;
        assert!(young.exists());
        wait_removed(&young).await;
    }

    #[tokio::test]
    async fn scheduled_gc_retries_a_skipped_transfer() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::open(HubOptions::new(dir.path())).unwrap();
        let blob = hub.store.put_small(b"old").unwrap();
        let path = hub.store.blob_path(digest_hex(&blob.digest).unwrap());
        crate::fsutil::set_mtime(&path, std::time::SystemTime::UNIX_EPOCH).unwrap();
        let scratch = dir.path().join(".llmman-pull-test");
        std::fs::create_dir(&scratch).unwrap();
        hub.request_gc(DEFAULT_GRACE, Duration::from_millis(30));
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(path.exists());
        std::fs::remove_dir(scratch).unwrap();
        wait_removed(&path).await;
    }
}
