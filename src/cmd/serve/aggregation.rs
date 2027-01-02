//! Aggregation — `llmman serve` daemons pooling hardware. (A group of
//! manatees is an aggregation.)
//!
//! Every node is a whole llmman; peers are listed, not discovered, and
//! there is no leader. [`route`] sends a request for a model not loaded
//! here to a peer that has it, or to the node with the most room;
//! [`spill`] sends one for a model whose slots here are all busy to a less
//! busy copy; the listing routes answer for every node. A forwarded request
//! carries [`HOP`] and is never forwarded again.
//!
//! What peers last said, what is running there for this node, where each
//! conversation went and which copies are being started is [`Pool`].
//!
//! Peers are sent this node's peer key (`Inner::peer_key`, defaulting to
//! the first of its own), so one shared key set is all a pool needs.

use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use futures::future::{join_all, BoxFuture};
use futures::FutureExt as _;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::time::{Duration, Instant};

use super::backend::load_timeout_from_env;
use super::{AppError, AppState, LoadOptions, PeerTarget, StatusCode, Target, Task};
use crate::hf::pull::is_stale_stored_model;
use crate::metrics::{self, ForwardReason};
use crate::storage::{default_tag, split_ref_revision, OciStore};
use crate::wire::{agents, history, Dialect};

/// Marks a request forwarded by a peer: answer for this node alone.
pub(super) const HOP: &str = "x-llmman-hop";

/// On the load-only request that starts another copy of a busy model: the
/// node must not pull or evict anything for it.
pub(super) const REPLICA: &str = "x-llmman-replica";

/// Short, so a peer that is down costs a cold request a moment.
const PEER_TIMEOUT: Duration = Duration::from_secs(3);

/// Shorter still when this node could serve the request itself.
const BUSY_TIMEOUT: Duration = Duration::from_millis(500);

/// How long a peer's answer is used, and how long one that gave none is left
/// alone.
const PEER_TTL: Duration = Duration::from_secs(1);
const DOWN_TTL: Duration = Duration::from_secs(10);

/// How long after a node refused a copy, or failed to load it, it is asked again.
const REPLICA_RETRY: Duration = Duration::from_secs(60);

/// How long a conversation is remembered after its last request, and how many.
const SESSION_TTL: Duration = Duration::from_secs(30 * 60);
const MAX_SESSIONS: usize = 4096;

/// Where clients that [`agents::identify`] cannot place name their
/// conversation, the first one sent winning.
const UNPLACED_SESSION_HEADERS: [&str; 5] = [
    agents::CLAUDE_CODE_SESSION_HEADER,
    agents::OPENCODE_SESSION_HEADER,
    agents::SESSION_AFFINITY_HEADER,
    agents::CODEX_SESSION_HEADER,
    "session_id",
];

/// What one node tells another about itself: `GET /llmman/node`.
#[derive(Serialize, Deserialize, Default, Debug, Clone, PartialEq)]
pub(super) struct Node {
    /// Bytes of model memory — see `hostgpu::memory_bytes`. 0 if unknown.
    pub(super) memory: u64,
    /// Loaded models by canonical reference, with their weight sizes.
    pub(super) loaded: HashMap<String, u64>,
    /// Models in the store, likewise.
    pub(super) stored: HashMap<String, u64>,
    /// How busy each loaded model is. `None` from a version without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) load: Option<HashMap<String, Load>>,
}

/// One loaded model's share of [`Node::load`].
#[derive(Serialize, Deserialize, Default, Debug, Clone, Copy, PartialEq)]
pub(super) struct Load {
    /// Requests being served or waiting.
    pub(super) in_flight: u32,
    /// Parallel slots, when known (`RunningModel::parallel_slots`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) slots: Option<u32>,
    /// The context window it is loaded with, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) context: Option<u32>,
}

impl From<&super::RunningModel> for Load {
    fn from(m: &super::RunningModel) -> Self {
        Self {
            in_flight: m.in_flight,
            slots: m.parallel_slots,
            context: m.context_window,
        }
    }
}

/// The pool uses the default tag for its keys. A peer reports the spelling
/// in its store, which can omit `:latest` (including before an HF revision).
/// Try that spelling too without scanning the inventory or counting the
/// same weights twice. Paths and URI sources have no default tag.
fn on_node<'a, T>(items: &'a HashMap<String, T>, model: &str) -> Option<&'a T> {
    items.get(model).or_else(|| {
        let (base, revision) = split_ref_revision(model);
        let bare = base.strip_suffix(":latest")?;
        if crate::storage::oci::is_opaque(model) {
            return None;
        }
        match revision {
            Some(rev) => items.get(&format!("{bare}@{rev}")),
            None => items.get(bare),
        }
    })
}

impl Node {
    /// Capacity less loaded weights; an estimate, but the same for all.
    fn free(&self) -> u64 {
        self.memory.saturating_sub(self.loaded.values().sum())
    }

    /// Whether another copy of `model` can start here: stored, and known to
    /// fit beside what is loaded. An older version would pull or evict.
    fn takes_replica(&self, model: &str) -> bool {
        self.load.is_some()
            && on_node(&self.loaded, model).is_none()
            && self.memory > 0
            && on_node(&self.stored, model).is_some_and(|&s| self.free() >= s)
    }
}

/// This node, as a peer would see it.
pub(super) async fn local_node(state: &AppState) -> Node {
    let (loaded, load) = state
        .0
        .manager
        .lock()
        .await
        .running
        .iter()
        .map(|(name, m)| ((name.clone(), m.size), (name.clone(), Load::from(m))))
        .unzip();
    let stored = OciStore::open(&state.0.store_path)
        .and_then(|s| s.list())
        .map(|list| list.into_iter().map(|i| (i.reference, i.size)).collect())
        .unwrap_or_default();
    Node {
        memory: state.0.memory,
        loaded,
        stored,
        load: Some(load),
    }
}

pub(super) async fn handle_node(State(state): State<AppState>) -> Json<Node> {
    Json(local_node(&state).await)
}

/// Marks `req` as a hop to a peer, with the peer key when there is one.
pub(super) fn hop(req: reqwest::RequestBuilder, key: Option<&str>) -> reqwest::RequestBuilder {
    let req = req.header(HOP, "1");
    match key {
        Some(key) => req.bearer_auth(key),
        None => req,
    }
}

/// The [`Target`] for the peer at `origin`, carrying this node's peer key.
pub(super) fn target(state: &AppState, origin: String) -> Target {
    Target::Peer(std::sync::Arc::new(PeerTarget {
        origin,
        api_key: state.0.peer_key.clone(),
    }))
}

/// Whether this node answers for the aggregation: it has peers, and the
/// request did not come from one.
pub(super) fn aggregates(state: &AppState, headers: &HeaderMap) -> bool {
    !state.0.peers.is_empty() && !headers.contains_key(HOP)
}

/// Whether `e` means the peer gave no answer at all: refused, unreachable, cut
/// off or timed out, rather than an error status or not the body asked for.
fn no_answer(e: &reqwest::Error) -> bool {
    e.is_timeout()
        || e.is_connect()
        || e.is_request()
        || e.is_body()
        || e.is_decode() && !unparsed(e)
}

/// Whether `e` is a body that came whole but is not the JSON asked for.
/// reqwest reports a body cut off on the way as a decode error too.
fn unparsed(e: &reqwest::Error) -> bool {
    e.is_decode() && std::error::Error::source(e).is_some_and(|s| s.is::<serde_json::Error>())
}

/// `GET path` from the peer at `origin`; an error if it is down, slow or
/// unparseable.
async fn ask<T: DeserializeOwned>(
    state: &AppState,
    origin: &str,
    path: &str,
    timeout: Duration,
) -> reqwest::Result<T> {
    let sent = hop(
        state.0.client.get(format!("{origin}{path}")),
        state.0.peer_key.as_deref(),
    )
    .timeout(timeout)
    .send()
    .await
    .and_then(|r| r.error_for_status());
    let body = match sent {
        Ok(resp) => resp.json::<T>().await,
        Err(e) => Err(e),
    };
    body.inspect_err(|e| crate::debug_log!("peer {origin}{path}: {e}"))
}

/// [`ask`] of every peer at once, as `(origin, body)`, skipping any that
/// gave no answer. One that gave none is left alone for [`DOWN_TTL`].
pub(super) async fn poll<T: DeserializeOwned>(state: &AppState, path: &str) -> Vec<(String, T)> {
    let pool = &state.0.pool;
    let up = state
        .0
        .peers
        .iter()
        .enumerate()
        .filter(|&(i, _)| !pool.down(i));
    join_all(up.map(|(i, peer)| async move {
        let asked = Instant::now();
        let body = ask(state, peer, path, PEER_TIMEOUT).await;
        pool.seen(i, asked, body.as_ref().is_err_and(no_answer));
        Some((peer.clone(), body.ok()?))
    }))
    .await
    .into_iter()
    .flatten()
    .collect()
}

/// A node by its index in `Inner::peers`; `None` is this one.
type At = Option<usize>;

/// What this daemon remembers of its aggregation between requests.
#[derive(Default)]
pub(super) struct Pool {
    /// Most copies of one model to start others up to; 0 is no cap, 1 never
    /// looks past a copy loaded here.
    pub(super) max_replicas: usize,
    /// As `Inner::peers`. Held while asking them, so a burst asks once.
    peers: tokio::sync::Mutex<Vec<Peer>>,
    sent: Arc<Mutex<Sent>>,
    sessions: Mutex<HashMap<u64, (At, Instant)>>,
    starts: Mutex<HashMap<String, Start>>,
    /// What [`poll`] and routing last found of each peer, by index. Not
    /// `peers`, so a listing never waits for a routing decision.
    health: Mutex<HashMap<usize, Health>>,
    /// Keys the conversation hashes, so they say nothing about a prompt.
    seed: RandomState,
}

/// Requests of this node running on each peer, by model.
type Sent = HashMap<(usize, String), u32>;

/// A peer's last answer.
#[derive(Default)]
struct Peer {
    node: Option<Node>,
    asked: Option<Instant>,
    /// Why `node` is `None`, once it has been asked.
    failure: Option<Failure>,
    /// This node's requests there when it was asked, which its answer counts.
    sent: HashMap<String, u32>,
}

/// Why a peer gave no answer, as the server log says it.
#[derive(Clone, Debug, PartialEq)]
enum Failure {
    /// It refused this node's peer key.
    Key,
    TimedOut,
    Other(String),
}

impl From<reqwest::Error> for Failure {
    fn from(e: reqwest::Error) -> Self {
        if e.status() == Some(StatusCode::UNAUTHORIZED) {
            return Self::Key;
        }
        if e.is_timeout() {
            return Self::TimedOut;
        }
        if let Some(status) = e.status() {
            return Self::Other(format!("HTTP status {status}"));
        }
        if unparsed(&e) {
            return Self::Other("its answer is not one of llmman's".into());
        }
        // The first cause, without the layers that only say a request failed.
        let e = anyhow::Error::new(e.without_url());
        let cause = e.root_cause();
        Self::Other(match cause.downcast_ref::<std::io::Error>() {
            Some(io) if io.kind() == std::io::ErrorKind::ConnectionRefused => io.kind().to_string(),
            _ => cause.to_string(),
        })
    }
}

/// What the server log says when the peer at `origin`, which last failed with
/// `old`, now fails with `new`; `None` is a peer that answered, or was never
/// asked. A peer that stays down is not told again when the reason changes, as
/// the shorter wait of a busy check can turn it into a timeout and back; only
/// a refused key is, being the one to fix here.
fn state_change(origin: &str, old: Option<&Failure>, new: Option<&Failure>) -> Option<String> {
    let says = match (old, new) {
        (None, None) | (Some(Failure::Key), Some(Failure::Key)) => return None,
        (Some(_), None) => "is back".to_string(),
        (_, Some(Failure::Key)) => {
            "refused this node's key (401); see LLMMAN_PEER_API_KEY".to_string()
        }
        (Some(Failure::TimedOut | Failure::Other(_)), Some(_)) => return None,
        (_, Some(Failure::TimedOut)) => "did not answer in time".to_string(),
        (_, Some(Failure::Other(why))) => format!("does not answer: {why}"),
    };
    Some(format!("peer {origin} {says}"))
}

impl Peer {
    fn stale(&self) -> bool {
        let ttl = match self.node {
            Some(_) => PEER_TTL,
            None => DOWN_TTL,
        };
        self.asked.is_none_or(|at| at.elapsed() >= ttl)
    }
}

/// When a peer last gave no answer, and last answered.
#[derive(Clone, Copy, Default)]
struct Health {
    down: Option<Instant>,
    up: Option<Instant>,
}

/// The copies of one model being started, or lately refused.
#[derive(Default)]
struct Start {
    task: Option<tokio::task::AbortHandle>,
    refused: HashMap<At, Instant>,
}

/// One request counted in [`Pool::sent`] until it is over.
pub(super) struct Claim {
    sent: Arc<Mutex<Sent>>,
    key: (usize, String),
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut sent = lock(&self.sent);
        if let Some(n) = sent.get_mut(&self.key) {
            *n -= 1;
            if *n == 0 {
                sent.remove(&self.key);
            }
        }
    }
}

/// Where [`route`] or [`spill`] sends a request.
pub(super) struct Forward {
    pub(super) origin: String,
    pub(super) claim: Claim,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Pool {
    pub(super) fn new(max_replicas: usize) -> Self {
        Self {
            max_replicas,
            ..Self::default()
        }
    }

    async fn peers(&self, state: &AppState) -> tokio::sync::MutexGuard<'_, Vec<Peer>> {
        let mut peers = self.peers.lock().await;
        peers.resize_with(state.0.peers.len(), Peer::default);
        peers
    }

    /// This node's requests on peer `i`, by model.
    fn sent_to(&self, i: usize) -> HashMap<String, u32> {
        lock(&self.sent)
            .iter()
            .filter(|((peer, _), _)| *peer == i)
            .map(|((_, model), n)| (model.clone(), *n))
            .collect()
    }

    fn claim(&self, i: usize, model: &str) -> Claim {
        let key = (i, model.to_string());
        *lock(&self.sent).entry(key.clone()).or_insert(0) += 1;
        Claim {
            sent: self.sent.clone(),
            key,
        }
    }

    /// The peers that have `model` loaded, each as busy as it said plus what
    /// this node has sent it since.
    fn copies(&self, peers: &[Peer], model: &str) -> Vec<Copy> {
        let sent = lock(&self.sent);
        let copy = |(i, peer): (usize, &Peer)| {
            let node = peer.node.as_ref()?;
            on_node(&node.loaded, model)?;
            let load = node.load.as_ref().and_then(|l| on_node(l, model).copied());
            let load = load.unwrap_or_default();
            let now = sent.get(&(i, model.to_string())).copied().unwrap_or(0);
            let then = peer.sent.get(model).copied().unwrap_or(0);
            let used = load.in_flight.saturating_add(now).saturating_sub(then);
            Some(Copy {
                at: Some(i),
                used: used.max(now),
                slots: load.slots.filter(|&s| s > 0),
                context: load.context,
            })
        };
        peers.iter().enumerate().filter_map(copy).collect()
    }

    /// Whether peer `i` was found down within [`DOWN_TTL`].
    fn down(&self, i: usize) -> bool {
        let down = lock(&self.health).get(&i).and_then(|h| h.down);
        down.is_some_and(|at| at.elapsed() < DOWN_TTL)
    }

    /// Records whether peer `i`, asked at `asked`, was `down`. A request sent
    /// before the peer last answered says nothing new, so it cannot mark it.
    fn seen(&self, i: usize, asked: Instant, down: bool) {
        let mut map = lock(&self.health);
        let health = map.entry(i).or_default();
        if !down {
            *health = Health {
                down: None,
                up: Some(Instant::now()),
            };
        } else if health.up.is_none_or(|up| up < asked) {
            health.down = Some(Instant::now());
        }
    }

    /// The key of `session` with `model`: each model has its own prompt cache.
    fn session_key(&self, model: &str, session: Option<u64>) -> Option<u64> {
        session.map(|s| self.seed.hash_one((model, s)))
    }

    /// The node the conversation `key` was last sent to.
    fn bound(&self, key: Option<u64>, now: Instant) -> Option<At> {
        let (at, used) = *lock(&self.sessions).get(&key?)?;
        (now - used < SESSION_TTL).then_some(at)
    }

    fn bind(&self, key: Option<u64>, at: At, now: Instant) {
        let Some(key) = key else { return };
        let mut sessions = lock(&self.sessions);
        if sessions.len() >= MAX_SESSIONS && !sessions.contains_key(&key) {
            sessions.retain(|_, (_, used)| now - *used < SESSION_TTL);
            if sessions.len() >= MAX_SESSIONS {
                let oldest = sessions.iter().min_by_key(|(_, (_, used))| *used);
                if let Some(oldest) = oldest.map(|(key, _)| *key) {
                    sessions.remove(&oldest);
                }
            }
        }
        sessions.insert(key, (at, now));
    }

    /// Gives up a copy of `model` being started, for an unload.
    pub(super) fn cancel_start(&self, model: &str) {
        if let Some(task) = lock(&self.starts)
            .remove(&default_tag(model))
            .and_then(|s| s.task)
        {
            task.abort();
        }
    }
}

/// Asks those of `peers` that `pick` selects, all at once, and logs those
/// that went down or came back.
async fn refresh(
    state: &AppState,
    peers: &mut [Peer],
    timeout: Duration,
    pick: impl Fn(usize, &Peer) -> bool,
) {
    let picked = (0..peers.len()).filter(|&i| pick(i, &peers[i]));
    let answers = join_all(picked.map(|i| async move {
        let sent = state.0.pool.sent_to(i);
        let started = Instant::now();
        let answer = ask(state, &state.0.peers[i], "/llmman/node", timeout).await;
        let down = answer.as_ref().is_err_and(no_answer);
        // A peer too slow for a short timeout may still be up.
        let slow = answer.as_ref().is_err_and(reqwest::Error::is_timeout);
        if !down || !slow || timeout >= PEER_TIMEOUT {
            state.0.pool.seen(i, started, down);
        }
        let asked = Some(Instant::now());
        let (node, failure) = match answer {
            Ok(node) => (Some(node), None),
            Err(e) => (None, Some(e.into())),
        };
        let peer = Peer {
            node,
            asked,
            failure,
            sent,
        };
        (i, peer)
    }))
    .await;
    for (i, peer) in answers {
        let (old, new) = (peers[i].failure.as_ref(), peer.failure.as_ref());
        if let Some(line) = state_change(&state.0.peers[i], old, new) {
            eprintln!("[llmman] {line}");
        }
        peers[i] = peer;
    }
}

/// A loaded copy of a model, without the request being placed.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Copy {
    at: At,
    used: u32,
    /// `None` when unknown: neither free nor full.
    slots: Option<u32>,
    context: Option<u32>,
}

impl Copy {
    fn full(&self) -> bool {
        self.slots.is_some_and(|slots| self.used >= slots)
    }

    /// `(queue, slots)` if one more request came, when the slots are known.
    fn queue(&self) -> Option<(u64, u64)> {
        let slots = self.slots?;
        let queue = (u64::from(self.used) + 1).saturating_sub(slots.into());
        Some((queue, slots.into()))
    }

    /// Less busy first: the most free slots, then those that do not say, then
    /// the shortest queue for its slots.
    fn by_load(&self, other: &Self) -> Ordering {
        let class = |c: &Self| match c.slots {
            Some(slots) if c.used < slots => 0,
            None => 1,
            Some(_) => 2,
        };
        class(self)
            .cmp(&class(other))
            .then_with(|| match (self.slots, other.slots) {
                (Some(a), Some(b)) if !self.full() => (b - other.used).cmp(&(a - self.used)),
                _ => match (self.queue(), other.queue()) {
                    (Some((qa, sa)), Some((qb, sb))) => (qa * sb).cmp(&(qb * sa)),
                    _ => self.used.cmp(&other.used),
                },
            })
    }

    /// Whether the wait here is shorter by a whole round of `other`'s slots:
    /// what a conversation gives up its prompt cache there for.
    fn clearly_better(&self, other: &Self) -> bool {
        match (self.queue(), other.queue()) {
            (Some((qa, sa)), Some((qb, sb))) => qb * sa >= qa * sb + sa * sb,
            _ => false,
        }
    }
}

/// The copy to use: where the conversation is unless another is clearly
/// better, else the least busy, the first (this node) on a tie.
fn choose(copies: &[Copy], bound: Option<At>) -> Option<Copy> {
    let best = copies.iter().min_by(|a, b| a.by_load(b))?;
    let bound = bound.and_then(|at| copies.iter().find(|c| c.at == at));
    Some(*bound.filter(|b| !best.clearly_better(b)).unwrap_or(best))
}

/// The conversation a request belongs to, for the prompt cache it left:
/// the client's own session id, if it sends one, with the first message that
/// is not a system prompt, which tells an agent's subagents apart. System
/// prompts are left out as some change on every request. `None` when nothing
/// identifies it, or when this node routes nowhere. `dialect` is as in
/// [`agents::Agent::session`].
pub(super) fn session(
    state: &AppState,
    headers: &HeaderMap,
    dialect: Option<Dialect>,
    cache_key: Option<&str>,
    opening: Option<impl Serialize>,
) -> Option<u64> {
    if !aggregates(state, headers) {
        return None;
    }
    let id = agents::identify(headers, dialect)
        .map(|s| s.id.as_bytes())
        .or_else(|| unplaced_session(headers))
        .or(cache_key.map(str::as_bytes));
    let opening = opening.and_then(|o| serde_json::to_value(o).ok());
    if id.is_none() && opening.is_none() {
        return None;
    }
    let mut hasher = state.0.pool.seed.build_hasher();
    id.hash(&mut hasher);
    if let Some(opening) = &opening {
        hash_text(opening, &mut hasher);
    }
    Some(hasher.finish())
}

/// The conversation named by a client no agent's rule places, whatever the
/// value is: a wrong guess here costs a prompt cache, nothing else.
fn unplaced_session(headers: &HeaderMap) -> Option<&[u8]> {
    let mut sent = UNPLACED_SESSION_HEADERS.iter();
    sent.find_map(|name| headers.get(*name))
        .map(|v| v.as_bytes())
}

/// [`session`] of a chat completion, Responses or Messages body.
pub(super) fn body_session(
    state: &AppState,
    headers: &HeaderMap,
    dialect: Option<Dialect>,
    body: &Value,
) -> Option<u64> {
    // A chat completion and a Messages body keep their messages alike; an
    // `input` list beside a `messages` one is not read.
    let dialects = if body["messages"].is_array() && body["input"].is_array() {
        &[Dialect::OpenAi][..]
    } else {
        &[Dialect::OpenAi, Dialect::Responses]
    };
    let content = body.as_object().and_then(|body| {
        let mut openers = dialects.iter().filter_map(|d| history::opener(body, *d));
        openers.next()?.content()
    });
    let cache_key = body["prompt_cache_key"].as_str();
    session(state, headers, dialect, cache_key, content)
}

/// Hashes what a message says, not how it is written: a text part is its
/// text, and clients move `cache_control` from message to message.
fn hash_text(value: &Value, hasher: &mut impl Hasher) {
    match value {
        Value::String(s) => s.hash(hasher),
        Value::Array(parts) => parts.iter().for_each(|p| hash_text(p, hasher)),
        Value::Object(part) => match part.get("text").and_then(Value::as_str) {
            Some(text) => text.hash(hasher),
            None => {
                let mut members: Vec<_> = part.iter().collect();
                members.sort_unstable_by_key(|(key, _)| *key);
                members
                    .into_iter()
                    .filter(|(key, _)| *key != "cache_control")
                    .for_each(|(_, v)| hash_text(v, hasher))
            }
        },
        _ => {}
    }
}

/// Where a request for `model`, not loaded here, should go: `None` for
/// this node, else a peer. `headers == None` is a pre-load, which is never
/// forwarded.
pub(super) async fn route(
    state: &AppState,
    model: &str,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
) -> Option<Forward> {
    let started = Instant::now();
    if !aggregates(state, headers?) {
        return None;
    }
    // Loaded with another context window: reloaded here.
    if local_copy(state, model).await.is_some() {
        return None;
    }
    let model = default_tag(model);
    let model = model.as_str();
    let pool = &state.0.pool;
    let mut peers = pool.peers(state).await;
    refresh(state, &mut peers, PEER_TIMEOUT, |_, p| p.stale()).await;
    let mut copies = pool.copies(&peers, model);
    if copies.is_empty() {
        // A load is worth asking everyone afresh.
        let old = |_: usize, p: &Peer| p.asked.is_none_or(|at| at < started);
        refresh(state, &mut peers, PEER_TIMEOUT, old).await;
        copies = pool.copies(&peers, model);
    }
    let key = pool.session_key(model, opts.session);
    let mut label = model;
    let (at, reason) = if copies.is_empty() || pool.max_replicas == 1 {
        let mut ats = vec![None];
        let mut nodes = vec![local_node(state).await];
        for (i, peer) in peers.iter().enumerate() {
            if let Some(node) = &peer.node {
                ats.push(Some(i));
                nodes.push(node.clone());
            }
        }
        // Any name can be asked for, and each label is a series for good.
        if copies.is_empty() && !nodes.iter().any(|n| on_node(&n.stored, model).is_some()) {
            label = "other";
        }
        let reason = match copies.is_empty() {
            true => ForwardReason::Placed,
            false => ForwardReason::Loaded,
        };
        (ats[place(&nodes, model)], reason)
    } else {
        let bound = pool.bound(key, Instant::now());
        if !opts.stays && copies.iter().all(Copy::full) {
            let here = local_node(state).await;
            // Later requests go to it alone, so as large a window as any.
            let ctx = opts.ctx.or(copies.iter().filter_map(|c| c.context).max());
            replicate(state, model, Some(&here), &peers, ctx);
        }
        let at = choose(&copies, bound)?.at;
        let reason = match bound == Some(at) {
            true => ForwardReason::Affinity,
            false => ForwardReason::Loaded,
        };
        (at, reason)
    };
    pool.bind(key, at, Instant::now());
    let i = at?;
    metrics::record_forward(label, reason);
    Some(forward(state, model, i, reason))
}

/// Where a request for `model`, which has claimed the copy loaded here,
/// should go instead: `None` to stay. With a free slot here nobody is asked
/// anything, except the peer that holds this conversation's prompt cache.
pub(super) async fn spill(
    state: &AppState,
    local: &str,
    headers: Option<&HeaderMap>,
    opts: LoadOptions,
) -> Option<Forward> {
    let pool = &state.0.pool;
    if !aggregates(state, headers?) || pool.max_replicas == 1 || opts.stays {
        return None;
    }
    // The manager still keys its running model by the local spelling.
    let model = default_tag(local);
    let model = model.as_str();
    let key = pool.session_key(model, opts.session);
    let bound = pool.bound(key, Instant::now());
    let holder = bound.flatten();
    let free = !local_copy(state, local).await?.full();
    if free && holder.is_none() {
        pool.bind(key, None, Instant::now());
        return None;
    }
    let mut peers = tokio::time::timeout(BUSY_TIMEOUT, pool.peers(state))
        .await
        .ok()?;
    refresh(state, &mut peers, BUSY_TIMEOUT, |i, p| {
        p.stale() && (!free || holder == Some(i))
    })
    .await;
    // Again: a slot may have come free meanwhile.
    let here = local_copy(state, local).await?;
    let mut copies = vec![here];
    // A smaller window could refuse what this one takes, and a different one
    // would be reloaded for `num_ctx`. One that does not say how busy it is
    // is no better than the queue here.
    copies.extend(pool.copies(&peers, model).into_iter().filter(|c| {
        (holder == c.at || (!free && c.slots.is_some()))
            && match opts.ctx {
                Some(_) => c.context == here.context,
                None => c.context >= here.context,
            }
    }));
    if copies.iter().all(Copy::full) {
        // With this window: one with less could not take what spills.
        replicate(state, model, None, &peers, opts.ctx.or(here.context));
    }
    let at = choose(&copies, bound)?.at;
    pool.bind(key, at, Instant::now());
    let reason = match bound == Some(at) {
        true => ForwardReason::Affinity,
        false => ForwardReason::Busy,
    };
    let i = at?;
    metrics::record_forward(model, reason);
    Some(forward(state, model, i, reason))
}

fn forward(state: &AppState, model: &str, i: usize, reason: ForwardReason) -> Forward {
    let origin = state.0.peers[i].clone();
    eprintln!(
        "[llmman] aggregation: {model} -> {origin} ({})",
        reason.as_str()
    );
    Forward {
        origin,
        claim: state.0.pool.claim(i, model),
    }
}

/// The copy loaded here, less the claim of the request asking.
async fn local_copy(state: &AppState, model: &str) -> Option<Copy> {
    let mgr = state.0.manager.lock().await;
    let load = Load::from(mgr.running.get(model)?);
    Some(Copy {
        at: None,
        used: load.in_flight.saturating_sub(1),
        slots: load.slots.filter(|&s| s > 0),
        context: load.context,
    })
}

/// Starts another copy of `model`, every one of which is busy, on the
/// roomiest node that has it stored and room for it, `here` included if
/// given. In the background: the request that asked queues meanwhile, and a
/// node that turns out not to have the room costs no one an error.
fn replicate(state: &AppState, model: &str, here: Option<&Node>, peers: &[Peer], ctx: Option<u32>) {
    let pool = &state.0.pool;
    let nodes = || {
        let peers = peers.iter().enumerate();
        let peers = peers.filter_map(|(i, p)| Some((Some(i), p.node.as_ref()?)));
        here.map(|node| (None, node)).into_iter().chain(peers)
    };
    let loaded = nodes().filter(|(_, n)| on_node(&n.loaded, model).is_some());
    let loaded = loaded.count() + usize::from(here.is_none());
    if pool.max_replicas != 0 && loaded >= pool.max_replicas {
        return;
    }
    let mut starts = lock(&pool.starts);
    if let Some(start) = starts.get_mut(model) {
        if start.task.is_some() {
            return;
        }
        start.refused.retain(|_, at| at.elapsed() < REPLICA_RETRY);
    }
    let refused = |at: &At| {
        starts
            .get(model)
            .is_some_and(|s| s.refused.contains_key(at))
    };
    let roomiest = nodes()
        .filter(|(at, node)| node.takes_replica(model) && !refused(at))
        .min_by_key(|(_, node)| std::cmp::Reverse(node.free()));
    let Some((at, _)) = roomiest else { return };
    let node = at.map_or("this node", |i| &state.0.peers[i]);
    eprintln!("[llmman] aggregation: every copy of {model} is busy, starting one on {node}");
    let (state, name) = (state.clone(), model.to_string());
    // The task takes `starts` to finish, so not before it is in there.
    let task = tokio::spawn(async move {
        let started = start_copy(&state, at, &name, ctx).await;
        if let Some(i) = at {
            state.0.pool.peers(&state).await[i].asked = None;
        }
        let mut starts = lock(&state.0.pool.starts);
        match started {
            Ok(()) => {
                starts.remove(&name);
            }
            Err(e) => {
                eprintln!("[llmman] aggregation: no second copy of {name}: {e:#}");
                if let Some(start) = starts.get_mut(&name) {
                    start.task = None;
                    start.refused.insert(at, Instant::now());
                }
            }
        }
    });
    starts.entry(model.to_string()).or_default().task = Some(task.abort_handle());
}

/// Loads `model` at `at` and waits for it. Boxed: loading here comes back
/// through [`route`].
fn start_copy<'a>(
    state: &'a AppState,
    at: At,
    model: &'a str,
    ctx: Option<u32>,
) -> BoxFuture<'a, anyhow::Result<()>> {
    async move {
        let Some(i) = at else {
            let mut headers = HeaderMap::new();
            for name in [HOP, REPLICA] {
                headers.insert(name, axum::http::HeaderValue::from_static("1"));
            }
            let opts = LoadOptions {
                ctx,
                stays: true,
                ..LoadOptions::default()
            };
            let loaded =
                super::ensure_model_for(state, model, Some(&headers), opts, Task::Other).await;
            return loaded.map(drop).map_err(|e| e.0);
        };
        let mut body = serde_json::json!({ "model": model });
        if let Some(ctx) = ctx {
            body["options"] = serde_json::json!({ "num_ctx": ctx });
        }
        let limit = load_timeout_from_env().unwrap_or(Duration::from_secs(24 * 3600));
        let origin = &state.0.peers[i];
        let resp = hop(
            state.0.client.post(format!("{origin}/api/generate")),
            state.0.peer_key.as_deref(),
        )
        .header(REPLICA, "1")
        .json(&body)
        .timeout(limit)
        .send()
        .await?;
        let status = resp.status();
        anyhow::ensure!(
            status.is_success(),
            "{origin} answered {status}: {}",
            resp.text().await.unwrap_or_default()
        );
        Ok(())
    }
    .boxed()
}

/// Whether this load is [`replicate`]'s.
pub(super) fn is_replica(headers: Option<&HeaderMap>) -> bool {
    headers.is_some_and(|h| h.contains_key(REPLICA))
}

/// Refuses a [`replicate`] load this node has no room for after all or would
/// pull again, or, with `max_replicas` 1, any.
pub(super) async fn admit_replica(state: &AppState, model: &str) -> Result<(), AppError> {
    let store = &state.0.store_path;
    let current = || {
        OciStore::open(store)
            .and_then(|s| s.find(model))
            .is_ok_and(|d| !is_stale_stored_model(store, model, &d.digest))
    };
    if state.0.pool.max_replicas != 1
        && local_node(state).await.takes_replica(&default_tag(model))
        && current()
    {
        return Ok(());
    }
    Err(refuse_replica(model))
}

pub(super) fn refuse_replica(model: &str) -> AppError {
    AppError::status(
        StatusCode::SERVICE_UNAVAILABLE,
        format!("this node takes no further copy of {model}"),
    )
}

/// A node that has `model` loaded; else, among those it fits on, one
/// that has it stored, then the most room; else the most room. Ties go
/// to the first (this node).
fn place(nodes: &[Node], model: &str) -> usize {
    if let Some(i) = nodes
        .iter()
        .position(|n| on_node(&n.loaded, model).is_some())
    {
        return i;
    }
    let size = nodes
        .iter()
        .find_map(|n| on_node(&n.stored, model).copied());
    let rank = |n: &Node| {
        let fits = size.is_none_or(|size| n.memory == 0 || n.free() >= size);
        (fits, fits && on_node(&n.stored, model).is_some(), n.free())
    };
    // `max_by_key` keeps the *last* maximum; reversed, that is the first.
    (0..nodes.len())
        .rev()
        .max_by_key(|&i| rank(&nodes[i]))
        .unwrap_or(0)
}

/// Asks every peer to unload `model`; `true` if one answered 2xx.
pub(super) async fn unload(state: &AppState, model: &str, headers: &HeaderMap) -> bool {
    if !aggregates(state, headers) {
        return false;
    }
    let body = serde_json::json!({ "model": model, "keep_alive": 0 });
    let unloaded = join_all(state.0.peers.iter().map(|peer| {
        hop(
            state.0.client.post(format!("{peer}/api/generate")),
            state.0.peer_key.as_deref(),
        )
        .json(&body)
        .timeout(PEER_TIMEOUT)
        .send()
    }))
    .await
    .into_iter()
    .any(|r| r.is_ok_and(|r| r.status().is_success()));
    for peer in state.0.pool.peers(state).await.iter_mut() {
        peer.asked = None;
    }
    unloaded
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(memory: u64, loaded: &[(&str, u64)], stored: &[(&str, u64)]) -> Node {
        let map = |kv: &[(&str, u64)]| {
            kv.iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect::<HashMap<_, _>>()
        };
        Node {
            memory,
            loaded: map(loaded),
            stored: map(stored),
            load: None,
        }
    }

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_node_that_has_the_model_loaded_wins_outright() {
        let nodes = [
            node(128 * GIB, &[], &[("m", GIB)]),
            node(8 * GIB, &[("m", GIB)], &[("m", GIB)]),
        ];
        assert_eq!(place(&nodes, "m"), 1);
    }

    #[test]
    fn a_node_that_has_the_model_stored_beats_a_roomier_one_it_fits_on() {
        let nodes = [
            node(128 * GIB, &[], &[]),
            node(16 * GIB, &[], &[("m", 4 * GIB)]),
        ];
        assert_eq!(place(&nodes, "m"), 1);
    }

    #[test]
    fn a_node_the_model_does_not_fit_on_loses_even_with_it_stored() {
        let nodes = [
            node(128 * GIB, &[], &[]),
            node(8 * GIB, &[("other", 6 * GIB)], &[("m", 4 * GIB)]),
        ];
        assert_eq!(place(&nodes, "m"), 0);
        // Fits nowhere: most room, stored or not.
        let nowhere = [
            node(2 * GIB, &[], &[("m", 4 * GIB)]),
            node(3 * GIB, &[], &[]),
        ];
        assert_eq!(place(&nowhere, "m"), 1);
    }

    #[test]
    fn otherwise_the_most_room_wins_and_ties_go_to_the_first() {
        let nodes = [
            node(64 * GIB, &[("big", 60 * GIB)], &[]),
            node(128 * GIB, &[], &[]),
            node(128 * GIB, &[], &[]),
        ];
        assert_eq!(place(&nodes, "m"), 1);
        let same = [node(8 * GIB, &[], &[]), node(8 * GIB, &[], &[])];
        assert_eq!(place(&same, "m"), 0);
    }

    #[test]
    fn unknown_memory_fits_anything_but_ranks_last() {
        let nodes = [node(0, &[], &[("m", GIB)]), node(GIB, &[], &[("m", GIB)])];
        assert_eq!(place(&nodes, "m"), 1);
        let only = [node(0, &[], &[])];
        assert_eq!(place(&only, "m"), 0);
    }

    #[test]
    fn free_never_underflows() {
        assert_eq!(node(GIB, &[("m", 2 * GIB)], &[]).free(), 0);
        assert_eq!(
            node(4 * GIB, &[("m", GIB), ("n", GIB)], &[]).free(),
            2 * GIB
        );
    }

    // -- load ---------------------------------------------------------------

    use super::super::test_support::{mock_peer, node as named, running_model_fixture, test_inner};
    use super::super::Inner;
    use super::super::{anthropic::handle_anthropic_count_tokens, apierror::Checked};

    const M: &str = "docker.io/ai/m:latest";

    fn copy(at: At, used: u32, slots: Option<u32>) -> Copy {
        Copy {
            at,
            used,
            slots,
            context: None,
        }
    }

    /// A daemon whose peers have said `nodes`, just now for as long as the
    /// test runs, so none is asked.
    async fn state_with(nodes: Vec<Node>, configure: impl FnOnce(&mut Inner)) -> AppState {
        let mut inner = test_inner(std::env::temp_dir());
        inner.peers = (0..nodes.len())
            .map(|i| format!("http://peer{i}"))
            .collect();
        configure(&mut inner);
        let state = AppState(Arc::new(inner));
        for (peer, node) in state.0.pool.peers(&state).await.iter_mut().zip(nodes) {
            peer.node = Some(node);
            peer.asked = Some(Instant::now() + Duration::from_secs(3600));
        }
        state
    }

    #[test]
    fn placement_and_replication_find_the_default_tag_without_widening_the_match() {
        let peer = |name| Node {
            load: Some(HashMap::new()),
            ..node(8 * GIB, &[], &[(name, 4 * GIB)])
        };
        for (stored, requested, same) in [
            ("docker.io/ai/m", M, true),
            ("hf.co/o/m@rev", "hf.co/o/m:latest@rev", true),
            ("hf.co/o/m@rev", "hf.co/o/m:latest@other", false),
            ("docker.io/ai/m", "docker.io/ai/m@sha256:abc", false),
            ("docker.io/ai/m", "docker.io/ai/m:v2", false),
            ("docker.io/ai/m:v2", M, false),
            ("s3://bucket/m", "s3://bucket/m:latest", false),
            ("/models/m", "/models/m:latest", false),
        ] {
            let nodes = [node(64 * GIB, &[], &[]), peer(stored)];
            assert_eq!(place(&nodes, requested) == 1, same, "{requested}");
            assert_eq!(nodes[1].takes_replica(requested), same, "{requested}");
        }
        let full = node(3 * GIB, &[], &[("docker.io/ai/m", 4 * GIB)]);
        assert_eq!(place(&[node(8 * GIB, &[], &[]), full], M), 0);
    }

    #[tokio::test]
    async fn both_spellings_share_a_loaded_copy_its_slots_and_claims() {
        let bare = "docker.io/ai/m";
        for (stored, requested) in [(bare, M), (M, bare)] {
            let load = Load {
                in_flight: 1,
                slots: Some(4),
                context: Some(4096),
            };
            let peer = Node {
                load: Some(HashMap::from([(stored.to_string(), load)])),
                ..node(8 * GIB, &[(stored, GIB)], &[(stored, GIB)])
            };
            assert!(!peer.takes_replica(M));
            let state = state_with(vec![peer], |inner| inner.pool = Pool::new(1)).await;
            let headers = HeaderMap::new();
            let sent = route(&state, requested, Some(&headers), LoadOptions::default())
                .await
                .unwrap();
            let pool = &state.0.pool;
            let peers = pool.peers(&state).await;
            let copies = pool.copies(&peers, M);
            assert_eq!(copies.len(), 1);
            assert_eq!(copies[0].used, 2);
            assert_eq!(copies[0].slots, Some(4));
            assert_eq!(copies[0].context, Some(4096));
            drop(sent);
            assert_eq!(pool.copies(&peers, M)[0].used, 1);
        }
    }

    /// A peer with [`M`] loaded.
    fn busy_node(in_flight: u32, slots: Option<u32>, context: Option<u32>) -> Node {
        let load = Load {
            in_flight,
            slots,
            context,
        };
        Node {
            load: Some(HashMap::from([(M.to_string(), load)])),
            ..node(8 * GIB, &[(M, GIB)], &[(M, GIB)])
        }
    }

    #[tokio::test]
    async fn spill_keeps_the_local_spelling_but_finds_a_tagged_peer() {
        let bare = "docker.io/ai/m";
        let state = state_with(vec![busy_node(0, Some(2), Some(4096))], |_| {}).await;
        load_here(&state, 2, 1).await;
        {
            let mut mgr = state.0.manager.lock().await;
            let running = mgr.running.remove(M).unwrap();
            mgr.running.insert(bare.to_string(), running);
        }
        let opts = LoadOptions {
            session: Some(4),
            ..LoadOptions::default()
        };
        let sent = spill(&state, bare, Some(&HeaderMap::new()), opts)
            .await
            .unwrap();
        let pool = &state.0.pool;
        let key = pool.session_key(M, Some(4));
        assert_eq!(pool.bound(key, Instant::now()), Some(Some(0)));
        assert_eq!(pool.sent_to(0).get(M), Some(&1));
        drop(sent);
    }

    /// [`M`] loaded here, the request asking among its `in_flight`.
    async fn load_here(state: &AppState, in_flight: u32, slots: u32) {
        let mut m = running_model_fixture(None, Duration::ZERO, in_flight);
        m.parallel_slots = Some(slots);
        m.context_window = Some(4096);
        state.0.manager.lock().await.running.insert(M.into(), m);
    }

    async fn spill_as(state: &AppState, session: Option<u64>) -> Option<Forward> {
        let opts = LoadOptions {
            session,
            ..LoadOptions::default()
        };
        spill(state, M, Some(&HeaderMap::new()), opts).await
    }

    #[test]
    fn a_peer_found_down_is_asked_again_after_a_while() {
        let pool = Pool::default();
        assert!(!pool.down(0));
        pool.seen(0, Instant::now(), true);
        assert!(pool.down(0));
        assert!(!pool.down(1));
        if let Some(at) = lock(&pool.health).get_mut(&0).unwrap().down.as_mut() {
            *at -= DOWN_TTL;
        }
        assert!(!pool.down(0));
        pool.seen(0, Instant::now(), true);
        pool.seen(0, Instant::now(), false);
        assert!(!pool.down(0));
    }

    /// A request that timed out after a later one was answered leaves the
    /// peer up.
    #[test]
    fn an_older_timeout_does_not_hide_a_peer_that_answered_since() {
        let pool = Pool::default();
        let older = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        pool.seen(0, Instant::now(), false);
        pool.seen(0, older, true);
        assert!(!pool.down(0));
        pool.seen(0, Instant::now(), true);
        assert!(pool.down(0));
    }

    /// The fields an older version lacks and does not know.
    #[test]
    fn an_older_version_is_understood_and_understands() {
        let old = r#"{"memory":8,"loaded":{"m":2},"stored":{"m":2}}"#;
        let parsed: Node = serde_json::from_str(old).unwrap();
        assert_eq!(parsed.load, None);
        assert!(!parsed.takes_replica("other"));

        #[derive(Deserialize)]
        struct Old {
            memory: u64,
            loaded: HashMap<String, u64>,
            stored: HashMap<String, u64>,
        }
        let new = serde_json::to_value(busy_node(1, None, None)).unwrap();
        assert_eq!(new["load"][M], serde_json::json!({ "in_flight": 1 }));
        let old: Old = serde_json::from_value(new).unwrap();
        assert_eq!(
            (old.memory, old.loaded[M], old.stored[M]),
            (8 * GIB, GIB, GIB)
        );
    }

    #[test]
    fn the_least_busy_copy_is_chosen_and_this_node_wins_a_tie() {
        let pick = |copies: &[Copy]| choose(copies, None).unwrap().at;
        let (here, a, b) = (None, Some(0), Some(1));
        // Free slots first, the most of them.
        let slots = |used, n| (used, Some(n));
        for (loads, want) in [
            ([slots(1, 1), slots(3, 4), slots(2, 4)], b),
            ([slots(1, 2), slots(3, 4), slots(1, 2)], here),
            // The queue for its slots: 1 on 1, 2 on 4, 3 on 4.
            ([slots(1, 1), slots(5, 4), slots(6, 4)], a),
            ([slots(1, 1), slots(1, 1), slots(4, 4)], b),
            ([slots(4, 2), slots(8, 4), slots(8, 4)], a),
            ([slots(3, 2), slots(7, 4), slots(7, 4)], here),
            // Not saying is worse than free and better than full.
            ([slots(1, 1), (9, None), slots(0, 1)], b),
            ([slots(1, 1), (9, None), (3, None)], b),
        ] {
            let copies: Vec<Copy> = [here, a, b]
                .into_iter()
                .zip(loads)
                .map(|(at, (used, slots))| copy(at, used, slots))
                .collect();
            assert_eq!(pick(&copies), want, "{copies:?}");
        }
    }

    #[test]
    fn a_conversation_moves_only_for_a_whole_round_less_of_waiting() {
        let bound = Some(None);
        let pick = |here: Copy, there: Copy| choose(&[here, there], bound).unwrap().at;
        let idle = copy(Some(0), 0, Some(4));
        // Three queued on four slots, then four.
        assert_eq!(pick(copy(None, 6, Some(4)), idle), None);
        assert_eq!(pick(copy(None, 7, Some(4)), idle), Some(0));
        assert_eq!(pick(copy(None, 1, Some(1)), idle), Some(0));
        assert_eq!(pick(copy(None, 0, Some(1)), idle), None);
        assert_eq!(pick(copy(None, 50, None), idle), None, "load unknown");
        // One that no longer has it loaded does not count.
        assert_eq!(choose(&[idle], bound), Some(idle));
    }

    /// A free slot here means nobody is asked; a busy one, everybody is.
    #[tokio::test]
    async fn a_free_slot_here_makes_no_network_call() {
        let polls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counted = polls.clone();
        let app = axum::Router::new().fallback(move || {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async { Json(busy_node(0, Some(1), Some(4096))) }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut inner = test_inner(std::env::temp_dir());
        inner.peers = vec![origin.clone()];
        let state = AppState(Arc::new(inner));
        let polls = || polls.load(std::sync::atomic::Ordering::SeqCst);

        load_here(&state, 2, 2).await;
        assert!(spill_as(&state, Some(1)).await.is_none());
        assert_eq!(polls(), 0);

        load_here(&state, 3, 2).await;
        let forward = spill_as(&state, Some(2))
            .await
            .expect("busy here, free there");
        assert_eq!((forward.origin, polls()), (origin, 1));
    }

    /// What this node just sent counts before the peer is asked again, and no
    /// longer once it is over.
    #[tokio::test]
    async fn a_burst_does_not_herd_onto_one_idle_peer() {
        let state = state_with(vec![busy_node(0, Some(2), Some(4096))], |_| {}).await;
        load_here(&state, 2, 1).await;
        let mut sent = Vec::new();
        while let Some(forward) = spill_as(&state, None).await {
            sent.push(forward);
            assert!(sent.len() < 9, "herded");
        }
        assert_eq!(
            sent.len(),
            3,
            "two slots, and one queued on two beats one on one"
        );
        sent.pop();
        assert!(spill_as(&state, None).await.is_some());
    }

    /// The peer's answer already counts what was running there when it gave it.
    #[tokio::test]
    async fn requests_a_peer_has_reported_are_not_counted_twice() {
        let state = state_with(vec![busy_node(3, Some(4), None)], |_| {}).await;
        let pool = &state.0.pool;
        let claims: Vec<Claim> = (0..2).map(|_| pool.claim(0, M)).collect();
        let mut peers = pool.peers(&state).await;
        assert_eq!(pool.copies(&peers, M)[0].used, 5, "sent since");
        peers[0].sent = pool.sent_to(0);
        assert_eq!(pool.copies(&peers, M)[0].used, 3, "reported");
        drop(claims);
        assert_eq!(pool.copies(&peers, M)[0].used, 1, "over since");
        assert!(lock(&pool.sent).is_empty());
    }

    #[tokio::test]
    async fn a_busy_node_keeps_what_a_peer_may_not_take() {
        let free = || vec![busy_node(0, Some(4), Some(4096))];
        let hopped = HeaderMap::from_iter([(
            axum::http::HeaderName::from_static(HOP),
            "1".parse().unwrap(),
        )]);
        let opts = LoadOptions::default();
        let stays = LoadOptions {
            stays: true,
            ..opts
        };
        let state = state_with(free(), |_| {}).await;
        load_here(&state, 9, 1).await;
        let here = HeaderMap::new();
        assert!(spill(&state, M, Some(&here), opts).await.is_some());
        assert!(spill(&state, M, Some(&here), stays).await.is_none());
        assert!(spill(&state, M, Some(&hopped), opts).await.is_none());
        assert!(spill(&state, M, None, opts).await.is_none(), "a pre-load");

        // `max_replicas` 1 is one copy, used here however busy.
        let state = state_with(free(), |i| i.pool.max_replicas = 1).await;
        load_here(&state, 9, 1).await;
        assert!(spill(&state, M, Some(&here), opts).await.is_none());

        let num_ctx = LoadOptions {
            ctx: Some(4096),
            ..opts
        };
        for (peer, opts, why) in [
            (busy_node(0, Some(4), Some(2048)), opts, "a smaller window"),
            (
                busy_node(0, Some(4), Some(8192)),
                num_ctx,
                "it would reload",
            ),
            (busy_node(0, None, Some(4096)), opts, "unknown slots"),
            (node(8 * GIB, &[(M, GIB)], &[]), opts, "an older version"),
        ] {
            let state = state_with(vec![peer], |_| {}).await;
            load_here(&state, 9, 1).await;
            assert!(spill(&state, M, Some(&here), opts).await.is_none(), "{why}");
        }
    }

    /// A conversation that spilled stays where its prompt cache is, even with
    /// a slot free here again, until that peer is gone.
    #[tokio::test]
    async fn a_conversation_follows_its_prompt_cache() {
        let state = state_with(vec![busy_node(0, Some(2), Some(4096))], |_| {}).await;
        load_here(&state, 2, 1).await;
        assert!(spill_as(&state, Some(1)).await.is_some());

        load_here(&state, 1, 1).await;
        assert!(
            spill_as(&state, Some(1)).await.is_some(),
            "its cache is there"
        );
        assert!(spill_as(&state, Some(2)).await.is_none(), "a new one");

        state.0.pool.peers(&state).await[0].node = None;
        assert!(spill_as(&state, Some(1)).await.is_none());
        let key = state.0.pool.session_key(M, Some(1));
        assert_eq!(state.0.pool.bound(key, Instant::now()), Some(None));
    }

    #[tokio::test]
    async fn a_model_loaded_on_several_peers_goes_to_the_least_busy() {
        let nodes = || {
            vec![
                busy_node(4, Some(4), None),
                busy_node(1, Some(4), None),
                node(64 * GIB, &[], &[]),
            ]
        };
        let to = |forward: Option<Forward>| forward.map(|f| f.origin);
        let here = HeaderMap::new();
        let opts = LoadOptions::default();
        let state = state_with(nodes(), |_| {}).await;
        let forward = route(&state, M, Some(&here), opts).await;
        assert_eq!(to(forward).as_deref(), Some("http://peer1"));
        // As before there was any load to go by.
        let state = state_with(nodes(), |i| i.pool.max_replicas = 1).await;
        let forward = route(&state, M, Some(&here), opts).await;
        assert_eq!(to(forward).as_deref(), Some("http://peer0"));
    }

    #[test]
    fn conversations_expire_and_are_bounded() {
        let pool = Pool::default();
        let now = Instant::now();
        pool.bind(Some(0), Some(3), now);
        let later = now + SESSION_TTL;
        assert_eq!(
            pool.bound(Some(0), later - Duration::from_secs(1)),
            Some(Some(3))
        );
        assert_eq!(pool.bound(Some(0), later), None);
        assert_eq!(pool.bound(None, now), None);

        for i in 0..MAX_SESSIONS as u64 + 5 {
            pool.bind(Some(i), None, now + Duration::from_millis(i));
        }
        assert_eq!(lock(&pool.sessions).len(), MAX_SESSIONS);
        assert_eq!(
            pool.bound(Some(4), now + Duration::from_secs(9)),
            None,
            "the oldest"
        );
        assert_eq!(
            pool.bound(Some(5), now + Duration::from_secs(9)),
            Some(None)
        );
    }

    /// One conversation has one key as it grows, however its client rewrites
    /// the system prompt and moves its cache marks.
    #[tokio::test]
    async fn a_conversation_is_known_by_its_opening() {
        let state = state_with(vec![Node::default()], |_| {}).await;
        let none = HeaderMap::new();
        let key = |headers: &HeaderMap, body: Value| body_session(&state, headers, None, &body);
        let first = serde_json::json!({ "messages": [
            { "role": "system", "content": "build 1" },
            { "role": "user", "content": [
                { "type": "text", "text": "fix it", "cache_control": { "type": "ephemeral" } },
            ] },
        ] });
        let next = serde_json::json!({ "messages": [
            { "role": "system", "content": "build 2" },
            { "role": "user", "content": "fix it" },
            { "role": "assistant", "content": "done" },
            { "role": "user", "content": "thanks" },
        ] });
        let responses = serde_json::json!({ "input": [
            { "type": "message", "role": "developer", "content": "build 3" },
            { "type": "message", "role": "user", "content": [
                { "type": "input_text", "text": "fix it" },
            ] },
        ] });
        let other = serde_json::json!({ "messages": [{ "role": "user", "content": "fix that" }] });
        let known = key(&none, first.clone());
        assert!(known.is_some());
        assert_eq!(key(&none, next.clone()), known);
        assert_eq!(key(&none, responses), known);
        let short = serde_json::json!({ "input": "fix it" });
        assert_eq!(key(&none, short), known);
        assert_ne!(key(&none, other.clone()), known);

        let image = |part: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":[{part}]}}]}}"#);
            key(&none, serde_json::from_str(&body).unwrap())
        };
        let written = image(r#"{"type":"image_url","image_url":{"url":"u","detail":"low"}}"#);
        assert!(written.is_some());
        assert_eq!(
            image(r#"{"image_url":{"detail":"low","url":"u"},"type":"image_url"}"#),
            written,
            "whatever order its members come in"
        );

        let session = |id: &str| {
            HeaderMap::from_iter([(
                axum::http::HeaderName::from_static(agents::CLAUDE_CODE_SESSION_HEADER),
                id.parse().unwrap(),
            )])
        };
        let named = key(&session("a"), first.clone());
        assert_eq!(key(&session("a"), next), named);
        assert_ne!(key(&session("b"), first.clone()), named);
        assert_ne!(key(&session("a"), other), named, "a subagent");
        assert_eq!(key(&none, serde_json::json!({ "prompt": "hi" })), None);

        let alone = AppState(Arc::new(test_inner(std::env::temp_dir())));
        assert_eq!(
            body_session(&alone, &none, None, &first),
            None,
            "nowhere to go"
        );
    }

    /// The key of a request with only these headers, on `state`.
    fn header_key(
        state: &AppState,
        dialect: Option<Dialect>,
        sent: &[(&'static str, &[u8])],
    ) -> Option<u64> {
        let headers = sent.iter().map(|(name, value)| {
            let value = axum::http::HeaderValue::from_bytes(value).unwrap();
            (axum::http::HeaderName::from_static(name), value)
        });
        // `collect` would keep the last of a repeated header.
        let mut map = HeaderMap::new();
        headers.for_each(|(name, value)| {
            map.append(name, value);
        });
        session(state, &map, dialect, None, None::<()>)
    }

    /// A client without an agent's marker is still known by any one of the
    /// headers, and by the first of several.
    #[tokio::test]
    async fn an_unplaced_client_is_known_by_the_header_it_sends() {
        let state = state_with(vec![Node::default()], |_| {}).await;
        let key = |sent: &[(&'static str, &[u8])]| header_key(&state, None, sent);
        let known = key(&[("session_id", b"a")]);
        assert!(known.is_some());
        assert_eq!(key(&[]), None);
        assert_eq!(key(&[("x-session-id", b"a")]), None);
        let order = [
            "x-claude-code-session-id",
            "x-opencode-session",
            "x-session-affinity",
            "session-id",
            "session_id",
        ];
        for (i, name) in order.into_iter().enumerate() {
            assert_eq!(key(&[(name, b"a")]), known, "{name}");
            assert_ne!(key(&[(name, b"b")]), known, "{name}");
            for later in &order[i + 1..] {
                assert_eq!(key(&[(later, b"b"), (name, b"a")]), known, "{name} {later}");
            }
        }
        // No identity for the library, a conversation all the same.
        let long = [b'x'; agents::MAX_SESSION_BYTES + 1];
        for odd in [&b"a,b"[..], b"a\xff", &long] {
            for name in order {
                assert!(key(&[(name, odd)]).is_some(), "{name}");
                assert_ne!(key(&[(name, odd)]), known, "{name}");
            }
        }
        let twice: [(_, &[u8]); 2] = [("session-id", b"a"), ("session-id", b"b")];
        assert_eq!(key(&twice), known);
    }

    /// An agent's own header comes before a stray one; where two agents
    /// could be meant, the order of the headers decides.
    #[tokio::test]
    async fn a_known_agents_session_comes_first() {
        let state = state_with(vec![Node::default()], |_| {}).await;
        let known = header_key(&state, None, &[("session_id", b"a")]);
        let key = |dialect, sent: &[(&'static str, &[u8])]| header_key(&state, dialect, sent);
        let chat = Some(Dialect::OpenAi);
        let codex = ("originator", &b"codex_exec"[..]);
        let pi = ("user-agent", &b"pi/1"[..]);
        let (own, stray) = (("session-id", &b"a"[..]), ("x-session-affinity", &b"b"[..]));
        assert_eq!(key(None, &[codex, stray, own]), known);
        assert_ne!(key(None, &[stray, own]), known);

        let affinity = ("x-session-affinity", &b"a"[..]);
        let other = ("x-opencode-session", &b"b"[..]);
        assert_eq!(key(chat, &[pi, other, affinity]), known);
        let responses = Some(Dialect::Responses);
        assert_ne!(key(responses, &[pi, other, affinity]), known);
        // Pi keeps its node from one API to the next.
        assert_eq!(key(responses, &[pi, affinity]), known);

        // OpenCode keeps its node whichever header names the conversation.
        let opencode = ("user-agent", &b"opencode/1"[..]);
        let named = ("x-opencode-session", &b"a"[..]);
        for dialect in [None, chat, responses] {
            assert_eq!(key(dialect, &[named]), known);
            assert_eq!(key(dialect, &[opencode, named]), known);
            assert_eq!(key(dialect, &[opencode, affinity]), known);
            assert_eq!(key(dialect, &[opencode, named, affinity]), known);
            // Two ids: the order of the headers decides.
            assert_eq!(key(dialect, &[opencode, named, stray]), known);
        }

        let claude = ("x-claude-code-session-id", &b"a"[..]);
        let codex_b = ("session-id", &b"b"[..]);
        assert_eq!(key(None, &[codex, codex_b, claude]), known);
    }

    // -- further copies -------------------------------------------------------

    #[test]
    fn a_copy_needs_the_model_stored_and_room_known_to_be_free() {
        let new = |memory, loaded: &[(&str, u64)], stored: &[(&str, u64)]| Node {
            load: Some(HashMap::new()),
            ..node(memory, loaded, stored)
        };
        let stored = [(M, 4 * GIB)];
        assert!(new(8 * GIB, &[("x", 4 * GIB)], &stored).takes_replica(M));
        assert!(!new(8 * GIB, &[("x", 5 * GIB)], &stored).takes_replica(M));
        assert!(!new(8 * GIB, &[], &[]).takes_replica(M), "it would pull");
        assert!(!new(0, &[], &stored).takes_replica(M), "memory unknown");
        assert!(!new(16 * GIB, &stored, &stored).takes_replica(M), "loaded");
    }

    /// A state with [`M`] full here and a real peer that could take a copy.
    async fn full_beside(
        peer: Node,
        max_replicas: usize,
    ) -> (
        AppState,
        Arc<tokio::sync::Mutex<Vec<(String, HeaderMap, axum::body::Bytes)>>>,
    ) {
        let (origin, seen) = mock_peer(peer.clone()).await;
        let state = state_with(vec![peer], |inner| {
            inner.peers = vec![origin];
            inner.pool.max_replicas = max_replicas;
        })
        .await;
        load_here(&state, 2, 1).await;
        (state, seen)
    }

    fn starting(state: &AppState) -> bool {
        lock(&state.0.pool.starts)
            .get(M)
            .is_some_and(|s| s.task.is_some())
    }

    async fn settled(state: &AppState) {
        let over = async {
            while starting(state) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let limit = Duration::from_secs(60);
        tokio::time::timeout(limit, over)
            .await
            .expect("the start ends");
    }

    #[tokio::test]
    async fn a_busy_pairs_token_count_is_not_sent_to_a_peer() {
        let (state, seen) = full_beside(busy_node(0, Some(4), Some(4096)), 2).await;
        let pair = format!("llmman.hybrid/{M},anthropic/m");
        let body = serde_json::json!({ "model": pair, "messages": [] }).to_string();
        let (state, body) = (axum::extract::State(state), Checked(body.into()));
        let _ = handle_anthropic_count_tokens(state, HeaderMap::new(), body).await;
        assert!(seen.lock().await.is_empty(), "the count left this node");
    }

    #[tokio::test]
    async fn when_every_copy_is_full_another_is_started_while_the_request_queues() {
        let (state, seen) = full_beside(named(8 << 30, &[], &[M]), 2).await;
        assert!(spill_as(&state, None).await.is_none());
        assert!(starting(&state));
        // Nothing has run the task yet, so this finds it under way.
        assert!(spill_as(&state, None).await.is_none());
        settled(&state).await;
        let seen = seen.lock().await;
        assert_eq!(seen.len(), 1, "{seen:?}");
        let (path, headers, body) = &seen[0];
        assert_eq!(path, "/api/generate");
        assert_eq!(
            (&headers[HOP], &headers[REPLICA]),
            (&"1".parse().unwrap(), &"1".parse().unwrap())
        );
        let body: Value = serde_json::from_slice(body).unwrap();
        let want = serde_json::json!({ "model": M, "options": { "num_ctx": 4096 } });
        assert_eq!(body, want, "the window of the copy here");
        let peers = state.0.pool.peers(&state).await;
        assert!(peers[0].stale(), "asked again for the copy it has now");
    }

    #[tokio::test]
    async fn no_copy_is_started_past_the_cap_or_without_room() {
        for (peer, cap, why) in [
            (named(8 << 30, &[], &[M]), 1, "capped at one"),
            (named(8 << 30, &[], &[]), 0, "not stored"),
            (named(1 << 29, &[], &[M]), 0, "does not fit"),
            (busy_node(8, Some(4), Some(4096)), 2, "two already"),
        ] {
            let (state, _) = full_beside(peer, cap).await;
            assert!(spill_as(&state, None).await.is_none());
            assert!(!starting(&state), "{why}");
        }
    }

    /// A node that refuses is left alone for a while, and an unload gives up
    /// a copy being started.
    #[tokio::test]
    async fn a_start_can_fail_and_can_be_given_up() {
        let state = state_with(vec![named(8 << 30, &[], &[M])], |i| {
            // Nothing listens on a port 0 origin.
            i.peers = vec!["http://127.0.0.1:0".into()];
        })
        .await;
        load_here(&state, 2, 1).await;
        assert!(spill_as(&state, None).await.is_none());
        settled(&state).await;
        {
            let mut peers = state.0.pool.peers(&state).await;
            peers[0].asked = Some(Instant::now() + Duration::from_secs(3600));
        }
        assert!(spill_as(&state, None).await.is_none());
        assert!(!starting(&state), "refused a moment ago");

        lock(&state.0.pool.starts).clear();
        assert!(spill_as(&state, None).await.is_none());
        assert!(starting(&state));
        // The local store can return the tagless spelling at unload.
        state.0.pool.cancel_start("docker.io/ai/m");
        assert!(!starting(&state));
    }

    #[test]
    fn a_change_in_a_peers_state_is_told_once() {
        let down = Failure::Other("connection refused".into());
        let (slow, key) = (Failure::TimedOut, Failure::Key);
        for (old, new, says) in [
            (None, None, None),
            (
                None,
                Some(&down),
                Some("does not answer: connection refused"),
            ),
            (None, Some(&slow), Some("did not answer in time")),
            (Some(&down), Some(&down), None),
            (Some(&down), Some(&slow), None),
            (
                Some(&down),
                Some(&key),
                Some("refused this node's key (401); see LLMMAN_PEER_API_KEY"),
            ),
            (Some(&key), Some(&key), None),
            (Some(&key), Some(&slow), Some("did not answer in time")),
            (Some(&down), None, Some("is back")),
            (Some(&key), None, Some("is back")),
        ] {
            assert_eq!(
                state_change("http://spark:17434", old, new),
                says.map(|says| format!("peer http://spark:17434 {says}")),
                "{old:?} -> {new:?}"
            );
        }
    }

    /// What is remembered of real peers: one with nothing listening, one that
    /// never replies, and others by what they reply.
    #[tokio::test]
    async fn a_peer_that_gives_no_answer_is_remembered_with_the_reason() {
        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap()
        };
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let replies = listener.local_addr().unwrap();
        let reply = |status: StatusCode, body: &'static str| {
            axum::routing::get(move || async move { (status, body) })
        };
        let app = axum::Router::new()
            .route("/key/llmman/node", reply(StatusCode::UNAUTHORIZED, ""))
            .route("/old/llmman/node", reply(StatusCode::NOT_FOUND, ""))
            .route("/other/llmman/node", reply(StatusCode::OK, "<html>"))
            .route(
                "/up/llmman/node",
                axum::routing::get(|| async { Json(Node::default()) }),
            );
        tokio::spawn(async move { axum::serve(listener, app).await });
        // Says more body than it sends, then hangs up.
        let cut = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cut_at = cut.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((mut conn, _)) = cut.accept().await {
                let _ = conn.read(&mut [0; 4096]).await;
                let head = "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"loaded\"";
                let _ = conn.write_all(head.as_bytes()).await;
            }
        });

        let mut inner = test_inner(std::env::temp_dir());
        inner.peer_key = Some("sk-secret".into());
        inner.peers = vec![
            format!("http://{closed}"),
            format!("http://{}", silent.local_addr().unwrap()),
            format!("http://{replies}/key"),
            format!("http://{replies}/old"),
            format!("http://{replies}/other"),
            format!("http://{replies}/up"),
            format!("http://{cut_at}"),
        ];
        let state = AppState(Arc::new(inner));
        let mut peers = state.0.pool.peers(&state).await;
        // Long, as Windows takes seconds to give up on a closed port.
        let long = Duration::from_secs(30);
        refresh(&state, &mut peers, long, |i, _| i != 1).await;
        refresh(&state, &mut peers, BUSY_TIMEOUT, |i, _| i == 1).await;

        let failures: Vec<_> = peers.iter().map(|p| p.failure.clone()).collect();
        let other = |why: &str| Some(Failure::Other(why.into()));
        assert_eq!(
            failures,
            [
                other("connection refused"),
                Some(Failure::TimedOut),
                Some(Failure::Key),
                other("HTTP status 404 Not Found"),
                other("its answer is not one of llmman's"),
                None,
                failures[6].clone(),
            ]
        );
        assert!(peers[5].node.is_some());
        assert!(failures[6].is_some());
        assert_ne!(failures[6], other("its answer is not one of llmman's"));
        let down: Vec<_> = (0..peers.len()).map(|i| state.0.pool.down(i)).collect();
        assert_eq!(down, [true, false, false, false, false, false, true]);
    }

    /// A short refresh, as for a busy model, still remembers a peer that
    /// failed at once without timing out.
    #[tokio::test]
    async fn a_short_refresh_remembers_a_prompt_failure() {
        // Hangs up in the middle of its answer.
        let cut = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let cut_at = cut.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((mut conn, _)) = cut.accept().await {
                let _ = conn.read(&mut [0; 4096]).await;
                let head = "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{";
                let _ = conn.write_all(head.as_bytes()).await;
            }
        });
        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap()
        };
        let mut inner = test_inner(std::env::temp_dir());
        inner.peers = vec![format!("http://{cut_at}"), format!("http://{closed}")];
        let state = AppState(Arc::new(inner));
        let mut peers = state.0.pool.peers(&state).await;
        refresh(&state, &mut peers, BUSY_TIMEOUT, |_, _| true).await;
        assert!(peers[0].failure.is_some());
        assert!(state.0.pool.down(0), "cut off");
        // Windows takes seconds to refuse, longer than BUSY_TIMEOUT.
        if !cfg!(windows) {
            assert_eq!(
                peers[1].failure,
                Some(Failure::Other("connection refused".into()))
            );
            assert!(state.0.pool.down(1), "refused");
        }
    }
}
