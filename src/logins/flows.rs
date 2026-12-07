//! Logins driven over HTTP: the CLI's own `login_with` on a daemon thread, one flow per
//! provider so an abandoned device code cannot later replace a freshly pasted key.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::anyhow;

use super::device::Clock;
use super::{login_with, pkce, Ctx, Endpoints, Hooks, Http, Options, Step};
use crate::credentials::Store;

/// Flows running at once, in all: a worker thread each.
const MAX_ACTIVE: usize = 8;
/// How long a finished flow can still be asked about, and how many there
/// are kept.
const KEEP_FINISHED: Duration = Duration::from_secs(15 * 60);
const MAX_KEPT: usize = 64;
/// How long a cancel waits for the worker to let go of its listener.
const CANCEL_WAIT: Duration = Duration::from_secs(3);
/// How long an error message may be.
const MAX_MESSAGE: usize = 500;

/// What a flow is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Pending,
    Done,
    Failed,
    Cancelled,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// What a client is told about a flow.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: String,
    pub provider: String,
    pub state: State,
    /// What the user has to do; only while pending. `expires_in` is what is left now.
    pub step: Option<Step>,
    /// Why it failed: no secret.
    pub error: Option<String>,
}

/// Why a login could not be started or did not finish within the request.
#[derive(Debug, PartialEq, Eq)]
pub enum FlowError {
    /// The login failed; the message is safe to show.
    Failed(String),
    /// Too many logins are waiting for a person already.
    Busy,
    /// The provider did not answer in time.
    Timeout,
    /// A newer login for the provider took its place.
    Cancelled,
}

/// The first thing a started login reports.
#[derive(Debug)]
pub enum Started {
    /// It finished before it needed anyone.
    Done,
    Pending {
        flow: String,
        step: Step,
    },
}

/// Real time, but a cancel ends a sleep within a tenth of a second.
struct Sliced {
    start: Instant,
    cancel: Arc<AtomicBool>,
}

impl Clock for Sliced {
    fn sleep(&self, d: Duration) {
        let end = Instant::now() + d;
        while !self.cancel.load(Ordering::Relaxed) {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(Duration::from_millis(100)));
        }
    }

    fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
}

type ClockFactory = Arc<dyn Fn(Arc<AtomicBool>) -> Box<dyn Clock> + Send + Sync>;

/// What a flow talks to: the real providers, or in a test a local server.
pub struct Config {
    ep: Endpoints,
    http: fn() -> Http,
    clock: ClockFactory,
    store: Option<Store>,
}

impl Config {
    pub fn live() -> Self {
        Self {
            ep: Endpoints::live(),
            http: Http::new,
            clock: Arc::new(|cancel| {
                Box::new(Sliced {
                    start: Instant::now(),
                    cancel,
                })
            }),
            store: None,
        }
    }

    /// Flows against `ep` over plain http, on `clock`, keeping logins in `store`.
    #[cfg(test)]
    pub fn against(ep: Endpoints, store: Store, clock: ClockFactory) -> Self {
        Self {
            ep,
            http: Http::allowing_http,
            clock,
            store: Some(store),
        }
    }
}

struct Shared {
    state: State,
    step: Option<(Step, Instant)>,
    error: Option<String>,
    /// The worker has returned: its listener is closed.
    exited: bool,
    finished_at: Option<Instant>,
}

struct Flow {
    id: String,
    provider: String,
    cancel: Arc<AtomicBool>,
    shared: Mutex<Shared>,
    changed: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Flow {
    fn snapshot(&self) -> Snapshot {
        let shared = lock(&self.shared);
        let step = match (&shared.state, &shared.step) {
            (
                State::Pending,
                Some((
                    Step::Device {
                        user_code,
                        url,
                        expires_in,
                    },
                    at,
                )),
            ) => Some(Step::Device {
                user_code: user_code.clone(),
                url: url.clone(),
                expires_in: expires_in.saturating_sub(at.elapsed()),
            }),
            (State::Pending, Some((step, _))) => Some(step.clone()),
            _ => None,
        };
        Snapshot {
            id: self.id.clone(),
            provider: self.provider.clone(),
            state: shared.state,
            step,
            error: shared.error.clone(),
        }
    }

    fn announce(&self, step: &Step) {
        let mut shared = lock(&self.shared);
        if shared.state == State::Pending {
            shared.step = Some((step.clone(), Instant::now()));
            self.changed.notify_all();
        }
    }

    /// The worker's result: a cancel that arrived first stays a cancel.
    fn finish(&self, result: Result<(), String>) {
        let mut shared = lock(&self.shared);
        if shared.state == State::Pending {
            match result {
                Ok(()) if !self.cancel.load(Ordering::Relaxed) => shared.state = State::Done,
                Ok(()) => shared.state = State::Cancelled,
                Err(_) if self.cancel.load(Ordering::Relaxed) => shared.state = State::Cancelled,
                Err(why) => {
                    shared.state = State::Failed;
                    shared.error = Some(why);
                }
            }
        }
        shared.step = None;
        shared.exited = true;
        shared.finished_at = Some(Instant::now());
        self.changed.notify_all();
    }

    /// Marks the flow cancelled and waits for the worker to release its listener.
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        let mut shared = lock(&self.shared);
        if shared.state == State::Pending {
            shared.state = State::Cancelled;
            shared.step = None;
        }
        let deadline = Instant::now() + CANCEL_WAIT;
        while !shared.exited {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            shared = self
                .changed
                .wait_timeout(shared, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn active(&self) -> bool {
        let shared = lock(&self.shared);
        shared.state == State::Pending && !shared.exited
    }
}

#[derive(Default)]
struct Registry {
    by_id: HashMap<String, Arc<Flow>>,
    by_provider: HashMap<String, String>,
}

impl Registry {
    fn prune(&mut self) {
        let finished = |f: &Arc<Flow>| lock(&f.shared).finished_at;
        self.by_id
            .retain(|_, f| finished(f).is_none_or(|at| at.elapsed() < KEEP_FINISHED));
        while self.by_id.len() > MAX_KEPT {
            let oldest = self
                .by_id
                .iter()
                .filter_map(|(id, f)| finished(f).map(|at| (at, id.clone())))
                .min()
                .map(|(_, id)| id);
            match oldest {
                Some(id) => {
                    self.by_id.remove(&id);
                }
                None => break,
            }
        }
        let live = &self.by_id;
        self.by_provider.retain(|_, id| live.contains_key(id));
    }
}

/// The logins in progress, and what they run against.
pub struct Hub {
    cfg: Arc<Config>,
    registry: Mutex<Registry>,
}

impl Hub {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg: Arc::new(cfg),
            registry: Mutex::new(Registry::default()),
        }
    }

    pub fn live() -> Self {
        Self::new(Config::live())
    }

    /// Runs a login that finishes within the request, cancelling the provider's older flow.
    pub fn run_now(&self, provider: &str, opts: &Options) -> Result<(), FlowError> {
        self.cancel_provider(provider);
        let silent = |_: &Step| {};
        let cancel = Arc::new(AtomicBool::new(false));
        run(&self.cfg, provider, opts, &cancel, &silent)
            .map_err(|e| FlowError::Failed(message(&e, opts)))
    }

    /// Starts a login that waits for a person; returns once it says what to do or is
    /// over, within `wait`.
    pub fn start(
        &self,
        provider: &str,
        opts: Options,
        wait: Duration,
    ) -> Result<Started, FlowError> {
        let flow = {
            let mut registry = lock(&self.registry);
            registry.prune();
            let old = registry.by_provider.get(provider).cloned();
            let live = registry.by_id.values().filter(|f| f.active()).count();
            let replacing = old
                .as_ref()
                .and_then(|id| registry.by_id.get(id))
                .is_some_and(|f| f.active());
            if live >= MAX_ACTIVE && !replacing {
                return Err(FlowError::Busy);
            }
            let id = pkce::random_token(18).map_err(|e| FlowError::Failed(message(&e, &opts)))?;
            let flow = Arc::new(Flow {
                id: id.clone(),
                provider: provider.to_string(),
                cancel: Arc::new(AtomicBool::new(false)),
                shared: Mutex::new(Shared {
                    state: State::Pending,
                    step: None,
                    error: None,
                    exited: false,
                    finished_at: None,
                }),
                changed: Condvar::new(),
            });
            let old = old.and_then(|id| registry.by_id.get(&id).cloned());
            registry.by_id.insert(id.clone(), flow.clone());
            registry.by_provider.insert(provider.to_string(), id);
            drop(registry);
            if let Some(old) = old {
                old.cancel();
            }
            flow
        };

        let worker = flow.clone();
        let cfg = self.cfg.clone();
        let provider_name = provider.to_string();
        let spawned = std::thread::Builder::new()
            .name("llmman-login".into())
            .spawn(move || {
                let announce = |step: &Step| worker.announce(step);
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    run(&cfg, &provider_name, &opts, &worker.cancel, &announce)
                        .map_err(|e| message(&e, &opts))
                }))
                .unwrap_or_else(|_| Err("the login stopped unexpectedly".to_string()));
                worker.finish(result);
            });
        if spawned.is_err() {
            flow.finish(Err("could not start a thread for the login".into()));
            return Err(FlowError::Failed("could not start the login".into()));
        }

        let deadline = Instant::now() + wait;
        let mut shared = lock(&flow.shared);
        loop {
            if shared.state != State::Pending || shared.step.is_some() {
                break;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                drop(shared);
                flow.cancel();
                return Err(FlowError::Timeout);
            }
            shared = flow
                .changed
                .wait_timeout(shared, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let state = shared.state;
        let error = shared.error.clone();
        drop(shared);
        match state {
            State::Pending => {
                let snap = flow.snapshot();
                match snap.step {
                    Some(step) => Ok(Started::Pending {
                        flow: flow.id.clone(),
                        step,
                    }),
                    // Went over between the check and here.
                    None => Err(FlowError::Failed("the login ended at once".into())),
                }
            }
            State::Done => Ok(Started::Done),
            State::Failed => Err(FlowError::Failed(error.unwrap_or_default())),
            State::Cancelled => Err(FlowError::Cancelled),
        }
    }

    /// How flow `id` is doing, or `None` if unknown or long finished.
    pub fn status(&self, id: &str) -> Option<Snapshot> {
        let flow = {
            let mut registry = lock(&self.registry);
            registry.prune();
            registry.by_id.get(id).cloned()?
        };
        Some(flow.snapshot())
    }

    /// Cancels flow `id`; its listener is closed when this returns. A finished flow is kept.
    pub fn cancel(&self, id: &str) -> Option<Snapshot> {
        let flow = lock(&self.registry).by_id.get(id).cloned()?;
        flow.cancel();
        Some(flow.snapshot())
    }

    /// Cancels `provider`'s flow in progress, if any.
    pub fn cancel_provider(&self, provider: &str) {
        let old = {
            let registry = lock(&self.registry);
            registry
                .by_provider
                .get(provider)
                .and_then(|id| registry.by_id.get(id))
                .cloned()
        };
        if let Some(old) = old.filter(|f| f.active()) {
            old.cancel();
        }
    }
}

/// One login as the command line runs it, but reading no terminal and opening nothing.
fn run(
    cfg: &Config,
    provider: &str,
    opts: &Options,
    cancel: &Arc<AtomicBool>,
    announce: &dyn Fn(&Step),
) -> anyhow::Result<()> {
    let store = cfg
        .store
        .clone()
        .or_else(Store::user)
        .ok_or_else(|| anyhow!("no home directory to keep the login in"))?;
    // The one secret a request carries answers a question for a secret
    // (a pasted service key); nothing else can be asked.
    let input = |question: &str, secret: bool| -> anyhow::Result<String> {
        match (&opts.token, secret) {
            (Some(token), true) => Ok(token.clone()),
            _ => Err(anyhow!(
                "this sign-in asks {:?}, which a request cannot answer; send it with the \
                 request, or run `llmman login --provider {provider}` on the computer \
                 running llmman",
                question.trim().trim_end_matches(':')
            )),
        }
    };
    let cancelled: &AtomicBool = cancel;
    let ctx = Ctx {
        store,
        ep: cfg.ep.clone(),
        http: (cfg.http)(),
        clock: (cfg.clock)(cancel.clone()),
        input: &input,
        open: &|_| {},
        hooks: Hooks {
            announce: Some(announce),
            cancel: Some(cancelled),
        },
    };
    login_with(&ctx, provider, opts)
}

/// An error as a client may read it: one bounded line, without the request's secrets.
fn message(error: &anyhow::Error, opts: &Options) -> String {
    let mut text: String = format!("{error:#}")
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    for secret in [opts.token.as_deref(), opts.command.as_deref()]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| s.len() >= 4)
    {
        text = text.replace(secret, "…");
    }
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > MAX_MESSAGE {
        flat.chars().take(MAX_MESSAGE).collect::<String>() + "…"
    } else {
        flat
    }
}

/// Test time: every `sleep` waits for one permit from the test, or gives up after a while.
#[cfg(test)]
pub(crate) mod gate {
    use super::*;

    #[derive(Default)]
    pub(crate) struct Permits {
        left: Mutex<u32>,
        cv: Condvar,
    }

    impl Permits {
        pub(crate) fn allow(&self, n: u32) {
            *lock(&self.left) += n;
            self.cv.notify_all();
        }
    }

    pub(crate) struct Stepped {
        pub permits: Arc<Permits>,
        pub cancel: Arc<AtomicBool>,
        pub now: Mutex<Duration>,
    }

    impl Clock for Stepped {
        fn sleep(&self, d: Duration) {
            let deadline = Instant::now() + Duration::from_secs(20);
            let mut left = lock(&self.permits.left);
            while *left == 0 && !self.cancel.load(Ordering::Relaxed) {
                let wait = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(20));
                if wait.is_zero() {
                    panic!("the test never allowed this poll");
                }
                left = self
                    .permits
                    .cv
                    .wait_timeout(left, wait)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            if *left > 0 {
                *left -= 1;
            }
            *lock(&self.now) += d;
        }

        fn elapsed(&self) -> Duration {
            *lock(&self.now)
        }
    }

    pub(crate) fn factory(permits: Arc<Permits>) -> ClockFactory {
        Arc::new(move |cancel| {
            Box::new(Stepped {
                permits: permits.clone(),
                cancel,
                now: Mutex::new(Duration::ZERO),
            })
        })
    }
}
