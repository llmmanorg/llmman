//! Sign-in over HTTP for clients with no terminal, driving the CLI's own `login_with`.
//! Secrets travel only in POST bodies; loopback and local-file sign-ins are for local clients.

use std::collections::BTreeMap;
use std::net::SocketAddr;

use axum::extract::{ConnectInfo, Path as UrlPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Extension;
use serde::Deserialize;
use serde_json::{json, Value};

use super::apierror::Checked;
use super::auth::Caller;
use super::{
    anyhow, daemon_key_usable, provider_catalog, provider_key_write_refusal, AppError, AppState,
    Json,
};
use crate::logins::describe::{self, Kind};
use crate::logins::flows::{FlowError, Snapshot, Started};
use crate::logins::{self, Options, Step};

/// How long a start waits for the provider to hand out a code or an address.
const START_WAIT: std::time::Duration = std::time::Duration::from_secs(40);
/// What a request's `params` may hold.
const MAX_PARAMS: usize = 16;
const MAX_FIELD: usize = 64 * 1024;

const BROWSER_NOT_HERE: &str = "This sign-in returns to a page on the computer running llmman, \
     and this device is not that computer. Finish it on that computer, or use a device-code \
     or paste method.";
const LOCAL_NOT_HERE: &str = "This reads files or tools on the computer running llmman, and this \
     device is not that computer. Do it there with `llmman login`, or use a paste method.";
const COMMAND_NEEDS_KEY: &str = "Running a command needs llmman serve to run with an API key \
     (LLMMAN_API_KEYS): it would otherwise run for anyone who can reach this port.";
const OPERATOR_ONLY: &str = "Only the daemon's API key, not a paired device, can use this method.";

/// Who is asking, as far as which methods may be offered.
struct Client {
    /// The connection is from this computer, and was not forwarded.
    loopback: bool,
    operator: bool,
    /// The daemon requires a key of every caller.
    keyed: bool,
}

impl Client {
    fn of(
        state: &AppState,
        peer: Option<&ConnectInfo<SocketAddr>>,
        headers: &HeaderMap,
        caller: &Caller,
    ) -> Self {
        // A proxy on this computer makes every client look local; a forwarding header gives
        // it away.
        let forwarded = ["forwarded", "x-forwarded-for", "x-real-ip"]
            .iter()
            .any(|h| headers.contains_key(*h));
        Self {
            loopback: !forwarded && peer.is_some_and(|p| p.0.ip().to_canonical().is_loopback()),
            operator: *caller == Caller::Operator,
            keyed: state.0.auth.enforced(),
        }
    }

    /// Why `method` cannot be used from here, or `None`.
    fn refuses(&self, kind: Kind, method: &str) -> Option<(StatusCode, &'static str)> {
        match kind {
            Kind::Browser if !self.loopback => Some((StatusCode::CONFLICT, BROWSER_NOT_HERE)),
            Kind::Local if !self.loopback => Some((StatusCode::CONFLICT, LOCAL_NOT_HERE)),
            Kind::Local if !self.operator => Some((StatusCode::FORBIDDEN, OPERATOR_ONLY)),
            Kind::Local if method == "command" && !self.keyed => {
                Some((StatusCode::FORBIDDEN, COMMAND_NEEDS_KEY))
            }
            _ => None,
        }
    }
}

async fn known_provider(id: &str) -> Result<std::sync::Arc<crate::providers::Catalog>, AppError> {
    let catalog = provider_catalog().await?;
    if catalog.get(id).is_none() {
        return Err(AppError(
            crate::providers::unknown_provider_error(id, &catalog),
            StatusCode::NOT_FOUND,
        ));
    }
    Ok(catalog)
}

/// `GET /llmman/providers/:id/login`.
pub(super) async fn handle_methods(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    peer: Option<ConnectInfo<SocketAddr>>,
    headers: HeaderMap,
    Extension(caller): Extension<Caller>,
) -> Result<Json<Value>, AppError> {
    known_provider(&id).await?;
    let client = Client::of(&state, peer.as_ref(), &headers, &caller);
    let own = logins::methods(&id);
    let methods: Vec<Value> = own
        .iter()
        .map(|m| (*m, false))
        .chain(logins::ADVANCED.iter().map(|m| (m, true)))
        .enumerate()
        .filter_map(|(i, (m, advanced))| {
            let spec = describe::spec(&id, m.name)?;
            let mut entry = json!({
                "name": m.name,
                "summary": m.summary,
                "kind": spec.kind,
                "default": i == 0,
                "advanced": advanced,
                "inputs": spec.inputs,
            });
            if let Some((_, why)) = client.refuses(spec.kind, m.name) {
                entry["unavailable"] = json!(why);
            }
            Some(entry)
        })
        .collect();
    Ok(Json(json!({
        "id": id,
        "loopback": client.loopback,
        "methods": methods,
    })))
}

/// `POST /llmman/providers/:id/login`.
#[derive(Deserialize)]
pub(super) struct LoginBody {
    /// Default: the provider's first method.
    #[serde(default)]
    method: Option<String>,
    /// A pasted key, token or key file's content; never echoed.
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    command: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    params: BTreeMap<String, String>,
}

fn bad_request(message: impl Into<String>) -> AppError {
    AppError::status(StatusCode::BAD_REQUEST, message)
}

impl LoginBody {
    /// The command line's options for this request, if it is well formed.
    fn options(self, method: &str) -> Result<Options, AppError> {
        let fields = [&self.token, &self.command, &self.file];
        if fields
            .iter()
            .any(|f| f.as_deref().is_some_and(|f| f.len() > MAX_FIELD))
            || self.params.len() > MAX_PARAMS
            || self
                .params
                .iter()
                .any(|(k, v)| k.len() > 64 || v.len() > MAX_FIELD)
        {
            return Err(bad_request("a field of the request is too long"));
        }
        Ok(Options {
            method: Some(method.to_string()),
            token: self.token.filter(|t| !t.trim().is_empty()),
            command: self.command,
            file: self.file,
            copy: false,
            params: self.params.into_iter().collect(),
        })
    }
}

fn step_json(step: &Step) -> Value {
    match step {
        Step::Device {
            user_code,
            url,
            expires_in,
        } => json!({
            "kind": "device",
            "user_code": user_code,
            "url": url,
            "expires_in": expires_in.as_secs_f64().ceil() as u64,
        }),
        Step::Browser { url } => json!({ "kind": "browser", "url": url }),
    }
}

fn flow_error(error: FlowError, quick: bool) -> AppError {
    match error {
        FlowError::Failed(why) if quick => bad_request(why),
        FlowError::Failed(why) => AppError::status(StatusCode::BAD_GATEWAY, why),
        FlowError::Busy => AppError::status(
            StatusCode::TOO_MANY_REQUESTS,
            "too many sign-ins are waiting; cancel one first",
        ),
        FlowError::Timeout => AppError::status(
            StatusCode::GATEWAY_TIMEOUT,
            "the provider did not answer in time",
        ),
        FlowError::Cancelled => {
            AppError::status(StatusCode::CONFLICT, "another sign-in replaced this one")
        }
    }
}

/// What a provider holds now: its credential's kind and health (never the
/// secret), and whether the daemon would spend it.
async fn provider_json(state: &AppState, id: &str) -> Result<Value, AppError> {
    let catalog = known_provider(id).await?;
    let provider = catalog.get(id).expect("looked up above");
    let key_env = provider.key_env.clone();
    Ok(json!({
        "id": id,
        "credential": provider.credential_report(),
        "key_usable": daemon_key_usable(state, provider),
        "key_env": key_env,
        "env_override": key_env
            .as_deref()
            .and_then(crate::providers::key_from_env)
            .is_some(),
    }))
}

/// `POST /llmman/providers/:id/login`.
pub(super) async fn handle_start(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    peer: Option<ConnectInfo<SocketAddr>>,
    headers: HeaderMap,
    Extension(caller): Extension<Caller>,
    Json(body): Json<LoginBody>,
) -> Result<Json<Value>, AppError> {
    if let Some(reason) = provider_key_write_refusal(&state, &headers) {
        return Err(AppError(anyhow!(reason), StatusCode::FORBIDDEN));
    }
    known_provider(&id).await?;
    let available = logins::methods(&id);
    let method = body
        .method
        .clone()
        .or_else(|| available.first().map(|m| m.name.to_string()))
        .unwrap_or_else(|| "key".to_string());
    let spec = available
        .iter()
        .copied()
        .chain(logins::ADVANCED.iter())
        .find(|m| m.name == method)
        .and_then(|m| describe::spec(&id, m.name))
        .ok_or_else(|| {
            bad_request(format!(
                "provider {id:?} has no login method {method:?}; it takes: {}",
                available
                    .iter()
                    .copied()
                    .chain(logins::ADVANCED.iter())
                    .map(|m| m.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    let client = Client::of(&state, peer.as_ref(), &headers, &caller);
    if let Some((status, why)) = client.refuses(spec.kind, &method) {
        return Err(AppError::status(status, why));
    }
    let opts = body.options(&method)?;

    let quick = matches!(spec.kind, Kind::Secret | Kind::Local);
    let hub_state = state.clone();
    let provider = id.clone();
    if quick {
        tokio::task::spawn_blocking(move || hub_state.0.logins.run_now(&provider, &opts))
            .await
            .map_err(|e| anyhow!("login task: {e}"))?
            .map_err(|e| flow_error(e, true))?;
        let mut done = provider_json(&state, &id).await?;
        done["state"] = json!("done");
        done["method"] = json!(method);
        return Ok(Json(done));
    }
    let started =
        tokio::task::spawn_blocking(move || hub_state.0.logins.start(&provider, opts, START_WAIT))
            .await
            .map_err(|e| anyhow!("login task: {e}"))?
            .map_err(|e| flow_error(e, false))?;
    match started {
        Started::Done => {
            let mut done = provider_json(&state, &id).await?;
            done["state"] = json!("done");
            done["method"] = json!(method);
            Ok(Json(done))
        }
        Started::Pending { flow, step } => Ok(Json(json!({
            "state": "pending",
            "id": id,
            "method": method,
            "flow": flow,
            "step": step_json(&step),
        }))),
    }
}

fn snapshot_json(snap: &Snapshot) -> Value {
    let mut out = json!({
        "flow": snap.id,
        "id": snap.provider,
        "state": snap.state.as_str(),
    });
    if let Some(step) = &snap.step {
        out["step"] = step_json(step);
    }
    if let Some(error) = &snap.error {
        out["error"] = json!(error);
    }
    out
}

fn no_such_flow() -> AppError {
    AppError::status(
        StatusCode::NOT_FOUND,
        "no such sign-in; it may have finished long ago",
    )
}

/// `GET /llmman/logins/:flow`.
pub(super) async fn handle_flow(
    State(state): State<AppState>,
    Checked(UrlPath(flow)): Checked<UrlPath<String>>,
) -> Result<Json<Value>, AppError> {
    let snap = state.0.logins.status(&flow).ok_or_else(no_such_flow)?;
    Ok(Json(snapshot_json(&snap)))
}

/// `DELETE /llmman/logins/:flow`: the listener is closed and the polling
/// stopped when this answers.
pub(super) async fn handle_cancel(
    State(state): State<AppState>,
    Checked(UrlPath(flow)): Checked<UrlPath<String>>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    if let Some(reason) = provider_key_write_refusal(&state, &headers) {
        return Err(AppError(anyhow!(reason), StatusCode::FORBIDDEN));
    }
    let snap = tokio::task::spawn_blocking(move || state.0.logins.cancel(&flow))
        .await
        .map_err(|e| anyhow!("login task: {e}"))?
        .ok_or_else(no_such_flow)?;
    Ok(Json(snapshot_json(&snap)))
}

/// `DELETE /llmman/providers/:id/login`: `llmman logout --provider`; a key in the
/// environment or `llmman.conf` outlives it.
pub(super) async fn handle_logout(
    State(state): State<AppState>,
    Checked(UrlPath(id)): Checked<UrlPath<String>>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    if let Some(reason) = provider_key_write_refusal(&state, &headers) {
        return Err(AppError(anyhow!(reason), StatusCode::FORBIDDEN));
    }
    known_provider(&id).await?;
    let hub_state = state.clone();
    let provider = id.clone();
    let removed = tokio::task::spawn_blocking(move || {
        hub_state.0.logins.cancel_provider(&provider);
        let store = crate::credentials::Store::user()
            .ok_or_else(|| anyhow!("no home directory to keep logins in"))?;
        store.remove(&provider)
    })
    .await
    .map_err(|e| anyhow!("logout task: {e}"))?
    .map_err(|e| {
        eprintln!("[llmman] logout of {id} failed: {e:#}");
        AppError::status(
            StatusCode::INTERNAL_SERVER_ERROR,
            "could not update the stored logins; llmman serve's log says why",
        )
    })?;
    let mut out = provider_json(&state, &id).await?;
    out["removed"] = json!(removed);
    out["config_key"] = json!(crate::config::provider_api_key(&id).is_some());
    Ok(Json(out))
}

#[cfg(test)]
mod tests;
