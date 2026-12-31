use clap::Args;
use serde::{Deserialize, Serialize};
use std::fmt::Write;

use crate::fmt::{human_size, relative_time_rfc3339, short_id, until_rfc3339};

#[derive(Args, Debug)]
pub struct PsArgs {
    /// Do not pipe output into a pager
    #[arg(long)]
    pub no_pager: bool,
    /// Print the models as JSON
    #[arg(long)]
    pub json: bool,
    /// Only show models whose reference starts with this prefix
    #[arg(value_name = "PREFIX")]
    pub prefix: Option<String>,
}

/// Wire shape of GET /api/ps's response — see cmd::serve's
/// `OllamaRunningModelInfo`/`OllamaPsResponse` for the server side these
/// field names must match. Deliberately a separate type (not shared via a
/// common module) rather than reusing the daemon's response, mirroring how
/// none of the other CLI commands (pull/push/run) share request/response
/// types with the daemon either — the two sides only need to agree on the
/// JSON shape, not a Rust type.
#[derive(Debug, Deserialize)]
struct PsResponse {
    models: Vec<PsModel>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
struct PsModel {
    name: String,
    digest: String,
    size: u64,
    processor: String,
    context_length: Option<u64>,
    started_at: String,
    /// `None` when this model's `keep_alive` is "forever" — rendered as
    /// "Forever" in the UNTIL column, same as `ollama ps` does for its own
    /// zero-value sentinel.
    expires_at: Option<String>,
    /// The peer this model is loaded on; absent for the daemon's own.
    #[serde(default)]
    node: Option<String>,
    /// Requests currently being served or waiting; absent from an older server.
    #[serde(default)]
    in_flight: Option<u32>,
    /// The engine's parallel slot count when known; absent otherwise.
    #[serde(default)]
    slots: Option<u32>,
}

/// `llmman ps` — list models currently loaded by a running `llmman serve`,
/// mirroring `ollama ps`'s NAME/ID/SIZE/UNTIL table. PROCESSOR shows which
/// engine loaded the model, and the share of its memory on the GPU only
/// where that engine reports it (see
/// cmd::serve::RunningModel::processor). STARTED (how long ago a model
/// loaded) is also kept alongside UNTIL (when it'll be auto-unloaded),
/// since `ollama ps` has no equivalent of the former. A NODE column
/// appears only when a model is loaded on an aggregation peer.
///
/// Unlike `pull`/`push`/`run`, this does not start `llmman serve` if it
/// isn't already running — matching `ollama ps`'s own `checkServerHeartbeat`
/// precondition, since if there's no daemon there's nothing running to list.
pub fn run(args: &PsArgs) -> anyhow::Result<()> {
    if !crate::daemon::server_answers()? {
        crate::daemon::check_legacy_port_record()?;
        anyhow::bail!(
            "llmman serve is not running (nothing is loaded) — start it with `llmman serve`"
        );
    }

    let origin = crate::daemon::server();
    let resp: PsResponse = crate::daemon::get_json_at(&origin, "/api/ps")?;
    let mut models: Vec<_> = resp
        .models
        .into_iter()
        .filter(|m| args.prefix.as_deref().is_none_or(|p| m.name.starts_with(p)))
        .collect();
    models.sort_by(|a, b| a.name.cmp(&b.name));

    // On stderr, so stdout stays as scripts expect.
    if crate::daemon::os_picks_port() {
        eprintln!("[llmman] llmman serve is on {origin}, the port the OS picked");
    }

    if args.json {
        return crate::pager::emit("ps", &ps_json(&models)?, false);
    }

    // Always print the header, even with zero rows — matches `ollama ps`,
    // which unconditionally renders its table (unlike `llmman list`, which
    // prints nothing at all for an empty store).

    // STARTED/UNTIL are rendered up front (not just measured) since both
    // are needed twice — once for column-width sizing, once for printing —
    // and relative_time_rfc3339/until_rfc3339 aren't free to call twice per
    // row.
    let rendered: Vec<(String, String)> = models
        .iter()
        .map(|m| {
            let started = relative_time_rfc3339(&m.started_at);
            let until = m
                .expires_at
                .as_deref()
                .map(until_rfc3339)
                .unwrap_or_else(|| "Forever".into());
            (started, until)
        })
        .collect();

    let name_w = models
        .iter()
        .map(|m| m.name.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let proc_w = models
        .iter()
        .map(|m| m.processor.len())
        .max()
        .unwrap_or(9)
        .max(9);
    let requests: Vec<String> = models
        .iter()
        .map(|m| requests_cell(m.in_flight, m.slots))
        .collect();
    // "REQUESTS" itself is 8 chars; widen if a queued count is wider.
    let req_w = requests.iter().map(String::len).max().unwrap_or(8).max(8);
    // "STARTED" itself is 7 chars, but header/row widths must agree, or
    // header labels drift out of alignment with values wider than the
    // label (e.g. "5 minutes ago").
    let started_w = rendered
        .iter()
        .map(|(started, _)| started.len())
        .max()
        .unwrap_or(7)
        .max(7);
    let nodes: Vec<&str> = models
        .iter()
        .map(|m| node_label(m.node.as_deref()))
        .collect();
    let node_w = models
        .iter()
        .any(|m| m.node.is_some())
        .then(|| nodes.iter().map(|n| n.len()).max().unwrap_or(4).max(4));

    // Its own segment (or nothing), so UNTIL stays last and unpadded.
    let node_col = |node: &str| {
        node_w
            .map(|w| format!("{node:<w$}    "))
            .unwrap_or_default()
    };

    let mut out = String::new();
    writeln!(
        &mut out,
        "{:<name_w$}    {:<12}    {:<10}    {:<proc_w$}    {:<9}    {:<req_w$}    {:<started_w$}    {}UNTIL",
        "NAME",
        "ID",
        "SIZE",
        "PROCESSOR",
        "CONTEXT",
        "REQUESTS",
        "STARTED",
        node_col("NODE"),
        name_w = name_w,
        proc_w = proc_w,
        req_w = req_w,
        started_w = started_w,
    )?;

    for (((m, (started, until)), req), node) in models
        .iter()
        .zip(rendered.iter())
        .zip(requests.iter())
        .zip(nodes)
    {
        writeln!(
            &mut out,
            "{:<name_w$}    {:<12}    {:<10}    {:<proc_w$}    {:<9}    {:<req_w$}    {:<started_w$}    {}{}",
            m.name,
            short_id(&m.digest),
            human_size(m.size),
            m.processor,
            m.context_length.map(|c| c.to_string()).unwrap_or_default(),
            req,
            started,
            node_col(node),
            until,
            name_w = name_w,
            proc_w = proc_w,
            req_w = req_w,
            started_w = started_w,
        )?;
    }
    crate::pager::emit("ps", &out, !args.no_pager)
}

/// `http://spark:17434` -> `spark:17434`; this daemon's own -> `local`.
fn node_label(node: Option<&str>) -> &str {
    let Some(node) = node else {
        return "local";
    };
    node.split_once("://").map_or(node, |(_, rest)| rest)
}

/// Renders the REQUESTS cell: `in_flight/slots`, `+N` for requests queued
/// beyond `slots`, `in_flight` alone when slots are unknown, or empty when
/// the server did not send `in_flight`.
fn requests_cell(in_flight: Option<u32>, slots: Option<u32>) -> String {
    let Some(in_flight) = in_flight else {
        return String::new();
    };
    match slots.filter(|&s| s > 0) {
        Some(slots) if in_flight > slots => {
            format!("{slots}/{slots} +{}", in_flight - slots)
        }
        Some(slots) => format!("{in_flight}/{slots}"),
        None => in_flight.to_string(),
    }
}

/// `--json`: `PsModel`'s fields in camelCase, as `usage --json`.
fn ps_json(models: &[PsModel]) -> anyhow::Result<String> {
    Ok(format!("{}\n", serde_json::to_string_pretty(models)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_label_drops_the_scheme_and_names_this_daemon_local() {
        assert_eq!(node_label(None), "local");
        assert_eq!(node_label(Some("http://spark:17434")), "spark:17434");
        assert_eq!(node_label(Some("asahi:17434")), "asahi:17434");
    }

    /// Reads `/api/ps` as `run` does, then prints it as `--json` does.
    fn round_trip(api_ps: &str) -> serde_json::Value {
        let resp: PsResponse = serde_json::from_str(api_ps).unwrap();
        serde_json::from_str(&ps_json(&resp.models).unwrap()).unwrap()
    }

    #[test]
    fn requests_cell_formats_slots_queue_unknown_and_missing() {
        assert_eq!(requests_cell(Some(0), Some(4)), "0/4");
        assert_eq!(requests_cell(Some(2), Some(4)), "2/4");
        assert_eq!(requests_cell(Some(4), Some(4)), "4/4");
        assert_eq!(requests_cell(Some(7), Some(4)), "4/4 +3");
        assert_eq!(requests_cell(Some(2), None), "2");
        assert_eq!(requests_cell(Some(2), Some(0)), "2");
        assert_eq!(requests_cell(None, None), "");
        assert_eq!(requests_cell(None, Some(4)), "");
    }

    #[test]
    fn ps_json_renames_the_fields_on_output_only() {
        let out = round_trip(
            r#"{"models":[{"name":"m","digest":"sha256:1","size":10,"processor":"CPU",
                "context_length":4096,"started_at":"2026-09-06T11:34:56Z",
                "expires_at":"2026-09-06T11:39:56Z","node":"http://spark:17434",
                "in_flight":2,"slots":4}]}"#,
        );
        assert_eq!(
            out,
            serde_json::json!([{
                "name": "m",
                "digest": "sha256:1",
                "size": 10,
                "processor": "CPU",
                "contextLength": 4096,
                "startedAt": "2026-09-06T11:34:56Z",
                "expiresAt": "2026-09-06T11:39:56Z",
                "node": "http://spark:17434",
                "inFlight": 2,
                "slots": 4,
            }])
        );
    }

    #[test]
    fn ps_json_keeps_missing_values_as_null() {
        let out = round_trip(
            r#"{"models":[{"name":"m","digest":"sha256:1","size":10,"processor":"CPU",
                "started_at":"2026-09-06T11:34:56Z"}]}"#,
        );
        for key in ["contextLength", "expiresAt", "node", "inFlight", "slots"] {
            assert_eq!(out[0].get(key), Some(&serde_json::Value::Null), "{key}");
        }
    }

    #[test]
    fn ps_json_prints_an_empty_list() {
        assert_eq!(ps_json(&[]).unwrap(), "[]\n");
    }
}
