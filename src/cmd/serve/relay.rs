//! The last step of a route that reached a backend: the answer on its
//! way to the client, and — for the pass-through helpers — the request
//! on its way out.
//!
//! Three shapes, by how much of the body each has to read. [`relay`]
//! forwards the bytes untouched; the `*_rewriting_model` family reads
//! far enough to put the canonical name back in the `"model"` field a
//! backend addressed by another name echoes (see `backend_wire_model`);
//! [`convert_upstream`] rebuilds the whole stream through an
//! [`LineConverter`], so a chat-completions answer can come back on
//! `/v1/messages` or `/v1/responses`.
//!
//! Each of them moves the [`ActivityGuard`] into the stream it returns
//! rather than dropping it on the way out — see that guard's own doc
//! comment for what goes wrong otherwise.

use anyhow::Context;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use reqwest::Client;

use super::openai::merged_after_refusal;
use super::sched::ActivityGuard;
use super::stream::bytes_to_lines;
use super::{
    AppError, ChatBody, ChatUpstream, Target, CHAT_COMPLETIONS_ROUTE, CHAT_INPUT_TOKENS_ROUTE,
};
use crate::wire::LineConverter;

/// POSTs `body` to `route` on `target` with the caller's `content-type`;
/// the request half of every `proxy*` helper. A local chat template that
/// refuses adjacent same-role messages is asked again with them merged.
pub(super) async fn send_proxied(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<reqwest::Response, AppError> {
    let resp = post_proxied(client, target, route, headers, body.clone()).await?;
    if !matches!(route, CHAT_COMPLETIONS_ROUTE | CHAT_INPUT_TOKENS_ROUTE)
        || !matches!(target, Target::Local(_))
        || resp.status() != StatusCode::BAD_REQUEST
    {
        return Ok(resp);
    }
    // A refusal is small and ends before any output: read it, and hand it
    // back as it came unless it is this one.
    let (status, reply_headers) = (resp.status(), resp.headers().clone());
    let reply = resp
        .bytes()
        .await
        .with_context(|| format!("proxy request to {}", target.describe()))?;
    if let Some(merged) = merged_after_refusal(target, status, &reply, &body) {
        return post_proxied(client, target, route, headers, merged).await;
    }
    let mut refusal = axum::http::Response::new(reply);
    *refusal.status_mut() = status;
    *refusal.headers_mut() = reply_headers;
    Ok(refusal.into())
}

async fn post_proxied(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<reqwest::Response, AppError> {
    // `Bytes` clones are refcounted, not copies — passing `body` straight
    // through (reqwest::Body: From<Bytes>) avoids an extra full-size
    // allocation that `body.to_vec()` would add on top of it, which
    // matters most for large multipart audio uploads.
    let body_len = body.len();
    let mut req = target.authorize(client.post(target.url(route)).body(body));
    if let Some(ct) = headers.get("content-type") {
        req = req.header("content-type", ct);
    }
    match target.send(req).await {
        Ok(resp) => Ok(resp),
        Err(e) if body_len > 0 && closed_during_upload(&e) => Err(AppError::status(
            StatusCode::BAD_GATEWAY,
            format!(
                "the {} closed the connection before answering, while or just after the \
                 {body_len}-byte request body was sent: a body over its size limit or a full \
                 queue does that",
                target.describe()
            ),
        )),
        Err(e) => Err(e)
            .with_context(|| format!("proxy request to {}", target.describe()))
            .map_err(AppError::from),
    }
}

/// hyper's error for a close before any answer; its error type is not a dependency, so match the text.
const HYPER_INCOMPLETE_MESSAGE: &str = "connection closed before message completed";

/// Whether `e` is the connection dying (broken pipe or reset) while the body was still being
/// written; any answer was lost with it. Also hyper's incomplete message, which is what the same
/// close looks like when it is read before the write fails (Windows).
pub(super) fn closed_during_upload(e: &anyhow::Error) -> bool {
    use std::io::ErrorKind::{BrokenPipe, ConnectionAborted, ConnectionReset};
    e.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| matches!(io.kind(), BrokenPipe | ConnectionReset | ConnectionAborted))
            || cause.to_string() == HYPER_INCOMPLETE_MESSAGE
    })
}

pub(super) async fn proxy(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
    activity: ActivityGuard,
) -> Result<Response, AppError> {
    let resp = send_proxied(client, target, route, headers, body).await?;
    Ok(relay(resp, activity))
}

/// The relay half of [`proxy`], split out so `remote_responses` can
/// inspect the status before deciding to relay.
pub(super) fn relay(resp: reqwest::Response, activity: ActivityGuard) -> Response {
    let status = resp.status();
    let resp_headers = resp.headers().clone();

    // Moved into the stream below (see ActivityGuard's doc comment) so it
    // isn't dropped — resetting this model's idle clock — until the whole
    // response body has actually been relayed.
    let stream = resp.bytes_stream().map(move |item| {
        let _activity = &activity;
        item.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)
    });

    let mut builder = Response::builder().status(status.as_u16());
    for (k, v) in &resp_headers {
        builder = builder.header(k, v);
    }
    builder.body(Body::from_stream(stream)).unwrap()
}

// ---------------------------------------------------------------------------
// Proxy helpers – like `proxy` above, but for a request whose backend
// needed a *different* "model" name than the client itself asked for
// (see `backend_wire_model`'s own doc comment — only ever true for an
// `Engine::Mlx` backend, addressed by its real on-disk directory path
// rather than a human-readable name). `mlx_lm.server` echoes whatever
// "model" value it received straight back into every response it sends
// — the one non-streamed JSON body for `stream: false`, and *every*
// individual `data: {...}` SSE chunk for `stream: true` — so a plain
// byte-for-byte relay like `proxy` would leak that internal directory
// path back to the client instead of the name it actually asked for.
// These two rewrite just that one field back to the canonical name
// before any of it reaches the client; every other field, and (for the
// streaming variant) the SSE framing itself, passes through unchanged.
// ---------------------------------------------------------------------------

/// Sets `value["model"]` to `canonical_model` if that key is present at
/// all — shared by both helpers below so a response shape that happens
/// not to carry one (an error body, a future backend response this
/// doesn't recognize) is left alone rather than gaining a field it
/// never had.
fn set_response_model(value: &mut serde_json::Value, canonical_model: &str) {
    if value.get("model").is_some() {
        value["model"] = serde_json::Value::String(canonical_model.to_string());
    }
    // A Responses API event nests it: `response.created`'s `response`.
    // So does a Messages API stream: `message_start`'s `message`.
    for key in ["response", "message"] {
        if let Some(nested) = value.get_mut(key) {
            if nested.get("model").is_some() {
                nested["model"] = serde_json::Value::String(canonical_model.to_string());
            }
        }
    }
}

/// [`proxy_rewriting_model`]'s actual rewrite, split out as a pure
/// `bytes -> bytes` function so it's directly unit-testable without any
/// networking at all. Parses `raw` as JSON, rewrites its `"model"` field
/// (see [`set_response_model`]), and re-serializes — or returns `raw`
/// completely unchanged if it isn't valid JSON at all (an error body's
/// own shape, or a future backend response this doesn't recognize)
/// rather than mangling or dropping it.
fn rewrite_json_response_model(raw: &Bytes, canonical_model: &str) -> Bytes {
    match serde_json::from_slice::<serde_json::Value>(raw) {
        Ok(mut value) => {
            set_response_model(&mut value, canonical_model);
            serde_json::to_vec(&value)
                .map(Bytes::from)
                .unwrap_or_else(|_| raw.clone())
        }
        Err(_) => raw.clone(),
    }
}

/// [`stream_rewriting_model`]'s actual per-line rewrite, split out as a
/// pure `&str -> String` function so it's directly unit-testable without
/// any networking at all. `line` is one already-decoded logical line
/// from [`bytes_to_lines`] (its own line ending already stripped, not
/// yet restored here — the caller does that once, uniformly, since
/// every branch below needs it regardless of which one fires): a
/// `data: {...}` line whose payload parses as JSON gets its `"model"`
/// field rewritten (see [`set_response_model`]); `data: [DONE]`, a
/// blank SSE event-separator line, or a `data: ` line whose payload
/// *doesn't* parse as JSON all pass through byte-for-byte unchanged.
fn rewrite_sse_line_model(line: &str, canonical_model: &str) -> String {
    match line.strip_prefix("data: ") {
        Some(payload) if payload != "[DONE]" => match serde_json::from_str(payload) {
            Ok(mut value) => {
                set_response_model(&mut value, canonical_model);
                format!(
                    "data: {}",
                    serde_json::to_string(&value).unwrap_or_else(|_| payload.to_string())
                )
            }
            Err(_) => line.to_string(),
        },
        _ => line.to_string(),
    }
}

/// Drops the SSE comment events (llama-server's keep-alive while a long
/// prompt is processed) for a client whose SSE reader cannot take them: the
/// official OpenAI Go SDK reads one as an event with empty data and fails
/// with "unexpected end of JSON input". Other clients get the stream as is.
/// Pool 1.0.16 (the CI pin) ships `OpenAI/Go 1.3.0`, which fails; newer SDKs skip
/// a data-less event, so this can go once Pool's pinned SDK does.
struct CommentFilter {
    active: bool,
    event: EventSoFar,
}

#[derive(PartialEq)]
enum EventSoFar {
    Empty,
    OnlyComments,
    HasFields,
}

impl CommentFilter {
    fn for_client(headers: &HeaderMap) -> Self {
        let sdk = headers
            .get(axum::http::header::USER_AGENT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|agent| agent.starts_with("OpenAI/Go"));
        Self {
            active: sdk,
            event: EventSoFar::Empty,
        }
    }

    /// Whether `line` is relayed: not a comment, nor the blank line that
    /// ends an event made of nothing else.
    fn keep(&mut self, line: &str) -> bool {
        if !self.active {
            return true;
        }
        if line.starts_with(':') {
            if self.event == EventSoFar::Empty {
                self.event = EventSoFar::OnlyComments;
            }
            return false;
        }
        if line.is_empty() {
            let only_comments = self.event == EventSoFar::OnlyComments;
            self.event = EventSoFar::Empty;
            return !only_comments;
        }
        self.event = EventSoFar::HasFields;
        true
    }
}

/// The non-streaming (`stream: false`, or no `stream` concept at all —
/// embeddings, the Responses API's token-counting endpoint) case:
/// buffers the whole response body (unlike `proxy`, which never does)
/// so its `"model"` field can be parsed, rewritten, and re-serialized
/// before forwarding it on. Every route that can reach this returns one
/// complete JSON object either way (never anything token-streamed a
/// client would notice the added latency of buffering first), so this
/// costs nothing a real client could observe.
///
/// `Content-Length`, if the backend sent one, is dropped rather than
/// forwarded: the rewritten body is a different size than the original
/// one that header described, and hyper/axum fill in the correct value
/// for a fixed (`Body::from(Bytes)`, not streamed) body on their own
/// when none is set explicitly.
pub(super) async fn proxy_rewriting_model(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
    activity: ActivityGuard,
    canonical_model: &str,
) -> Result<Response, AppError> {
    let resp = send_proxied(client, target, route, headers, body).await?;
    relay_rewriting_model(resp, activity, canonical_model).await
}

/// [`proxy`] for a route whose reply is one JSON object that `rewrite`
/// changes on the way out. The body is read whole, as in
/// [`proxy_rewriting_model`]; an `Err` from `rewrite` is the reply.
pub(super) async fn proxy_buffered(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
    activity: ActivityGuard,
    rewrite: impl FnOnce(&Bytes) -> Result<Bytes, AppError>,
) -> Result<Response, AppError> {
    let resp = send_proxied(client, target, route, headers, body).await?;
    relay_buffered(resp, activity, rewrite).await
}

/// The relay half of [`proxy_rewriting_model`]; see [`relay`].
pub(super) async fn relay_rewriting_model(
    resp: reqwest::Response,
    activity: ActivityGuard,
    canonical_model: &str,
) -> Result<Response, AppError> {
    relay_buffered(resp, activity, |raw| {
        Ok(rewrite_json_response_model(raw, canonical_model))
    })
    .await
}

/// The relay half of [`proxy_buffered`]; see [`relay`].
async fn relay_buffered(
    resp: reqwest::Response,
    activity: ActivityGuard,
    rewrite: impl FnOnce(&Bytes) -> Result<Bytes, AppError>,
) -> Result<Response, AppError> {
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let raw = resp
        .bytes()
        .await
        .context("read inference backend response")?;
    // The whole body is already collected by this point, so there's no
    // partial relay left for keeping this alive any longer to protect —
    // see `proxy`'s own comment on why it instead holds this open across
    // its whole (streamed) relay.
    drop(activity);

    let rewritten = rewrite(&raw)?;

    let mut builder = Response::builder().status(status.as_u16());
    for (k, v) in &resp_headers {
        if k == reqwest::header::CONTENT_LENGTH {
            continue;
        }
        builder = builder.header(k, v);
    }
    Ok(builder.body(Body::from(rewritten)).unwrap())
}

/// The streaming (`stream: true`) case: like `stream_ollama`/
/// `anthropic_messages_to`, uses `bytes_to_lines` so a `data: {...}` SSE line
/// split across two TCP reads is never parsed as JSON prematurely — but
/// unlike those two (which convert into a completely different wire
/// format, ndjson/Anthropic SSE, and so don't need to preserve the
/// original SSE framing at all), this must reproduce the exact original
/// OpenAI SSE shape byte-for-byte except for the one field being
/// rewritten: every blank line (an SSE event separator) and the
/// trailing `data: [DONE]` sentinel pass through completely unchanged;
/// only a `data: {...}` line whose payload actually parses as a JSON
/// object carrying a `model` field gets rewritten.
pub(super) async fn stream_rewriting_model(
    client: &Client,
    target: &Target,
    route: &str,
    headers: &HeaderMap,
    body: Bytes,
    activity: ActivityGuard,
    canonical_model: String,
) -> Result<Response, AppError> {
    let resp = send_proxied(client, target, route, headers, body).await?;
    Ok(relay_stream_rewriting_model(
        resp,
        activity,
        canonical_model,
        headers,
    ))
}

/// The relay half of [`stream_rewriting_model`]; see [`relay`].
pub(super) fn relay_stream_rewriting_model(
    resp: reqwest::Response,
    activity: ActivityGuard,
    canonical_model: String,
    client_headers: &HeaderMap,
) -> Response {
    let status = resp.status();
    // Every header but the ones describing a body about to be rewritten
    // line by line: a provider's `request-id`, rate limits and
    // `Retry-After` matter to the client.
    let mut resp_headers = resp.headers().clone();
    resp_headers.remove(reqwest::header::CONTENT_LENGTH);
    resp_headers.remove(reqwest::header::TRANSFER_ENCODING);

    // `bytes_to_lines` reads a transport error as EOF: hold it back and
    // send it after the last line, so a dying backend aborts the stream.
    let failure = std::sync::Arc::new(std::sync::Mutex::new(None));
    let record = failure.clone();
    let upstream = resp.bytes_stream().map(move |item| {
        item.or_else(|e| {
            *record.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
            Ok(Bytes::new())
        })
    });
    let mut comments = CommentFilter::for_client(client_headers);
    let lines = bytes_to_lines(upstream).filter_map(move |line| {
        // See `proxy`'s own comment on this same pattern.
        let _activity = &activity;
        // bytes_to_lines strips the original line ending; restored here,
        // uniformly, regardless of which of rewrite_sse_line_model's own
        // branches actually fired.
        let out = comments.keep(&line).then(|| {
            Ok::<_, reqwest::Error>(Bytes::from(
                rewrite_sse_line_model(&line, &canonical_model) + "\n",
            ))
        });
        async move { out }
    });
    let error =
        futures::stream::once(
            async move { failure.lock().unwrap_or_else(|e| e.into_inner()).take() },
        )
        .filter_map(|e| async move { e.map(Err) });

    let mut builder = Response::builder().status(status.as_u16());
    for (k, v) in &resp_headers {
        builder = builder.header(k, v);
    }
    builder.body(Body::from_stream(lines.chain(error))).unwrap()
}

/// [`relay`] for a [`ChatUpstream`]: `activity` lives until the whole
/// body has been relayed (see `ActivityGuard`).
pub(super) fn relay_chat_upstream(upstream: ChatUpstream, activity: ActivityGuard) -> Response {
    let stream = upstream.body.map(move |item| {
        let _activity = &activity;
        item.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)
    });
    let mut builder = Response::builder().status(upstream.status.as_u16());
    for (k, v) in &upstream.headers {
        builder = builder.header(k, v);
    }
    builder.body(Body::from_stream(stream)).unwrap()
}

/// `body` translated by `converter`: streamed as SSE, or folded into one JSON
/// object (502 when the converter failed).
pub(super) async fn convert_upstream(
    body: ChatBody,
    activity: ActivityGuard,
    converter: impl LineConverter,
    streaming: bool,
) -> Response {
    let lines = bytes_to_lines(body);
    if !streaming {
        let lines: Vec<String> = lines.collect().await;
        drop(activity);
        return folded(converter, lines);
    }
    sse(lines, activity, converter, |converter, line| {
        converter.line(&line)
    })
}

/// The one JSON object of a reply that is not streamed.
pub(super) fn folded(mut converter: impl LineConverter, lines: Vec<String>) -> Response {
    let response = converter.fold(lines);
    let status = if converter.failed() {
        StatusCode::BAD_GATEWAY
    } else {
        StatusCode::OK
    };
    (status, Json(response)).into_response()
}

/// A streamed reply: what `feed` makes of each step, with a trailing `None`
/// so the converter can close a stream ended without `[DONE]`.
pub(super) fn sse<S: Send + 'static, C: LineConverter>(
    steps: impl futures::Stream<Item = S> + Send + 'static,
    activity: ActivityGuard,
    mut converter: C,
    feed: fn(&mut C, S) -> String,
) -> Response {
    let sse_stream = steps
        .map(Some)
        .chain(futures::stream::once(futures::future::ready(None)))
        .map(move |step| {
            let _activity = &activity;
            let out = match step {
                Some(step) => feed(&mut converter, step),
                None => converter.finish(),
            };
            Ok::<_, std::convert::Infallible>(Bytes::from(out))
        });
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(sse_stream))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test guarding against exactly the leak CodeRabbit
    /// flagged in review: an `Engine::Mlx` backend is addressed by its
    /// real on-disk directory path (see `backend_wire_model`), and
    /// `mlx_lm.server` echoes whatever `"model"` value it received
    /// straight back into its own response — so a plain byte-for-byte
    /// relay would leak that internal path back to the client instead of
    /// the name it actually asked for. `set_response_model` is the one
    /// place both `rewrite_json_response_model` and
    /// `rewrite_sse_line_model` delegate the actual field substitution
    /// to.
    #[test]
    fn set_response_model_overwrites_an_existing_model_field_and_leaves_a_missing_one_alone() {
        let mut with_model = serde_json::json!({"model": "/abs/path/to/model", "id": "x"});
        set_response_model(&mut with_model, "gemma4:latest");
        assert_eq!(
            with_model,
            serde_json::json!({"model": "gemma4:latest", "id": "x"})
        );

        let mut without_model = serde_json::json!({"id": "x"});
        set_response_model(&mut without_model, "gemma4:latest");
        assert_eq!(without_model, serde_json::json!({"id": "x"}));

        // A Responses event carries it nested.
        let mut event =
            serde_json::json!({"type": "response.created", "response": {"model": "wire"}});
        set_response_model(&mut event, "canonical");
        assert_eq!(event["response"]["model"], "canonical");
    }

    #[test]
    fn rewrite_json_response_model_rewrites_a_json_body_and_leaves_every_other_field_alone() {
        let raw = Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "id": "chatcmpl-1",
                "model": "/home/user/.local/share/llmman/cache/abcd/model-dir",
                "choices": [{"message": {"content": "hi"}}]
            }))
            .unwrap(),
        );
        let rewritten = rewrite_json_response_model(&raw, "gemma4:latest");
        let value: serde_json::Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(value["model"], "gemma4:latest");
        assert_eq!(value["id"], "chatcmpl-1");
        assert_eq!(value["choices"][0]["message"]["content"], "hi");
    }

    #[test]
    fn rewrite_json_response_model_passes_non_json_bodies_through_unchanged() {
        // An error body, or any other shape this doesn't recognize —
        // must never be mangled or dropped just because it isn't JSON.
        let raw = Bytes::from_static(b"not json at all");
        assert_eq!(rewrite_json_response_model(&raw, "gemma4:latest"), raw);
    }

    fn kept(agent: &str, stream: &str) -> String {
        let mut headers = HeaderMap::new();
        headers.insert(axum::http::header::USER_AGENT, agent.parse().unwrap());
        let mut filter = CommentFilter::for_client(&headers);
        stream
            .lines()
            .filter(|line| filter.keep(line))
            .map(|line| format!("{line}\n"))
            .collect()
    }

    #[test]
    fn the_openai_go_sdk_gets_no_comment_only_event() {
        let stream = ":\n\n: keep-alive\n\ndata: {\"a\":1}\n\n:\n\ndata: [DONE]\n\n";
        assert_eq!(
            kept("OpenAI/Go 1.3.0", stream),
            "data: {\"a\":1}\n\ndata: [DONE]\n\n"
        );
    }

    #[test]
    fn a_comment_inside_an_event_leaves_the_event_terminated() {
        let stream = "data: 1\n: note\n\ndata: 2\n\n";
        assert_eq!(kept("OpenAI/Go 1.3.0", stream), "data: 1\n\ndata: 2\n\n");
    }

    #[test]
    fn other_clients_get_the_comments() {
        let stream = ":\n\ndata: 1\n\n";
        for agent in ["OpenAI/Python 1.0", "curl/8"] {
            assert_eq!(kept(agent, stream), stream, "{agent}");
        }
        let mut none = CommentFilter::for_client(&HeaderMap::new());
        assert!(none.keep(":"));
    }

    #[test]
    fn rewrite_sse_line_model_rewrites_only_the_model_field_of_a_data_line() {
        let line = r#"data: {"id":"1","model":"/abs/path","choices":[{"delta":{"content":"h"}}]}"#;
        let rewritten = rewrite_sse_line_model(line, "gemma4:latest");
        let payload = rewritten.strip_prefix("data: ").expect("data: prefix");
        let value: serde_json::Value = serde_json::from_str(payload).unwrap();
        assert_eq!(value["model"], "gemma4:latest");
        assert_eq!(value["id"], "1");
        assert_eq!(value["choices"][0]["delta"]["content"], "h");
    }

    #[test]
    fn rewrite_sse_line_model_leaves_the_done_sentinel_and_blank_separators_untouched() {
        assert_eq!(
            rewrite_sse_line_model("data: [DONE]", "gemma4:latest"),
            "data: [DONE]"
        );
        assert_eq!(rewrite_sse_line_model("", "gemma4:latest"), "");
    }

    #[test]
    fn rewrite_sse_line_model_passes_a_non_json_data_line_through_unchanged() {
        assert_eq!(
            rewrite_sse_line_model("data: not json", "gemma4:latest"),
            "data: not json"
        );
    }

    /// `message_start` nests the model one level down.
    #[test]
    fn set_response_model_reaches_a_messages_stream_event() {
        let mut event = serde_json::json!({
            "type": "message_start",
            "message": { "id": "msg_1", "model": "claude-x" }
        });
        set_response_model(&mut event, "mine");
        assert_eq!(event["message"]["model"], "mine");
    }

    /// A backend that answers 413 after the headers (and the whole body if `drain`), then
    /// closes; without `drain` it hangs up before answering, resetting the client's write.
    /// Without `answer` it reads as `drain` says and then closes without a word.
    async fn early_refusing_backend(drain: bool, answer: bool) -> Target {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        // a small receive buffer keeps the client writing while the answer goes out
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(16).unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut head = Vec::new();
                    let mut buf = [0u8; 4096];
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => head.extend_from_slice(&buf[..n]),
                        }
                    }
                    if !drain {
                        return;
                    }
                    {
                        // read the whole body first
                        let text = String::from_utf8_lossy(&head).to_lowercase();
                        let len: usize = text
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length: "))
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(0);
                        let start = head.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                        let mut got = head.len() - start;
                        while got < len {
                            match sock.read(&mut buf).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => got += n,
                            }
                        }
                    }
                    if !answer {
                        return;
                    }
                    let msg = br#"{"error":{"code":413,"message":"too big","type":"invalid_request_error"}}"#;
                    let _ = sock
                        .write_all(
                            format!(
                                "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                                msg.len()
                            )
                            .as_bytes(),
                        )
                        .await;
                    let _ = sock.write_all(msg).await;
                    // closing with part of the body unread resets the connection
                });
            }
        });
        Target::Local(port)
    }

    #[tokio::test]
    async fn a_backend_that_refuses_a_large_body_without_reading_it_is_a_502_not_a_broken_pipe() {
        let state = super::super::test_support::test_state();
        let target = early_refusing_backend(false, true).await;
        let body = Bytes::from(vec![7u8; 32 << 20]);
        let mut headers = HeaderMap::new();
        headers.insert(
            "content-type",
            "multipart/form-data; boundary=x".parse().unwrap(),
        );
        let activity =
            super::super::sched::begin_activity(ActivityGuard::new(&state, "m"), None).await;
        let err = proxy(
            &state.0.client,
            &target,
            "/v1/audio/transcriptions",
            &headers,
            body,
            activity,
        )
        .await
        .unwrap_err();
        assert_eq!(err.1, StatusCode::BAD_GATEWAY, "{:?}", err.0);
        let msg = format!("{:#}", err.0);
        assert!(msg.contains("33554432-byte request body"), "{msg}");
        assert!(!msg.contains("Broken pipe"), "{msg}");
    }

    #[tokio::test]
    async fn a_backend_that_closes_without_answering_a_body_is_a_502() {
        let state = super::super::test_support::test_state();
        let target = early_refusing_backend(true, false).await;
        let body = Bytes::from(vec![7u8; 1 << 20]);
        let mut headers = HeaderMap::new();
        headers.insert(
            "content-type",
            "multipart/form-data; boundary=x".parse().unwrap(),
        );
        let activity =
            super::super::sched::begin_activity(ActivityGuard::new(&state, "m"), None).await;
        let err = proxy(
            &state.0.client,
            &target,
            "/v1/audio/transcriptions",
            &headers,
            body,
            activity,
        )
        .await
        .unwrap_err();
        assert_eq!(err.1, StatusCode::BAD_GATEWAY, "{:?}", err.0);
        let msg = format!("{:#}", err.0);
        assert!(msg.contains("1048576-byte request body"), "{msg}");
    }

    #[tokio::test]
    async fn a_backend_that_reads_the_body_before_refusing_gets_its_413_relayed() {
        let state = super::super::test_support::test_state();
        let target = early_refusing_backend(true, true).await;
        let body = Bytes::from(vec![7u8; 32 << 20]);
        let mut headers = HeaderMap::new();
        headers.insert(
            "content-type",
            "multipart/form-data; boundary=x".parse().unwrap(),
        );
        let activity =
            super::super::sched::begin_activity(ActivityGuard::new(&state, "m"), None).await;
        let resp = proxy(
            &state.0.client,
            &target,
            "/v1/audio/transcriptions",
            &headers,
            body,
            activity,
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("too big"));
    }

    #[test]
    fn only_a_connection_dying_mid_write_counts_as_a_closed_upload() {
        let reset = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
            .context("proxy request");
        assert!(closed_during_upload(&reset));
        let refused =
            anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::ConnectionRefused));
        assert!(!closed_during_upload(&refused));
        assert!(!closed_during_upload(&anyhow::anyhow!("something else")));
        let incomplete = anyhow::anyhow!("connection closed before message completed")
            .context("client error (SendRequest)")
            .context("error sending request");
        assert!(closed_during_upload(&incomplete));
    }
}
