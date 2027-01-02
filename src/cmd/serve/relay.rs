//! The last step of a route that reached a backend: the answer on its
//! way to the client, and — for the pass-through helpers — the request
//! on its way out.
//!
//! Three shapes, by how much of the body each has to read. [`relay`]
//! forwards the bytes untouched; the `*_rewriting_model` family puts the
//! canonical name back in the `"model"` field a backend addressed by
//! another name echoes (see `backend_wire_model`) with
//! [`crate::wire::relabel`];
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
use crate::usage::LINE_LIMIT;
use crate::wire::relabel::{relabel_body, Relabeler};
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

/// Drops the SSE comment events (llama-server's keep-alive while a long
/// prompt is processed) for a client whose SSE reader cannot take them: the
/// official OpenAI Go SDK reads one as an event with empty data and fails
/// with "unexpected end of JSON input". Other clients get the stream as is.
/// Pool 1.0.16 (the CI pin) ships `OpenAI/Go 1.3.0`, which fails; newer SDKs skip
/// a data-less event, so this can go once Pool's pinned SDK does.
struct CommentFilter {
    active: bool,
    event: EventSoFar,
    /// The last line was relayed.
    kept: bool,
    /// The last byte read was a CR: an LF now belongs to that line.
    after_cr: bool,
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
            kept: true,
            after_cr: false,
        }
    }

    /// `lines` without the ones not to relay. A piece ends where a line does,
    /// though perhaps between its CR and LF, or at the end of the stream.
    fn filter(&mut self, lines: Vec<u8>) -> Vec<u8> {
        if !self.active {
            return lines;
        }
        let mut out = Vec::with_capacity(lines.len());
        for line in lines.split_inclusive(|b| matches!(b, b'\n' | b'\r')) {
            let text = line.strip_suffix(b"\n").unwrap_or(line);
            let text = text.strip_suffix(b"\r").unwrap_or(text);
            if !(std::mem::take(&mut self.after_cr) && line == b"\n") {
                self.kept = self.keep(text);
            }
            self.after_cr = line.ends_with(b"\r");
            if self.kept {
                out.extend_from_slice(line);
            }
        }
        out
    }

    /// Whether `line` is relayed: not a comment, nor the blank line that
    /// ends an event made of nothing else.
    fn keep(&mut self, line: &[u8]) -> bool {
        if !self.active {
            return true;
        }
        if line.starts_with(b":") {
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
/// so its `"model"` field can be rewritten before forwarding it on. Every
/// route that can reach this returns one complete JSON object either way
/// (never anything token-streamed a client would notice the added latency
/// of buffering first), so this costs nothing a real client could observe.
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
        Ok(relabel_body(raw.clone(), canonical_model))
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

/// The streaming (`stream: true`) case: the backend's event stream byte for
/// byte, but for the model name (see [`Relabeler`]) and the comments
/// [`CommentFilter`] drops.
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

    let state = Relabeling {
        upstream: resp.bytes_stream().boxed(),
        relabeler: Some(Relabeler::new(&canonical_model, LINE_LIMIT)),
        comments: CommentFilter::for_client(client_headers),
        failure: None,
        _activity: activity,
    };
    let stream = futures::stream::unfold(state, |mut state| async move {
        let item = state.next().await?;
        Some((item, state))
    });

    let mut builder = Response::builder().status(status.as_u16());
    for (k, v) in &resp_headers {
        builder = builder.header(k, v);
    }
    builder.body(Body::from_stream(stream)).unwrap()
}

/// The body of [`relay_stream_rewriting_model`].
struct Relabeling {
    upstream: futures::stream::BoxStream<'static, reqwest::Result<Bytes>>,
    /// `None` once the stream ended or failed.
    relabeler: Option<Relabeler>,
    comments: CommentFilter,
    /// Held back until the last line was sent, then aborts the stream.
    failure: Option<axum::BoxError>,
    /// See [`relay`]'s own comment on this same pattern.
    _activity: ActivityGuard,
}

impl Relabeling {
    async fn next(&mut self) -> Option<Result<Bytes, axum::BoxError>> {
        loop {
            if let Some(failure) = self.failure.take() {
                return Some(Err(failure));
            }
            let mut relabeler = self.relabeler.take()?;
            let mut out = Vec::new();
            let result = match self.upstream.next().await {
                Some(Ok(chunk)) => {
                    let result = relabeler.push(&chunk, &mut out);
                    if result.is_ok() {
                        self.relabeler = Some(relabeler);
                    }
                    result
                }
                end => {
                    self.failure = end.and_then(Result::err).map(Into::into);
                    relabeler.finish(&mut out)
                }
            };
            if let Err(e) = result {
                self.failure = Some(e.into());
            }
            let out = self.comments.filter(out);
            if !out.is_empty() {
                return Some(Ok(out.into()));
            }
        }
    }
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

    fn kept(agent: &str, stream: &str) -> String {
        let mut headers = HeaderMap::new();
        headers.insert(axum::http::header::USER_AGENT, agent.parse().unwrap());
        let mut filter = CommentFilter::for_client(&headers);
        stream
            .lines()
            .filter(|line| filter.keep(line.as_bytes()))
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
        assert!(none.keep(b":"));
    }

    /// The comments go with their own line endings, wherever a piece ends.
    #[test]
    fn comments_are_dropped_under_every_line_ending() {
        let mut headers = HeaderMap::new();
        headers.insert(axum::http::header::USER_AGENT, "OpenAI/Go".parse().unwrap());
        for ending in ["\n", "\r\n", "\r"] {
            let of = |text: &str| text.replace('\n', ending).into_bytes();
            let stream = of(":\n\ndata: 1\n: note\n\n: a\n\ndata: 2\n\ndata: 3");
            for size in [1, 2, 3, stream.len()] {
                let mut relabeler = Relabeler::new("m", 64);
                let mut filter = CommentFilter::for_client(&headers);
                let mut sent = Vec::new();
                for chunk in stream.chunks(size) {
                    let mut out = Vec::new();
                    relabeler.push(chunk, &mut out).unwrap();
                    sent.extend(filter.filter(out));
                }
                let mut out = Vec::new();
                relabeler.finish(&mut out).unwrap();
                sent.extend(filter.filter(out));
                assert_eq!(sent, of("data: 1\n\ndata: 2\n\ndata: 3"), "{ending:?}");
            }
        }
    }

    /// What a client gets of a backend's `chunks`: the bytes, and the error
    /// that aborted the stream.
    async fn relayed(chunks: Vec<std::io::Result<Bytes>>) -> (Vec<u8>, Option<String>) {
        let body = reqwest::Body::wrap_stream(futures::stream::iter(chunks));
        let resp = axum::http::Response::builder()
            .header("request-id", "r1")
            .header("content-length", "9")
            .body(body)
            .unwrap();
        let state = super::super::test_support::test_state();
        let resp = relay_stream_rewriting_model(
            resp.into(),
            ActivityGuard::new(&state, "m"),
            "m".to_string(),
            &HeaderMap::new(),
        );
        assert_eq!(resp.headers()["request-id"], "r1");
        assert!(!resp.headers().contains_key("content-length"));
        let mut stream = resp.into_body().into_data_stream();
        let mut sent = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(bytes) => sent.extend_from_slice(&bytes),
                Err(e) => {
                    assert!(stream.next().await.is_none(), "nothing after the error");
                    return (sent, Some(format!("{:#}", anyhow::Error::from(e))));
                }
            }
        }
        (sent, None)
    }

    #[tokio::test]
    async fn a_relayed_stream_changes_only_in_its_model_name() {
        let chunks = [
            "data:{\"model\":\"/abs",
            "/path\", \"n\":1.0}\r",
            "\n\r\n: c\n\ndata: [DONE]\n\n",
        ];
        let (sent, error) = relayed(chunks.map(|c| Ok(c.into())).into()).await;
        assert_eq!(
            String::from_utf8(sent).unwrap(),
            "data:{\"model\":\"m\", \"n\":1.0}\r\n\r\n: c\n\ndata: [DONE]\n\n"
        );
        assert_eq!(error, None);
    }

    #[tokio::test]
    async fn a_transport_error_aborts_the_stream_after_its_last_line() {
        let (sent, error) = relayed(vec![
            Ok("data: 1\n\ndata: {\"model\":\"x\"}".into()),
            Err(std::io::Error::other("gone")),
            Ok("never".into()),
        ])
        .await;
        assert_eq!(sent, b"data: 1\n\ndata: {\"model\":\"m\"}");
        assert!(error.unwrap().contains("gone"));
    }

    #[tokio::test]
    async fn a_line_over_the_limit_aborts_the_stream_after_the_lines_before_it() {
        let long = vec![b'x'; LINE_LIMIT];
        let (sent, error) = relayed(vec![
            Ok("data: 1\n\ndata: ".into()),
            Ok(long.into()),
            Ok("\n\ndata: 2\n\n".into()),
        ])
        .await;
        assert_eq!(sent, b"data: 1\n\n");
        assert!(error.unwrap().contains("longer than"));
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
