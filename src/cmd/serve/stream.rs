//! Streaming on the way back out: buffering a backend's SSE bytes into
//! whole lines and driving the Ollama transcoder of [`crate::wire::ollama`]
//! over a response for `/api/chat` and `/api/generate`.

use std::collections::VecDeque;

use anyhow::anyhow;
use axum::body::{Body, Bytes};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use reqwest::Client;
use serde::Serialize;
use tokio::time::{Duration, Instant};

use super::sched::ActivityGuard;
use super::types::*;
use super::{post_chat, AppError, Target};
use crate::wire::ollama::{OllamaDelta, OllamaFold, OllamaLineDecoder};
use crate::wire::sse::LineBuffer;

// ---------------------------------------------------------------------------
// SSE line buffering
//
// reqwest::bytes_stream() delivers raw TCP chunks; a single `data: {json}\n`
// SSE line can be split across two chunks.  bytes_to_lines buffers incomplete
// data (a `LineBuffer`) and only yields complete newline-terminated lines, so
// downstream JSON parsing never sees a partial line.
// ---------------------------------------------------------------------------

pub(super) fn bytes_to_lines(
    stream: impl futures::Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
) -> impl futures::Stream<Item = String> + Send + 'static {
    futures::stream::unfold(
        (
            stream.boxed(),
            LineBuffer::new(),
            VecDeque::<String>::new(),
            false,
        ),
        |(mut stream, mut buf, mut ready, mut ended)| async move {
            loop {
                if let Some(line) = ready.pop_front() {
                    return Some((line, (stream, buf, ready, ended)));
                }
                if ended {
                    return None;
                }
                match futures::StreamExt::next(&mut stream).await {
                    Some(Ok(chunk)) => ready.extend(buf.push(&chunk)),
                    Some(Err(_)) | None => {
                        ended = true;
                        ready.extend(buf.finish());
                    }
                }
            }
        },
    )
}

/// Streams (or folds) a chat completion as Ollama chunks built by
/// `build_chunk`. `started` is when the request arrived and
/// `load_duration` how long its model took to load, for the metrics on
/// the done chunk.
#[allow(clippy::too_many_arguments)]
pub(super) async fn stream_ollama<T: Serialize + Send + 'static>(
    streaming: bool,
    client: Client,
    target: Target,
    mut oai_req: OAIChatRequest,
    activity: ActivityGuard,
    started: Instant,
    load_duration: Duration,
    build_chunk: impl Fn(OllamaDelta) -> T + Send + 'static,
) -> Result<Response, AppError> {
    oai_req.stream_options = Some(serde_json::json!({ "include_usage": true }));
    let resp = post_chat(&client, &target, &mut oai_req).await?;

    // `stream: false` answers with the one JSON object Ollama returns.
    // llama-server is still asked to stream either way: a non-streaming
    // upstream sends nothing until generation ends, risking a read timeout.
    if !streaming {
        let _activity = activity;
        let decoder = OllamaLineDecoder::new(started.into_std(), load_duration);
        let mut fold = OllamaFold::default();
        let mut lines = Box::pin(bytes_to_lines(resp));
        while let Some(line) = lines.next().await {
            if let Some(delta) = decoder.decode(&line) {
                fold.push(delta);
            }
        }
        if let Some(delta) = decoder.finish() {
            fold.push(delta);
        }
        if let Some(err) = decoder.error() {
            return Err(AppError(anyhow!("{err}"), StatusCode::BAD_GATEWAY));
        }
        // bytes_to_lines reports a mid-response read failure as a clean end
        // of stream, so a missing terminal chunk is the only evidence the
        // backend died. Without this the caller gets 200 and `done: true`
        // over silently truncated text; the streaming path at least ends
        // without ever sending a `done` chunk.
        if !fold.done {
            return Err(AppError(
                anyhow!("inference backend closed the connection before finishing"),
                StatusCode::BAD_GATEWAY,
            ));
        }
        return Ok(Json(build_chunk(fold.into_delta())).into_response());
    }

    let decoder = OllamaLineDecoder::new(started.into_std(), load_duration);
    let mut error_sent = false;
    // A trailing `None` closes a stream the backend ended without `[DONE]`.
    let stream = bytes_to_lines(resp)
        .map(Some)
        .chain(futures::stream::once(futures::future::ready(None)))
        .map(move |line| {
            // Moved into this closure purely to keep it alive until the
            // stream is dropped (see ActivityGuard), not referenced.
            let _activity = &activity;
            if error_sent {
                return Ok::<_, std::convert::Infallible>(Bytes::new());
            }
            let delta = match line {
                Some(line) => decoder.decode(&line),
                None => decoder.finish(),
            };
            let out = if let Some(err) = decoder.error() {
                error_sent = true;
                serde_json::json!({ "error": err }).to_string() + "\n"
            } else {
                delta
                    .map(|delta| {
                        serde_json::to_string(&build_chunk(delta)).unwrap_or_default() + "\n"
                    })
                    .unwrap_or_default()
            };
            Ok::<_, std::convert::Infallible>(Bytes::from(out))
        });

    Ok(Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A multi-byte character split across chunk boundaries must survive.
    /// Decoding each chunk on its own turned the split halves into U+FFFD.
    #[test]
    fn bytes_to_lines_preserves_utf8_split_across_chunks() {
        let line = "data: g\u{fc}nayd\u{131}n \u{1f600}";
        // One byte per chunk: every multi-byte character is split.
        let raw = format!("{line}\n");
        let chunks: Vec<reqwest::Result<Bytes>> = raw
            .as_bytes()
            .iter()
            .map(|b| Ok(Bytes::copy_from_slice(&[*b])))
            .collect();
        let stream = bytes_to_lines(futures::stream::iter(chunks));
        let lines: Vec<String> = futures::executor::block_on(StreamExt::collect::<Vec<_>>(stream));
        assert_eq!(lines, vec![line.to_string()]);
    }

    /// Ported from ollama's api/client_test.go (TestClientStream): SSE
    /// lines split across arbitrary TCP chunk boundaries must be
    /// reassembled, CRLF line endings trimmed, and a trailing
    /// unterminated line flushed when the stream ends.
    #[test]
    fn bytes_to_lines_ported_ollama_client_stream_chunking() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![
            // One logical line split across two chunks.
            Ok(Bytes::from("data: {\"a\":")),
            // ...ending CRLF, plus a complete LF-terminated line.
            Ok(Bytes::from("1}\r\ndata: {\"b\":2}\n")),
            // A trailing line with no terminator at all.
            Ok(Bytes::from("data: tail")),
        ];
        let stream = bytes_to_lines(futures::stream::iter(chunks));
        let lines: Vec<String> = futures::executor::block_on(StreamExt::collect::<Vec<_>>(stream));
        assert_eq!(
            lines,
            vec![
                "data: {\"a\":1}".to_string(),
                "data: {\"b\":2}".to_string(),
                "data: tail".to_string(),
            ]
        );
    }
}
