//! Reading an OpenAI chat-completions stream: whole lines from bytes, one
//! chunk's content, thinking and finish reason, and the fallback that splits
//! raw `<think>` or harmony channel tokens out of `content`.

use super::types::OAIChunk;

/// The payload of an SSE `data:` line; the space after the colon is optional.
pub fn data_payload(line: &str) -> Option<&str> {
    let payload = line.strip_prefix("data:")?;
    Some(payload.strip_prefix(' ').unwrap_or(payload))
}

/// Buffers a byte stream into whole lines, line ending removed, holding the
/// incomplete tail across reads.
#[derive(Debug, Default, Clone)]
pub struct LineBuffer {
    buf: Vec<u8>,
    limit: Option<usize>,
    overflowed: bool,
    // The last line ended at a CR that closed a read; an LF first in the
    // next read is the other half of that CRLF.
    skip_lf: bool,
}

impl LineBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// A buffer that holds no line longer than `max_line_bytes`. The first
    /// line over it sets [`LineBuffer::overflowed`] and the buffer reads no more.
    pub fn with_limit(max_line_bytes: usize) -> Self {
        Self {
            limit: Some(max_line_bytes),
            ..Self::default()
        }
    }

    /// Whether a line went over the limit ([`LineBuffer::with_limit`]).
    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Adds `chunk`; returns every line it completed.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        let mut lines = Vec::new();
        if self.overflowed {
            return lines;
        }
        self.buf.extend_from_slice(chunk);
        let mut start = 0;
        if self.skip_lf && !self.buf.is_empty() {
            self.skip_lf = false;
            if self.buf[0] == b'\n' {
                start = 1;
            }
        }
        // A line ends at LF, CRLF or a lone CR. A CR that ends the buffer
        // ends its line now; a following LF is skipped on the next push.
        while let Some(offset) = self.buf[start..]
            .iter()
            .position(|&b| b == b'\n' || b == b'\r')
        {
            let end = start + offset;
            let skip = match (self.buf[end], self.buf.get(end + 1)) {
                (b'\r', Some(b'\n')) => 2,
                (b'\r', None) => {
                    self.skip_lf = true;
                    1
                }
                _ => 1,
            };
            let line = &self.buf[start..end];
            if self.limit.is_some_and(|limit| line.len() > limit) {
                return self.overflow(lines);
            }
            lines.push(String::from_utf8_lossy(line).into_owned());
            start = end + skip;
        }
        self.buf.drain(..start);
        if self.limit.is_some_and(|limit| self.buf.len() > limit) {
            return self.overflow(lines);
        }
        lines
    }

    fn overflow(&mut self, lines: Vec<String>) -> Vec<String> {
        self.overflowed = true;
        self.buf = Vec::new();
        lines
    }

    /// The unterminated last line, if any, at the end of the stream.
    pub fn finish(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let line = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        Some(line)
    }
}

/// A payload as (content, thinking, finish reason). `[DONE]` is a finish with
/// an empty reason; a chunk without choices (the usage chunk) is `None`.
pub fn oai_chunk_to_content(payload: &str) -> Option<(String, Option<String>, Option<String>)> {
    if payload == "[DONE]" {
        return Some((String::new(), None, Some(String::new())));
    }
    let chunk = serde_json::from_str::<OAIChunk>(payload).ok()?;
    let choice = chunk.choices.first()?;
    let content = choice.delta.content.as_deref().unwrap_or("").to_string();
    let thinking = choice
        .delta
        .reasoning_content
        .clone()
        .or_else(|| choice.delta.reasoning.clone())
        .or_else(|| choice.delta.thinking.clone())
        .filter(|s| !s.is_empty());
    let finish = choice
        .finish_reason
        .clone()
        .filter(|r| !r.is_empty() && r != "null");
    Some((content, thinking, finish))
}

/// Splits raw `<think>...</think>` or gpt-oss harmony channel tokens out of
/// `content` for a backend that does not send them as `reasoning_content` or
/// `thinking`. One per streamed reply, fed every chunk's `content` in order.
pub enum RawContentExtractor {
    /// Not enough content yet to tell which, if any; it is held until it is.
    /// A lone `"<"` is a prefix of every candidate tag.
    Undetermined(String),
    /// The backend sent structured thinking: raw content is never scanned,
    /// whatever tag-like text it holds.
    Passthrough,
    Harmony(Box<crate::harmony::HarmonyMessageHandler>),
    PlainThink(Box<crate::thinking::Parser>),
}

/// The tags [`RawContentExtractor::Undetermined`] waits to tell apart: harmony's
/// two stream starts and a plain `<think>`.
pub const CANDIDATE_TAGS: [&str; 3] = ["<|start|>", "<|channel|>", "<think>"];

impl Default for RawContentExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl RawContentExtractor {
    pub fn new() -> Self {
        RawContentExtractor::Undetermined(String::new())
    }

    /// Returns the (content, thinking) to actually emit for this chunk,
    /// given what the backend itself already reported.
    pub fn process(
        &mut self,
        content: String,
        backend_thinking: Option<String>,
    ) -> (String, Option<String>) {
        if backend_thinking.is_some() {
            // What `Undetermined` held must still reach the client.
            let buffered = self.flush();
            *self = RawContentExtractor::Passthrough;
            return (buffered + &content, backend_thinking);
        }
        match self {
            RawContentExtractor::Passthrough => (content, None),
            RawContentExtractor::Harmony(h) => {
                let (c, t, tool) = h.add_content(&content);
                (c, non_empty_thinking(t, tool))
            }
            RawContentExtractor::PlainThink(p) => {
                let (t, c) = p.add_content(&content);
                (c, (!t.is_empty()).then_some(t))
            }
            RawContentExtractor::Undetermined(buf) => {
                buf.push_str(&content);
                let trimmed = buf.trim_start();
                if trimmed.is_empty()
                    || CANDIDATE_TAGS
                        .iter()
                        .any(|tag| tag.starts_with(trimmed) && trimmed.len() < tag.len())
                {
                    // Whitespace, or a prefix of a candidate tag: keep holding.
                    return (String::new(), None);
                }
                let buffered = std::mem::take(buf);
                let trimmed_starts_with = |tag: &str| buffered.trim_start().starts_with(tag);
                if trimmed_starts_with("<|start|>") || trimmed_starts_with("<|channel|>") {
                    let mut h = crate::harmony::HarmonyMessageHandler::new();
                    // The chat template sent `<|start|>assistant` in the prompt, so a
                    // stream can begin at `<|channel|>`; the parser needs the start.
                    if trimmed_starts_with("<|channel|>") {
                        h.parser.add_implicit_start();
                    }
                    let (c, t, tool) = h.add_content(&buffered);
                    let thinking = non_empty_thinking(t, tool);
                    *self = RawContentExtractor::Harmony(Box::new(h));
                    (c, thinking)
                } else {
                    let mut p = crate::thinking::Parser::new("<think>", "</think>");
                    let (t, c) = p.add_content(&buffered);
                    *self = RawContentExtractor::PlainThink(Box::new(p));
                    (c, (!t.is_empty()).then_some(t))
                }
            }
        }
    }

    /// What `Undetermined` still holds, at the end of the stream, so a reply
    /// that ends on a lone `"<"` is not dropped. Nothing for the other variants.
    pub fn flush(&mut self) -> String {
        match self {
            RawContentExtractor::Undetermined(buf) => std::mem::take(buf),
            _ => String::new(),
        }
    }
}

/// A harmony tool-call channel's raw text joined to the thinking: this
/// fallback has no tool-call path, and raw JSON is better hidden than shown.
pub fn non_empty_thinking(thinking: String, tool: String) -> Option<String> {
    let combined = thinking + &tool;
    (!combined.is_empty()).then_some(combined)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line over the limit stops the buffer, whether it arrives whole or
    /// in pieces, and lines before it are still returned.
    #[test]
    fn a_line_buffer_with_a_limit_stops_at_the_first_long_line() {
        let mut lines = LineBuffer::with_limit(8);
        assert_eq!(lines.push(b"abc\nde"), ["abc"]);
        assert_eq!(lines.push(b"f\n"), ["def"]);
        assert!(!lines.overflowed());
        assert_eq!(lines.push(b"short\n123456789\nafter\n"), ["short"]);
        assert!(lines.overflowed());
        assert!(lines.push(b"more\n").is_empty());

        let mut lines = LineBuffer::new();
        assert_eq!(lines.push(b"a\rb\r"), ["a", "b"]);
        assert_eq!(lines.push(b"\nc\r\rd\r\n"), ["c", "", "d"]);
        assert_eq!(lines.push(b"e\r"), ["e"]);
        assert_eq!(lines.push(b"f\n"), ["f"]);

        let mut lines = LineBuffer::with_limit(8);
        for piece in b"123456789".chunks(2) {
            lines.push(piece);
        }
        assert!(lines.overflowed(), "a partial line over the limit");

        let mut lines = LineBuffer::with_limit(8);
        assert_eq!(
            lines.push(b"12345678\n"),
            ["12345678"],
            "the limit itself is allowed"
        );
        assert!(!lines.overflowed());
        let mut unbounded = LineBuffer::new();
        assert_eq!(
            unbounded.push("x".repeat(1 << 20).as_bytes()),
            Vec::<String>::new()
        );
        assert!(!unbounded.overflowed());
    }

    #[test]
    fn oai_chunk_to_content_ported_ollama_stream_decoding_cases() {
        // Plain content token, stream not finished.
        assert_eq!(
            oai_chunk_to_content(
                r#"{"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#
            ),
            Some(("hi".into(), None, None))
        );
        // A finish_reason is carried through.
        assert_eq!(
            oai_chunk_to_content(
                r#"{"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}"#
            ),
            Some((String::new(), None, Some("stop".into())))
        );
        // The [DONE] sentinel is a finish with no reason.
        assert_eq!(
            oai_chunk_to_content("[DONE]"),
            Some((String::new(), None, Some(String::new())))
        );
        // Every reasoning field spelling surfaces as thinking: llama-server's
        // "reasoning_content" (Homebrew) and "thinking" (git), vLLM's "reasoning".
        for field in ["reasoning_content", "reasoning", "thinking"] {
            assert_eq!(
                oai_chunk_to_content(&format!(
                    r#"{{"choices":[{{"delta":{{"{field}":"hmm"}},"finish_reason":null}}]}}"#
                )),
                Some((String::new(), Some("hmm".into()), None))
            );
        }
        // An empty reasoning string is filtered out rather than surfaced.
        assert_eq!(
            oai_chunk_to_content(
                r#"{"choices":[{"delta":{"content":"x","reasoning_content":""},"finish_reason":null}]}"#
            ),
            Some(("x".into(), None, None))
        );
        // Malformed JSON and an empty choices array are skipped, not fatal.
        assert_eq!(oai_chunk_to_content("not json"), None);
        assert_eq!(oai_chunk_to_content(r#"{"choices":[]}"#), None);
    }

    #[test]
    fn raw_content_extractor_passes_plain_content_through_untouched() {
        let mut ext = RawContentExtractor::new();
        assert_eq!(
            ext.process("hello there".into(), None),
            ("hello there".into(), None)
        );
        assert_eq!(
            ext.process(" friend".into(), None),
            (" friend".into(), None)
        );
    }

    /// Once a backend has ever supplied structured `thinking` on a
    /// stream, raw content must never be scanned again, even if it
    /// later happens to contain literal `<think>` text as part of a
    /// genuine reply (e.g. the model discussing the tag itself).
    #[test]
    fn raw_content_extractor_locks_into_passthrough_once_backend_thinking_seen() {
        let mut ext = RawContentExtractor::new();
        assert_eq!(
            ext.process(String::new(), Some("reasoning".into())),
            (String::new(), Some("reasoning".into()))
        );
        assert_eq!(
            ext.process("<think>literal text</think>".into(), None),
            ("<think>literal text</think>".into(), None)
        );
    }

    /// Regression test: a chunk still buffered in `Undetermined` (a
    /// strict prefix of a candidate tag, e.g. a lone `"<"`) must not be
    /// silently dropped when a *later* chunk turns out to carry
    /// backend-structured thinking instead, that transition previously
    /// overwrote `self` with `Passthrough` without ever draining it.
    #[test]
    fn raw_content_extractor_recovers_a_buffered_prefix_when_backend_thinking_appears_later() {
        let mut ext = RawContentExtractor::new();
        // "<" alone is a strict prefix of every candidate tag, so it's
        // held back rather than emitted.
        assert_eq!(ext.process("<".into(), None), (String::new(), None));
        // The backend now reports structured thinking on this chunk -
        // the buffered "<" must be prepended to this chunk's own content,
        // not lost.
        assert_eq!(
            ext.process("hello".into(), Some("reasoning".into())),
            ("<hello".into(), Some("reasoning".into()))
        );
        // Now locked into Passthrough: a later flush has nothing left to
        // recover.
        assert_eq!(ext.flush(), "");
    }

    #[test]
    fn raw_content_extractor_falls_back_to_plain_think_tags() {
        let mut ext = RawContentExtractor::new();
        let (c1, t1) = ext.process("<think>".into(), None);
        assert_eq!((c1, t1), (String::new(), None));
        let (c2, t2) = ext.process("hmm".into(), None);
        assert_eq!((c2, t2), (String::new(), Some("hmm".into())));
        let (c3, t3) = ext.process("</think>answer".into(), None);
        assert_eq!((c3, t3), ("answer".into(), None));
    }

    #[test]
    fn raw_content_extractor_falls_back_to_harmony_channels() {
        let mut ext = RawContentExtractor::new();
        let (content, thinking) = ext.process(
            "<|start|>assistant<|channel|>analysis<|message|>thinking...<|end|>\
             <|start|>assistant<|channel|>final<|message|>the answer<|end|>"
                .into(),
            None,
        );
        assert_eq!(content, "the answer");
        assert_eq!(thinking, Some("thinking...".into()));
    }

    #[test]
    fn raw_content_extractor_leaves_content_without_any_tag_untouched() {
        let mut ext = RawContentExtractor::new();
        let (content, thinking) = ext.process("just a normal reply".into(), None);
        assert_eq!(content, "just a normal reply");
        assert_eq!(thinking, None);
    }

    /// Regression test: a real streamed response hands this one token (or
    /// even one byte) at a time, the very first chunk of a harmony
    /// stream is never the whole `"<|channel|>..."` string at once, just
    /// its first byte, which is also a valid prefix of `<|start|>` and
    /// `<think>`. `Undetermined` must buffer across calls instead of
    /// deciding (wrongly, into `PlainThink`) from that first ambiguous
    /// byte alone.
    #[test]
    fn raw_content_extractor_buffers_across_calls_to_classify_a_token_split_harmony_stream() {
        let mut ext = RawContentExtractor::new();
        let whole = "<|start|>assistant<|channel|>analysis<|message|>thinking...<|end|>\
             <|start|>assistant<|channel|>final<|message|>the answer<|end|>";
        let mut content = String::new();
        let mut thinking = String::new();
        for ch in whole.chars() {
            let mut buf = [0u8; 4];
            let (c, t) = ext.process(ch.encode_utf8(&mut buf).to_string(), None);
            content.push_str(&c);
            if let Some(t) = t {
                thinking.push_str(&t);
            }
        }
        assert_eq!(content, "the answer");
        assert_eq!(thinking, "thinking...");
    }

    /// Regression test: llama-server's own chat template already emits
    /// the assistant's `<|start|>assistant` preamble as part of the
    /// *prompt*, so a real raw completion stream for a gpt-oss
    /// model routinely starts directly at `<|channel|>`, never repeating
    /// `<|start|>` itself. Without priming the harmony parser via
    /// `add_implicit_start` for exactly this case, `HarmonyParser` would
    /// sit in `LookingForMessageStart` forever and never emit anything.
    #[test]
    fn raw_content_extractor_primes_harmony_when_a_stream_starts_mid_message() {
        let mut ext = RawContentExtractor::new();
        let (content, thinking) = ext.process(
            "<|channel|>analysis<|message|>thinking...<|end|>\
             <|start|>assistant<|channel|>final<|message|>the answer<|end|>"
                .into(),
            None,
        );
        assert_eq!(content, "the answer");
        assert_eq!(thinking, Some("thinking...".into()));
    }

    /// Regression test: a reply that ends while `Undetermined` is still
    /// holding back a strict prefix of a candidate tag (here, the whole
    /// reply is just a lone `"<"`) must not silently lose that text -
    /// `flush` (called by `stream_ollama` on its `done` chunk) drains it.
    #[test]
    fn raw_content_extractor_flush_recovers_a_buffered_prefix_at_stream_end() {
        let mut ext = RawContentExtractor::new();
        let (content, thinking) = ext.process("<".into(), None);
        assert_eq!(content, "");
        assert_eq!(thinking, None);
        assert_eq!(ext.flush(), "<");
        // Idempotent: a second flush (mirroring the two `done` chunks a
        // real stream can produce) must not resurrect it.
        assert_eq!(ext.flush(), "");
    }

    /// `flush` is a no-op once a mode has been decided, that buffering
    /// is `thinking::Parser`/`harmony::HarmonyMessageHandler`'s own
    /// internal concern (see `RawContentExtractor::flush`'s own doc
    /// comment on why this mirrors real Ollama's own, identical
    /// limitation rather than a new gap).
    #[test]
    fn raw_content_extractor_flush_is_a_no_op_once_a_mode_is_decided() {
        let mut ext = RawContentExtractor::new();
        ext.process("just a normal reply".into(), None);
        assert_eq!(ext.flush(), "");

        let mut ext = RawContentExtractor::new();
        ext.process(String::new(), Some("reasoning".into()));
        assert_eq!(ext.flush(), "");
    }
}
