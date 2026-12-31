//! Classification of client-facing generated content in a server-sent event
//! stream, for time-to-first-token metrics.
//!
//! An [`Observer`] sees the bytes sent to a client, after any translation,
//! cut into chunks anywhere. It classifies which events carry generated
//! content: any generated output (reasoning, answer text, refusals, tool-call
//! arguments) fires the first-token milestone, and answer text and refusals
//! alone fire the first-answer-token milestone. Each fires at most once per
//! response.
//!
//! It holds at most one partial line and one event under assembly, keeps no
//! content once an event is classified, and stops parsing once both
//! milestones fired or the response's terminal event arrived, so a stream
//! that never carries answer text is not parsed to its end. A malformed or
//! oversized payload ends observation for the response, and the milestones
//! already observed stand. The observer only reads: the bytes are the
//! caller's to send on unchanged.
//!
//! ```
//! use llmman::wire::milestones::Observer;
//! use llmman::wire::Dialect;
//!
//! let mut observer = Observer::new(Dialect::OpenAi, 1 << 20).unwrap();
//! let seen = observer.observe(b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n");
//! assert!(seen.milestones.token && !seen.milestones.answer);
//! let seen = observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n");
//! assert!(!seen.milestones.token && seen.milestones.answer, "only what is new fires");
//! ```

use serde_json::Value;

use super::sse::{data_payload, LineBuffer};
use super::Dialect;
use crate::usage::is_responses_end;

/// Which first-output milestones one observed chunk fired. A payload that
/// first carries both reasoning and answer text fires both.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Milestone {
    /// Any generated output: reasoning, answer text, a refusal or tool-call
    /// arguments.
    pub token: bool,
    /// Answer text or a refusal.
    pub answer: bool,
}

impl std::ops::BitOr for Milestone {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self {
            token: self.token | rhs.token,
            answer: self.answer | rhs.answer,
        }
    }
}

impl std::ops::BitOrAssign for Milestone {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// What one observed chunk carried.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Observation {
    /// The milestones this chunk fired. Each fires at most once per
    /// response, so a later chunk with more of the same content fires
    /// nothing.
    pub milestones: Milestone,
    /// Set on the chunk that ended observation before the response did. The
    /// milestones already observed stand.
    pub ended: Option<ObservationEnd>,
}

/// Why observation of a stream ended before the response did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObservationEnd {
    /// The response carried a payload that is not JSON.
    Malformed,
    /// A line, or the data of one event, was longer than the limit given to
    /// the [`Observer`]. A healthy stream can exceed it, so it is not a fault
    /// of the response.
    Limit,
}

/// The shapes of event the observer classifies: a [`Dialect`]'s, and the
/// legacy Completions stream and llama-server's `/infill`, which have none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Chat,
    Completions,
    Infill,
    Responses,
    Messages,
}

/// The most of a chunk handed to the line buffer at once.
const SLICE_BYTES: usize = 8 << 10;

/// Observes one streamed response's client-facing events, as bytes in
/// chunks. One per response; see the [module](self).
#[derive(Debug)]
pub struct Observer {
    shape: Shape,
    lines: LineBuffer,
    limit: usize,
    /// One event under assembly: its `data:` payloads, joined. A dispatched
    /// event is dropped as soon as it is classified.
    event: String,
    token: bool,
    answer: bool,
    ended: Option<ObservationEnd>,
    /// The response's terminal event arrived: nothing further is classified,
    /// even when a milestone is still unobserved.
    terminal: bool,
    /// The next line is the stream's first, which may open with a BOM.
    first_line: bool,
}

impl Observer {
    /// An observer for a client reading `dialect`'s event stream, holding no
    /// line longer than `max_line_bytes` (its field name counted, its line
    /// ending not) and no more event data than that. `None` for a dialect
    /// that is not server-sent events with classifiable content (Ollama's
    /// NDJSON, Gemini). [`Dialect::OpenAi`] is chat completions; the legacy
    /// Completions stream has [`Observer::completions`].
    pub fn new(dialect: Dialect, max_line_bytes: usize) -> Option<Self> {
        let shape = match dialect {
            Dialect::OpenAi => Shape::Chat,
            Dialect::Responses => Shape::Responses,
            Dialect::Anthropic => Shape::Messages,
            Dialect::Ollama | Dialect::Gemini => return None,
        };
        Some(Self::of(shape, max_line_bytes))
    }

    /// An observer for the legacy OpenAI Completions stream
    /// (`choices[].text`), under the same bound as [`Observer::new`].
    pub fn completions(max_line_bytes: usize) -> Self {
        Self::of(Shape::Completions, max_line_bytes)
    }

    /// An observer for llama-server's native `/infill` stream (a top-level
    /// `content`, ended by `stop: true`), under the same bound as
    /// [`Observer::new`].
    pub fn infill(max_line_bytes: usize) -> Self {
        Self::of(Shape::Infill, max_line_bytes)
    }

    fn of(shape: Shape, max_line_bytes: usize) -> Self {
        Self {
            shape,
            lines: LineBuffer::with_limit(max_line_bytes),
            limit: max_line_bytes,
            event: String::new(),
            token: false,
            answer: false,
            ended: None,
            terminal: false,
            first_line: true,
        }
    }

    /// Whether the first-token milestone has fired.
    pub fn token(&self) -> bool {
        self.token
    }

    /// Whether the first-answer-token milestone has fired.
    pub fn answer(&self) -> bool {
        self.answer
    }

    /// Why observation ended early, if it did.
    pub fn ended(&self) -> Option<ObservationEnd> {
        self.ended
    }

    /// Feeds one chunk of the stream, split anywhere. Returns the milestones
    /// it fired and, on the chunk that ended it, why observation ended. After
    /// both milestones, the terminal event or an end, a chunk is not read.
    ///
    /// An event still open when the stream closes (no blank line after it)
    /// is never classified, as a server-sent event client would discard it.
    pub fn observe(&mut self, chunk: &[u8]) -> Observation {
        let mut observation = Observation::default();
        if self.stopped() {
            return observation;
        }
        // Bounded slices keep the lines materialized at once small.
        'slices: for slice in chunk.chunks(SLICE_BYTES) {
            for line in self.lines.push(slice) {
                if !self.line(&line, &mut observation.milestones) {
                    break 'slices;
                }
            }
            if self.lines.overflowed() {
                self.end(ObservationEnd::Limit);
                break;
            }
        }
        if self.stopped() {
            self.lines = LineBuffer::new();
        }
        observation.ended = self.ended;
        observation
    }

    /// Nothing left to observe: both milestones seen, or the response ended.
    fn done(&self) -> bool {
        self.terminal || (self.token && self.answer)
    }

    /// Feeding stops here: observation ended, or there is nothing left.
    fn stopped(&self) -> bool {
        self.ended.is_some() || self.done()
    }

    /// Ends observation for `reason`: what was observed stands, and nothing
    /// further is classified. The first reason wins, so an earlier malformed
    /// payload is not hidden by a bound met later in the same chunk.
    fn end(&mut self, reason: ObservationEnd) {
        if self.ended.is_none() {
            self.ended = Some(reason);
        }
        self.event = String::new();
    }

    /// One complete line, without its terminator; returns whether feeding
    /// continues.
    fn line(&mut self, line: &str, fired: &mut Milestone) -> bool {
        let line = if std::mem::take(&mut self.first_line) {
            line.strip_prefix('\u{feff}').unwrap_or(line)
        } else {
            line
        };
        if line.is_empty() {
            self.dispatch(fired);
            return !self.stopped();
        }
        let Some(payload) = data_payload(line) else {
            return true;
        };
        let payload = payload.trim_ascii_start();
        if payload.is_empty() {
            return true;
        }
        // An event's data lines are joined with newlines.
        if self.event.len() + payload.len() + usize::from(!self.event.is_empty()) > self.limit {
            self.end(ObservationEnd::Limit);
            return false;
        }
        if !self.event.is_empty() {
            self.event.push('\n');
        }
        self.event.push_str(payload);
        true
    }

    /// Classifies the event under assembly, if it carries data. Only the
    /// move from unseen to seen fires a milestone, so a second reasoning
    /// chunk records nothing new.
    fn dispatch(&mut self, fired: &mut Milestone) {
        let event = std::mem::take(&mut self.event);
        if event.is_empty() {
            return;
        }
        if event == "[DONE]" {
            self.terminal = true;
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(&event) else {
            self.end(ObservationEnd::Malformed);
            return;
        };
        let payload = self.classify(&value);
        fired.token |= !self.token && payload.milestones.token;
        fired.answer |= !self.answer && payload.milestones.answer;
        self.token |= payload.milestones.token;
        self.answer |= payload.milestones.answer;
        self.terminal |= payload.terminal;
    }

    /// Which milestones one payload carries, and whether it ends the
    /// response. Only nonempty strings count: role announcements, empty
    /// deltas, usage-only events and completion markers generate nothing.
    fn classify(&self, value: &Value) -> Payload {
        let mut payload = Payload::default();
        let marks = &mut payload.milestones;
        match self.shape {
            Shape::Chat => {
                let choices = value.get("choices").and_then(Value::as_array);
                for choice in choices.into_iter().flatten() {
                    let delta = choice.get("delta");
                    if text(delta, "reasoning_content").is_some()
                        || text(delta, "reasoning").is_some()
                        || text(delta, "thinking").is_some()
                        || has_tool_arguments(choice)
                    {
                        marks.token = true;
                    }
                    // Answer text and a refusal are both generated output the
                    // client reads as the answer.
                    if text(delta, "content").is_some() || text(delta, "refusal").is_some() {
                        marks.token = true;
                        marks.answer = true;
                    }
                    // A finish reason ends one choice, not the reply: with
                    // several choices a later one may still send text, so
                    // only `[DONE]` ends a chat reply.
                }
            }
            Shape::Completions => {
                let choices = value.get("choices").and_then(Value::as_array);
                for choice in choices.into_iter().flatten() {
                    if text(Some(choice), "text").is_some() {
                        marks.token = true;
                        marks.answer = true;
                    }
                }
            }
            Shape::Infill => {
                if text(Some(value), "content").is_some() {
                    marks.token = true;
                    marks.answer = true;
                }
                payload.terminal = value.get("stop").and_then(Value::as_bool) == Some(true);
            }
            Shape::Responses => {
                payload.terminal = event_type(value).is_some_and(is_responses_end);
                match event_type(value) {
                    Some("response.output_text.delta" | "response.refusal.delta") => {
                        marks.answer = delta_text(value).is_some();
                        marks.token = marks.answer;
                    }
                    Some(
                        "response.reasoning_text.delta"
                        | "response.reasoning_summary_text.delta"
                        | "response.function_call_arguments.delta"
                        | "response.custom_tool_call_input.delta",
                    ) => marks.token = delta_text(value).is_some(),
                    // Complete content, for a reply whose deltas carried none.
                    Some("response.output_text.done") => {
                        marks.answer = text(Some(value), "text").is_some();
                        marks.token = marks.answer;
                    }
                    Some("response.refusal.done") => {
                        marks.answer = text(Some(value), "refusal").is_some();
                        marks.token = marks.answer;
                    }
                    Some(
                        "response.reasoning_text.done" | "response.reasoning_summary_text.done",
                    ) => marks.token = text(Some(value), "text").is_some(),
                    Some("response.function_call_arguments.done") => {
                        marks.token = text(Some(value), "arguments").is_some();
                    }
                    Some("response.custom_tool_call_input.done") => {
                        marks.token = text(Some(value), "input").is_some();
                    }
                    _ => {}
                }
            }
            Shape::Messages => {
                payload.terminal = event_type(value) == Some("message_stop");
                match event_type(value) {
                    // A block may open with text or thinking already in it,
                    // and no delta may follow.
                    Some("content_block_start") => {
                        let block = value.get("content_block");
                        if text(block, "thinking").is_some() {
                            marks.token = true;
                        }
                        if text(block, "text").is_some() {
                            marks.answer = true;
                            marks.token = true;
                        }
                    }
                    Some("content_block_delta") => {
                        let delta = value.get("delta");
                        match delta
                            .and_then(|delta| delta.get("type"))
                            .and_then(Value::as_str)
                        {
                            Some("text_delta") => {
                                marks.answer = text(delta, "text").is_some();
                                marks.token = marks.answer;
                            }
                            Some("thinking_delta") => {
                                marks.token = text(delta, "thinking").is_some();
                            }
                            Some("input_json_delta") => {
                                marks.token = text(delta, "partial_json").is_some();
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        payload
    }
}

/// What one event carried.
#[derive(Clone, Copy, Debug, Default)]
struct Payload {
    milestones: Milestone,
    /// Whether the event ends the response: the dialect's terminal event.
    terminal: bool,
}

/// The `type` of a named event.
fn event_type(value: &Value) -> Option<&str> {
    value.get("type").and_then(Value::as_str)
}

/// A nonempty string field of `value`. Whitespace alone counts as generated
/// text.
fn text<'a>(value: Option<&'a Value>, field: &str) -> Option<&'a str> {
    value
        .and_then(|value| value.get(field))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

/// Whether a chat delta carries tool-call arguments, in the `tool_calls`
/// array or the legacy `function_call` object.
fn has_tool_arguments(choice: &Value) -> bool {
    let delta = choice.get("delta");
    let in_array = delta
        .and_then(|delta| delta.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|calls| {
            calls
                .iter()
                .any(|call| text(call.get("function"), "arguments").is_some())
        });
    in_array
        || text(
            delta.and_then(|delta| delta.get("function_call")),
            "arguments",
        )
        .is_some()
}

/// A Responses delta event's text, when nonempty.
fn delta_text(value: &Value) -> Option<&str> {
    value
        .get("delta")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: usize = 4096;

    fn chat() -> Observer {
        Observer::new(Dialect::OpenAi, LIMIT).unwrap()
    }

    /// Feeds each payload as its own event, returning the milestones fired
    /// and the end reported, if it ended.
    fn observe_all(observer: &mut Observer, payloads: &[&str]) -> Observation {
        let mut total = Observation::default();
        for payload in payloads {
            let line = format!("data: {payload}\n\n");
            let observed = observer.observe(line.as_bytes());
            total.milestones |= observed.milestones;
            total.ended = total.ended.or(observed.ended);
        }
        total
    }

    const TOKEN: Milestone = Milestone {
        token: true,
        answer: false,
    };
    const BOTH: Milestone = Milestone {
        token: true,
        answer: true,
    };

    fn observer(shape: Shape) -> Observer {
        Observer::of(shape, LIMIT)
    }

    /// llama-server's `/infill` stream: its first nonempty top-level
    /// `content` is the first token, and `stop: true` ends it.
    #[test]
    fn an_infill_stream_fires_on_its_first_content_and_ends_on_stop() {
        let mut infill = Observer::infill(LIMIT);
        let seen = infill.observe(b"data: {\"content\":\"\",\"stop\":false}\n\n");
        assert_eq!(seen.milestones, Milestone::default());
        let seen = infill.observe(b"data: {\"content\":\"a + \",\"stop\":false}\n\n");
        assert_eq!(seen.milestones, BOTH);
        let mut ended = Observer::infill(LIMIT);
        let seen = ended.observe(b"data: {\"content\":\"\",\"stop\":true}\n\n");
        assert_eq!(seen.milestones, Milestone::default());
        assert!(ended.terminal);
    }

    /// Which payload carries which milestone, per dialect. A payload that
    /// first carries both reasoning and answer text fires both.
    #[test]
    fn each_dialect_classifies_its_generated_content() {
        use Shape::{Chat, Completions, Messages, Responses};
        for (shape, why, payloads, expected) in [
            (
                Chat,
                "a role announcement alone generates nothing",
                &[r#"{"choices":[{"delta":{"role":"assistant"}}]}"#][..],
                Milestone::default(),
            ),
            (
                Chat,
                "reasoning counts toward the first token, not the first answer",
                &[
                    r#"{"choices":[{"delta":{"reasoning_content":"th"}}]}"#,
                    r#"{"choices":[{"delta":{"reasoning_content":"ink"}}]}"#,
                ][..],
                TOKEN,
            ),
            (
                Chat,
                "the reasoning spelling of other servers counts as well",
                &[r#"{"choices":[{"delta":{"reasoning":"th"}}]}"#][..],
                TOKEN,
            ),
            (
                Chat,
                "answer text is generated output as well",
                &[r#"{"choices":[{"delta":{"content":"hi"}}]}"#][..],
                BOTH,
            ),
            (
                Chat,
                "reasoning and answer in one payload fire both",
                &[r#"{"choices":[{"delta":{"reasoning_content":"t","content":"h"}}]}"#][..],
                BOTH,
            ),
            (
                Chat,
                "whitespace content counts as generated text",
                &[r#"{"choices":[{"delta":{"content":" "}}]}"#][..],
                BOTH,
            ),
            (
                Chat,
                "tool arguments are generated output, not answer text",
                &[
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":""}}]}}]}"#,
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}"#,
                ][..],
                TOKEN,
            ),
            (
                Chat,
                "a tool call that only names the function generates nothing yet",
                &[
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":""}}]}}]}"#,
                ][..],
                Milestone::default(),
            ),
            (
                Chat,
                "a refusal is the answer the client reads",
                &[r#"{"choices":[{"delta":{"refusal":"I cannot help with that."}}]}"#][..],
                BOTH,
            ),
            (
                Chat,
                "empty deltas, empty content and a usage-only chunk generate nothing",
                &[
                    r#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
                    r#"{"choices":[{"delta":{}}]}"#,
                    r#"{"choices":[],"usage":{"prompt_tokens":1}}"#,
                    r#""[DONE]""#,
                ][..],
                Milestone::default(),
            ),
            (
                Completions,
                "legacy completions text is answer text",
                &[r#"{"choices":[{"text":"Once"}]}"#][..],
                BOTH,
            ),
            (
                Completions,
                "empty legacy text generates nothing",
                &[r#"{"choices":[{"text":""}]}"#][..],
                Milestone::default(),
            ),
            (
                Responses,
                "reasoning and answer deltas are classified apart",
                &[
                    r#"{"type":"response.created","response":{}}"#,
                    r#"{"type":"response.reasoning_text.delta","delta":"thinking"}"#,
                    r#"{"type":"response.output_text.delta","delta":"answer"}"#,
                ][..],
                BOTH,
            ),
            (
                Responses,
                "a reasoning summary is reasoning",
                &[r#"{"type":"response.reasoning_summary_text.delta","delta":"so"}"#][..],
                TOKEN,
            ),
            (
                Responses,
                "an empty delta generates nothing",
                &[r#"{"type":"response.output_text.delta","delta":""}"#][..],
                Milestone::default(),
            ),
            (
                Responses,
                "complete text counts when no delta carried it",
                &[r#"{"type":"response.output_text.done","text":"All of it"}"#][..],
                BOTH,
            ),
            (
                Responses,
                "function arguments are generated output, not answer text",
                &[r#"{"type":"response.function_call_arguments.delta","delta":"{\"x\":"}"#][..],
                TOKEN,
            ),
            (
                Responses,
                "custom tool input is generated output, not answer text",
                &[r#"{"type":"response.custom_tool_call_input.delta","delta":"hello"}"#][..],
                TOKEN,
            ),
            (
                Responses,
                "a refusal delta is the answer the client reads",
                &[r#"{"type":"response.refusal.delta","delta":"I cannot"}"#][..],
                BOTH,
            ),
            (
                Responses,
                "a complete refusal counts when no delta carried it",
                &[r#"{"type":"response.refusal.done","refusal":"I cannot help"}"#][..],
                BOTH,
            ),
            (
                Messages,
                "thinking and answer deltas are classified apart",
                &[
                    r#"{"type":"content_block_start","content_block":{"type":"text"}}"#,
                    r#"{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hm"}}"#,
                    r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}"#,
                ][..],
                BOTH,
            ),
            (
                Messages,
                "tool input is generated output, not answer text",
                &[
                    r#"{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}"#,
                ][..],
                TOKEN,
            ),
            (
                Messages,
                "a block that opens with text carries answer content at once",
                &[r#"{"type":"content_block_start","content_block":{"type":"text","text":"Hi"}}"#]
                    [..],
                BOTH,
            ),
            (
                Messages,
                "a block that opens with thinking carries generated output at once",
                &[
                    r#"{"type":"content_block_start","content_block":{"type":"thinking","thinking":"hm"}}"#,
                ][..],
                TOKEN,
            ),
            (
                Messages,
                "a message start and an empty block generate nothing",
                &[
                    r#"{"type":"message_start","message":{"role":"assistant","content":[]}}"#,
                    r#"{"type":"content_block_start","content_block":{"type":"text","text":""}}"#,
                    r#"{"type":"ping"}"#,
                ][..],
                Milestone::default(),
            ),
        ] {
            let mut observer = observer(shape);
            assert_eq!(
                observe_all(&mut observer, payloads).milestones,
                expected,
                "{why}"
            );
        }
    }

    /// Whole streams, one per dialect and kind of reply, with what each
    /// should fire.
    fn streams() -> Vec<(&'static str, Shape, String, Milestone)> {
        let chat = |delta: &str| format!("data: {{\"choices\":[{{\"delta\":{delta}}}]}}\n\n");
        let responses = |kind: &str, field: &str, text: &str| {
            format!("event: {kind}\ndata: {{\"type\":\"{kind}\",\"{field}\":\"{text}\"}}\n\n")
        };
        let messages = |kind: &str, delta: &str| {
            format!("event: {kind}\ndata: {{\"type\":\"{kind}\",\"delta\":{delta}}}\n\n")
        };
        let end = "data: [DONE]\n\n";
        vec![
            (
                "chat reasoning then answer",
                Shape::Chat,
                chat(r#"{"role":"assistant"}"#)
                    + &chat(r#"{"reasoning_content":"h\u00e9llo \ud83d\ude00"}"#)
                    + &chat(r#"{"content":"Hi"}"#)
                    + end,
                BOTH,
            ),
            (
                "chat reasoning only",
                Shape::Chat,
                chat(r#"{"reasoning_content":"thinking"}"#)
                    + "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                    + end,
                TOKEN,
            ),
            (
                "chat tool call only",
                Shape::Chat,
                chat(r#"{"tool_calls":[{"index":0,"function":{"name":"f","arguments":""}}]}"#)
                    + &chat(r#"{"tool_calls":[{"index":0,"function":{"arguments":"{\"a\":1}"}}]}"#)
                    + "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
                    + end,
                TOKEN,
            ),
            (
                "chat refusal",
                Shape::Chat,
                chat(r#"{"refusal":"No."}"#) + end,
                BOTH,
            ),
            (
                "completions text",
                Shape::Completions,
                "data: {\"choices\":[{\"text\":\"Once\"}]}\r\n\r\ndata: [DONE]\r\n\r\n".to_string(),
                BOTH,
            ),
            (
                "responses reasoning then answer",
                Shape::Responses,
                responses("response.created", "x", "")
                    + &responses("response.reasoning_summary_text.delta", "delta", "so")
                    + &responses("response.output_text.delta", "delta", "Hi")
                    + &responses("response.completed", "x", ""),
                BOTH,
            ),
            (
                "responses tool call only",
                Shape::Responses,
                responses("response.function_call_arguments.delta", "delta", "{}")
                    + &responses("response.completed", "x", ""),
                TOKEN,
            ),
            (
                "responses refusal",
                Shape::Responses,
                responses("response.refusal.delta", "delta", "No.")
                    + &responses("response.completed", "x", ""),
                BOTH,
            ),
            (
                "messages reasoning then answer",
                Shape::Messages,
                messages(
                    "content_block_delta",
                    r#"{"type":"thinking_delta","thinking":"hm"}"#,
                ) + &messages(
                    "content_block_delta",
                    r#"{"type":"text_delta","text":"Hi"}"#,
                ) + "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                BOTH,
            ),
            (
                "messages tool call only",
                Shape::Messages,
                messages(
                    "content_block_delta",
                    r#"{"type":"input_json_delta","partial_json":"{}"}"#,
                ) + "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                TOKEN,
            ),
        ]
    }

    /// Every byte split of a stream observes the same milestones, and a
    /// stream fed a byte at a time does as well.
    #[test]
    fn chunk_splits_never_change_the_milestones() {
        for (name, shape, stream, expected) in streams() {
            let bytes = stream.as_bytes();
            let mut whole = observer(shape);
            let once = whole.observe(bytes);
            assert_eq!(once.milestones, expected, "{name}");
            assert_eq!(once.ended, None, "{name}");
            assert_eq!((whole.token(), whole.answer()), (true, expected.answer));
            for split in 0..=bytes.len() {
                let mut observer = observer(shape);
                let mut fired = observer.observe(&bytes[..split]);
                let second = observer.observe(&bytes[split..]);
                fired.milestones |= second.milestones;
                fired.ended = fired.ended.or(second.ended);
                assert_eq!(fired, once, "{name}: split at {split}");
            }
            let mut observer = observer(shape);
            let mut fired = Observation::default();
            for byte in bytes {
                let seen = observer.observe(std::slice::from_ref(byte));
                fired.milestones |= seen.milestones;
                fired.ended = fired.ended.or(seen.ended);
            }
            assert_eq!(fired, once, "{name}: one byte at a time");
        }
    }

    #[test]
    fn only_sse_dialects_have_an_observer() {
        for dialect in [Dialect::OpenAi, Dialect::Responses, Dialect::Anthropic] {
            assert!(Observer::new(dialect, LIMIT).is_some(), "{dialect:?}");
        }
        for dialect in [Dialect::Ollama, Dialect::Gemini] {
            assert!(Observer::new(dialect, LIMIT).is_none(), "{dialect:?}");
        }
        assert_eq!(Observer::completions(LIMIT).shape, Shape::Completions);
    }

    #[test]
    fn a_line_over_the_limit_ends_observation_and_keeps_earlier_milestones() {
        let mut observer = Observer::new(Dialect::OpenAi, 64).unwrap();
        let reasoning = r#"{"choices":[{"delta":{"reasoning_content":"t"}}]}"#;
        assert!(observe_all(&mut observer, &[reasoning]).milestones.token);
        // The line arrives in two chunks, so its partial bytes pass the limit.
        let head = format!("data: {}", "x".repeat(65));
        let ended = observer.observe(head.as_bytes()).ended;
        let ended = ended.or(observer.observe(b"\n").ended);
        assert!(observer.token(), "earlier milestones are kept");
        assert_eq!(ended, Some(ObservationEnd::Limit), "a bound, not a fault");
        assert_eq!(observer.ended(), Some(ObservationEnd::Limit));
        let after = observe_all(
            &mut observer,
            &[r#"{"choices":[{"delta":{"content":"hi"}}]}"#],
        );
        assert_eq!(after, Observation::default(), "observation ended");
        assert!(!observer.answer());
    }

    #[test]
    fn a_whole_line_over_the_limit_ends_observation() {
        let mut observer = Observer::new(Dialect::OpenAi, 64).unwrap();
        let huge = format!("data: {}\n\n", "x".repeat(65));
        let observation = observer.observe(huge.as_bytes());
        assert_eq!(observation.ended, Some(ObservationEnd::Limit));
        assert_eq!(observation.milestones, Milestone::default());
    }

    /// The limit counts the event's data lines together: several lines that
    /// each fit but together do not end observation without buffering the
    /// total.
    #[test]
    fn the_event_bound_aggregates_its_data_lines() {
        let mut observer = Observer::new(Dialect::OpenAi, 64).unwrap();
        let line = format!("data: {}\n", "x".repeat(40));
        let mut ended = None;
        for _ in 0..3 {
            ended = ended.or(observer.observe(line.as_bytes()).ended);
        }
        assert_eq!(ended, Some(ObservationEnd::Limit));
        assert!(observer.event.is_empty(), "the event is dropped");
    }

    /// A line at exactly the limit, its `data: ` included, is read.
    #[test]
    fn a_line_at_the_limit_is_classified() {
        let payload = r#"{"choices":[{"delta":{"content":"hi"}}]}"#;
        let mut observer = Observer::new(Dialect::OpenAi, "data: ".len() + payload.len()).unwrap();
        let seen = observer.observe(format!("data: {payload}\n\n").as_bytes());
        assert_eq!((seen.milestones, seen.ended), (BOTH, None));
    }

    /// An event's `data:` lines join into one payload: JSON split across
    /// data lines still classifies.
    #[test]
    fn multiline_data_events_join_before_classification() {
        let mut observer = chat();
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\ndata: \"hi\"}}]}\n\n";
        assert_eq!(observer.observe(stream.as_bytes()).milestones, BOTH);
    }

    /// Other fields and comment lines never dispatch; only the blank line
    /// does, and a payload without a space after `data:` is read.
    #[test]
    fn event_and_comment_lines_do_not_dispatch() {
        let mut observer = chat();
        let stream = ": keep-alive\nevent: message\nid: 7\ndata:{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n";
        assert_eq!(
            observer.observe(stream.as_bytes()).milestones,
            Milestone::default()
        );
        assert_eq!(observer.observe(b"\n").milestones, BOTH);
    }

    #[test]
    fn an_event_never_closed_is_not_classified() {
        let mut observer = chat();
        let open = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n";
        assert_eq!(observer.observe(open.as_bytes()), Observation::default());
        assert!(!observer.token());
    }

    /// Only the move from unseen to seen fires: repeated reasoning across
    /// events records one milestone, and the answer does not re-fire the
    /// token milestone.
    #[test]
    fn milestones_fire_once_across_separate_events() {
        let mut observer = chat();
        let reasoning =
            |text| format!(r#"{{"choices":[{{"delta":{{"reasoning_content":"{text}"}}}}]}}"#);
        assert_eq!(
            observe_all(&mut observer, &[&reasoning("a")]).milestones,
            TOKEN
        );
        assert_eq!(
            observe_all(&mut observer, &[&reasoning("b")]).milestones,
            Milestone::default()
        );
        assert_eq!(
            observe_all(
                &mut observer,
                &[r#"{"choices":[{"delta":{"content":"hi"}}]}"#]
            )
            .milestones,
            Milestone {
                token: false,
                answer: true
            },
            "the answer fires only its own new milestone"
        );
    }

    /// With both milestones fired the observer stops reading, so what it
    /// holds stays empty.
    #[test]
    fn nothing_is_read_once_both_milestones_fired() {
        let mut observer = chat();
        observe_all(
            &mut observer,
            &[r#"{"choices":[{"delta":{"content":"hi"}}]}"#],
        );
        assert_eq!(
            observer.observe(b"data: {not json}\n\n"),
            Observation::default()
        );
        assert_eq!(observer.ended(), None, "later payloads are not even parsed");
    }

    /// The completion marker carries no content and ends the response, so
    /// nothing after it is classified.
    #[test]
    fn the_done_marker_ends_the_response() {
        let mut observer = chat();
        assert_eq!(
            observer.observe(b"data: [DONE]\n\n"),
            Observation::default()
        );
        assert_eq!(
            observe_all(
                &mut observer,
                &[r#"{"choices":[{"delta":{"content":"hi"}}]}"#]
            ),
            Observation::default(),
            "the response already ended"
        );
    }

    /// Each dialect stops at its own terminal event, so a stream that never
    /// carries answer text is not parsed to its end. The terminal event is no
    /// milestone and no observation end.
    #[test]
    fn each_dialect_stops_at_its_terminal_event() {
        use Shape::{Chat, Completions, Messages, Responses};
        for (shape, why, generated, terminal, later) in [
            (
                Chat,
                "[DONE] ends a chat reply",
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
                "[DONE]",
                r#"{"choices":[{"delta":{"content":"late"}}]}"#,
            ),
            (
                Completions,
                "so does the legacy dialect's",
                r#"{"choices":[{"text":"Once"}]}"#,
                "[DONE]",
                r#"{"choices":[{"text":"late"}]}"#,
            ),
            (
                Responses,
                "a completed response ends observation",
                r#"{"type":"response.reasoning_text.delta","delta":"thinking"}"#,
                r#"{"type":"response.completed","response":{}}"#,
                r#"{"type":"response.output_text.delta","delta":"late"}"#,
            ),
            (
                Responses,
                "so does one that fell short",
                r#"{"type":"response.reasoning_text.delta","delta":"thinking"}"#,
                r#"{"type":"response.incomplete","response":{}}"#,
                r#"{"type":"response.output_text.delta","delta":"late"}"#,
            ),
            (
                Responses,
                "and one that failed",
                r#"{"type":"response.reasoning_text.delta","delta":"thinking"}"#,
                r#"{"type":"response.failed","response":{}}"#,
                r#"{"type":"response.output_text.delta","delta":"late"}"#,
            ),
            (
                Messages,
                "message_stop ends observation",
                r#"{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
                r#"{"type":"message_stop"}"#,
                r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"late"}}"#,
            ),
        ] {
            let mut observer = observer(shape);
            assert!(
                observe_all(&mut observer, &[generated]).milestones.token,
                "{why}: the generated output is observed"
            );
            assert_eq!(
                observe_all(&mut observer, &[terminal]),
                Observation::default(),
                "{why}: the terminal event is no milestone and no end"
            );
            assert_eq!(
                observe_all(&mut observer, &[later]),
                Observation::default(),
                "{why}: nothing after the terminal event is classified"
            );
            // Only the legacy text is answer text already.
            assert_eq!(observer.answer(), shape == Completions, "{why}");
        }
    }

    /// A finish reason ends one choice, so a later choice's answer still
    /// fires, in both chat dialects.
    #[test]
    fn a_finished_choice_does_not_end_the_reply() {
        let mut chat = observer(Shape::Chat);
        let first = observe_all(
            &mut chat,
            &[
                r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"{}"}}]}}]}"#,
                r#"{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            ],
        );
        assert_eq!(first.milestones, TOKEN);
        let later = observe_all(
            &mut chat,
            &[r#"{"choices":[{"index":1,"delta":{"content":"Hi"}}]}"#],
        );
        assert!(later.milestones.answer);

        let mut completions = observer(Shape::Completions);
        observe_all(
            &mut completions,
            &[r#"{"choices":[{"index":0,"text":"","finish_reason":"stop"}]}"#],
        );
        let later = observe_all(
            &mut completions,
            &[r#"{"choices":[{"index":1,"text":"Hi"}]}"#],
        );
        assert_eq!(later.milestones, BOTH);
    }

    /// Thinking and the legacy `function_call` are generated output too.
    #[test]
    fn thinking_and_legacy_function_call_arguments_fire_the_token() {
        for delta in [
            r#"{"thinking":"hm"}"#,
            r#"{"function_call":{"arguments":"{}"}}"#,
        ] {
            let mut observer = chat();
            let seen = observe_all(
                &mut observer,
                &[&format!(r#"{{"choices":[{{"delta":{delta}}}]}}"#)],
            );
            assert_eq!(seen.milestones, TOKEN, "{delta}");
        }
        let mut observer = chat();
        let seen = observe_all(
            &mut observer,
            &[r#"{"choices":[{"delta":{"function_call":{"name":"f","arguments":""}}}]}"#],
        );
        assert_eq!(seen.milestones, Milestone::default(), "a name alone");
    }

    /// An oversized line after both milestones, in the same chunk, is not a
    /// failure of the observation.
    #[test]
    fn an_overflow_after_both_milestones_is_not_reported() {
        let mut observer = Observer::new(Dialect::OpenAi, 64).unwrap();
        let mut chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n".to_vec();
        chunk.extend(std::iter::repeat_n(b'x', 100));
        chunk.push(b'\n');
        let seen = observer.observe(&chunk);
        assert_eq!(seen.milestones, BOTH);
        assert_eq!(seen.ended, None);
    }

    #[test]
    fn lone_cr_framing_and_a_leading_bom_are_read() {
        let event = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}";
        for stream in [format!("{event}\r\r"), format!("\u{feff}{event}\n\n")] {
            for cut in 0..stream.len() {
                if !stream.is_char_boundary(cut) && cut > 3 {
                    continue;
                }
                let mut observer = chat();
                let bytes = stream.as_bytes();
                let first = observer.observe(&bytes[..cut]);
                let second = observer.observe(&bytes[cut..]);
                assert_eq!(
                    first.milestones | second.milestones,
                    BOTH,
                    "{stream:?} at {cut}"
                );
            }
        }
    }

    #[test]
    fn responses_done_events_with_complete_output_fire_the_token() {
        for (kind, field) in [
            ("response.reasoning_text.done", "text"),
            ("response.reasoning_summary_text.done", "text"),
            ("response.function_call_arguments.done", "arguments"),
            ("response.custom_tool_call_input.done", "input"),
        ] {
            let mut observer = Observer::new(Dialect::Responses, LIMIT).unwrap();
            let seen = observer
                .observe(format!("data: {{\"type\":\"{kind}\",\"{field}\":\"x\"}}\n\n").as_bytes());
            assert!(seen.milestones.token && !seen.milestones.answer, "{kind}");
        }
    }

    /// The line ending does not count toward the limit, CR included.
    #[test]
    fn a_crlf_line_at_the_limit_fits() {
        let line = r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#;
        for pieces in [
            vec![format!("{line}\r\n\r\n")],
            vec![format!("{line}\r"), "\n\r\n".into()],
        ] {
            let mut observer = Observer::new(Dialect::OpenAi, line.len()).unwrap();
            let mut seen = Observation::default();
            for piece in &pieces {
                let observed = observer.observe(piece.as_bytes());
                seen.milestones |= observed.milestones;
                seen.ended = seen.ended.or(observed.ended);
            }
            assert_eq!(seen.milestones, BOTH, "{pieces:?}");
            assert_eq!(seen.ended, None);
        }
    }

    /// A malformed payload ends observation: earlier milestones stand, later
    /// content is not classified, and the caller learns it ended.
    #[test]
    fn a_malformed_payload_ends_observation() {
        let mut observer = chat();
        assert_eq!(
            observe_all(
                &mut observer,
                &[r#"{"choices":[{"delta":{"reasoning_content":"a"}}]}"#]
            )
            .milestones,
            TOKEN
        );
        let ended = observer.observe(b"data: {not json}\n\n").ended;
        assert_eq!(ended, Some(ObservationEnd::Malformed));
        assert_eq!(
            observer.observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"),
            Observation::default()
        );
        assert!(observer.token());
        assert!(!observer.answer(), "prior milestones stand");
    }

    #[test]
    fn a_malformed_payload_ends_observation_in_every_dialect() {
        for dialect in [Dialect::OpenAi, Dialect::Responses, Dialect::Anthropic] {
            let mut observer = Observer::new(dialect, LIMIT).unwrap();
            for bad in ["data: {\"choices\":[\n\n", "data: not json at all\n\n"] {
                let mut observer = Observer::new(dialect, LIMIT).unwrap();
                let seen = observer.observe(bad.as_bytes());
                assert_eq!(seen.ended, Some(ObservationEnd::Malformed), "{dialect:?}");
                assert_eq!(seen.milestones, Milestone::default());
            }
            // A payload that is JSON but not an event generates nothing and
            // does not end observation.
            let seen = observer.observe(b"data: [1,2]\n\ndata: \"text\"\n\ndata: null\n\n");
            assert_eq!(seen, Observation::default(), "{dialect:?}");
            assert_eq!(observer.ended(), None);
        }
    }

    /// A malformed payload earlier in a chunk that later exceeds a bound is
    /// still reported as malformed: the bound is met after the fault.
    #[test]
    fn the_first_end_reason_wins_within_one_chunk() {
        let mut observer = Observer::new(Dialect::OpenAi, 64).unwrap();
        let chunk = format!("data: {{not json}}\n\ndata: {}\n\n", "x".repeat(65));
        assert_eq!(
            observer.observe(chunk.as_bytes()).ended,
            Some(ObservationEnd::Malformed)
        );
    }

    /// The end is reported on the chunk that caused it only.
    #[test]
    fn the_end_is_reported_on_one_chunk() {
        let mut observer = chat();
        assert_eq!(
            observer.observe(b"data: {x\n\n").ended,
            Some(ObservationEnd::Malformed)
        );
        assert_eq!(observer.observe(b"data: {x\n\n").ended, None);
        assert_eq!(observer.ended(), Some(ObservationEnd::Malformed));
    }

    #[test]
    fn a_milestone_combines_with_or() {
        let mut seen = TOKEN;
        seen |= Milestone {
            token: false,
            answer: true,
        };
        assert_eq!(seen, BOTH);
        assert_eq!(TOKEN | Milestone::default(), TOKEN);
    }
}
