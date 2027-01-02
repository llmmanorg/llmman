//! Puts the model name the client asked for into a provider's reply.
//!
//! A provider answers with its own name for a model, which is often not the
//! name the client knows. [`relabel_body`] rewrites a reply held whole and
//! [`Relabeler`] an event stream, as its bytes pass.
//!
//! # What is rewritten
//!
//! A string at one of three paths of the top-level object: `model` (chat
//! completions, Completions, Messages and Responses objects),
//! `message.model` (the `message_start` event of a Messages stream) and
//! `response.model` (the events of a Responses stream). Every occurrence of a
//! duplicated key counts. A missing field is not added, a value that is not a
//! string is left alone, and so is a `model` anywhere else.
//!
//! Only the bytes of that string change: whitespace, key order, number
//! spelling, escapes and unknown fields stay as they came, and a name that is
//! already right is not touched. Input that is not one valid JSON value
//! passes through unchanged.
//!
//! ```
//! use llmman::wire::relabel::{relabel_body, Relabeler};
//!
//! let body = bytes::Bytes::from_static(br#"{ "model": "vendor/m-0613", "n": 1.0 }"#);
//! assert_eq!(relabel_body(body, "m"), r#"{ "model": "m", "n": 1.0 }"#);
//!
//! let mut stream = Relabeler::new("m", 1 << 20);
//! let mut out = Vec::new();
//! // Chunks may be cut anywhere.
//! stream.push(b"data: {\"model\":\"vendor/m-", &mut out)?;
//! assert!(out.is_empty(), "a line is written once it is whole");
//! stream.push(b"0613\"}\n\ndata: [DONE]\n\n", &mut out)?;
//! stream.finish(&mut out)?;
//! assert_eq!(out, b"data: {\"model\":\"m\"}\n\ndata: [DONE]\n\n");
//! # Ok::<(), llmman::wire::relabel::RelabelError>(())
//! ```

use std::ops::Range;

use bytes::Bytes;

/// `body`, one JSON value, with the model name set to `model` (see the
/// [module](self)). When there is nothing to change the same `Bytes` come
/// back, not copied.
pub fn relabel_body(body: Bytes, model: &str) -> Bytes {
    let mut out = Vec::new();
    match Name::new(model).replace(&body, &mut out) {
        0 => body,
        copied => {
            out.extend_from_slice(&body[copied..]);
            out.into()
        }
    }
}

/// Why a [`Relabeler`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RelabelError {
    /// A line was longer than the bound given to [`Relabeler::new`].
    #[non_exhaustive]
    LineTooLong {
        /// That bound.
        max_line_bytes: usize,
    },
}

impl std::fmt::Display for RelabelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LineTooLong { max_line_bytes } => {
                write!(f, "a stream line is longer than {max_line_bytes} bytes")
            }
        }
    }
}

impl std::error::Error for RelabelError {}

/// Sets the model name in one server-sent event stream (see the
/// [module](self)). One per reply.
///
/// Lines end at LF, CRLF or a lone CR, and everything but the name is written
/// as it came: line endings, the optional space after `data:`, comments,
/// other fields, blank lines and `[DONE]`. A byte order mark before the first
/// line is kept and the line still read.
///
/// Each `data:` line is read on its own. JSON spread over several `data:`
/// lines of one event is not joined, so a name in it passes through, unless
/// one of those lines is a whole JSON object by itself.
#[derive(Clone, Debug)]
pub struct Relabeler {
    name: Name,
    max_line_bytes: usize,
    /// The unfinished line, never longer than `max_line_bytes`.
    held: Vec<u8>,
    /// The last byte read was a CR: an LF now belongs to it.
    after_cr: bool,
    /// The next line is the stream's first, which may open with a BOM.
    first_line: bool,
    failed: bool,
}

impl Relabeler {
    /// A rewriter to the name `model` that accepts no line longer than
    /// `max_line_bytes`: its field name counted, its line ending not. It
    /// holds no more than that of the stream.
    pub fn new(model: &str, max_line_bytes: usize) -> Self {
        Self {
            name: Name::new(model),
            max_line_bytes,
            held: Vec::new(),
            after_cr: false,
            first_line: true,
            failed: false,
        }
    }

    /// Reads the next chunk, cut anywhere, and appends to `out` every line it
    /// completed.
    ///
    /// # Errors
    ///
    /// On a line over the bound, whether or not its end was seen. The lines
    /// before it are in `out` and are to be sent on; nothing of it is. The
    /// stream stays failed: each later call returns the error and writes
    /// nothing.
    pub fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<(), RelabelError> {
        if self.failed {
            return Err(self.too_long());
        }
        // Room for one longer name, so an ordinary chunk allocates once. Taken
        // at the first line ending: an unfinished line needs none.
        let mut needed = self.held.len() + chunk.len() + self.name.json.len();
        let mut rest = chunk;
        while let Some(&first) = rest.first() {
            if std::mem::take(&mut self.after_cr) && first == b'\n' {
                out.reserve(std::mem::take(&mut needed));
                out.push(first);
                rest = &rest[1..];
                continue;
            }
            // `held` is within the bound, and a line may use all of it.
            let room = self.max_line_bytes - self.held.len();
            let window = &rest[..rest.len().min(room.saturating_add(1))];
            let Some(end) = find(window, |w| zero_bytes(w ^ LF) | zero_bytes(w ^ CR)) else {
                if rest.len() > room {
                    self.failed = true;
                    self.held = Vec::new();
                    return Err(self.too_long());
                }
                self.held.extend_from_slice(rest);
                break;
            };
            out.reserve(std::mem::take(&mut needed));
            if self.held.is_empty() {
                self.line(&rest[..end], out);
            } else {
                let mut line = std::mem::take(&mut self.held);
                line.extend_from_slice(&rest[..end]);
                self.line(&line, out);
                line.clear();
                self.held = line;
            }
            out.push(rest[end]);
            self.after_cr = rest[end] == b'\r';
            rest = &rest[end + 1..];
        }
        Ok(())
    }

    /// Ends the stream: appends to `out` the last line if it had no ending,
    /// rewritten like any other.
    ///
    /// # Errors
    ///
    /// If [`Relabeler::push`] failed before; nothing is written then.
    pub fn finish(mut self, out: &mut Vec<u8>) -> Result<(), RelabelError> {
        if self.failed {
            return Err(self.too_long());
        }
        let line = std::mem::take(&mut self.held);
        self.line(&line, out);
        Ok(())
    }

    fn too_long(&self) -> RelabelError {
        RelabelError::LineTooLong {
            max_line_bytes: self.max_line_bytes,
        }
    }

    /// Writes one line, its ending not included.
    fn line(&mut self, line: &[u8], out: &mut Vec<u8>) {
        let mut text = line;
        if std::mem::take(&mut self.first_line) {
            text = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
        }
        let Some(payload) = text.strip_prefix(b"data:") else {
            return out.extend_from_slice(line);
        };
        // The space after the colon is whitespace to JSON too.
        out.extend_from_slice(&line[..line.len() - payload.len()]);
        let copied = self.name.replace(payload, out);
        out.extend_from_slice(&payload[copied..]);
    }
}

/// The name to write, as it is and as a JSON string with its quotes.
#[derive(Clone, Debug)]
struct Name {
    plain: String,
    json: String,
}

impl Name {
    fn new(model: &str) -> Self {
        Self {
            plain: model.to_string(),
            json: serde_json::Value::from(model).to_string(),
        }
    }

    /// Writes `json` to `out` up to the end of the last name replaced and
    /// returns how much of `json` that covers: 0, with nothing written, if
    /// there is nothing to replace. The rest is the caller's to copy.
    fn replace(&self, json: &[u8], out: &mut Vec<u8>) -> usize {
        // Only an object has the fields: skip `[DONE]` and the like.
        if json.trim_ascii_start().first() != Some(&b'{') {
            return 0;
        }
        let start = out.len();
        let mut copied = 0;
        let valid = scan(json, |found| {
            let old = &json[found.clone()];
            if old != self.json.as_bytes() && !is_text(old, &self.plain) {
                out.extend_from_slice(&json[copied..found.start]);
                out.extend_from_slice(self.json.as_bytes());
                copied = found.end;
            }
        });
        if valid {
            return copied;
        }
        out.truncate(start);
        0
    }
}

/// Whether `json`, a valid JSON string with its quotes, spells `text`.
fn is_text(json: &[u8], text: &str) -> bool {
    if !json.contains(&b'\\') {
        return json.get(1..json.len() - 1) == Some(text.as_bytes());
    }
    serde_json::from_slice::<String>(json).is_ok_and(|s| s == text)
}

/// Whether `json` is exactly one valid JSON value (RFC 8259, UTF-8). Calls
/// `found` with the place, quotes included, of each string at a model path,
/// in order, before it is known whether the rest is valid.
///
/// Written out because a `serde_json` visitor allocates for nested values,
/// has a depth limit and refuses valid numbers and escapes it cannot hold.
fn scan(json: &[u8], found: impl FnMut(Range<usize>)) -> bool {
    Scanner { json, at: 0 }.document(found).is_some()
}

/// What the value after a key is.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Model,
    /// `message` or `response` of the top-level object.
    Reply,
    Other,
}

struct Scanner<'a> {
    json: &'a [u8],
    at: usize,
}

/// `None` from any of these means the input is not JSON.
impl Scanner<'_> {
    fn document(&mut self, mut found: impl FnMut(Range<usize>)) -> Option<()> {
        let mut open = Nesting::default();
        let mut field = Field::Other;
        // The object two levels deep is a `Reply`.
        let mut in_reply = false;
        loop {
            self.space();
            let start = self.at;
            match self.next()? {
                bracket @ (b'{' | b'[') => {
                    let object = bracket == b'{';
                    open.push(object);
                    if open.depth == 2 {
                        in_reply = object && field == Field::Reply;
                    }
                    self.space();
                    if self.peek() == Some(if object { b'}' } else { b']' }) {
                        self.at += 1;
                        open.pop();
                    } else {
                        field = self.field(&open, in_reply)?;
                        continue;
                    }
                }
                b'"' => {
                    self.string()?;
                    if field == Field::Model {
                        found(start..self.at);
                    }
                }
                b't' => self.literal(b"rue")?,
                b'f' => self.literal(b"alse")?,
                b'n' => self.literal(b"ull")?,
                first @ (b'-' | b'0'..=b'9') => self.number(first)?,
                _ => return None,
            }
            // A value ended, and with it perhaps what it is in.
            loop {
                self.space();
                if open.depth == 0 {
                    return (self.at == self.json.len()).then_some(());
                }
                match (self.next()?, open.in_object()) {
                    (b',', _) => break,
                    (b'}', true) | (b']', false) => open.pop(),
                    _ => return None,
                }
            }
            field = self.field(&open, in_reply)?;
        }
    }

    /// In an object, reads the next key and its colon.
    fn field(&mut self, open: &Nesting, in_reply: bool) -> Option<Field> {
        if !open.in_object() {
            return Some(Field::Other);
        }
        self.space();
        let start = self.at;
        if self.next()? != b'"' {
            return None;
        }
        self.string()?;
        let key = &self.json[start..self.at];
        let field = match open.depth {
            1 if is_text(key, "model") => Field::Model,
            1 if is_text(key, "message") || is_text(key, "response") => Field::Reply,
            2 if in_reply && is_text(key, "model") => Field::Model,
            _ => Field::Other,
        };
        self.space();
        (self.next()? == b':').then_some(field)
    }

    fn peek(&self) -> Option<u8> {
        self.json.get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.at += 1;
        Some(byte)
    }

    fn space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.at += 1;
        }
    }

    fn literal(&mut self, rest: &[u8]) -> Option<()> {
        let found = self.json[self.at..].starts_with(rest);
        self.at += rest.len();
        found.then_some(())
    }

    /// The rest of a string whose opening quote was read.
    fn string(&mut self) -> Option<()> {
        let start = self.at;
        let mut seen = 0;
        loop {
            self.at += find(&self.json[self.at..], |w| {
                seen |= w;
                zero_bytes(w ^ QUOTE) | zero_bytes(w ^ BACKSLASH) | control_bytes(w)
            })?;
            match self.next()? {
                b'"' => break,
                b'\\' => match self.next()? {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        let digits = self.json.get(self.at..self.at + 4)?;
                        if !digits.iter().all(u8::is_ascii_hexdigit) {
                            return None;
                        }
                        self.at += 4;
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        // `seen` may hold bytes past the end, which costs a check at most.
        if seen & HIGH != 0 {
            std::str::from_utf8(&self.json[start..self.at]).ok()?;
        }
        Some(())
    }

    /// The rest of a number that starts with `first`.
    fn number(&mut self, first: u8) -> Option<()> {
        let first = if first == b'-' { self.next()? } else { first };
        match first {
            b'0' => {}
            b'1'..=b'9' => {
                self.digits();
            }
            _ => return None,
        }
        if self.peek() == Some(b'.') {
            self.at += 1;
            self.digits().then_some(())?;
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.at += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.at += 1;
            }
            self.digits().then_some(())?;
        }
        Some(())
    }

    /// Skips digits; whether there were any.
    fn digits(&mut self) -> bool {
        let start = self.at;
        while let Some(b'0'..=b'9') = self.peek() {
            self.at += 1;
        }
        self.at > start
    }
}

/// The open arrays and objects, one bit each. Allocates past 64 levels only.
#[derive(Default)]
struct Nesting {
    depth: usize,
    /// The innermost levels, the last in the lowest bit: 1 for an object.
    bits: u64,
    /// Full words of the levels further out.
    outer: Vec<u64>,
}

impl Nesting {
    fn push(&mut self, object: bool) {
        if self.depth > 0 && self.depth.is_multiple_of(64) {
            self.outer.push(self.bits);
        }
        self.bits = self.bits << 1 | u64::from(object);
        self.depth += 1;
    }

    fn pop(&mut self) {
        self.depth -= 1;
        self.bits >>= 1;
        if self.depth > 0 && self.depth.is_multiple_of(64) {
            self.bits = self.outer.pop().unwrap_or_default();
        }
    }

    fn in_object(&self) -> bool {
        self.bits & 1 == 1
    }
}

const ONES: u64 = u64::MAX / 255;
const HIGH: u64 = ONES << 7;
const LF: u64 = ONES * b'\n' as u64;
const CR: u64 = ONES * b'\r' as u64;
const QUOTE: u64 = ONES * b'"' as u64;
const BACKSLASH: u64 = ONES * b'\\' as u64;

/// Marks the high bit of each zero byte. A byte above a marked one may be
/// marked wrongly; the lowest mark is exact.
fn zero_bytes(word: u64) -> u64 {
    word.wrapping_sub(ONES) & !word & HIGH
}

/// As [`zero_bytes`], for bytes under 0x20.
fn control_bytes(word: u64) -> u64 {
    word.wrapping_sub(ONES * 0x20) & !word & HIGH
}

/// The first byte `marks` marks, reading eight at a time.
fn find(bytes: &[u8], mut marks: impl FnMut(u64) -> u64) -> Option<usize> {
    let first = |marked: u64| (marked != 0).then(|| marked.trailing_zeros() as usize / 8);
    let (words, rest) = bytes.as_chunks::<8>();
    for (i, word) in words.iter().enumerate() {
        if let Some(offset) = first(marks(u64::from_le_bytes(*word))) {
            return Some(i * 8 + offset);
        }
    }
    // Padded with a byte no caller looks for.
    let mut word = [b'a'; 8];
    word[..rest.len()].copy_from_slice(rest);
    first(marks(u64::from_le_bytes(word))).map(|offset| words.len() * 8 + offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, value::RawValue, Value};

    const NEW: &str = "gemma4:latest";
    const OLD: &str = "/abs/path/to/model";

    fn body(json: &str) -> String {
        let out = relabel_body(Bytes::copy_from_slice(json.as_bytes()), NEW);
        String::from_utf8(out.into()).unwrap()
    }

    /// `input` in `chunks`, with what was written before an error.
    fn stream<'a>(
        chunks: impl IntoIterator<Item = &'a [u8]>,
        max_line_bytes: usize,
    ) -> (Vec<u8>, Result<(), RelabelError>) {
        let mut relabeler = Relabeler::new(NEW, max_line_bytes);
        let mut out = Vec::new();
        for chunk in chunks {
            if let Err(e) = relabeler.push(chunk, &mut out) {
                return (out, Err(e));
            }
        }
        let end = relabeler.finish(&mut out);
        (out, end)
    }

    fn whole(input: &str) -> String {
        let (out, end) = stream([input.as_bytes()], usize::MAX);
        end.unwrap();
        String::from_utf8(out).unwrap()
    }

    /// The same change made on a parsed value.
    fn reference(value: &mut Value, model: &str) {
        let set = |value: &mut Value| {
            if let Some(name @ Value::String(_)) = value.get_mut("model") {
                *name = model.into();
            }
        };
        set(value);
        for key in ["response", "message"] {
            if let Some(nested @ Value::Object(_)) = value.get_mut(key) {
                set(nested);
            }
        }
    }

    /// Xorshift: the same numbers on every run.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as usize % n
        }
    }

    // -- whole bodies -------------------------------------------------------

    #[test]
    fn a_body_gets_an_existing_model_field_overwritten_and_a_missing_one_left_alone() {
        assert_eq!(
            body(r#"{"model":"/abs/path/to/model","id":"x"}"#),
            r#"{"model":"gemma4:latest","id":"x"}"#
        );
        // A Responses event and a Messages event carry it nested.
        assert_eq!(
            body(r#"{"type":"response.created","response":{"model":"wire"}}"#),
            r#"{"type":"response.created","response":{"model":"gemma4:latest"}}"#
        );
        assert_eq!(
            body(r#"{"type":"message_start","message":{"id":"msg_1","model":"claude-x"}}"#),
            r#"{"type":"message_start","message":{"id":"msg_1","model":"gemma4:latest"}}"#
        );
        for same in [
            r#"{"id":"x"}"#,
            r#"{"id":"x","message":{},"response":[]}"#,
            r#"{"error":{"message":"no","model":"x"}}"#,
        ] {
            assert_eq!(body(same), same);
        }
    }

    #[test]
    fn a_body_keeps_every_other_byte() {
        assert_eq!(
            body(concat!(
                "\r\n{ \"n\" : 1.50e+02,\t\"big\":123456789012345678901234567890,\n",
                "  \"model\" :  \"/abs/path/to/model\" , \"z\":\"\\u00e9\\/é\", \"a\":[ ] }\n ",
            )),
            concat!(
                "\r\n{ \"n\" : 1.50e+02,\t\"big\":123456789012345678901234567890,\n",
                "  \"model\" :  \"gemma4:latest\" , \"z\":\"\\u00e9\\/é\", \"a\":[ ] }\n ",
            )
        );
    }

    #[test]
    fn a_model_field_anywhere_else_is_left_alone() {
        for same in [
            r#"{"choices":[{"model":"x","message":{"model":"x","content":"\"model\":\"x\""}}]}"#,
            r#"{"message":{"message":{"model":"x"},"response":{"model":"x"}}}"#,
            r#"{"message":[{"model":"x"}],"response":"{\"model\":\"x\"}"}"#,
            r#"{"message":{"content":[{"model":"x"}],"a":{"model":"x"}},"a":{"model":"x"}}"#,
            r#"{"message":{},"other":{"model":"x"},"Model":"x","model ":"x"}"#,
            r#"{"model":{"model":"x"},"response":{"model":["x"]}}"#,
            r#"{"model":null}"#,
            r#"{"model":7,"message":null,"response":{"model":true}}"#,
            r#"[{"model":"x"}]"#,
            r#""model""#,
        ] {
            assert_eq!(body(same), same);
        }
        // The field after a nested one is the top-level one again.
        assert_eq!(
            body(r#"{"message":{"a":[{"model":"x"}]},"model":"x"}"#),
            r#"{"message":{"a":[{"model":"x"}]},"model":"gemma4:latest"}"#
        );
    }

    #[test]
    fn escaped_and_duplicated_keys_are_all_found() {
        assert_eq!(
            body(
                r#"{"mod\u0065l":"a","model":"b","model":3,"\u006dessage":{"model":"c","\u006Dodel":"d"},"message":{"model":"e"},"response":{"model":"f"},"response":0}"#
            ),
            r#"{"mod\u0065l":"gemma4:latest","model":"gemma4:latest","model":3,"\u006dessage":{"model":"gemma4:latest","\u006Dodel":"gemma4:latest"},"message":{"model":"gemma4:latest"},"response":{"model":"gemma4:latest"},"response":0}"#
        );
    }

    #[test]
    fn an_unchanged_body_is_not_copied() {
        for same in [
            r#"{"model":"gemma4:latest","id":"x"}"#,
            r#"{"model":"gemma4\u003alatest"}"#,
            r#"{"id":"x"}"#,
            r#"{"model":"x"} trailing"#,
            "not json at all",
            "",
        ] {
            let raw = Bytes::copy_from_slice(same.as_bytes());
            let out = relabel_body(raw.clone(), NEW);
            assert_eq!((out.as_ptr(), out.len()), (raw.as_ptr(), raw.len()));
            assert_eq!(out, same);
        }
    }

    #[test]
    fn a_name_is_written_as_a_json_string() {
        for name in ["", "a\"b\\c\n\u{1}", "模型/é", "x\u{2028}"] {
            let out = relabel_body(Bytes::from_static(br#"{"model":"x"}"#), name);
            let value: Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(value, json!({ "model": name }));
            assert_eq!(relabel_body(out.clone(), name).as_ptr(), out.as_ptr());
        }
    }

    #[test]
    fn invalid_json_passes_through_unchanged() {
        for bad in [
            &br#"{"model":"x""#[..],
            br#"{"model":"x",}"#,
            br#"{"model":"x"}{"#,
            br#"{"model":"x"}{"model":"x"}"#,
            br#"{"model":"x","a":01}"#,
            br#"{"model":"x","a":1.}"#,
            br#"{"model":"x","a":-}"#,
            br#"{"model":"x","a":1e}"#,
            br#"{"model":"x","a":"\x"}"#,
            br#"{"model":"x","a":"\u12g4"}"#,
            br#"{"model":"x","a":"\u12"#,
            br#"{"model":"x","a":tru"#,
            br#"{"model":"x","a":[}]}"#,
            br#"{"model":"x","a":[1,]}"#,
            br#"{"model":"x" "a":1}"#,
            br#"{"model":"x",1:1}"#,
            b"{\"model\":\"x\",\"a\":\"\n\"}",
            b"{\"model\":\"x\",\"a\":\"\xff\"}",
            b"{\"model\":\"x\",\"a\":\"\xed\xa0\x80\"}",
            b"{\"model\":\"x\",\xc3\xa9:1}",
            b"\xef\xbb\xbf{\"model\":\"x\"}",
            b"\x0c{\"model\":\"x\"}",
        ] {
            let raw = Bytes::from_static(bad);
            assert_eq!(relabel_body(raw.clone(), NEW), raw);
        }
    }

    /// Valid JSON that `serde_json::Value` refuses still has its name set.
    #[test]
    fn json_a_parsed_value_cannot_hold_is_rewritten() {
        for rest in [
            r#""a":1e999}"#.to_string(),
            r#""a":"\ud800"}"#.to_string(),
            format!(
                "\"a\":{}{}}}",
                "[{\"k\":".repeat(50_000) + "0",
                "}]".repeat(50_000)
            ),
        ] {
            assert_eq!(
                body(&format!("{{\"model\":\"x\",{rest}")),
                format!("{{\"model\":\"gemma4:latest\",{rest}")
            );
        }
    }

    /// Nesting across the 64-level words, arrays and objects mixed.
    #[test]
    fn nesting_is_tracked_at_every_depth() {
        let mut random = Random(7);
        for depth in 1..200 {
            let kinds: Vec<bool> = (0..depth).map(|_| random.below(2) == 0).collect();
            let mut text = String::new();
            for &object in &kinds {
                text += if object { "{\"k\":" } else { "[1," };
            }
            text += "0";
            for &object in kinds.iter().rev() {
                text += if object { ",\"j\":2}" } else { ",2]" };
            }
            assert!(scan(text.as_bytes(), |_| {}), "{text}");
            let mut bytes = text.into_bytes();
            let closers: Vec<usize> = (0..bytes.len())
                .filter(|&i| b"]}".contains(&bytes[i]))
                .collect();
            let at = closers[random.below(depth)];
            bytes[at] = if bytes[at] == b']' { b'}' } else { b']' };
            assert!(!scan(&bytes, |_| {}));
        }
    }

    // -- against references -------------------------------------------------

    /// A random value whose keys are often the ones that matter.
    fn random_value(random: &mut Random, depth: usize) -> Value {
        const KEYS: [&str; 6] = ["model", "message", "response", "choices", "é\"\n", ""];
        match random.below(if depth == 0 { 6 } else { 10 }) {
            0 => Value::Null,
            1 => json!(random.below(2) == 0),
            2 => json!(random.below(1000) as f64 / 8.0 - 50.0),
            3 => json!(OLD),
            4 => json!(NEW),
            5 => json!("\"model\":\"x\" \\ \t 模型 \u{1f600}"),
            6 => (0..random.below(4))
                .map(|_| random_value(random, depth - 1))
                .collect(),
            _ => Value::Object(
                (0..random.below(6))
                    .map(|_| {
                        let key = KEYS[random.below(KEYS.len())].to_string();
                        (key, random_value(random, depth - 1))
                    })
                    .collect(),
            ),
        }
    }

    #[test]
    fn many_shapes_come_out_as_the_parsed_reference_has_them() {
        let mut random = Random(0x5eed);
        for round in 0..20_000 {
            let mut value = random_value(&mut random, 4);
            let text = if round % 2 == 0 {
                serde_json::to_string(&value).unwrap()
            } else {
                serde_json::to_string_pretty(&value).unwrap()
            };
            let out = body(&text);
            reference(&mut value, NEW);
            assert_eq!(
                serde_json::from_str::<Value>(&out).unwrap(),
                value,
                "{text}"
            );
        }
    }

    /// Changes one to three bytes: flipped, removed, added or repeated.
    fn mutate(random: &mut Random, bytes: &mut Vec<u8>) {
        const LIKELY: &[u8] = b"{}[]\",:\\ \r\n0e.-u\x00\x80\xff";
        for _ in 0..=random.below(3) {
            if bytes.is_empty() {
                return;
            }
            let at = random.below(bytes.len());
            match random.below(5) {
                0 => bytes[at] = random.below(256) as u8,
                1 => bytes[at] = LIKELY[random.below(LIKELY.len())],
                2 => {
                    bytes.remove(at);
                }
                3 => bytes.insert(at, LIKELY[random.below(LIKELY.len())]),
                _ => {
                    let end = (at + random.below(40)).min(bytes.len());
                    let piece = bytes[at..end].to_vec();
                    bytes.splice(at..at, piece);
                }
            }
        }
    }

    /// The scanner takes exactly the JSON `serde_json` takes.
    #[test]
    fn mutated_json_is_judged_as_serde_json_judges_it() {
        let mut random = Random(0xfeed);
        let mut valid = 0;
        for _ in 0..40_000 {
            let mut bytes = serde_json::to_vec(&random_value(&mut random, 3)).unwrap();
            mutate(&mut random, &mut bytes);
            let expected = serde_json::from_slice::<&RawValue>(&bytes).is_ok();
            valid += usize::from(expected);
            assert_eq!(scan(&bytes, |_| {}), expected, "{}", bytes.escape_ascii());
        }
        assert!((4_000..36_000).contains(&valid), "{valid} valid");
    }

    /// Mutated streams in random pieces: no panic, the same as in one piece,
    /// and no valid JSON line with another name at a model path.
    #[test]
    fn mutated_streams_never_keep_the_old_name() {
        let mut random = Random(0xabcdef);
        let mut renamed = 0;
        for _ in 0..10_000 {
            let mut input = MIXED.as_bytes().to_vec();
            mutate(&mut random, &mut input);
            let (out, end) = stream([&input[..]], usize::MAX);
            end.unwrap();

            let mut pieces = Vec::new();
            let mut rest = &input[..];
            while !rest.is_empty() {
                let (piece, tail) = rest.split_at(random.below(rest.len().min(90)) + 1);
                pieces.push(piece);
                rest = tail;
            }
            assert_eq!(stream(pieces, usize::MAX).0, out);

            let text = out.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&out);
            for line in text.split(|b| matches!(b, b'\n' | b'\r')) {
                let Some(payload) = line.strip_prefix(b"data:") else {
                    continue;
                };
                let Ok(value) = serde_json::from_slice::<Value>(payload) else {
                    continue;
                };
                for path in ["/model", "/message/model", "/response/model"] {
                    // `pointer` also indexes arrays, but never with a name.
                    if let Some(Value::String(name)) = value.pointer(path) {
                        assert_eq!(name, NEW, "{}", input.escape_ascii());
                        renamed += 1;
                    }
                }
            }
        }
        assert!(renamed > 10_000, "{renamed} names seen");
    }

    // -- streams ------------------------------------------------------------

    /// Every line ending, field, spacing and API shape, and an unterminated end.
    const MIXED: &str = concat!(
        "\u{feff}data: {\"id\":\"1\",\"model\":\"/abs/path/to/model\",\"choices\":[{\"delta\":{\"content\":\"h模\u{1f600}\"}}]}\n\n",
        ": keep-alive\r\n\r\n",
        "event: message_start\r\ndata:{\"type\":\"message_start\",\"message\":{\"model\":\"/abs/path/to/model\"}}\r\n\r\n",
        "id: 7\rdata:  {\"response\":{\"mod\\u0065l\":\"/abs/path/to/model\"} , \"n\":1.0}\r\r",
        "data\ndata:\ndata: not json\ndata: {\"model\":\"/abs/path/to/model\"\n",
        "data: {\"choices\":[\ndata: {\"a\":1}]}\n\n",
        " data: {\"model\":\"kept\"}\nretry: 5\n\n",
        "data: {\"model\":\"gemma4:latest\"}\n\ndata: [DONE]\n\n",
        "data: {\"model\":\"/abs/path/to/model\"}",
    );

    #[test]
    fn a_mixed_stream_changes_only_in_its_names() {
        let expected = MIXED
            .replace(
                "model\":\"/abs/path/to/model\"",
                "model\":\"gemma4:latest\"",
            )
            .replace(
                "mod\\u0065l\":\"/abs/path/to/model\"",
                "mod\\u0065l\":\"gemma4:latest\"",
            )
            // The line whose object is not closed is not JSON.
            .replace(
                "{\"model\":\"gemma4:latest\"\n",
                "{\"model\":\"/abs/path/to/model\"\n",
            );
        assert_eq!(whole(MIXED), expected);
    }

    #[test]
    fn a_stream_cut_anywhere_comes_out_the_same() {
        let input = MIXED.as_bytes();
        let expected = whole(MIXED).into_bytes();
        for at in 0..=input.len() {
            let (head, tail) = input.split_at(at);
            assert_eq!(stream([head, tail], usize::MAX).0, expected, "cut at {at}");
            assert_eq!(stream([head, b"", tail], usize::MAX).0, expected);
        }
        for size in 1..40 {
            assert_eq!(stream(input.chunks(size), usize::MAX).0, expected);
        }
    }

    #[test]
    fn a_line_is_written_as_soon_as_its_ending_begins() {
        let mut relabeler = Relabeler::new(NEW, 64);
        let mut out = Vec::new();
        relabeler
            .push(b"data:{\"model\":\"x\"}\r", &mut out)
            .unwrap();
        assert_eq!(out, b"data:{\"model\":\"gemma4:latest\"}\r");
        out.clear();
        relabeler.push(b"\n", &mut out).unwrap();
        relabeler.push(b"\n", &mut out).unwrap();
        assert_eq!(out, b"\n\n");
    }

    #[test]
    fn done_blank_lines_and_data_that_is_not_json_pass_through() {
        for same in [
            "",
            "\n",
            "data: [DONE]",
            "data: [DONE]\n\n",
            "data: not json\n",
        ] {
            assert_eq!(whole(same), same);
        }
    }

    /// A BOM counts only where the stream starts.
    #[test]
    fn a_bom_is_skipped_on_the_first_line_only() {
        assert_eq!(
            whole("\u{feff}data: {\"model\":\"x\"}\n\u{feff}data: {\"model\":\"x\"}\n"),
            "\u{feff}data: {\"model\":\"gemma4:latest\"}\n\u{feff}data: {\"model\":\"x\"}\n"
        );
    }

    #[test]
    fn every_api_shape_is_rewritten() {
        let chat = r#"{"id":"c1","object":"chat.completion.chunk","created":1,"model":"OLD","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"model\":\"arg\"}"}}]},"finish_reason":null}],"usage":null}"#;
        let completions = r#"{"id":"cmpl-1","object":"text_completion","choices":[{"text":"\"model\": \"x\"","index":0,"logprobs":null}],"model":"OLD"}"#;
        let responses = r#"{"type":"response.completed","sequence_number":9,"response":{"id":"r1","model":"OLD","output":[{"type":"message","model":"kept","content":[]}]}}"#;
        let messages = r#"{"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"OLD","content":[],"usage":{"input_tokens":3}}}"#;
        for (event, json) in [
            ("", chat),
            ("", completions),
            ("event: response.completed\n", responses),
            ("event: message_start\n", messages),
        ] {
            let of = |name: &str| format!("{event}data: {}\n\n", json.replace("OLD", name));
            assert_eq!(whole(&of(OLD)), of(NEW));
            assert_eq!(whole(&of(NEW)), of(NEW));
        }
    }

    // -- the bound ----------------------------------------------------------

    #[test]
    fn a_line_over_the_bound_fails_the_stream_however_it_is_cut() {
        const LIMIT: usize = 64;
        let line = |len: usize| {
            let frame = "data: {\"model\":\"x\",\"a\":\"\"}".len();
            format!(
                "data: {{\"model\":\"x\",\"a\":\"{}\"}}",
                "a".repeat(len - frame)
            )
        };
        for len in [LIMIT - 1, LIMIT, LIMIT + 1] {
            for ending in ["\n", "\r\n", "\r", ""] {
                let input = format!("event: a\n{}{ending}", line(len));
                let rest = if ending.is_empty() {
                    ""
                } else {
                    "data: {\"model\":\"x\"}\n"
                };
                let input = input + rest;
                for size in [input.len(), 1, 2, 7, LIMIT, LIMIT + 1] {
                    let (out, end) = stream(input.as_bytes().chunks(size), LIMIT);
                    if len > LIMIT {
                        let error = RelabelError::LineTooLong {
                            max_line_bytes: LIMIT,
                        };
                        assert_eq!(end, Err(error), "{len} by {size}");
                        assert_eq!(out, b"event: a\n", "only the line before it");
                    } else {
                        assert_eq!(end, Ok(()), "{len} by {size}");
                        assert_eq!(String::from_utf8(out).unwrap(), whole(&input));
                    }
                }
            }
        }
    }

    #[test]
    fn a_failed_stream_stays_failed() {
        let mut relabeler = Relabeler::new(NEW, 4);
        let mut out = Vec::new();
        relabeler.push(b"1234", &mut out).unwrap();
        let error = relabeler.push(b"5", &mut out).unwrap_err();
        assert_eq!(error.to_string(), "a stream line is longer than 4 bytes");
        for more in [&b""[..], b"\n", b"ok\n"] {
            assert_eq!(relabeler.push(more, &mut out), Err(error));
        }
        assert_eq!(relabeler.finish(&mut out), Err(error));
        assert!(out.is_empty());

        // A bound of nothing accepts blank lines.
        assert_eq!(stream([&b"\n\r\n"[..]], 0), (b"\n\r\n".to_vec(), Ok(())));
        assert!(stream([&b"\na"[..]], 0).1.is_err());
    }

    /// Two megabytes a byte at a time: done at once, or never if each byte
    /// rescanned the line.
    #[test]
    fn a_long_line_in_tiny_chunks_takes_linear_time() {
        let text = "x".repeat(2 << 20);
        let input = format!("data: {{\"a\":\"{text}\",\"model\":\"x\"}}\n");
        let (out, end) = stream(input.as_bytes().chunks(1), input.len());
        end.unwrap();
        assert!(out.ends_with(b"\"model\":\"gemma4:latest\"}\n"));
    }

    /// A caller may pass a fresh buffer each time, so one that gets nothing
    /// must cost nothing.
    #[test]
    fn a_chunk_that_completes_no_line_allocates_no_output() {
        let line = format!("data: {{\"a\":\"{}\",\"model\":\"x\"}}", "x".repeat(10_000));
        let mut relabeler = Relabeler::new(NEW, line.len());
        for chunk in line.as_bytes().chunks(16) {
            let mut out = Vec::new();
            relabeler.push(chunk, &mut out).unwrap();
            assert_eq!(out.capacity(), 0);
        }
        let mut over = relabeler.clone();
        let mut out = Vec::new();
        over.push(b"x\n", &mut out).unwrap_err();
        assert_eq!(out.capacity(), 0);

        relabeler.push(b"\n", &mut out).unwrap();
        let expected = line.replace("\"model\":\"x\"", "\"model\":\"gemma4:latest\"") + "\n";
        assert_eq!(String::from_utf8(out).unwrap(), expected);
    }

    // -- speed --------------------------------------------------------------

    /// Parsing and serializing each event, as a comparison:
    /// `cargo test --release --no-default-features --features gateway --lib
    /// relabel_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, for release mode"]
    fn relabel_speed() {
        use crate::wire::sse::LineBuffer;
        const EVENTS: usize = 2_000;

        fn parse_and_serialize(chunk: &[u8], lines: &mut LineBuffer, out: &mut Vec<Vec<u8>>) {
            for line in lines.push(chunk) {
                let line = match line
                    .strip_prefix("data: ")
                    .map(|p| (p, serde_json::from_str(p)))
                {
                    Some((_, Ok(mut value))) => {
                        reference(&mut value, NEW);
                        format!("data: {value}")
                    }
                    _ => line,
                };
                out.push((line + "\n").into_bytes());
            }
        }

        let event = |model: &str, i: usize, extra: &str| {
            format!(
                "data: {{\"id\":\"chatcmpl-9f8e7d6c5b4a\",\"object\":\"chat.completion.chunk\",\
                 \"created\":1750000000,\"model\":\"{model}\",\"system_fingerprint\":\"fp_1\",\
                 \"choices\":[{{\"index\":0,\"delta\":{{\"content\":\" token{i}\"}},\
                 \"logprobs\":null,\"finish_reason\":null}}]{extra}}}\n\n"
            )
        };
        let extra = format!(
            ",\"x_provider\":{{\"route\":[{}],\"timings\":{{\"a\":1.25,\"b\":[1,2,3]}},\"note\":\"{}\"}}",
            ["{\"host\":\"h\",\"ms\":12.5,\"ok\":true}"; 12].join(","),
            "caf\u{e9} \\n ".repeat(20),
        );
        for (name, model, extra, piece) in [
            ("common", OLD, "", usize::MAX),
            ("already right", NEW, "", usize::MAX),
            ("fragmented", OLD, "", 16),
            ("extension-heavy", OLD, &extra[..], usize::MAX),
        ] {
            let events: Vec<String> = (0..EVENTS).map(|i| event(model, i, extra)).collect();
            let pieces: Vec<&[u8]> = events
                .iter()
                .flat_map(|e| e.as_bytes().chunks(piece))
                .collect();
            let time = |run: &dyn Fn()| {
                (0..30)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        run();
                        start.elapsed().as_nanos() as usize / EVENTS
                    })
                    .min()
                    .unwrap()
            };
            let new = time(&|| {
                let mut relabeler = Relabeler::new(NEW, 1 << 20);
                for piece in &pieces {
                    let mut out = Vec::new();
                    relabeler.push(piece, &mut out).unwrap();
                    std::hint::black_box(out);
                }
            });
            let old = time(&|| {
                let mut lines = LineBuffer::new();
                for piece in &pieces {
                    let mut out = Vec::new();
                    parse_and_serialize(piece, &mut lines, &mut out);
                    std::hint::black_box(out);
                }
            });
            println!("{name}: {new} ns per event, parsed and serialized {old} ns");
            assert!(new <= old, "{name}");
        }
    }
}
