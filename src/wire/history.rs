//! Read-only questions about the conversation in a native request body: its
//! messages, the one that opens it, the last user message, whether it ends
//! with tool results, and whether tools are offered. Everything borrows from
//! the body, and a field of an unexpected shape is as good as absent.
//!
//! | Dialect | Messages | Their text |
//! |---|---|---|
//! | [`Dialect::OpenAi`], [`Dialect::Ollama`], [`Dialect::Anthropic`] | `messages` | `content` |
//! | [`Dialect::Responses`] | the items of `input`, or `input` itself when it is a string | `content` |
//! | [`Dialect::Gemini`] | `contents` | `parts` |
//!
//! Instructions outside that list (`system`, `instructions`,
//! `systemInstruction`) are not messages. A body with a bare `prompt`
//! (`/v1/completions`, `/api/generate`) has none.
//!
//! ```
//! use llmman::wire::{history, Dialect};
//!
//! let request = serde_json::json!({
//!     "messages": [
//!         { "role": "system", "content": "Be brief." },
//!         { "role": "user", "content": [{ "type": "text", "text": "List the files." }] },
//!         { "role": "assistant", "tool_calls": [{ "id": "c1" }] },
//!         { "role": "tool", "tool_call_id": "c1", "content": "a.txt" },
//!     ],
//!     "tools": [{ "type": "function", "function": { "name": "ls" } }],
//! });
//! let body = request.as_object().unwrap();
//! let opener = history::opener(body, Dialect::OpenAi).unwrap();
//! assert!(opener.texts().eq(["List the files."]));
//! assert!(history::ends_with_tool_results(body, Dialect::OpenAi));
//! assert!(history::offers_tools(body, Dialect::OpenAi));
//! ```

use serde_json::{Map, Value};

use super::Dialect;

/// One message of a request, or one item of a Responses `input`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Message<'a> {
    value: &'a Value,
    dialect: Dialect,
}

impl<'a> Message<'a> {
    /// The message as the request has it: an object, or the string a
    /// Responses `input` can be.
    pub fn value(&self) -> &'a Value {
        self.value
    }

    /// Who speaks. `None` for an item that is not a message, such as a
    /// Responses `function_call`. A Responses `input` string is the user's,
    /// and so is a message that leaves its role out where the dialect allows
    /// it: a Responses item of type `message`, or a Gemini content.
    pub fn role(&self) -> Option<&'a str> {
        let optional = match self.dialect {
            Dialect::Responses => self.value.is_string() || kind(self.value) == Some("message"),
            Dialect::Gemini => true,
            Dialect::OpenAi | Dialect::Ollama | Dialect::Anthropic => false,
        };
        match self.value.get("role") {
            None if optional => Some("user"),
            role => role.and_then(Value::as_str),
        }
    }

    /// What the message says, as written, whatever its type: `content`, or
    /// Gemini's `parts`. `None` when absent or `null`.
    pub fn content(&self) -> Option<&'a Value> {
        let field = match self.dialect {
            _ if self.value.is_string() => return Some(self.value),
            Dialect::Gemini => "parts",
            _ => "content",
        };
        self.value.get(field).filter(|content| !content.is_null())
    }

    /// The text of the message in order: the string its content is, or that
    /// of each `text`, `input_text` and `output_text` block. A Gemini part
    /// has no `type` and is text when it has a `text` string. What a tool
    /// returned is not the message's own text, so a tool result
    /// ([`Self::is_tool_result`]) has none in any dialect; [`Self::content`]
    /// still gives its raw value.
    pub fn texts(&self) -> impl Iterator<Item = &'a str> + 'a {
        let dialect = self.dialect;
        let own = self.content().filter(|_| !self.is_tool_result());
        own.and_then(Value::as_str)
            .filter(|_| dialect != Dialect::Gemini)
            .into_iter()
            .chain(list(own).iter().filter_map(move |p| text(p, dialect)))
    }

    /// Whether the message is text and nothing else: a string, or one or more
    /// blocks that are all text. Tool calls (`tool_calls` or the older
    /// `function_call`) or Ollama's `images` beside the content make it
    /// `false`, and so does being a tool result.
    pub fn is_text_only(&self) -> bool {
        let call = self.value.get("function_call");
        let beside = ["tool_calls", "images"]
            .iter()
            .any(|field| !list(self.value.get(field)).is_empty())
            || call.is_some_and(Value::is_object);
        let parts = self.parts();
        !beside
            && self.texts().next().is_some()
            && parts.iter().all(|part| text(part, self.dialect).is_some())
    }

    /// Whether the message only returns tool results to the model:
    ///
    /// - chat completions and Ollama: its role is `tool`;
    /// - Responses: an item whose type ends in `_output`, such as
    ///   `function_call_output`;
    /// - Messages: a `user` message of one or more blocks that are all
    ///   `tool_result`;
    /// - Gemini: one or more parts that are all a `functionResponse`.
    ///
    /// Results mixed with anything else, such as new text from the user, are
    /// `false`: the message also says something of its own.
    pub fn is_tool_result(&self) -> bool {
        let parts = self.parts();
        match self.dialect {
            Dialect::OpenAi | Dialect::Ollama => self.role() == Some("tool"),
            Dialect::Responses => kind(self.value).is_some_and(|k| k.ends_with("_output")),
            Dialect::Anthropic => {
                self.role() == Some("user")
                    && !parts.is_empty()
                    && parts.iter().all(|p| kind(p) == Some("tool_result"))
            }
            Dialect::Gemini => {
                // The API reads either spelling.
                let response = |part: &Value| {
                    ["functionResponse", "function_response"]
                        .iter()
                        .any(|field| part.get(field).is_some_and(Value::is_object))
                };
                !parts.is_empty() && parts.iter().all(response)
            }
        }
    }

    fn parts(&self) -> &'a [Value] {
        list(self.content())
    }
}

/// The messages or input items of `body`, in order. An element that is not
/// an object is passed over.
pub fn messages(
    body: &Map<String, Value>,
    dialect: Dialect,
) -> impl DoubleEndedIterator<Item = Message<'_>> + Clone {
    let (field, whole) = match dialect {
        Dialect::OpenAi | Dialect::Ollama | Dialect::Anthropic => ("messages", None),
        Dialect::Responses => ("input", body.get("input").filter(|i| i.is_string())),
        Dialect::Gemini => ("contents", None),
    };
    let listed = list(body.get(field)).iter().filter(|m| m.is_object());
    whole
        .into_iter()
        .chain(listed)
        .map(move |value| Message { value, dialect })
}

/// The first message that is not a system or developer instruction: every
/// later turn of the conversation sends it again. An item with no role, such
/// as a Responses `reasoning` item, is passed over.
pub fn opener(body: &Map<String, Value>, dialect: Dialect) -> Option<Message<'_>> {
    messages(body, dialect).find(|m| m.role().is_some_and(|role| !is_instruction(role)))
}

/// The last message whose role is `user`. Messages and Gemini return tool
/// results in that role too: [`Message::is_tool_result`] tells them apart.
pub fn last_user(body: &Map<String, Value>, dialect: Dialect) -> Option<Message<'_>> {
    messages(body, dialect).rfind(|m| m.role() == Some("user"))
}

/// Whether the last message or item only returns tool results to the model
/// ([`Message::is_tool_result`]), so that the request goes on with a turn
/// rather than starts one.
pub fn ends_with_tool_results(body: &Map<String, Value>, dialect: Dialect) -> bool {
    messages(body, dialect)
        .next_back()
        .is_some_and(|m| m.is_tool_result())
}

/// Whether the request offers the model any tool, hosted ones included:
/// `tools` is a list that is not empty, in every dialect.
pub fn offers_tools(body: &Map<String, Value>, dialect: Dialect) -> bool {
    match dialect {
        Dialect::OpenAi
        | Dialect::Ollama
        | Dialect::Anthropic
        | Dialect::Responses
        | Dialect::Gemini => !list(body.get("tools")).is_empty(),
    }
}

/// Whether `role` instructs the model rather than takes part in the
/// conversation; `developer` is the newer spelling of `system`.
pub(crate) fn is_instruction(role: &str) -> bool {
    matches!(role, "system" | "developer")
}

fn list(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn kind(value: &Value) -> Option<&str> {
    value.get("type").and_then(Value::as_str)
}

fn text(part: &Value, dialect: Dialect) -> Option<&str> {
    let is_text = dialect == Dialect::Gemini
        || matches!(kind(part), Some("text" | "input_text" | "output_text"));
    part.get("text").filter(|_| is_text).and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const ALL: [Dialect; 5] = [
        Dialect::OpenAi,
        Dialect::Ollama,
        Dialect::Anthropic,
        Dialect::Responses,
        Dialect::Gemini,
    ];

    /// What every question answers for one body, texts joined by `|`.
    #[derive(Debug, Default, PartialEq)]
    struct Answers {
        messages: usize,
        opener: Option<String>,
        last_user: Option<String>,
        last_user_is_text: bool,
        tool_results: bool,
        tools: bool,
    }

    fn ask(body: &Value, dialect: Dialect) -> Answers {
        let body = body.as_object().unwrap();
        let said = |m: Message| m.texts().collect::<Vec<_>>().join("|");
        Answers {
            messages: messages(body, dialect).count(),
            opener: opener(body, dialect).map(said),
            last_user: last_user(body, dialect).map(said),
            last_user_is_text: last_user(body, dialect).is_some_and(|m| m.is_text_only()),
            tool_results: ends_with_tool_results(body, dialect),
            tools: offers_tools(body, dialect),
        }
    }

    type Row = (
        &'static str,
        Value,
        usize,
        Option<&'static str>,
        Option<&'static str>,
        [bool; 3],
    );

    /// Each row: name, body, messages, opener, last user message, and whether
    /// that is text only, the body ends with tool results, tools are offered.
    fn check(dialect: Dialect, rows: Vec<Row>) {
        for (name, body, messages, opener, last_user, [is_text, results, tools]) in rows {
            let want = Answers {
                messages,
                opener: opener.map(str::to_owned),
                last_user: last_user.map(str::to_owned),
                last_user_is_text: is_text,
                tool_results: results,
                tools,
            };
            assert_eq!(ask(&body, dialect), want, "{dialect:?}: {name}");
        }
    }

    #[test]
    fn chat_completions() {
        let function = json!([{ "type": "function", "function": { "name": "ls" } }]);
        let rows = vec![
            (
                "a first turn with text blocks and an image",
                json!({ "model": "m", "tools": [], "messages": [
                    { "role": "developer", "content": "be brief" },
                    { "role": "system", "content": "be kind" },
                    { "role": "user", "content": [
                        { "type": "text", "text": "what is" },
                        { "type": "image_url", "image_url": { "url": "data:," } },
                        { "type": "text", "text": "this" },
                    ] },
                ] }),
                3,
                Some("what is|this"),
                Some("what is|this"),
                [false, false, false],
            ),
            (
                "an agent's turn",
                json!({ "tools": function, "messages": [
                    { "role": "user", "content": "first" },
                    { "role": "assistant", "content": "ok" },
                    { "role": "user", "content": [{ "type": "text", "text": "second" }] },
                    { "role": "assistant", "content": null, "tool_calls": [{ "id": "a" }, { "id": "b" }] },
                    { "role": "tool", "tool_call_id": "a", "content": "a.txt" },
                    { "role": "tool", "tool_call_id": "b", "content": [{ "type": "text", "text": "b" }] },
                ] }),
                6,
                Some("first"),
                Some("second"),
                [true, true, true],
            ),
            (
                "the user after tool results",
                json!({ "tools": null, "messages": [
                    { "role": "assistant", "content": "welcome" },
                    { "role": "tool", "tool_call_id": "a", "content": "x" },
                    { "role": "user", "content": "go on" },
                ] }),
                3,
                Some("welcome"),
                Some("go on"),
                [true, false, false],
            ),
            (
                "instructions alone",
                json!({ "messages": [{ "role": "system", "content": "s" }] }),
                1,
                None,
                None,
                [false; 3],
            ),
            (
                "a legacy completion",
                json!({ "prompt": "hi" }),
                0,
                None,
                None,
                [false; 3],
            ),
            (
                "a type does not stand in for a role",
                json!({ "messages": [{ "type": "message", "content": "hi" }] }),
                1,
                None,
                None,
                [false; 3],
            ),
            (
                "another dialect's field",
                json!({ "input": "hi", "contents": [{ "parts": [{ "text": "hi" }] }] }),
                0,
                None,
                None,
                [false; 3],
            ),
        ];
        check(Dialect::OpenAi, rows);

        for (field, beside, is_text) in [
            ("tool_calls", json!([{ "id": "a" }]), false),
            ("tool_calls", json!([]), true),
            (
                "function_call",
                json!({ "name": "ls", "arguments": "{}" }),
                false,
            ),
            ("function_call", json!(null), true),
            ("function_call", json!("ls"), true),
            ("name", json!("bot"), true),
        ] {
            let body =
                json!({ "messages": [{ "role": "assistant", "content": "ok", field: beside }] });
            let m = opener(body.as_object().unwrap(), Dialect::OpenAi).unwrap();
            assert_eq!(m.is_text_only(), is_text, "{body}");
        }
    }

    #[test]
    fn ollama() {
        let rows = vec![
            (
                "a chat with an image",
                json!({ "messages": [
                    { "role": "system", "content": "s" },
                    { "role": "user", "content": "look", "images": ["aGk="] },
                ] }),
                2,
                Some("look"),
                Some("look"),
                [false; 3],
            ),
            (
                "a tool's result",
                json!({ "tools": [{ "type": "function" }], "messages": [
                    { "role": "user", "content": "weather?", "images": [] },
                    { "role": "assistant", "content": "", "tool_calls": [{ "function": { "name": "w" } }] },
                    { "role": "tool", "tool_name": "w", "content": "sunny" },
                ] }),
                3,
                Some("weather?"),
                Some("weather?"),
                [true, true, true],
            ),
            (
                "a load",
                json!({ "messages": [] }),
                0,
                None,
                None,
                [false; 3],
            ),
            (
                "a generate",
                json!({ "prompt": "hi" }),
                0,
                None,
                None,
                [false; 3],
            ),
        ];
        check(Dialect::Ollama, rows);
    }

    #[test]
    fn anthropic_messages() {
        let result = json!({ "type": "tool_result", "tool_use_id": "t", "content": [
            { "type": "text", "text": "the tool's text" },
        ] });
        let call = json!({ "role": "assistant", "content": [
            { "type": "text", "text": "looking" },
            { "type": "tool_use", "id": "t", "name": "ls", "input": {} },
        ] });
        let rows = vec![
            (
                "a first turn",
                json!({ "system": "s", "tools": [{ "name": "ls", "input_schema": {} }], "messages": [
                    { "role": "user", "content": [
                        { "type": "text", "text": "a", "cache_control": { "type": "ephemeral" } },
                        { "type": "text", "text": "b" },
                    ] },
                ] }),
                1,
                Some("a|b"),
                Some("a|b"),
                [true, false, true],
            ),
            (
                "tool results alone are a user message with no text of its own",
                json!({ "messages": [
                    { "role": "system", "content": "s" },
                    { "role": "user", "content": "list" },
                    call,
                    { "role": "user", "content": [result, result] },
                ] }),
                4,
                Some("list"),
                Some(""),
                [false, true, false],
            ),
            (
                "results with new user text are the user's turn",
                json!({ "messages": [
                    { "role": "user", "content": "list" },
                    call,
                    { "role": "user", "content": [result, { "type": "text", "text": "stop" }] },
                ] }),
                3,
                Some("list"),
                Some("stop"),
                [false; 3],
            ),
            (
                "only a user returns results, and an empty message returns none",
                json!({ "messages": [
                    { "role": "user", "content": [] },
                    { "role": "assistant", "content": [result] },
                ] }),
                2,
                Some(""),
                Some(""),
                [false; 3],
            ),
            (
                "an empty last message",
                json!({ "messages": [{ "role": "user", "content": [] }] }),
                1,
                Some(""),
                Some(""),
                [false; 3],
            ),
        ];
        check(Dialect::Anthropic, rows);
    }

    #[test]
    fn responses() {
        let rows = vec![
            (
                "a string",
                json!({ "instructions": "s", "input": "hi", "tools": [{ "type": "web_search" }] }),
                1,
                Some("hi"),
                Some("hi"),
                [true, false, true],
            ),
            (
                "an empty string",
                json!({ "input": "" }),
                1,
                Some(""),
                Some(""),
                [true, false, false],
            ),
            (
                "an agent's turn",
                json!({ "input": [
                    { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "s" }] },
                    { "type": "reasoning", "id": "r", "summary": [] },
                    { "type": "message", "role": "user", "content": [
                        { "type": "input_text", "text": "fix" },
                        { "type": "input_text", "text": "it" },
                    ] },
                    { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "ok" }] },
                    { "type": "function_call", "call_id": "c", "name": "ls", "arguments": "{}" },
                    { "type": "function_call_output", "call_id": "c", "output": "a.txt" },
                ] }),
                6,
                Some("fix|it"),
                Some("fix|it"),
                [true, true, false],
            ),
            (
                "the shorthand without a type, after an output",
                json!({ "input": [
                    { "type": "function_call_output", "call_id": "c", "output": "a.txt" },
                    { "role": "assistant", "content": [{ "type": "output_text", "text": "done" }] },
                    { "role": "user", "content": [{ "type": "input_image", "image_url": "u" }] },
                ] }),
                3,
                Some("done"),
                Some(""),
                [false; 3],
            ),
            (
                "a message that leaves its role out is the user's",
                json!({ "input": [
                    { "type": "message", "content": "fix" },
                    { "type": "message", "role": "assistant", "content": "ok" },
                    { "type": "message", "content": [{ "type": "input_text", "text": "more" }] },
                ] }),
                3,
                Some("fix"),
                Some("more"),
                [true, false, false],
            ),
            (
                "no other item without a role is anyone's",
                json!({ "input": [
                    { "content": "no type" },
                    { "type": "message", "role": null, "content": "a null role" },
                    { "type": "message", "role": 7, "content": "an odd role" },
                    { "type": "reasoning", "content": [{ "type": "text", "text": "hm" }] },
                    { "type": "function_call", "call_id": "c", "name": "ls", "arguments": "{}" },
                    { "type": "function_call_output", "call_id": "c", "output": "a.txt" },
                ] }),
                6,
                None,
                None,
                [false, true, false],
            ),
            (
                "stored state and nothing new",
                json!({ "previous_response_id": "resp_1", "input": [] }),
                0,
                None,
                None,
                [false; 3],
            ),
            (
                "a string is a message only as the whole input",
                json!({ "input": ["hi", ["hi"]] }),
                0,
                None,
                None,
                [false; 3],
            ),
        ];
        check(Dialect::Responses, rows);

        for (kind, output) in [
            ("custom_tool_call_output", true),
            ("local_shell_call_output", true),
            ("shell_call_output", true),
            ("apply_patch_call_output", true),
            ("computer_call_output", true),
            ("function_call", false),
            ("reasoning", false),
            ("message", false),
        ] {
            let body = json!({ "input": [{ "type": kind, "output": "x" }] });
            assert_eq!(
                ask(&body, Dialect::Responses).tool_results,
                output,
                "{kind}"
            );
        }
    }

    #[test]
    fn gemini() {
        let response = json!({ "functionResponse": { "name": "ls", "response": { "text": "x" } } });
        let rows = vec![
            (
                "a role left out is the user's",
                json!({ "systemInstruction": { "parts": [{ "text": "s" }] },
                        "contents": [{ "parts": [{ "text": "hi" }] }] }),
                1,
                Some("hi"),
                Some("hi"),
                [true, false, false],
            ),
            (
                "text with data",
                json!({ "contents": [
                    { "role": "user", "parts": [{ "text": "first" }] },
                    { "role": "model", "parts": [{ "text": "ok" }] },
                    { "role": "user", "parts": [{ "text": "see" }, { "inlineData": { "data": "aGk=" } }] },
                ] }),
                3,
                Some("first"),
                Some("see"),
                [false; 3],
            ),
            (
                "a function's response",
                json!({ "tools": [{ "functionDeclarations": [] }], "contents": [
                    { "role": "user", "parts": [{ "text": "list" }] },
                    { "role": "model", "parts": [{ "functionCall": { "name": "ls" } }] },
                    { "role": "user", "parts": [response, { "function_response": { "name": "ls" } }] },
                ] }),
                3,
                Some("list"),
                Some(""),
                [false, true, true],
            ),
            (
                "a response with new text",
                json!({ "contents": [{ "role": "user", "parts": [response, { "text": "stop" }] }] }),
                1,
                Some("stop"),
                Some("stop"),
                [false; 3],
            ),
            (
                "parts that are not a list",
                json!({ "contents": [{ "role": "user", "parts": "hi" }] }),
                1,
                Some(""),
                Some(""),
                [false; 3],
            ),
        ];
        check(Dialect::Gemini, rows);
    }

    /// Each row: dialect, message, its raw content (`null` for none).
    #[test]
    fn a_tool_result_has_no_text_of_its_own() {
        let blocks = json!([{ "type": "text", "text": "x" }]);
        let result = json!([{ "type": "tool_result", "tool_use_id": "t", "content": blocks }]);
        let response = json!([{ "functionResponse": { "name": "ls" }, "text": "x" }]);
        for (dialect, message, content) in [
            (
                Dialect::OpenAi,
                json!({ "role": "tool", "tool_call_id": "a", "content": "x" }),
                json!("x"),
            ),
            (
                Dialect::OpenAi,
                json!({ "role": "tool", "tool_call_id": "a", "content": blocks }),
                blocks.clone(),
            ),
            (
                Dialect::Ollama,
                json!({ "role": "tool", "tool_name": "w", "content": "x" }),
                json!("x"),
            ),
            (
                Dialect::Anthropic,
                json!({ "role": "user", "content": result }),
                result.clone(),
            ),
            (
                Dialect::Responses,
                json!({ "type": "function_call_output", "call_id": "c", "output": "x" }),
                Value::Null,
            ),
            (
                Dialect::Responses,
                json!({ "type": "function_call_output", "call_id": "c", "content": blocks }),
                blocks.clone(),
            ),
            (
                Dialect::Gemini,
                json!({ "role": "user", "parts": response }),
                response.clone(),
            ),
        ] {
            let list = json!([message]);
            let body = json!({ "messages": list, "input": list, "contents": list });
            let m = messages(body.as_object().unwrap(), dialect).next().unwrap();
            assert!(m.is_tool_result(), "{dialect:?}: {message}");
            assert_eq!(m.texts().count(), 0, "{dialect:?}: {message}");
            assert!(!m.is_text_only(), "{dialect:?}: {message}");
            assert_eq!(m.content().unwrap_or(&Value::Null), &content, "{dialect:?}");
        }
    }

    fn odd() -> Vec<Value> {
        vec![
            Value::Null,
            json!(true),
            json!(7),
            json!(-1.5),
            json!({}),
            json!({ "role": "user", "content": "hi" }),
            json!([]),
            json!([null, 1, "x", [], [[{ "role": "user", "content": "hi" }]]]),
        ]
    }

    #[test]
    fn a_list_of_another_shape_holds_nothing() {
        for dialect in ALL {
            assert_eq!(ask(&json!({}), dialect), Answers::default());
            for odd in odd() {
                let body = json!({ "messages": odd, "input": odd, "contents": odd });
                assert_eq!(
                    ask(&body, dialect),
                    Answers::default(),
                    "{dialect:?}: {body}"
                );
            }
            for odd in [
                json!(null),
                json!("x"),
                json!(1),
                json!({ "a": 1 }),
                json!([]),
            ] {
                let body = json!({ "tools": odd });
                assert!(!ask(&body, dialect).tools, "{dialect:?}: {body}");
            }
        }
    }

    /// Every odd value in every place of a message is no text, no role and
    /// no tool result.
    #[test]
    fn odd_members_of_a_message_are_none() {
        for dialect in ALL {
            let field = if dialect == Dialect::Gemini {
                "parts"
            } else {
                "content"
            };
            for odd in odd() {
                for message in [
                    json!({ "role": "user", field: odd }),
                    json!({ "role": "user", field: [odd] }),
                    json!({ "role": "user", field: [{ "type": "text", "text": odd }] }),
                    json!({ "role": "user", field: [{ "type": odd, "text": odd }] }),
                    json!({ "role": "user", "type": odd }),
                    json!({ "role": odd, field: [{ "type": "text", "text": "hi" }] }),
                ] {
                    let list = json!([message]);
                    let body = json!({ "messages": list, "input": list, "contents": list });
                    let answers = ask(&body, dialect);
                    assert_eq!(answers.messages, 1, "{dialect:?}: {body}");
                    assert!(!answers.tool_results, "{dialect:?}: {body}");
                    if message["role"] == "user" {
                        assert_eq!(
                            answers.last_user.as_deref(),
                            Some(""),
                            "{dialect:?}: {body}"
                        );
                        assert!(!answers.last_user_is_text, "{dialect:?}: {body}");
                    } else {
                        assert_eq!(answers.opener, None, "{dialect:?}: {body}");
                        assert_eq!(answers.last_user, None, "{dialect:?}: {body}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_message_is_handed_back_as_written() {
        let body = json!({ "messages": [
            { "role": "user", "content": { "odd": 1 } },
            { "role": "assistant", "content": null },
            { "content": "no role" },
        ] });
        let body = body.as_object().unwrap();
        let all: Vec<_> = messages(body, Dialect::OpenAi).collect();
        assert!(std::ptr::eq(all[0].value(), &body["messages"][0]));
        assert_eq!(all[0].content(), Some(&json!({ "odd": 1 })));
        assert_eq!((all[1].role(), all[1].content()), (Some("assistant"), None));
        assert_eq!(all[2].role(), None);
        assert!(messages(body, Dialect::OpenAi)
            .rev()
            .eq(all.into_iter().rev()));
    }
}
