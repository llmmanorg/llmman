//! The parts of the Responses dialect a caller opts into or asks about:
//! freeform tools, reasoning read back, tool results with images, the
//! strict check, a truthful finish, bounds, and failures that say why.

use super::tests::{events, kinds, roles};
use super::*;

fn chunk(delta: Value) -> String {
    format!(
        "data: {}",
        json!({ "id": "c", "choices": [{ "index": 0, "delta": delta, "finish_reason": null }] })
    )
}

fn finish(reason: &str) -> String {
    format!(
        "data: {}",
        json!({ "id": "c", "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }] })
    )
}

/// Runs `lines` (then the end of the stream) through a converter, returning
/// it and every event it wrote.
fn run(
    request: Value,
    options: Options,
    limits: Option<Limits>,
    lines: &[String],
) -> (StreamConverter, Vec<Value>) {
    let mut converter =
        StreamConverter::with_ids("m", &request, "resp_test", "msg_test", 1_700_000_000)
            .options(options)
            .limits(limits);
    let mut sse = String::new();
    for line in lines {
        sse.push_str(&converter.line(line));
    }
    sse.push_str(&converter.finish());
    (converter, events(&sse))
}

fn plain(request: Value, lines: &[String]) -> (StreamConverter, Vec<Value>) {
    run(request, Options::default(), None, lines)
}

const TEXT_MODE: Options = Options {
    honest_finish: false,
    report_tool_truncation: false,
    reasoning_text: true,
    generic_errors: false,
};

const TRUTHFUL: Options = Options {
    honest_finish: true,
    report_tool_truncation: false,
    reasoning_text: false,
    generic_errors: false,
};

const BOUNDS: Limits = Limits {
    line_bytes: 64,
    tool_calls: 2,
    tool_argument_bytes: 16,
    output_bytes: 16,
};

// -- state ------------------------------------------------------------------

/// A conversation is state held for the client, as a previous response is.
#[test]
fn a_conversation_is_refused_like_a_previous_response_id() {
    for state in [
        json!({ "input": "hi", "conversation": "conv_1" }),
        json!({ "input": "hi", "conversation": { "id": "conv_1" } }),
        json!({ "input": "hi", "previous_response_id": "resp_1" }),
    ] {
        let error = from_responses_request(&state).unwrap_err().to_string();
        assert!(error.contains("stateless"), "{state}: {error}");
        assert!(references_state(state.as_object().unwrap()), "{state}");
    }
    for stateless in [
        json!({ "input": "hi", "conversation": null, "previous_response_id": null }),
        json!({ "input": "hi", "store": true }),
        json!({ "input": "hi" }),
    ] {
        assert!(from_responses_request(&stateless).is_ok(), "{stateless}");
        assert!(
            !references_state(stateless.as_object().unwrap()),
            "{stateless}"
        );
    }
}

// -- freeform tools ---------------------------------------------------------

fn freeform_request() -> Value {
    json!({
        "model": "m",
        "input": [
            { "role": "user", "content": "patch it" },
            { "type": "custom_tool_call", "call_id": "c1", "name": "apply_patch",
              "input": "*** Begin Patch" },
            { "type": "custom_tool_call_output", "call_id": "c1", "output": "Success" },
        ],
        "tools": [
            { "type": "custom", "name": "apply_patch", "description": "Applies a patch",
              "format": { "type": "grammar", "syntax": "lark", "definition": "start: patch" } },
            { "type": "namespace", "name": "files", "tools": [
                { "type": "custom", "name": "write" },
                { "type": "function", "name": "read" },
            ] },
        ],
        "tool_choice": { "type": "custom", "name": "apply_patch" },
    })
}

/// An assistant message between a freeform call and its output is folded
/// into the call's message, as for a function call, so the result still
/// follows its call.
#[test]
fn a_freeform_result_stays_next_to_its_call() {
    let chat = from_responses_request(&json!({
        "model": "m",
        "input": [
            { "role": "user", "content": "patch it" },
            { "type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": "x" },
            { "role": "assistant", "content": "Patching." },
            { "type": "custom_tool_call_output", "call_id": "c1", "output": "Success" },
        ],
        "tools": [{ "type": "custom", "name": "apply_patch" }],
    }))
    .unwrap();
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(roles(messages), ["user", "assistant", "tool"]);
    assert_eq!(messages[1]["content"], "Patching.");
}

#[test]
fn a_freeform_tool_is_a_function_taking_one_string() {
    let chat = from_responses_request(&freeform_request()).unwrap();
    let tools = chat["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 3);
    let patch = &tools[0]["function"];
    assert_eq!(patch["name"], "apply_patch");
    assert_eq!(
        patch["parameters"],
        json!({ "type": "object", "properties": { "input": { "type": "string" } },
                "required": ["input"] })
    );
    assert_eq!(
        patch["description"],
        "Applies a patch\nThe input string must follow this grammar:\nstart: patch"
    );
    assert_eq!(tools[1]["function"]["name"], "files_write");
    assert_eq!(
        tools[1]["function"]["parameters"]["required"],
        json!(["input"])
    );
    assert_eq!(tools[2]["function"]["name"], "files_read");
    assert!(tools[2]["function"]["parameters"].is_null());
    assert_eq!(
        chat["tool_choice"],
        json!({ "type": "function", "function": { "name": "apply_patch" } })
    );

    // The call and its output are an assistant tool call and a tool result.
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(roles(messages), ["user", "assistant", "tool"]);
    assert_eq!(
        messages[1]["tool_calls"][0]["function"]["arguments"],
        json!({ "input": "*** Begin Patch" }).to_string()
    );
    assert_eq!(messages[2]["tool_call_id"], "c1");
    assert_eq!(messages[2]["content"], "Success");
}

#[test]
fn a_call_to_a_freeform_tool_comes_back_as_a_custom_tool_call() {
    let request = freeform_request();
    let lines = [
        chunk(json!({ "tool_calls": [{ "index": 0, "id": "a",
            "function": { "name": "apply_patch", "arguments": "{\"input\":\"hello" } }] })),
        chunk(
            json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "\\nworld\"}" } }] }),
        ),
        chunk(json!({ "tool_calls": [{ "index": 1, "id": "b",
            "function": { "name": "files_write", "arguments": "{\"input\":\"x\"}" } }] })),
        chunk(json!({ "tool_calls": [{ "index": 2, "id": "r",
            "function": { "name": "files_read", "arguments": "{}" } }] })),
        finish("tool_calls"),
    ];
    let (converter, events) = plain(request, &lines);
    assert!(!converter.failed());
    let done: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.custom_tool_call_input.done")
        .collect();
    assert_eq!(done.len(), 2);
    assert_eq!(done[0]["input"], "hello\nworld");
    assert_eq!(done[1]["input"], "x");
    let output = events.last().unwrap()["response"]["output"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["type"], "custom_tool_call");
    assert_eq!(output[0]["name"], "apply_patch");
    assert_eq!(output[0]["input"], "hello\nworld");
    assert_eq!(output[0]["call_id"], "a");
    assert_eq!(output[1]["type"], "custom_tool_call");
    assert_eq!(output[1]["namespace"], "files");
    assert_eq!(output[1]["name"], "write");
    assert_eq!(output[2]["type"], "function_call");
    assert_eq!(output[2]["namespace"], "files");
    assert_eq!(output[2]["arguments"], "{}");
}

// -- reasoning --------------------------------------------------------------

#[test]
fn reasoning_text_is_its_own_content_and_names_the_field_it_came_in() {
    for (field, id) in [
        ("reasoning_content", "rs_rc_test"),
        ("reasoning", "rs_rf_test"),
        ("thinking", "rs_rc_test"),
    ] {
        let lines = [
            chunk(json!({ field: "Let me " })),
            chunk(json!({ field: "think." })),
            chunk(json!({ "content": "OK" })),
            finish("stop"),
        ];
        let (_, events) = run(json!({}), TEXT_MODE, None, &lines);
        assert_eq!(
            kinds(&events),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ],
            "{field}"
        );
        assert_eq!(
            events[2]["item"],
            json!({ "id": id, "type": "reasoning", "summary": [], "content": [] })
        );
        assert_eq!(events[3]["content_index"], 0);
        assert_eq!(events[5]["text"], "Let me think.");
        assert_eq!(
            events[6]["item"],
            json!({ "id": id, "type": "reasoning", "summary": [],
                    "content": [{ "type": "reasoning_text", "text": "Let me think." }] })
        );
        assert!(events[6]["item"].get("encrypted_content").is_none());
    }
}

/// Reasoning item and message item ids are unique when a reply has more than
/// one of either, and the indices follow the order they arrive in.
#[test]
fn reasoning_after_text_is_an_item_after_the_message() {
    let lines = [
        chunk(json!({ "content": "Hi" })),
        chunk(json!({ "reasoning": "late" })),
        chunk(json!({ "content": "Again" })),
        chunk(json!({ "reasoning": "later" })),
        finish("stop"),
    ];
    let (converter, events) = run(json!({}), TEXT_MODE, None, &lines);
    assert!(!converter.failed());
    let done: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.done")
        .collect();
    let seen: Vec<(u64, &str, &str)> = done
        .iter()
        .map(|e| {
            (
                e["output_index"].as_u64().unwrap(),
                e["item"]["type"].as_str().unwrap(),
                e["item"]["id"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        seen,
        [
            (0, "message", "msg_test"),
            (1, "reasoning", "rs_rf_test"),
            (2, "message", "msg_test_1"),
            (3, "reasoning", "rs_rf_test_1"),
        ]
    );
    let output = &events.last().unwrap()["response"]["output"];
    assert_eq!(output.as_array().unwrap().len(), 4);
}

/// The reasoning this translation returned goes back, in its own field, on
/// the assistant message it preceded, in the current turn only.
#[test]
fn reasoning_is_read_back_in_the_current_turn_in_its_own_field() {
    for (field, id) in [("reasoning_content", "rs_rc_x"), ("reasoning", "rs_rf_x")] {
        let request = json!({ "model": "m", "input": [
            { "type": "message", "role": "user", "content": "earlier" },
            { "type": "reasoning", "id": "rs_rc_old", "summary": [],
              "content": [{ "type": "reasoning_text", "text": "old turn" }] },
            { "type": "message", "role": "assistant", "content": "done before" },
            { "type": "message", "role": "user", "content": "fix it" },
            { "type": "reasoning", "id": id, "summary": [],
              "content": [{ "type": "reasoning_text", "text": "check the file" }] },
            { "type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "ok" },
        ]});
        let chat = from_responses_request(&request).unwrap();
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(
            roles(messages),
            ["user", "assistant", "user", "assistant", "tool"],
            "{messages:#?}"
        );
        assert!(
            messages[1].get("reasoning_content").is_none(),
            "earlier turn"
        );
        assert_eq!(messages[3][field], "check the file");
        assert_eq!(messages[3]["tool_calls"][0]["id"], "call_1");
        let other = if field == "reasoning" {
            "reasoning_content"
        } else {
            "reasoning"
        };
        assert!(messages[3].get(other).is_none());
    }
}

/// Reasoning of another provider (an id of its own, or encrypted) has no chat
/// input and is not read back; nor is reasoning left over after a user turn.
#[test]
fn reasoning_of_another_provider_is_not_read_back() {
    let chat = from_responses_request(&json!({ "input": [
        { "type": "message", "role": "user", "content": "go" },
        { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "s" }],
          "encrypted_content": "opaque", "content": [{ "type": "reasoning_text", "text": "x" }] },
        { "type": "message", "role": "assistant", "content": "ok" },
    ]}))
    .unwrap();
    assert_eq!(
        chat["messages"][1],
        json!({ "role": "assistant", "content": "ok" })
    );
    let chat = from_responses_request(&json!({ "input": [
        { "type": "message", "role": "user", "content": "go" },
        { "type": "reasoning", "id": "rs_rc_a", "summary": [],
          "content": [{ "type": "reasoning_text", "text": "unused" }] },
        { "type": "message", "role": "user", "content": "again" },
    ]}))
    .unwrap();
    assert!(!chat.to_string().contains("unused"), "{chat}");
}

#[test]
fn the_reasoning_ids_this_translation_minted_are_forgotten_for_a_native_upstream() {
    let mut request = json!({ "model": "m", "store": false, "input": [
        { "type": "message", "role": "user", "content": "go" },
        { "type": "reasoning", "id": "rs_rc_chat1", "summary": [],
          "content": [{ "type": "reasoning_text", "text": "t" }] },
        { "type": "reasoning", "id": "rs_upstream", "summary": [], "encrypted_content": "e" },
        { "type": "reasoning", "id": "rs_rf_signed", "summary": [], "encrypted_content": "e" },
        { "type": "function_call", "id": "fc_chat1_0", "call_id": "c", "name": "f", "arguments": "{}" },
    ]});
    forget_minted_reasoning_ids(request.as_object_mut().unwrap());
    let input = request["input"].as_array().unwrap();
    assert_eq!(input.len(), 5, "items are kept");
    assert!(input[1].get("id").is_none());
    assert_eq!(input[1]["content"][0]["text"], "t");
    assert_eq!(input[2]["id"], "rs_upstream");
    assert_eq!(
        input[3]["id"], "rs_rf_signed",
        "encrypted content is a real upstream's"
    );
    assert_eq!(input[4]["id"], "fc_chat1_0");
}

// -- translating ------------------------------------------------------------

/// A tool result that returned images keeps its text in place and the images
/// follow the group of results, in one user message.
#[test]
fn image_tool_results_follow_the_group_of_results() {
    let chat = from_responses_request(&json!({ "input": [
        { "type": "function_call_output", "call_id": "a", "output": [
            { "type": "input_text", "text": "first" },
            { "type": "input_image", "image_url": "https://example.com/image.png" } ] },
        { "type": "function_call_output", "call_id": "b", "output": "second" },
        { "role": "user", "content": "continue" },
    ]}))
    .unwrap();
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(roles(messages), ["tool", "tool", "user", "user"]);
    assert_eq!(messages[0]["content"], "first");
    assert_eq!(messages[1]["tool_call_id"], "b");
    assert_eq!(
        messages[2]["content"][0],
        json!({ "type": "text", "text": "Image returned by tool call a:" })
    );
    assert_eq!(messages[2]["content"][1]["type"], "image_url");
    assert_eq!(messages[3]["content"], "continue");
}

#[test]
fn more_fields_take_their_chat_spellings() {
    let chat = from_responses_request(&json!({
        "input": "x", "presence_penalty": 0.5, "frequency_penalty": 0.25, "seed": 7,
        "text": { "format": { "type": "json_schema", "name": "out", "description": "d",
                              "schema": { "type": "object" }, "strict": true } },
    }))
    .unwrap();
    assert_eq!(chat["presence_penalty"], 0.5);
    assert_eq!(chat["frequency_penalty"], 0.25);
    assert_eq!(chat["seed"], 7);
    assert_eq!(
        chat["response_format"],
        json!({ "type": "json_schema", "json_schema": {
            "name": "out", "description": "d", "schema": { "type": "object" }, "strict": true } })
    );
}

#[test]
fn a_call_without_a_call_id_is_refused() {
    for item in [
        json!({ "type": "function_call", "name": "f", "arguments": "{}" }),
        json!({ "type": "function_call_output", "output": "x" }),
        json!({ "type": "custom_tool_call", "call_id": "", "name": "f", "input": "x" }),
    ] {
        let error = from_responses_request(&json!({ "input": [item.clone()] }))
            .unwrap_err()
            .to_string();
        assert!(error.contains("call_id"), "{item}: {error}");
    }
}

// -- the strict check ------------------------------------------------------

#[test]
fn the_strict_check_names_what_would_be_dropped() {
    let refused = [
        (json!({ "input": "x", "truncation": "auto" }), "truncation"),
        (json!({ "input": "x", "background": true }), "background"),
        (json!({ "input": "x", "prompt": { "id": "p" } }), "prompt"),
        (
            json!({ "input": "x", "include": ["file_search_call.results"] }),
            "file_search_call",
        ),
        (
            json!({ "input": "x", "text": { "format": { "type": "xml" } } }),
            "text format",
        ),
        (
            json!({ "input": "x", "text": { "stop": "x" } }),
            "text.stop",
        ),
        (
            json!({ "input": "x", "text": { "verbosity": 3 } }),
            "text.verbosity",
        ),
        (
            json!({ "input": "x", "reasoning": { "budget": 1 } }),
            "reasoning.budget",
        ),
        (
            json!({ "input": "x", "reasoning": { "effort": 42 } }),
            "reasoning.effort",
        ),
        (
            json!({ "input": [{ "type": "item_reference", "id": "m" }] }),
            "item_reference",
        ),
        (
            json!({ "input": [{ "type": "web_search_call", "id": "w" }] }),
            "web_search_call",
        ),
        (
            json!({ "input": [{ "type": "local_shell_call", "call_id": "c" }] }),
            "local_shell_call",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_file", "file_id": "f" }] }] }),
            "input_file",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "file_id": "f" }] }] }),
            "input_image",
        ),
        (
            json!({ "input": [{ "role": "tool", "content": "x" }] }),
            "role",
        ),
        (
            json!({ "input": "x", "tools": [{ "type": "file_search" }] }),
            "file_search",
        ),
        (
            json!({ "input": "x", "tools": [{ "type": "local_shell" }] }),
            "local_shell",
        ),
        (
            json!({ "input": "x", "tools": [{ "type": "web_search" }], "tool_choice": "required" }),
            "web search",
        ),
        (
            json!({ "input": "x", "tools": [{ "type": "web_search" }], "tool_choice": { "type": "web_search" } }),
            "web_search",
        ),
        (
            json!({ "input": "x", "tool_choice": "required" }),
            "required",
        ),
        (
            json!({ "input": "x", "tool_choice": "sometimes" }),
            "sometimes",
        ),
        (
            json!({ "input": "x", "tool_choice": { "type": "function", "name": "f" } }),
            "not declared",
        ),
        (json!({ "input": [] }), "at least one message"),
        (json!({ "input": 3 }), "input"),
        (json!({ "input": "x", "conversation": "c" }), "stateless"),
    ];
    for (request, named) in refused {
        let reason = unsupported(&request).unwrap_or_else(|| panic!("{request} was accepted"));
        assert!(reason.contains(named), "{request}: {reason}");
    }
}

#[test]
fn the_strict_check_accepts_what_translates() {
    for request in [
        json!({ "input": "x" }),
        json!({ "instructions": "be brief" }),
        json!({ "input": [{ "role": "user", "content": "seven" }], "previous_response_id": null,
                "conversation": null, "store": true, "truncation": "disabled",
                "background": false }),
        json!({ "input": "x", "tools": [], "tool_choice": "auto" }),
        json!({ "input": "x", "tools": [{ "type": "web_search" }] }),
        json!({ "input": "x", "text": { "verbosity": "low" } }),
        json!({ "input": "x", "text": { "verbosity": null, "format": { "type": "text" } } }),
        json!({ "input": "x", "reasoning": { "summary": "auto" }, "include": ["reasoning.encrypted_content"] }),
        json!({ "input": "x", "tools": [{ "name": "untyped" }, { "type": "custom", "name": "p" }],
                "tool_choice": { "type": "allowed_tools", "mode": "auto", "tools": [] } }),
        json!({ "input": [
            { "type": "reasoning", "id": "rs", "summary": [] },
            { "role": "developer", "content": [{ "type": "input_text", "text": "x" }] },
            { "type": "function_call", "call_id": "c", "name": "f" },
            { "type": "function_call_output", "call_id": "c", "output": { "any": "json" } },
        ] }),
        freeform_request(),
    ] {
        assert_eq!(unsupported(&request), None, "{request}");
        assert!(from_responses_request(&request).is_ok(), "{request}");
    }
}

// -- a truthful finish -------------------------------------------------------

#[test]
fn a_truncated_reply_is_incomplete_when_asked() {
    for (finish_reason, reason) in [
        ("length", "max_output_tokens"),
        ("content_filter", "content_filter"),
    ] {
        let lines = [
            chunk(json!({ "content": "partial" })),
            chunk(json!({ "tool_calls": [{ "index": 0, "id": "a",
                "function": { "name": "f", "arguments": "{}" } }] })),
            finish(finish_reason),
            "data: [DONE]".to_string(),
        ];
        let (converter, events) = run(json!({}), TRUTHFUL, None, &lines);
        assert!(!converter.failed());
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["status"], "incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], reason);
        let output = last["response"]["output"].as_array().unwrap();
        assert_eq!(output[0]["status"], "incomplete");
        assert_eq!(output[1]["status"], "incomplete");
        assert!(!kinds(&events).contains(&"response.completed"));
        // The whole-reply form says the same.
        let response = StreamConverter::with_ids("m", &json!({}), "resp_t", "msg_t", 1)
            .options(TRUTHFUL)
            .fold(lines.iter().map(String::as_str));
        assert_eq!(response["status"], "incomplete");
    }
}

#[test]
fn a_cutoff_keeps_complete_parallel_calls_when_reporting_tool_truncation() {
    let options = Options {
        report_tool_truncation: true,
        ..Options::default()
    };
    for (reason, detail) in [
        ("length", "max_output_tokens"),
        ("content_filter", "content_filter"),
    ] {
        // Call 1 finishes while call 0 is still receiving arguments.
        let lines = [
            chunk(json!({ "tool_calls": [
                { "index": 0, "function": { "name": "a", "arguments": "{" } },
                { "index": 1, "function": { "name": "b", "arguments": "{}" } }
            ] })),
            chunk(json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "\"x\":" } }] })),
            finish(reason),
        ];
        let (_, events) = run(json!({}), options, None, &lines);
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        let response = &last["response"];
        assert_eq!(response["incomplete_details"]["reason"], detail);
        let output = response["output"].as_array().unwrap();
        assert_eq!(output[0]["status"], "incomplete");
        assert_eq!(output[0]["arguments"], r#"{"x":"#);
        assert_eq!(output[1]["status"], "completed");
        let done: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| &e["item"])
            .collect();
        assert_eq!(done, [&output[0], &output[1]]);

        let (_, default) = plain(json!({}), &lines);
        assert_eq!(default.last().unwrap()["type"], "response.completed");
    }
}

#[test]
fn a_cutoff_uses_the_last_fragment_for_unwrapped_freeform_input() {
    let options = Options {
        report_tool_truncation: true,
        ..Options::default()
    };
    for reason in ["length", "content_filter"] {
        let lines = [
            chunk(json!({ "tool_calls": [
                { "index": 3, "function": { "name": "apply_patch", "arguments": "be" } },
                { "index": 7, "function": { "name": "files_write", "arguments": "hello" } }
            ] })),
            chunk(json!({ "tool_calls": [{ "index": 3, "function": { "arguments": "gi" } }] })),
            chunk(json!({ "tool_calls": [{ "index": 7, "function": { "arguments": "" } }] })),
            finish(reason),
        ];
        let (_, events) = run(freeform_request(), options, None, &lines);
        let response = &events.last().unwrap()["response"];
        assert_eq!(response["status"], "incomplete");
        let items = &response["output"];
        assert_eq!(items[0]["input"], "begi");
        assert_eq!(items[0]["status"], "incomplete");
        assert_eq!(items[1]["input"], "hello");
        assert_eq!(items[1]["status"], "completed");
        let done: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| &e["item"])
            .collect();
        assert_eq!(done, [&items[0], &items[1]]);
    }
}

#[test]
fn a_name_fragment_alone_can_be_the_last_part_of_a_freeform_call() {
    let options = Options {
        report_tool_truncation: true,
        ..Options::default()
    };
    let lines = [
        chunk(json!({ "tool_calls": [
            { "index": 0, "function": { "name": "apply_", "arguments": "begin" } },
            { "index": 1, "function": { "name": "files_write", "arguments": "hello" } }
        ] })),
        chunk(json!({ "tool_calls": [{ "index": 0, "function": { "name": "patch" } }] })),
        chunk(json!({ "tool_calls": [{ "index": 1, "function": { "name": "" } }] })),
        finish("length"),
    ];
    let (_, events) = run(freeform_request(), options, None, &lines);
    let items = &events.last().unwrap()["response"]["output"];
    assert_eq!(items[0]["name"], "apply_patch");
    assert_eq!(items[0]["status"], "incomplete");
    assert_eq!(items[1]["status"], "completed");
}

#[test]
fn a_cutoff_keeps_json_checks_for_wrapped_and_ordinary_calls() {
    let options = Options {
        report_tool_truncation: true,
        ..Options::default()
    };
    let lines = [
        chunk(json!({ "tool_calls": [
            { "index": 0, "function": { "name": "apply_patch", "arguments": "plain" } },
            { "index": 1, "function": { "name": "files_read", "arguments": "plain" } },
            { "index": 2, "function": { "name": "apply_patch", "arguments": "  {\"input\":\"part" } },
            { "index": 3, "function": { "name": "apply_patch", "arguments": "" } },
            { "index": 4, "function": { "name": "files_write", "arguments": "{\"input\":\"done\"}" } }
        ] })),
        finish("length"),
    ];
    let (_, events) = run(freeform_request(), options, None, &lines);
    let output = &events.last().unwrap()["response"]["output"];
    assert_eq!(output[0]["status"], "completed");
    for i in 1..=3 {
        assert_eq!(output[i]["status"], "incomplete");
    }
    assert_eq!(output[4]["input"], "done");
    assert_eq!(output[4]["status"], "completed");
}

#[test]
fn reporting_tool_truncation_leaves_text_and_unknown_finishes_alone() {
    let options = Options {
        report_tool_truncation: true,
        ..Options::default()
    };
    let text = chunk(json!({ "content": "partial" }));
    let call = chunk(json!({ "tool_calls": [{ "function": { "name": "f", "arguments": "{" } }] }));
    for lines in [[text, finish("length")], [call, finish("mystery")]] {
        let (_, events) = run(json!({}), options, None, &lines);
        assert_eq!(events.last().unwrap()["type"], "response.completed");
    }
}

#[test]
fn every_finish_is_completed_unless_asked_otherwise() {
    for reason in ["stop", "tool_calls", "function_call"] {
        let lines = [chunk(json!({ "content": "x" })), finish(reason)];
        let (_, events) = run(json!({}), TRUTHFUL, None, &lines);
        assert_eq!(
            events.last().unwrap()["type"],
            "response.completed",
            "{reason}"
        );
        assert_eq!(
            events.last().unwrap()["response"]["output"][0]["status"],
            "completed"
        );
    }
}

#[test]
fn a_finish_reason_nobody_knows_is_a_failure_when_asked() {
    let lines = [chunk(json!({ "content": "x" })), finish("mystery")];
    let (converter, events) = run(json!({}), TRUTHFUL, None, &lines);
    assert!(converter.failed());
    let failure = converter.failure().unwrap();
    assert_eq!(failure.kind, super::super::FailureKind::Unsupported);
    assert!(failure.detail.contains("mystery"));
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    // Without the option it is a completed reply, as it was.
    let (converter, events) = plain(json!({}), &lines);
    assert!(!converter.failed());
    assert_eq!(events.last().unwrap()["type"], "response.completed");
}

// -- failures that say why --------------------------------------------------

#[test]
fn a_failed_reply_says_why_and_a_generic_one_quotes_nothing() {
    let cases: [(Vec<String>, super::super::FailureKind); 3] = [
        (
            vec![format!(
                "data: {}",
                json!({ "error": { "message": "echo of the prompt: SECRET-SENTINEL" } })
            )],
            super::super::FailureKind::Upstream,
        ),
        (
            vec![chunk(json!({ "content": "partial" }))],
            super::super::FailureKind::Malformed,
        ),
        (
            vec![
                chunk(json!({ "content": "partial" })),
                "data: [DONE]".to_string(),
            ],
            super::super::FailureKind::Malformed,
        ),
    ];
    for (lines, kind) in cases {
        let (converter, events) = plain(json!({}), &lines);
        let failure = converter.failure().expect("a failure");
        assert_eq!(failure.kind, kind);
        let message = events.last().unwrap()["response"]["error"]["message"]
            .as_str()
            .unwrap();
        assert_eq!(
            message, failure.detail,
            "by default the detail is the message"
        );

        let generic = Options {
            generic_errors: true,
            ..Options::default()
        };
        let (converter, events) = run(json!({}), generic, None, &lines);
        let failure = converter.failure().unwrap();
        let message = events.last().unwrap()["response"]["error"]["message"]
            .as_str()
            .unwrap();
        assert_eq!(message, kind.summary());
        assert!(!message.contains("SECRET"), "{message}");
        assert_eq!(failure.kind, kind);
    }
    let upstream = Failure::upstream("echo SECRET-SENTINEL");
    assert!(upstream.detail.contains("SECRET"));
    assert!(!upstream.kind.as_str().contains("SECRET"));
}

#[test]
fn a_reply_can_be_ended_from_outside() {
    let mut converter = StreamConverter::with_ids("m", &json!({}), "resp_t", "msg_t", 1);
    converter.line(&chunk(json!({ "content": "x" })));
    let out = converter.abort(Failure::limit("too long"));
    let events = events(&out);
    assert_eq!(kinds(&events), ["response.failed"]);
    assert!(converter.failed());
    assert_eq!(converter.abort(Failure::limit("again")), "");
    assert_eq!(converter.finish(), "");
}

// -- bounds -----------------------------------------------------------------

fn limited(lines: &[String]) -> (StreamConverter, Vec<Value>) {
    run(json!({}), Options::default(), Some(BOUNDS), lines)
}

fn assert_limit(converter: &StreamConverter, events: &[Value]) {
    let failure = converter.failure().expect("a failure");
    assert_eq!(
        failure.kind,
        super::super::FailureKind::Limit,
        "{failure:?}"
    );
    assert_eq!(events.last().unwrap()["type"], "response.failed");
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.failed")
            .count(),
        1
    );
}

#[test]
fn a_reply_can_hold_what_the_limits_allow_and_no_more() {
    // At the bound: fine.
    let lines = [chunk(json!({ "content": "x".repeat(16) })), finish("stop")];
    let (converter, events) = limited(&lines);
    assert!(!converter.failed());
    assert_eq!(events.last().unwrap()["type"], "response.completed");

    // Text and refusal share one bound, in either order.
    for (first, second) in [("refusal", "content"), ("content", "refusal")] {
        let lines = [
            chunk(json!({ first: "x".repeat(16) })),
            chunk(json!({ second: "x" })),
            finish("stop"),
        ];
        let (converter, events) = limited(&lines);
        assert_limit(&converter, &events);
    }

    // Reasoning has a bound of its own, apart from the text.
    let lines = [
        chunk(json!({ "reasoning_content": "x".repeat(16) })),
        chunk(json!({ "content": "y".repeat(16) })),
        finish("stop"),
    ];
    let (converter, _) = limited(&lines);
    assert!(!converter.failed());
    let lines = [
        chunk(json!({ "reasoning_content": "x".repeat(16) })),
        chunk(json!({ "reasoning_content": "x" })),
    ];
    let (converter, events) = limited(&lines);
    assert_limit(&converter, &events);

    // The bound is on the whole reply: an answer between two reasoning items
    // does not give back what the first one held.
    let lines = [
        chunk(json!({ "reasoning_content": "x".repeat(16) })),
        chunk(json!({ "content": "y" })),
        chunk(json!({ "reasoning_content": "x".repeat(16) })),
    ];
    let (converter, events) = limited(&lines);
    assert_limit(&converter, &events);
    // Within it, both items fit.
    let lines = [
        chunk(json!({ "reasoning_content": "x".repeat(8) })),
        chunk(json!({ "content": "y" })),
        chunk(json!({ "reasoning_content": "x".repeat(8) })),
        finish("stop"),
    ];
    let (converter, _) = limited(&lines);
    assert!(!converter.failed());
}

#[test]
fn tool_calls_and_their_arguments_are_bounded() {
    let call = |index: u64, arguments: &str| {
        chunk(json!({ "tool_calls": [{ "index": index, "id": "a",
            "function": { "name": "f", "arguments": arguments } }] }))
    };
    let (converter, _) = limited(&[call(0, "{}"), call(1, "{}"), finish("tool_calls")]);
    assert!(!converter.failed());
    let (converter, events) = limited(&[call(0, "{}"), call(2, "{}")]);
    assert_limit(&converter, &events);
    let (converter, events) = limited(&[call(0, &"x".repeat(16)), call(0, "x")]);
    assert_limit(&converter, &events);

    // A name sent in pieces, with no arguments, is bounded too.
    let piece =
        |name: &str| chunk(json!({ "tool_calls": [{ "index": 0, "function": { "name": name } }] }));
    let (converter, _) = limited(&[
        piece(&"n".repeat(8)),
        piece(&"n".repeat(8)),
        finish("tool_calls"),
    ]);
    assert!(!converter.failed());
    let (converter, events) = limited(&[piece(&"n".repeat(8)), piece(&"n".repeat(9))]);
    assert_limit(&converter, &events);
}

#[test]
fn nothing_is_bounded_without_limits() {
    let lines = [
        chunk(json!({ "content": "x".repeat(1 << 16) })),
        finish("stop"),
    ];
    let (converter, _) = plain(json!({}), &lines);
    assert!(!converter.failed());
}
