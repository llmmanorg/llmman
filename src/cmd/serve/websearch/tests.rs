//! Hosted web search against a scripted engine and a scripted service.

use std::collections::BTreeMap;
use std::sync::Mutex;

use axum::extract::Request;
use axum::Router;

use super::super::aggregation;
use super::super::anthropic::{anthropic_messages_to, count_tokens_on};
use super::super::inference_tests::{finished, value};
use super::super::openai::{forward_openai_request, proxy_openai_generation_to};
use super::super::responses::{remote_responses, RESPONSES_INPUT_TOKENS_ROUTE, RESPONSES_ROUTE};
use super::super::running_key;
use super::super::spend::Spend;
use super::super::test_support::{
    ledger_of, remote_target, running_model_fixture, serve_router, serve_router_with, test_inner,
};
use super::super::usage_tests::HeldCatalog;
use super::*;
use crate::config::{SearchKey, SearchServiceSettings, SearchSettings};
use crate::credentials::Secret;
use crate::testserver::{server, Server};

const KEY: &str = "sk-search-0123456789";
const MODEL: &str = "qwen3.5:0.8b";

/// Every body the engine was sent, as sent.
type Asked = Arc<Mutex<Vec<Bytes>>>;

/// An engine that answers these streams in order, then the last for good.
async fn engine(replies: Vec<String>) -> (u16, Asked) {
    let asked = Asked::default();
    let seen = asked.clone();
    let app = Router::new().fallback(move |req: Request| {
        let (seen, replies) = (seen.clone(), replies.clone());
        async move {
            let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                .await
                .unwrap();
            let mut seen = seen.lock().unwrap();
            let reply = replies[seen.len().min(replies.len() - 1)].clone();
            seen.push(body);
            ([("content-type", "text/event-stream")], reply)
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (port, asked)
}

fn sent(asked: &Asked, round: usize) -> Value {
    serde_json::from_slice(&asked.lock().unwrap()[round]).unwrap()
}

/// One stream of chat-completion deltas with its ending.
fn stream(deltas: &[Value], reason: &str, usage: (u64, u64)) -> String {
    let mut out = String::new();
    for delta in deltas {
        let chunk = json!({ "choices": [{ "index": 0, "delta": delta, "finish_reason": null }] });
        out.push_str(&format!("data: {chunk}\n\n"));
    }
    let end = json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }] });
    let usage = json!({ "choices": [], "usage": {
        "prompt_tokens": usage.0, "completion_tokens": usage.1, "total_tokens": usage.0 + usage.1
    }});
    out + &format!("data: {end}\n\ndata: {usage}\n\ndata: [DONE]\n\n")
}

fn call(index: u64, name: &str, arguments: &str) -> Value {
    json!({ "tool_calls": [{ "index": index, "id": format!("call_{index}"), "type": "function",
                             "function": { "name": name, "arguments": arguments } }] })
}

fn searches(query: &str) -> String {
    let arguments = json!({ "query": query }).to_string();
    stream(
        &[
            json!({ "content": "Looking." }),
            call(0, "web_search", &arguments),
        ],
        "tool_calls",
        (100, 10),
    )
}

fn answers(text: &str) -> String {
    stream(&[json!({ "content": text })], "stop", (150, 20))
}

/// A service with one result, and the state that asks it.
fn searching() -> (AppState, Server) {
    let service = server();
    service.fake.on(
        "/search",
        vec![(
            200,
            json!({ "results": [{ "title": "A", "url": "https://a.com/x",
                                  "content": "snippet of a" }] }),
        )],
    );
    (configured(&service.origin), service)
}

fn configured(url: &str) -> AppState {
    let tavily = SearchServiceSettings {
        url: Some(url.to_string()),
        key_env: Some(None),
        key: SearchKey {
            api_key: Some(Secret::new(KEY.into())),
            external: None,
        },
    };
    let mut inner = test_inner(std::env::temp_dir());
    inner.web_search = Arc::new(
        Search::new(&SearchSettings {
            provider: "tavily".into(),
            fetch: None,
            services: BTreeMap::from([("tavily".to_string(), tavily)]),
        })
        .unwrap(),
    );
    AppState(Arc::new(inner))
}

fn plain() -> AppState {
    AppState(Arc::new(test_inner(std::env::temp_dir())))
}

async fn messages(state: &AppState, target: Target, req: &Value) -> Response {
    anthropic_messages_to(
        state,
        &HeaderMap::new(),
        req,
        MODEL.into(),
        target,
        ActivityGuard::new(state, MODEL),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0))
}

async fn generation(state: &AppState, target: Target, route: &str, req: &Value) -> Response {
    proxy_openai_generation_to(
        state,
        &HeaderMap::new(),
        req.clone(),
        route,
        MODEL,
        MODEL.into(),
        target,
        ActivityGuard::new(state, MODEL),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0))
}

async fn text(reply: Response) -> String {
    let body = axum::body::to_bytes(reply.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(body.to_vec()).unwrap()
}

async fn object(reply: Response) -> Value {
    serde_json::from_str(&text(reply).await).unwrap()
}

fn events(sse: &str) -> Vec<Value> {
    sse.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

fn ask_messages(tool: Value) -> Value {
    let mut search = json!({ "type": "web_search_20250305", "name": "web_search" });
    search
        .as_object_mut()
        .unwrap()
        .extend(tool.as_object().unwrap().clone());
    json!({
        "model": MODEL,
        "max_tokens": 1000,
        "system": "Be brief.",
        "tools": [{ "name": "Read", "input_schema": { "type": "object" } }, search],
        "messages": [{ "role": "user", "content": "what is new?" }]
    })
}

#[tokio::test]
async fn a_messages_client_gets_the_search_and_a_cited_answer_in_one_reply() {
    let answer = "New: [A](https://a.com/x).";
    for streamed in [false, true] {
        let (state, service) = searching();
        let (port, asked) = engine(vec![searches("news"), answers(answer)]).await;
        let mut req = ask_messages(json!({}));
        req["stream"] = json!(streamed);
        let reply = messages(&state, Target::Local(port), &req).await;
        assert_eq!(reply.status(), StatusCode::OK);
        let (content, usage, stop) = if streamed {
            let events = events(&text(reply).await);
            assert_eq!(events.last().unwrap()["type"], "message_stop");
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e["type"] == "message_start")
                    .count(),
                1
            );
            // Each block opened once, in order, and closed.
            let indices = |kind: &str| -> Vec<u64> {
                events
                    .iter()
                    .filter(|e| e["type"] == kind)
                    .map(|e| e["index"].as_u64().unwrap())
                    .collect()
            };
            assert_eq!(indices("content_block_start"), [0, 1, 2, 3]);
            assert_eq!(indices("content_block_stop"), [0, 1, 2, 3]);
            let mut blocks: Vec<Value> = events
                .iter()
                .filter(|e| e["type"] == "content_block_start")
                .map(|e| e["content_block"].clone())
                .collect();
            for event in events.iter().filter(|e| e["type"] == "content_block_delta") {
                let block = &mut blocks[event["index"].as_u64().unwrap() as usize];
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap() {
                    "text_delta" => {
                        let so_far = block["text"].as_str().unwrap().to_string();
                        block["text"] = json!(so_far + delta["text"].as_str().unwrap());
                    }
                    "input_json_delta" => {
                        block["input"] =
                            serde_json::from_str(delta["partial_json"].as_str().unwrap()).unwrap()
                    }
                    "citations_delta" => block["citations"] = json!([delta["citation"]]),
                    other => panic!("{other}"),
                }
            }
            let end = events
                .iter()
                .find(|e| e["type"] == "message_delta")
                .unwrap()
                .clone();
            (
                Value::Array(blocks),
                end["usage"].clone(),
                end["delta"]["stop_reason"].clone(),
            )
        } else {
            let reply = object(reply).await;
            (
                reply["content"].clone(),
                reply["usage"].clone(),
                reply["stop_reason"].clone(),
            )
        };
        assert_eq!(content[0], json!({ "type": "text", "text": "Looking." }));
        assert_eq!(content[1]["type"], "server_tool_use");
        assert_eq!(content[1]["input"], json!({ "query": "news" }));
        assert_eq!(content[2]["type"], "web_search_tool_result");
        assert_eq!(content[2]["tool_use_id"], content[1]["id"]);
        assert_eq!(content[2]["content"][0]["url"], "https://a.com/x");
        assert_eq!(content[3]["text"], answer);
        assert_eq!(content[3]["citations"][0]["url"], "https://a.com/x");
        assert_eq!(content[3]["citations"][0]["cited_text"], "snippet of a");
        assert_eq!(content.as_array().unwrap().len(), 4);
        assert_eq!(stop, "end_turn");
        // The last prompt, and all that was generated.
        assert_eq!(usage["input_tokens"], 150);
        assert_eq!(usage["output_tokens"], 30);
        assert_eq!(usage["server_tool_use"]["web_search_requests"], 1);

        assert_eq!(service.fake.hits("/search").len(), 1);
        let (first, second) = (sent(&asked, 0), sent(&asked, 1));
        assert_eq!(first["tools"][1]["function"]["name"], "web_search");
        let conversation = second["messages"].as_array().unwrap();
        let before = first["messages"].as_array().unwrap();
        assert_eq!(&conversation[..before.len()], &before[..]);
        let added = &conversation[before.len()..];
        assert_eq!(added[0]["role"], "assistant");
        assert_eq!(added[0]["content"], "Looking.");
        assert_eq!(added[0]["tool_calls"][0]["id"], "call_0");
        assert_eq!(added[1]["role"], "tool");
        assert_eq!(added[1]["tool_call_id"], "call_0");
        assert!(added[1]["content"]
            .as_str()
            .unwrap()
            .contains("snippet of a"));
        assert_eq!(added.len(), 2);
        // The client's limit is for the whole reply.
        assert_eq!(second["max_tokens"], 990);
    }
}

#[tokio::test]
async fn a_responses_client_gets_web_search_call_items_and_annotations() {
    let answer = "É: https://a.com/x";
    for streamed in [false, true] {
        let (state, _service) = searching();
        let (port, asked) = engine(vec![searches("news"), answers(answer)]).await;
        let req = json!({
            "model": MODEL, "input": "what is new?", "stream": streamed,
            "tools": [{ "type": "web_search", "external_web_access": false }],
            "tool_choice": { "type": "web_search" },
            "include": ["web_search_call.action.sources"],
        });
        let reply = generation(&state, Target::Local(port), RESPONSES_ROUTE, &req).await;
        assert_eq!(reply.status(), StatusCode::OK);
        let response = if streamed {
            let events = events(&text(reply).await);
            let numbers: Vec<u64> = events
                .iter()
                .map(|e| e["sequence_number"].as_u64().unwrap())
                .collect();
            assert_eq!(numbers, (0..events.len() as u64).collect::<Vec<_>>());
            let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
            let at = |kind: &str| kinds.iter().position(|k| *k == kind).expect(kind);
            assert!(
                at("response.output_text.done") < at("response.web_search_call.in_progress"),
                "{kinds:?}"
            );
            assert!(
                at("response.web_search_call.in_progress")
                    < at("response.web_search_call.searching")
            );
            assert!(
                at("response.web_search_call.searching") < at("response.web_search_call.completed")
            );
            at("response.output_text.annotation.added");
            let last = events.last().unwrap();
            assert_eq!(last["type"], "response.completed");
            // What was streamed is what the final object holds.
            let done: Vec<&Value> = events
                .iter()
                .filter(|e| e["type"] == "response.output_item.done")
                .map(|e| &e["item"])
                .collect();
            let held: Vec<&Value> = last["response"]["output"]
                .as_array()
                .unwrap()
                .iter()
                .collect();
            assert_eq!(done, held);
            last["response"].clone()
        } else {
            object(reply).await
        };
        let output = response["output"].as_array().unwrap();
        let kinds: Vec<&str> = output.iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["message", "web_search_call", "message"]);
        assert_eq!(output[1]["status"], "completed");
        assert_eq!(output[1]["action"]["query"], "news");
        assert_eq!(output[1]["action"]["sources"][0]["url"], "https://a.com/x");
        assert_eq!(
            output[2]["content"][0]["annotations"],
            json!([{ "type": "url_citation", "start_index": 3, "end_index": 18,
                     "url": "https://a.com/x", "title": "A" }])
        );
        // The client's own tool is echoed, not the function in its place.
        assert_eq!(response["tools"], req["tools"]);
        assert_eq!(
            sent(&asked, 0)["tool_choice"]["function"]["name"],
            "web_search"
        );
        // Forced once: the model must be able to answer.
        assert_eq!(sent(&asked, 1)["tool_choice"], "auto");
    }
}

/// With search configured, a request that asks for none reaches the engine
/// with the bytes it would have without; and without it configured, one that
/// asks is offered nothing.
#[tokio::test]
async fn other_requests_reach_the_engine_byte_for_byte_as_before() {
    let tool = json!({ "type": "function", "name": "web_search", "parameters": {} });
    let own = json!({ "name": "web_search", "input_schema": { "type": "object" } });
    let requests = [
        (
            "/v1/messages",
            json!({ "model": MODEL, "max_tokens": 9, "tools": [own], "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "a" },
                    { "type": "server_tool_use", "id": "s", "name": "web_search", "input": {} },
                    { "type": "web_search_tool_result", "tool_use_id": "s", "content": [] },
                    { "type": "text", "text": "b" }
                ]},
                { "role": "user", "content": "and?" }
            ]}),
        ),
        (
            RESPONSES_ROUTE,
            json!({ "model": MODEL, "input": [
                { "role": "user", "content": "hi" },
                { "type": "web_search_call", "id": "ws_1", "status": "completed" }
            ], "tools": [tool], "stream": true }),
        ),
        (
            "/v1/chat/completions",
            json!({ "model": MODEL, "stream": true, "web_search_options": {},
                    "messages": [{ "role": "user", "content": "hi" }] }),
        ),
    ];
    let (state, service) = searching();
    let (port, asked) = engine(vec![answers("ok")]).await;
    for (route, req) in &requests {
        for state in [&plain(), &state] {
            let target = Target::Local(port);
            let reply = match *route {
                "/v1/messages" => messages(state, target, req).await,
                route => generation(state, target, route, req).await,
            };
            text(reply).await;
        }
        let bodies: Vec<Bytes> = asked.lock().unwrap().drain(..).collect();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0], bodies[1], "{route}");
    }
    assert!(service.fake.hits("/search").is_empty());

    let reply = messages(&plain(), Target::Local(port), &ask_messages(json!({}))).await;
    assert_eq!(object(reply).await["content"][0]["text"], "ok");
    let tools = sent(&asked, 0)["tools"].clone();
    assert_eq!(tools.as_array().unwrap().len(), 1, "{tools}");
}

/// A peer may have no search of its own: it counts the function this daemon
/// offers its model.
#[tokio::test]
async fn a_token_count_includes_the_offered_function() {
    let (state, _service) = searching();
    let (port, asked) = engine(vec!["{}".into()]).await;
    let req = json!({ "model": MODEL, "input": "hi", "tools": [{ "type": "web_search" }] });
    let peer = aggregation::target(&state, format!("http://127.0.0.1:{port}"));
    for (target, name) in [
        (Target::Local(port), "/tools/0/function/name"),
        (peer, "/tools/0/name"),
    ] {
        let reply = forward_openai_request(
            &state,
            &HeaderMap::new(),
            req.clone(),
            target,
            ActivityGuard::new(&state, MODEL),
            None,
            RESPONSES_INPUT_TOKENS_ROUTE,
        )
        .await
        .unwrap_or_else(|e| panic!("{:#}", e.0));
        text(reply).await;
        let last = asked.lock().unwrap().len() - 1;
        let body = sent(&asked, last);
        assert_eq!(body.pointer(name), Some(&json!("web_search")), "{body}");
    }
    // Nor does a peer add a search that only it has.
    for (state, offered) in [(state, vec![true; 2]), (plain(), vec![true])] {
        let peer = aggregation::target(&state, format!("http://127.0.0.1:{port}"));
        let guard = ActivityGuard::new(&state, MODEL);
        let (headers, req) = (HeaderMap::new(), ask_messages(json!({})));
        let _ = count_tokens_on(&state, &headers, &req, MODEL.into(), peer, guard).await;
        let last = asked.lock().unwrap().len() - 1;
        let body = sent(&asked, last);
        let tools = body["tools"].as_array().unwrap().iter();
        let ours: Vec<_> = tools.map(|t| t.get("input_schema").is_some()).collect();
        assert_eq!(ours, offered, "{body}");
    }
}

/// The client runs its own tools, so the reply ends with the searches made
/// and its calls left to it.
#[tokio::test]
async fn a_round_that_also_calls_the_clients_tool_ends_there() {
    let mixed = stream(
        &[
            call(0, "Read", r#"{"path":"x"}"#),
            call(1, "web_search", r#"{"query":"news"}"#),
        ],
        "tool_calls",
        (100, 10),
    );
    for streamed in [false, true] {
        let (state, service) = searching();
        let (port, asked) = engine(vec![mixed.clone()]).await;
        let mut req = ask_messages(json!({}));
        req["stream"] = json!(streamed);
        let reply = messages(&state, Target::Local(port), &req).await;
        let kinds: Vec<String> = if streamed {
            let events = events(&text(reply).await);
            let stops = events
                .iter()
                .filter(|e| e["type"] == "content_block_stop")
                .count();
            assert_eq!(stops, 3);
            let end = events
                .iter()
                .find(|e| e["type"] == "message_delta")
                .unwrap();
            assert_eq!(end["delta"]["stop_reason"], "tool_use");
            events
                .iter()
                .filter(|e| e["type"] == "content_block_start")
                .map(|e| e["content_block"]["type"].as_str().unwrap().to_string())
                .collect()
        } else {
            let reply = object(reply).await;
            assert_eq!(reply["stop_reason"], "tool_use");
            reply["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b["type"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(
            kinds,
            ["tool_use", "server_tool_use", "web_search_tool_result"]
        );
        assert_eq!(asked.lock().unwrap().len(), 1);
        assert_eq!(service.fake.hits("/search").len(), 1);
    }
}

/// A model that never stops searching is stopped.
#[tokio::test]
async fn the_clients_limit_and_the_hard_limit_end_the_searches() {
    for (tool, allowed) in [(json!({ "max_uses": 2 }), 2), (json!({}), 10)] {
        let (state, service) = searching();
        let (port, asked) = engine(vec![searches("again")]).await;
        let reply = messages(&state, Target::Local(port), &ask_messages(tool)).await;
        let reply = object(reply).await;
        assert_eq!(service.fake.hits("/search").len(), allowed);
        // The searches, the one refused, and the last word without the tool.
        let rounds = asked.lock().unwrap().len();
        assert_eq!(rounds, allowed + 2);
        assert_eq!(
            sent(&asked, rounds - 1)["tools"].as_array().unwrap().len(),
            1
        );
        let codes: Vec<&Value> = reply["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["content"].get("error_code"))
            .collect();
        assert_eq!(codes, ["max_uses_exceeded"]);
        assert_eq!(reply["stop_reason"], "end_turn");
        assert_eq!(
            reply["usage"]["server_tool_use"]["web_search_requests"],
            allowed
        );
    }
}

/// The model hears that it failed; what went wrong is for the log.
#[tokio::test]
async fn a_failed_search_is_reported_and_the_model_answers_anyway() {
    for (status, code) in [(401, "unavailable"), (429, "too_many_requests")] {
        let service = server();
        service.fake.on(
            "/search",
            vec![(status, json!({ "error": "inner detail" }))],
        );
        let state = configured(&service.origin);
        let (port, asked) = engine(vec![searches("news"), answers("I could not look.")]).await;
        let reply = messages(&state, Target::Local(port), &ask_messages(json!({}))).await;
        let reply = object(reply).await;
        assert_eq!(reply["content"][2]["content"]["error_code"], code);
        assert_eq!(reply["content"][3]["text"], "I could not look.");
        assert!(reply["usage"].get("server_tool_use").is_none());
        let told = sent(&asked, 1)["messages"].to_string();
        assert!(told.contains(code), "{told}");
        for said in [told, reply.to_string()] {
            assert!(!said.contains("inner detail") && !said.contains(KEY));
        }
    }
}

#[tokio::test]
async fn a_malformed_call_or_a_broken_later_round_does_not_hang_or_pass_for_an_answer() {
    let (state, service) = searching();
    let bad = stream(&[call(0, "web_search", "{\"q")], "tool_calls", (1, 1));
    let (port, asked) = engine(vec![bad, "data: {\"choices\":[]}\n\n".into()]).await;
    let reply = messages(&state, Target::Local(port), &ask_messages(json!({}))).await;
    assert_eq!(reply.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(object(reply).await["type"], "error");
    assert!(service.fake.hits("/search").is_empty());
    let repeated = &sent(&asked, 1)["messages"][2]["tool_calls"][0]["function"];
    assert_eq!(repeated["arguments"], "{}");

    // Cut off by the token limit, the call may be half a call.
    let cut = stream(
        &[call(0, "web_search", "{\"query\":\"ne")],
        "length",
        (1, 1),
    );
    let (port, asked) = engine(vec![cut]).await;
    let reply = messages(&state, Target::Local(port), &ask_messages(json!({}))).await;
    assert_eq!(object(reply).await["stop_reason"], "max_tokens");
    assert_eq!(asked.lock().unwrap().len(), 1);

    // A whole call that used up the limit leaves nothing to answer with.
    let spent = stream(
        &[call(0, "web_search", r#"{"query":"news"}"#)],
        "tool_calls",
        (1, 1000),
    );
    let (port, asked) = engine(vec![spent]).await;
    let reply = messages(&state, Target::Local(port), &ask_messages(json!({}))).await;
    assert_eq!(object(reply).await["stop_reason"], "max_tokens");
    assert_eq!(asked.lock().unwrap().len(), 1);
}

/// Tells its channel when it is dropped.
struct Gone(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for Gone {
    fn drop(&mut self) {
        if let Some(gone) = self.0.take() {
            let _ = gone.send(());
        }
    }
}

/// The search under way is given up with the client.
#[tokio::test]
async fn a_client_that_leaves_in_mid_search_ends_the_search() {
    let (arrived, has_arrived) = tokio::sync::oneshot::channel();
    let (gone, is_gone) = tokio::sync::oneshot::channel();
    let signals = Arc::new(Mutex::new(Some((arrived, Gone(Some(gone))))));
    let app = Router::new().fallback(move || {
        let signals = signals.lock().unwrap().take();
        async move {
            let (arrived, _gone) = signals.expect("one search");
            let _ = arrived.send(());
            // Never answers.
            std::future::pending::<()>().await;
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let state = configured(&origin);
    let (port, asked) = engine(vec![searches("news")]).await;
    let mut req = ask_messages(json!({}));
    req["stream"] = json!(true);
    let reply = messages(&state, Target::Local(port), &req).await;
    let mut body = reply.into_body().into_data_stream();
    let mut seen = String::new();
    let reading = async {
        while let Some(chunk) = body.next().await {
            seen.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
        }
    };
    tokio::select! {
        _ = reading => panic!("the reply ended"),
        arrived = has_arrived => arrived.unwrap(),
    }
    // The client was told what is being searched before it was found.
    assert!(seen.contains("server_tool_use"), "{seen}");
    drop(body);
    is_gone.await.unwrap();
    assert_eq!(asked.lock().unwrap().len(), 1);
}

/// A hosted provider with a Responses route of its own keeps its own search.
#[tokio::test]
async fn a_provider_that_can_search_is_left_to_it() {
    let (state, service) = searching();
    let (port, asked) = engine(vec!["data: {\"type\":\"response.completed\"}\n\n".into()]).await;
    let req = json!({ "model": "m", "input": "hi", "stream": true,
                      "tools": [{ "type": "web_search" }] });
    let target = remote_target(&format!("http://127.0.0.1:{port}/v1"));
    let search = available(&state, &HeaderMap::new());
    assert!(search.is_some());
    let reply = remote_responses(
        &state.0.client,
        &target,
        &HeaderMap::new(),
        req.clone(),
        search,
        ActivityGuard::new(&state, "m"),
        "m".into(),
    )
    .await
    .unwrap_or_else(|e| panic!("{:#}", e.0));
    text(reply).await;
    assert_eq!(sent(&asked, 0), req);
    assert!(service.fake.hits("/search").is_empty());
}

/// One line for the request, with the tokens of all its rounds, each priced
/// at the tier of its own prompt. A round that fails takes none of the
/// earlier ones with it.
#[tokio::test]
async fn the_ledger_and_the_cap_count_every_round_of_a_hosted_model_once() {
    let query = call(0, "web_search", r#"{"query":"news"}"#);
    let (port, asked) = engine(vec![
        stream(std::slice::from_ref(&query), "tool_calls", (200_000, 10)),
        stream(&[json!({ "content": "New." })], "stop", (210_000, 20)),
        stream(std::slice::from_ref(&query), "tool_calls", (200_000, 10)),
        stream(&[json!({ "content": "New." })], "stop", (300_000, 20)),
        stream(std::slice::from_ref(&query), "tool_calls", (200_000, 10)),
        "data: {\"choices\":[]}\n\n".into(),
    ])
    .await;
    let _held = HeldCatalog::at(&format!("http://127.0.0.1:{port}/v1"));
    for streamed in [false, true] {
        asked.lock().unwrap().clear();
        let (state, _service) = searching();
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(crate::usage::FILE);
        let mut inner = test_inner(std::env::temp_dir());
        inner.web_search = state.0.web_search.clone();
        inner.usage_log = Some(log.clone());
        let today = || chrono::NaiveDate::from_ymd_opt(2026, 3, 10).unwrap();
        let spend = Spend::load_with(1, &log, today).unwrap();
        inner.hybrid.spend = Some(spend.clone());
        let base = serve_router(AppState(Arc::new(inner))).await;
        let mut req = ask_messages(json!({}));
        req["model"] = json!("llmman.hybrid/gemma4,openai/gpt-6.2-sol");
        req["stream"] = json!(streamed);
        let failed = if streamed {
            StatusCode::OK
        } else {
            StatusCode::BAD_GATEWAY
        };
        let wants = [
            (StatusCode::OK, (410_000, 30), 0.8203, true),
            (StatusCode::OK, (500_000, 30), 1.6004, false),
            (failed, (200_000, 10), 0.4001, true),
        ];
        for (n, (status, tokens, cost, one_rate)) in wants.into_iter().enumerate() {
            let reply = reqwest::Client::new()
                .post(format!("{base}/v1/messages"))
                .bearer_auth("sk-caller")
                .header(crate::hybrid::ROUTE_HEADER, "cloud")
                .json(&req)
                .send()
                .await
                .unwrap();
            assert_eq!(reply.status(), status);
            reply.bytes().await.unwrap();
            let entries = ledger_of(&log, n + 1).await;
            assert_eq!(entries.len(), n + 1);
            let entry = &entries[n];
            assert_eq!((entry.tokens.input, entry.tokens.output), tokens);
            assert!((entry.cost.unwrap() - cost).abs() < 1e-9, "{entry:?}");
            assert_eq!(entry.rate.is_some(), one_rate);
            let recorded: f64 = entries.iter().filter_map(|e| e.cost).sum();
            let counted = spend.total() as f64 / 1e9;
            if n < 2 {
                assert!((counted - recorded).abs() < 1e-6, "{counted}");
            } else {
                assert!(counted > recorded, "the lost reply was billed: {counted}");
            }
            assert_eq!(spend.total(), spend.spent(), "nothing is still held");
        }
    }
}

/// One request to its client, and to the engine a prompt and an answer each
/// round. The search between them is not time spent on tokens. A round whose
/// tokens are missing is not hidden by one that has them.
#[tokio::test]
async fn the_metrics_count_every_round_of_a_local_model_in_one_request() {
    for (streamed, counted) in [(false, true), (true, true), (false, false), (true, false)] {
        let (state, _service) = searching();
        let mut first = searches("news");
        if !counted {
            first = first.replace("\"usage\"", "\"unused\"");
        }
        let (port, _asked) = engine(vec![first, answers("New.")]).await;
        let model = format!("docker.io/ai/searched-{streamed}-{counted}:latest");
        let mut loaded = running_model_fixture(None, std::time::Duration::ZERO, 0);
        loaded.port = port;
        let key = running_key(&state, &model);
        state.0.manager.lock().await.running.insert(key, loaded);
        let base = serve_router_with(state, true).await;
        let mut req = ask_messages(json!({}));
        req["model"] = json!(model);
        req["stream"] = json!(streamed);
        let reply = reqwest::Client::new()
            .post(format!("{base}/v1/messages"))
            .json(&req)
            .send()
            .await
            .unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        reply.bytes().await.unwrap();
        finished(&model, "local", "ok", 1.0).await;
        let of = |family| value(&model, "local", family, "");
        let (prompt, generated, without) = match counted {
            true => (250.0, 30.0, 0.0),
            false => (150.0, 20.0, 1.0),
        };
        assert_eq!(of("prompt_tokens_total"), prompt);
        assert_eq!(of("generated_tokens_total"), generated);
        assert_eq!(of("inference_requests_without_usage_total"), without);
        assert_eq!(of("time_to_first_token_seconds_count"), 1.0);
        assert_eq!(of("time_per_output_token_seconds_count"), 0.0);
    }
}

#[test]
fn a_call_is_the_clients_as_soon_as_its_name_says_so() {
    let fragment = |name: &str, arguments: &str| json!({ "index": 0, "function": { "name": name, "arguments": arguments } });
    let mut round = Round::default();
    assert!(round.sort(0, fragment("web_", ""), "web_search").is_empty());
    let released = round.sort(0, fragment("read", "{"), "web_search");
    assert_eq!(released.len(), 2);
    assert_eq!(round.sort(0, fragment("", "}"), "web_search").len(), 1);
    assert_eq!(round.client_calls, [0]);

    let mut round = Round::default();
    for (name, arguments) in [("web_", ""), ("search", "{\"query\":"), ("", "\"x\"}")] {
        assert!(round
            .sort(0, fragment(name, arguments), "web_search")
            .is_empty());
    }
    assert_eq!(round.calls[&0].query().as_deref(), Some("x"));
}

#[test]
fn usage_adds_up_what_is_billed_and_else_reports_the_last_prompt() {
    let usage = |prompt: u64, completion: u64, cached: u64| {
        json!({ "prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "prompt_tokens_details": { "cached_tokens": cached } })
    };
    let (first, second) = (usage(100, 10, 0), usage(150, 20, 100));
    assert_eq!(
        add_usage(first.clone(), second.clone(), true).to_string(),
        usage(250, 30, 100).to_string(),
        "in the engine's order"
    );
    assert_eq!(
        add_usage(first.clone(), second.clone(), true),
        usage(250, 30, 100)
    );
    assert_eq!(add_usage(first, second, false), usage(150, 30, 100));
}

#[tokio::test]
async fn the_ollama_routes_answer_in_ollamas_shape() {
    let (state, service) = searching();
    let base = serve_router(state).await;
    let post = |path: &str, body: &'static str| {
        reqwest::Client::new()
            .post(format!("{base}{path}"))
            .body(body)
            .send()
    };
    for path in ["/api/web_search", "/api/experimental/web_search"] {
        let reply = post(path, r#"{"query":"what is new?"}"#).await.unwrap();
        assert_eq!(reply.status(), 200);
        assert_eq!(
            reply.json::<Value>().await.unwrap(),
            json!({ "results": [{ "title": "A", "url": "https://a.com/x",
                                  "content": "snippet of a" }] })
        );
    }
    post("/api/web_search", r#"{"query":"q","max_results":99}"#)
        .await
        .unwrap();
    let asked: Vec<u64> = service
        .fake
        .hits("/search")
        .iter()
        .map(|seen| {
            serde_json::from_str::<Value>(&seen.body).unwrap()["max_results"]
                .as_u64()
                .unwrap()
        })
        .collect();
    assert_eq!(asked, [3, 3, 10]);

    for (path, body) in [
        ("/api/web_search", ""),
        ("/api/web_search", "{}"),
        ("/api/web_search", r#"{"query":" "}"#),
        ("/api/web_search", "nonsense"),
        ("/api/web_fetch", "{}"),
        ("/api/web_fetch", r#"{"url":"http://127.0.0.1/"}"#),
        (
            "/api/experimental/web_fetch",
            r#"{"url":"file:///etc/passwd"}"#,
        ),
    ] {
        let reply = post(path, body).await.unwrap();
        assert_eq!(reply.status(), 400, "{path} {body}");
        assert!(reply.json::<Value>().await.unwrap()["error"].is_string());
    }
}

#[tokio::test]
async fn the_ollama_routes_are_off_by_default() {
    let base = serve_router(plain()).await;
    for (path, body) in [
        ("/api/web_search", r#"{"query":"q"}"#),
        ("/api/web_fetch", r#"{"url":"https://example.com"}"#),
    ] {
        let reply = reqwest::Client::new()
            .post(format!("{base}{path}"))
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(reply.status(), 403, "{path}");
        let error = reply.json::<Value>().await.unwrap()["error"].to_string();
        assert!(error.contains("llmman config set search."), "{error}");
    }
}

/// What would spend a provider's key is what may spend a service's.
#[tokio::test]
async fn a_page_of_another_site_cannot_search() {
    let (state, service) = searching();
    let mut headers = HeaderMap::new();
    headers.insert("sec-fetch-site", "cross-site".parse().unwrap());
    assert!(available(&state, &headers).is_none());
    let body = Bytes::from_static(br#"{"query":"q"}"#);
    let Err(refused) = handle_web_search(State(state), headers, Checked(body)).await else {
        panic!("searched");
    };
    assert_eq!(refused.1, StatusCode::FORBIDDEN);
    assert!(service.fake.hits("/search").is_empty());
}
