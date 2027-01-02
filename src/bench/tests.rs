use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::*;
use crate::testserver::{server, Rendezvous, Server};

const PATH: &str = "/v1/chat/completions";
const GENERATION: Generation = Generation {
    max_tokens: 5,
    temperature: 0.0,
    seed: None,
    ignore_eos: true,
    tool_calls: false,
};

fn endpoint(server: &Server) -> Endpoint {
    Endpoint::url(&server.origin, None, Duration::from_secs(60)).unwrap()
}

/// A stream that says `text` and reports `usage`.
fn stream(text: &str, usage: Value) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]}),
        json!({"choices": [], "usage": usage}),
    )
}

fn usage(prompt: u64, completion: u64, cached: Option<u64>) -> Value {
    let mut usage = json!({"prompt_tokens": prompt, "completion_tokens": completion});
    if let Some(cached) = cached {
        usage["prompt_tokens_details"] = json!({"cached_tokens": cached});
    }
    usage
}

fn session(turns: usize) -> Session {
    let mut messages = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
    ];
    for i in 1..turns {
        messages.push(json!({"role": "assistant", "content": format!("recorded {i}")}));
        messages.push(json!({"role": "tool", "content": format!("result {i}")}));
    }
    Session::new(messages, vec![json!({"type": "function"})])
}

fn sent(server: &Server) -> Vec<Value> {
    server
        .fake
        .hits(PATH)
        .iter()
        .map(|seen| serde_json::from_str(&seen.body).unwrap())
        .collect()
}

fn sample(ttft_ms: u64, total_ms: u64, prompt_tokens: u64, completion_tokens: u64) -> Sample {
    Sample {
        ttft: Duration::from_millis(ttft_ms),
        total: Duration::from_millis(total_ms),
        prompt_tokens,
        completion_tokens,
    }
}

fn reply(sample: Sample, cached_tokens: Option<u64>) -> Reply {
    Reply {
        sample,
        cached_tokens,
        content: String::new(),
    }
}

#[test]
fn a_url_is_taken_with_or_without_v1() {
    let url = |url: &str| Endpoint::url(url, None, Duration::from_secs(1)).map(|e| e.chat_url);
    for given in [
        "http://h:1",
        "http://h:1/",
        "http://h:1/v1",
        "http://h:1/v1/",
    ] {
        assert_eq!(url(given).unwrap(), "http://h:1/v1/chat/completions");
    }
    assert_eq!(
        url("https://h/openai/v1").unwrap(),
        "https://h/openai/v1/chat/completions"
    );
    assert!(url("localhost:8080").is_err());
    assert!(url("h").is_err());
}

#[tokio::test]
async fn a_reply_is_read_for_text_tokens_and_cache() {
    let server = server();
    let thinking = json!({"choices": [{"index": 0, "delta": {"reasoning": "hm "}}]});
    let body = format!(
        "data: {thinking}\n\n{}",
        stream("hi", usage(100, 7, Some(80)))
    );
    server.fake.on_text(PATH, vec![(200, body)]);
    let mut heard = String::new();
    let reply = chat(
        &endpoint(&server),
        "m",
        &[json!({"role": "user", "content": "u"})],
        &[],
        &GENERATION,
        |text| heard.push_str(text),
    )
    .await
    .unwrap();
    assert_eq!(heard, "hm hi");
    assert_eq!(reply.content, "hi");
    assert_eq!(reply.cached_tokens, Some(80));
    assert_eq!(reply.sample.prompt_tokens, 100);
    assert_eq!(reply.sample.completion_tokens, 7);
    assert!(reply.sample.ttft <= reply.sample.total);

    let body = &sent(&server)[0];
    assert_eq!(body["ignore_eos"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    for absent in ["tools", "tool_choice", "seed"] {
        assert!(body.get(absent).is_none(), "{absent}");
    }
}

/// Google and xAI leave thinking out of the output count: 18 tokens here.
#[tokio::test]
async fn the_host_of_the_url_names_the_provider() {
    let server = server();
    let mut usage = usage(11, 4, None);
    usage["total_tokens"] = json!(33);
    server.fake.on_text(PATH, vec![(200, stream("hi", usage))]);
    let addr = server.origin.strip_prefix("http://").unwrap();
    let addr: std::net::SocketAddr = addr.parse().unwrap();
    for (host, output) in [
        ("generativelanguage.googleapis.com", 22),
        ("api.x.ai", 22),
        ("api.openai.com", 4),
        ("api.x.ai.example.com", 4),
        ("not-api.x.ai", 4),
        ("x.ai", 4),
    ] {
        let client = reqwest::Client::builder().no_proxy().resolve(host, addr);
        let url = format!("http://{host}:{}/v1", addr.port());
        let endpoint = Endpoint::new(client, &url, Duration::from_secs(60)).unwrap();
        let reply = chat(&endpoint, "m", &[], &[], &GENERATION, |_| {})
            .await
            .unwrap();
        assert_eq!(reply.sample.completion_tokens, output, "{host}");
    }
}

#[tokio::test]
async fn llama_server_timings_give_the_cache_count_that_usage_leaves_out() {
    let timings = json!({"prompt_n": 20, "cache_n": 80, "predicted_n": 7});
    for (in_usage, expected) in [(None, 80), (Some(0), 0)] {
        let usage = usage(100, 7, in_usage);
        let together = json!({"choices": [], "usage": usage, "timings": timings});
        let before = json!({"choices": [], "timings": timings});
        for body in [
            format!("data: {together}\n\ndata: [DONE]\n\n"),
            format!("data: {before}\n\n{}", stream("hi", usage)),
        ] {
            let server = server();
            server.fake.on_text(PATH, vec![(200, body)]);
            let reply = chat(&endpoint(&server), "m", &[], &[], &GENERATION, |_| {})
                .await
                .unwrap();
            assert_eq!(reply.cached_tokens, Some(expected));
            assert_eq!(reply.sample.prompt_tokens, 100);
        }
    }
}

#[tokio::test]
async fn only_the_key_given_is_sent() {
    let server = server();
    server
        .fake
        .on_text(PATH, vec![(200, stream("hi", usage(1, 1, None)))]);
    for key in [None, Some("secret")] {
        let endpoint = Endpoint::url(&server.origin, key, Duration::from_secs(60)).unwrap();
        chat(&endpoint, "m", &[], &[], &GENERATION, |_| {})
            .await
            .unwrap();
    }
    let hits = server.fake.hits(PATH);
    assert_eq!(hits[0].headers.get("authorization"), None);
    assert_eq!(hits[1].headers["authorization"], "Bearer secret");
}

#[tokio::test]
async fn a_failed_or_cut_reply_is_an_error() {
    let whole = stream("hi", usage(1, 1, None));
    for (status, body, why) in [
        (400, "too long".to_string(), "400 Bad Request: too long"),
        (200, whole.replace("data: [DONE]\n\n", ""), "[DONE]"),
        (
            200,
            "data: {\"choices\":[]}\n\ndata: [DONE]\n\n".to_string(),
            "usage",
        ),
        (
            200,
            format!("data: {{\"error\":{{\"message\":\"boom\"}}}}\n\n{whole}"),
            "boom",
        ),
    ] {
        let server = server();
        server.fake.on_text(PATH, vec![(status, body)]);
        let error = chat(&endpoint(&server), "m", &[], &[], &GENERATION, |_| {})
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains(why), "{error:#}");
    }
}

#[tokio::test]
async fn a_refused_request_reports_the_servers_own_message() {
    for (body, expected) in [
        (
            r#"{"error":{"message":"too long","type":"invalid_request_error"}}"#,
            "m: too long",
        ),
        (r#"{"error":"too long"}"#, "m: too long"),
        (
            "<h1>Bad Request</h1>",
            "m: server returned 400 Bad Request: <h1>Bad Request</h1>",
        ),
    ] {
        let server = server();
        server.fake.on_text(PATH, vec![(400, body.to_string())]);
        let error = chat(&endpoint(&server), "m", &[], &[], &GENERATION, |_| {})
            .await
            .unwrap_err();
        assert_eq!(format!("{error:#}"), expected);
    }
}

#[tokio::test]
async fn each_turn_sends_the_whole_recorded_history() {
    let server = server();
    server.fake.on_text(
        PATH,
        vec![(200, stream("generated", usage(10, 5, Some(4))))],
    );
    let session = session(3);
    let level = run_level(
        &endpoint(&server),
        "m",
        vec![session.clone()],
        1,
        &GENERATION,
        Assistant::Recorded,
    )
    .await;
    assert_eq!((level.requests, level.completed, level.errors), (3, 3, 0));
    assert_eq!(level.output_tokens, 15);
    assert_eq!(level.prompt_tokens, 30);
    assert_eq!(level.cached_prompt_tokens, Some(12));
    let sent = sent(&server);
    assert_eq!(sent.len(), 3);
    for (body, end) in sent.iter().zip([2, 4, 6]) {
        assert_eq!(body["messages"], json!(session.messages[..end]));
        assert_eq!(body["tools"], json!(session.tools));
        assert_eq!(body["tool_choice"], "none");
    }
}

#[tokio::test]
async fn a_model_that_may_call_tools_is_not_told_otherwise() {
    let server = server();
    server
        .fake
        .on_text(PATH, vec![(200, stream("call", usage(1, 1, None)))]);
    let generation = Generation {
        ignore_eos: false,
        tool_calls: true,
        ..GENERATION
    };
    let session = session(1);
    let reply = chat(
        &endpoint(&server),
        "m",
        &session.messages[..2],
        &session.tools,
        &generation,
        |_| {},
    )
    .await;
    assert!(reply.is_ok());
    let body = &sent(&server)[0];
    assert_eq!(body["tools"], json!(session.tools));
    for absent in ["tool_choice", "ignore_eos"] {
        assert!(body.get(absent).is_none(), "{absent}");
    }
}

#[tokio::test]
async fn generated_answers_replace_the_recorded_text_when_asked() {
    let server = server();
    server.fake.on_text(
        PATH,
        vec![
            (200, stream("one", usage(1, 1, None))),
            (200, stream("two", usage(1, 1, None))),
            (200, stream("three", usage(1, 1, None))),
        ],
    );
    let level = run_level(
        &endpoint(&server),
        "m",
        vec![session(3)],
        1,
        &GENERATION,
        Assistant::Generated,
    )
    .await;
    assert_eq!(level.completed, 3);
    let last = &sent(&server)[2]["messages"];
    assert_eq!(last[2]["content"], "one");
    assert_eq!(last[3]["content"], "result 1");
    assert_eq!(last[4]["content"], "two");
}

#[tokio::test]
async fn a_generated_answer_replaces_every_message_of_the_recorded_one() {
    let server = server();
    server
        .fake
        .on_text(PATH, vec![(200, stream("new", usage(1, 1, None)))]);
    let messages = ["user", "assistant", "assistant", "user"]
        .map(|role| json!({"role": role, "content": "recorded"}));
    let session = Session::new(messages.to_vec(), Vec::new());
    let level = run_level(
        &endpoint(&server),
        "m",
        vec![session],
        1,
        &GENERATION,
        Assistant::Generated,
    )
    .await;
    assert_eq!(level.completed, 2);
    let last = &sent(&server)[1]["messages"];
    for (i, content) in ["recorded", "new", "", "recorded"].iter().enumerate() {
        assert_eq!(last[i]["content"], *content);
    }
}

#[tokio::test]
async fn a_failure_ends_its_session_and_is_counted() {
    let server = server();
    server.fake.on_text(
        PATH,
        vec![
            (200, stream("hi", usage(10, 5, None))),
            (500, "boom".to_string()),
        ],
    );
    let level = run_level(
        &endpoint(&server),
        "m",
        vec![session(4)],
        1,
        &GENERATION,
        Assistant::Recorded,
    )
    .await;
    assert_eq!((level.requests, level.completed, level.errors), (4, 1, 1));
    assert!(level.first_error.unwrap().contains("boom"));
    assert_eq!(sent(&server).len(), 2);
}

/// Sessions overlap up to the level asked for, never beyond it.
#[tokio::test]
async fn sessions_run_side_by_side_up_to_the_concurrency() {
    const CONCURRENCY: usize = 3;
    let meet = Rendezvous::new(CONCURRENCY);
    let (running, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let app = axum::Router::new().fallback({
        let (meet, running, peak) = (meet.clone(), running.clone(), peak.clone());
        move || async move {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            meet.meet().await;
            running.fetch_sub(1, Ordering::SeqCst);
            stream("hi", usage(1, 1, None))
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let serving = tokio::spawn(async move { axum::serve(listener, app).await });
    let level = run_level(
        &Endpoint::url(&origin, None, Duration::from_secs(60)).unwrap(),
        "m",
        vec![session(2); 5],
        CONCURRENCY,
        &GENERATION,
        Assistant::Recorded,
    )
    .await;
    serving.abort();
    assert_eq!(level.first_error, None);
    assert_eq!((level.sessions, level.completed), (5, 10));
    assert_eq!(peak.load(Ordering::SeqCst), CONCURRENCY);
}

#[test]
fn a_level_sums_up_its_requests() {
    let level = summarize(
        2,
        Duration::from_secs(10),
        vec![
            Replay {
                planned: 2,
                replies: vec![
                    reply(sample(1000, 2000, 100, 11), None),
                    reply(sample(100, 1100, 200, 21), Some(90)),
                ],
                error: None,
            },
            Replay {
                planned: 3,
                replies: vec![reply(sample(500, 1500, 150, 31), Some(60))],
                error: Some("boom".into()),
            },
        ],
    );
    assert_eq!((level.sessions, level.requests), (2, 5));
    assert_eq!((level.completed, level.errors), (3, 1));
    assert_eq!(level.first_error.as_deref(), Some("boom"));
    assert_eq!(level.wall_ms, 10_000.0);
    assert_eq!(level.ttft_p50_ms, Some(500.0));
    assert_eq!(level.ttft_p95_ms, Some(1000.0));
    assert_eq!(level.reply_p50_ms, Some(1500.0));
    assert_eq!(level.reply_p95_ms, Some(2000.0));
    assert_eq!(level.decode_p50_toks_per_sec, Some(20.0));
    assert_eq!(level.output_tokens, 63);
    assert_eq!(level.output_toks_per_sec, 6.3);
    assert_eq!((level.prompt_tokens, level.max_prompt_tokens), (450, 200));
    assert_eq!(level.cached_prompt_tokens, Some(150));
    assert_eq!(level.cached_unknown_requests, 1);
    assert!(!level.warm_start);
}

#[test]
fn an_unreported_cache_is_unknown_and_a_reported_zero_is_zero() {
    let level = |cached| {
        summarize(
            1,
            Duration::from_secs(1),
            vec![Replay {
                planned: 1,
                replies: vec![reply(sample(1, 2, 10, 2), cached)],
                error: None,
            }],
        )
    };
    assert_eq!(level(None).cached_prompt_tokens, None);
    assert_eq!(level(Some(0)).cached_prompt_tokens, Some(0));
    assert_eq!(level(Some(0)).cached_unknown_requests, 0);
}

#[test]
fn a_level_whose_first_requests_were_all_cached_started_warm() {
    let warm = |openings: &[Option<u64>]| {
        let replays = openings.iter().map(|&cached| Replay {
            planned: 1,
            replies: vec![reply(sample(1, 2, 100, 2), cached)],
            error: None,
        });
        summarize(1, Duration::from_secs(1), replays.collect()).warm_start
    };
    assert!(warm(&[Some(90), Some(99)]));
    // The second session reused the first one's system prompt.
    assert!(!warm(&[Some(3), Some(90)]));
    assert!(!warm(&[None, Some(90)]));
    assert!(!warm(&[]));
}

#[test]
fn a_level_without_a_completed_request_has_no_percentiles() {
    let level = summarize(
        1,
        Duration::ZERO,
        vec![Replay {
            planned: 2,
            replies: Vec::new(),
            error: Some("boom".into()),
        }],
    );
    assert_eq!(
        (level.ttft_p50_ms, level.decode_p50_toks_per_sec),
        (None, None)
    );
    assert_eq!(level.output_toks_per_sec, 0.0);
    assert_eq!((level.errors, level.cached_prompt_tokens), (1, None));
}

#[test]
fn median_and_p95_are_ranks() {
    let values = |n: u32| (1..=n).rev().map(f64::from).collect::<Vec<_>>();
    assert_eq!(median_p95(values(100)), (51.0, 95.0));
    assert_eq!(median_p95(values(5)), (3.0, 5.0));
    assert_eq!(median_p95(Vec::new()), (0.0, 0.0));
}

#[test]
fn prefill_toks_per_sec_divides_prompt_tokens_by_ttft() {
    let s = sample(1000, 5000, 512, 200);
    assert!((s.prefill_toks_per_sec() - 512.0).abs() < 0.01);
}

#[test]
fn decode_toks_per_sec_excludes_the_first_token_already_counted_in_ttft() {
    let s = sample(1000, 5000, 512, 200);
    assert!((s.decode_toks_per_sec() - 49.75).abs() < 0.01);
}

#[test]
fn decode_toks_per_sec_is_zero_for_a_single_completion_token() {
    let s = sample(1000, 1000, 512, 1);
    assert_eq!(s.decode_toks_per_sec(), 0.0);
}

#[test]
fn zero_duration_denominators_report_zero_instead_of_dividing_by_zero() {
    let s = sample(0, 0, 512, 200);
    assert_eq!(s.prefill_toks_per_sec(), 0.0);
    assert_eq!(s.decode_toks_per_sec(), 0.0);
}

#[test]
fn mean_averages_every_field_across_samples() {
    let m = Sample::mean(&[sample(1000, 3000, 100, 50), sample(2000, 5000, 200, 150)]);
    assert_eq!(m, sample(1500, 4000, 150, 100));
}

#[test]
fn mean_of_a_single_sample_is_itself() {
    let a = sample(1234, 5678, 111, 222);
    assert_eq!(Sample::mean(&[a]), a);
}
