//! Every service against a scripted local server: no key here is real and
//! nothing leaves the machine.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::Arc;

use super::*;
use crate::config::{SearchKey, SearchServiceSettings};
use crate::testserver::{server, Seen, Server};

const KEY: &str = "sk-search-0123456789";

/// `ids` as the services to ask, each at its URL with [`KEY`].
fn settings(ids: &[(&str, &str)]) -> SearchSettings {
    let list: Vec<&str> = ids.iter().map(|(id, _)| *id).collect();
    let services: BTreeMap<String, SearchServiceSettings> = ids
        .iter()
        .map(|(id, url)| {
            let service = SearchServiceSettings {
                url: Some(url.to_string()),
                // The developer's own keys are not for tests.
                key_env: Some(None),
                key: SearchKey {
                    api_key: Some(Secret::new(KEY.into())),
                    external: None,
                },
            };
            (id.to_string(), service)
        })
        .collect();
    SearchSettings {
        provider: list.join(","),
        fetch: None,
        services,
    }
}

fn query(text: &str) -> Query {
    Query {
        text: text.into(),
        max_results: 5,
        domains: Domains::default(),
    }
}

fn hit(title: &str, url: &str, content: &str, date: Option<&str>) -> Hit {
    Hit {
        title: title.into(),
        url: url.into(),
        content: content.into(),
        date: date.map(str::to_string),
    }
}

async fn ask(server: &Server, id: &str, query: &Query) -> Result<Vec<Hit>, Failure> {
    Search::new(&settings(&[(id, &server.origin)]))
        .unwrap()
        .search(query)
        .await
}

fn body(seen: &Seen) -> Value {
    serde_json::from_str(&seen.body).unwrap()
}

/// Each service's documented reply, at its documented path, and what a
/// request to it carries.
#[tokio::test]
async fn every_service_is_asked_and_read_in_its_own_format() {
    // Keeps another test's stored login from being the key.
    let _no_logins = crate::config::CredentialsFixture::new();
    let bearer = ("authorization", format!("Bearer {KEY}"));
    let key = |name| (name, KEY.to_string());
    let plain = hit("T", "https://a.com/", "text", None);
    let dated = |date| hit("T", "https://a.com/", "text", Some(date));
    let cases = [
        (
            "brave",
            "/web/search",
            json!({ "type": "search", "query": { "original": "q" }, "web": { "type": "search", "results": [
                { "type": "search_result", "title": "T", "url": "https://a.com/",
                  "description": "text", "page_age": "2026-01-02T00:00:00", "extra_snippets": ["more"] }
            ]}}),
            key("x-subscription-token"),
            hit(
                "T",
                "https://a.com/",
                "text\nmore",
                Some("2026-01-02T00:00:00"),
            ),
        ),
        (
            "custom",
            "/api/web_search",
            json!({ "results": [{ "title": "T", "url": "https://a.com/", "content": "text" }] }),
            bearer.clone(),
            plain.clone(),
        ),
        (
            "exa",
            "/search",
            json!({ "requestId": "r", "results": [
                { "title": "T", "url": "https://a.com/", "id": "https://a.com/",
                  "publishedDate": "2026-01-02T00:00:00.000Z", "author": null,
                  "highlights": ["text"] }
            ]}),
            key("x-api-key"),
            dated("2026-01-02T00:00:00.000Z"),
        ),
        (
            "ollama",
            "/api/web_search",
            json!({ "results": [{ "title": "T", "url": "https://a.com/", "content": "text" }] }),
            bearer.clone(),
            plain.clone(),
        ),
        (
            "perplexity",
            "/search",
            json!({ "id": "i", "results": [
                { "title": "T", "url": "https://a.com/", "snippet": "text", "date": "2026-01-02",
                  "last_updated": "2026-01-03" }
            ]}),
            bearer.clone(),
            dated("2026-01-02"),
        ),
        (
            "searxng",
            "/search",
            json!({ "query": "q", "number_of_results": 0, "answers": [], "results": [
                { "title": "T", "url": "https://a.com/", "content": "text", "engine": "x",
                  "publishedDate": null, "score": 1.0 }
            ]}),
            bearer.clone(),
            plain.clone(),
        ),
        (
            "serper",
            "/search",
            json!({ "searchParameters": { "q": "q" }, "organic": [
                { "title": "T", "link": "https://a.com/", "snippet": "text", "position": 1 }
            ]}),
            key("x-api-key"),
            plain.clone(),
        ),
        (
            "tavily",
            "/search",
            json!({ "query": "q", "answer": null, "images": [], "response_time": 1.0, "results": [
                { "title": "T", "url": "https://a.com/", "content": "text", "score": 0.9 }
            ]}),
            bearer.clone(),
            plain,
        ),
    ];
    assert_eq!(cases.len(), Service::ALL.len());
    for (id, path, reply, (header, value), expected) in cases {
        let server = server();
        server.fake.on(path, vec![(200, reply)]);
        let found = ask(&server, id, &query("what is new?")).await;
        assert_eq!(found.unwrap(), [expected], "{id}");
        let seen = &server.fake.hits(path)[0];
        assert_eq!(seen.headers.get(header), Some(&value), "{id}");
        assert!(
            !seen.query.contains(KEY) && !seen.body.contains(KEY),
            "{id}"
        );
        if seen.body.is_empty() {
            assert!(
                seen.query.contains("what+is+new%3F"),
                "{id}: {}",
                seen.query
            );
        } else {
            let body = body(seen);
            let asked = body.get("query").or(body.get("q"));
            assert_eq!(asked.unwrap(), "what is new?", "{id}");
        }
    }
}

#[tokio::test]
async fn a_reply_without_results_is_an_empty_list_not_an_error() {
    for (id, path, reply) in [
        (
            "brave",
            "/web/search",
            json!({ "type": "search", "query": {} }),
        ),
        ("serper", "/search", json!({ "organic": [] })),
        ("tavily", "/search", json!({ "results": [] })),
    ] {
        let server = server();
        server.fake.on(path, vec![(200, reply)]);
        assert_eq!(ask(&server, id, &query("q")).await.unwrap(), [], "{id}");
    }
}

/// The filter is sent in the service's own form, and holds even for one that
/// ignores it.
#[tokio::test]
async fn domain_filters_are_sent_and_enforced() {
    let filtered = |allowed: &[&str], blocked: &[&str]| Query {
        domains: Domains {
            allowed: allowed.iter().map(|d| d.to_string()).collect(),
            blocked: blocked.iter().map(|d| d.to_string()).collect(),
        },
        ..query("q")
    };
    let results = json!([
        { "title": "in", "url": "https://docs.a.com/1", "link": "https://docs.a.com/1" },
        { "title": "out", "url": "https://b.com/", "link": "https://b.com/" }
    ]);
    for id in ["custom", "exa", "perplexity", "serper", "tavily"] {
        let path = if id == "custom" {
            "/api/web_search"
        } else {
            "/search"
        };
        let server = server();
        let reply = json!({ "results": results, "organic": results });
        server.fake.on(path, vec![(200, reply)]);
        for query in [filtered(&["a.com"], &[]), filtered(&[], &["b.com"])] {
            let found = ask(&server, id, &query).await.unwrap();
            assert_eq!(found.len(), 1, "{id}");
            assert_eq!(found[0].title, "in", "{id}");
        }
        let seen = server.fake.hits(path);
        let sent = |i: usize, field: &str| body(&seen[i])[field].clone();
        match id {
            "exa" => {
                assert_eq!(sent(0, "includeDomains"), json!(["a.com"]));
                assert_eq!(sent(1, "excludeDomains"), json!(["b.com"]));
            }
            "perplexity" => {
                assert_eq!(sent(0, "search_domain_filter"), json!(["a.com"]));
                assert_eq!(sent(1, "search_domain_filter"), json!(["-b.com"]));
            }
            "serper" => {
                assert_eq!(sent(0, "q"), "q site:a.com");
                assert_eq!(sent(1, "q"), "q -site:b.com");
            }
            "tavily" => {
                assert_eq!(sent(0, "include_domains"), json!(["a.com"]));
                assert_eq!(sent(1, "exclude_domains"), json!(["b.com"]));
            }
            _ => assert_eq!(sent(0, "query"), "q"),
        }
    }
    let two = Domains {
        allowed: vec!["a.com".into(), "b.com/x/*".into()],
        blocked: vec![],
    };
    assert_eq!(
        with_site_operators("q", &two),
        "q (site:a.com OR site:b.com/x/)"
    );
    let blocked = Domains {
        allowed: vec![],
        blocked: vec!["a.com".into(), "b.com/*/x".into()],
    };
    assert_eq!(with_site_operators("q", &blocked), "q -site:a.com");
}

/// A server that accepts a connection and hangs up.
fn hangs_up() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || listener.incoming().for_each(drop));
    origin
}

/// A server that refuses the key and hangs up in the middle of saying so.
fn refuses_and_hangs_up() -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let _ = stream.read(&mut [0; 16 << 10]);
            let _ = stream.write_all(b"HTTP/1.1 401 No\r\ncontent-length: 100\r\n\r\nbad");
        }
    });
    origin
}

#[tokio::test]
async fn a_refusal_cut_short_is_still_a_refusal() {
    let next = server();
    let search = Search::new(&settings(&[
        ("brave", &refuses_and_hangs_up()),
        ("perplexity", &next.origin),
    ]))
    .unwrap();
    let failure = search.search(&query("q")).await.unwrap_err();
    assert_eq!(failure.kind, FailureKind::Refused);
    assert!(next.fake.hits("/search").is_empty());
}

#[test]
fn a_key_is_redacted_as_json_writes_it_too() {
    for key in ["sk-plain", r#"sk"quoted"#, r"sk\back\", "sk-end\""] {
        let text = format!("{key} {}", json!({ "error": key }));
        assert_eq!(redact(&text, key), r#"<redacted> {"error":"<redacted>"}"#);
    }
    assert_eq!(redact("as it was", ""), "as it was");
}

#[tokio::test]
async fn the_next_service_is_asked_only_when_one_cannot_answer() {
    let found = json!({ "results": [{ "title": "B", "url": "https://b.com/", "content": "" }] });
    for (status, next) in [
        (429, true),
        (500, true),
        (503, true),
        (400, false),
        (401, false),
        (403, false),
        (422, false),
        (302, false),
    ] {
        let (first, second) = (server(), server());
        first
            .fake
            .on("/search", vec![(status, json!({ "error": "no" }))]);
        second.fake.on("/search", vec![(200, found.clone())]);
        let search = Search::new(&settings(&[
            ("tavily", &first.origin),
            ("perplexity", &second.origin),
        ]))
        .unwrap();
        let answer = search.search(&query("q")).await;
        assert_eq!(answer.is_ok(), next, "{status}");
        assert_eq!(
            second.fake.hits("/search").len(),
            usize::from(next),
            "{status}"
        );
        if let Err(failure) = answer {
            assert!(failure.to_string().contains("tavily"), "{failure}");
        }
    }

    let second = server();
    second.fake.on("/search", vec![(200, found.clone())]);
    let search = Search::new(&settings(&[
        ("tavily", &hangs_up()),
        ("perplexity", &second.origin),
    ]))
    .unwrap();
    assert_eq!(search.search(&query("q")).await.unwrap()[0].title, "B");

    // Something that is no search reply is not a reason to ask elsewhere.
    let (first, second) = (server(), server());
    first.fake.on("/search", vec![(200, json!({ "hello": 1 }))]);
    let search = Search::new(&settings(&[
        ("tavily", &first.origin),
        ("perplexity", &second.origin),
    ]))
    .unwrap();
    let failure = search.search(&query("q")).await.unwrap_err();
    assert_eq!(failure.kind, FailureKind::Refused);
    assert!(second.fake.hits("/search").is_empty());
}

#[tokio::test]
async fn no_error_or_debug_output_holds_the_key_or_the_query() {
    let server = server();
    // At the point where the message is cut short.
    let echo = format!("{}{KEY} was refused", "x".repeat(150));
    let both = format!("{KEY} asked for private words");
    server
        .fake
        .on_text("/web/search", vec![(401, echo), (500, both)]);
    let settings = settings(&[("brave", &server.origin)]);
    let search = Search::new(&settings).unwrap();
    search.announce();
    for _ in 0..2 {
        let failure = search.search(&query("private words")).await.unwrap_err();
        let said = format!("{failure} {failure:?}");
        assert!(!said.contains("sk-search"), "{said}");
    }
    let shown = format!("{settings:?} {search:?}");
    assert!(!shown.contains(KEY), "{shown}");

    let down = Search::new(&self::settings(&[("brave", &hangs_up())])).unwrap();
    let failure = down.search(&query("private words")).await.unwrap_err();
    assert_eq!(failure.kind, FailureKind::Unreachable);
    assert!(!format!("{failure:?}").contains("private"), "{failure:?}");
}

/// Runs the test above on its own, to read what it logs.
#[test]
fn the_log_holds_neither_the_key_nor_the_query() {
    let run = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "--nocapture"])
        .arg("websearch::tests::no_error_or_debug_output_holds_the_key_or_the_query")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{log}");
    for line in [
        "web search: brave",
        "answered 401",
        "answered 500",
        "could not be reached",
    ] {
        assert!(log.contains(line), "no {line:?} in {log}");
    }
    assert!(!log.contains("sk-search"), "{log}");
    assert!(!log.contains("private"), "{log}");
}

#[tokio::test]
async fn nothing_configured_is_off_and_says_how_to_turn_it_on() {
    let search = Search::new(&SearchSettings::default()).unwrap();
    assert!(!search.enabled());
    let failure = search.search(&query("q")).await.unwrap_err();
    assert_eq!(failure.kind, FailureKind::Setup);
    let said = failure.to_string();
    assert!(said.contains("llmman config set search.provider"), "{said}");
    assert!(
        said.contains("brave, custom, exa, ollama, perplexity, searxng, serper, tavily"),
        "{said}"
    );
    let failure = search.fetch("https://example.com").await.unwrap_err();
    assert_eq!(failure.kind, FailureKind::Setup);
    assert!(failure.to_string().contains("search.fetch"), "{failure}");
}

/// A service that is not set up is an error to fix, not one to pass over.
#[tokio::test]
async fn a_service_without_its_key_or_url_is_reported_and_not_asked() {
    let server = server();
    let mut without_key = settings(&[("exa", &server.origin), ("tavily", &server.origin)]);
    without_key.services.get_mut("exa").unwrap().key.api_key = None;
    let failure = Search::new(&without_key)
        .unwrap()
        .search(&query("q"))
        .await
        .unwrap_err();
    assert_eq!(failure.kind, FailureKind::Setup);
    assert!(
        failure.to_string().contains("llmman login --search exa"),
        "{failure}"
    );
    assert!(server.fake.hits("/search").is_empty());

    let no_url = SearchSettings {
        provider: "searxng".into(),
        ..Default::default()
    };
    let failure = Search::new(&no_url)
        .unwrap()
        .search(&query("q"))
        .await
        .unwrap_err();
    assert!(
        failure.to_string().contains("search.searxng.url"),
        "{failure}"
    );
}

#[test]
fn a_stored_login_is_the_key_and_outranks_the_file() {
    let fixture = crate::config::CredentialsFixture::new();
    let search = Search::new(&settings(&[("tavily", "http://127.0.0.1:1")])).unwrap();
    let endpoint = search.endpoint(Service::Tavily);
    assert_eq!(endpoint.key().unwrap().unwrap().expose(), KEY);
    assert_eq!(endpoint.key_status().unwrap().kind, "config");
    fixture
        .store
        .put(
            "search/tavily",
            crate::credentials::Credential::ApiKey {
                key: "sk-stored".into(),
                flow: None,
            },
        )
        .unwrap();
    assert_eq!(endpoint.key().unwrap().unwrap().expose(), "sk-stored");
    assert_eq!(endpoint.key_status().unwrap().kind, "api_key");
}

#[test]
fn the_services_are_listed_alphabetically_with_their_place() {
    let search = Search::new(&settings(&[
        ("tavily", "http://127.0.0.1:1"),
        ("brave", "http://127.0.0.1:1"),
    ]))
    .unwrap();
    let listed = search.services();
    let ids: Vec<_> = listed.iter().map(|s| s.id).collect();
    assert!(ids.is_sorted(), "{ids:?}");
    let order = |id| listed.iter().find(|s| s.id == id).unwrap().order;
    assert_eq!(
        (order("tavily"), order("brave"), order("exa")),
        (Some(1), Some(2), None)
    );
    for (i, service) in Service::ALL.into_iter().enumerate() {
        assert_eq!(service as usize, i);
        assert_eq!(search.endpoint(service).service, service);
    }
    assert!(!serde_json::to_string(&listed).unwrap().contains(KEY));
}

#[test]
fn an_unknown_or_repeated_service_is_refused() {
    let error = Service::parse_list("brave, goggle").unwrap_err();
    assert!(
        error.contains("goggle") && error.contains("brave, custom"),
        "{error}"
    );
    assert!(Service::parse_list("exa,exa").is_err());
    assert_eq!(
        Service::parse_list(" SearXNG ,, exa").unwrap(),
        [Service::Searxng, Service::Exa]
    );
    assert!(check_fetch("direct").is_ok() && check_fetch("tavily").is_ok());
    let error = check_fetch("brave").unwrap_err();
    assert!(
        error.contains("direct, custom, exa, ollama, tavily"),
        "{error}"
    );
}

#[test]
fn a_custom_server_may_be_named_by_its_route() {
    for (base, search, fetch) in [
        (
            "http://h",
            "http://h/api/web_search",
            "http://h/api/web_fetch",
        ),
        (
            "http://h/v2/web_search",
            "http://h/v2/web_search",
            "http://h/v2/web_fetch",
        ),
    ] {
        assert_eq!(ollama_route(base, "web_search"), search);
        assert_eq!(ollama_route(base, "web_fetch"), fetch);
    }
}

// ---------------------------------------------------------------------------
// Fetching
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_page_can_come_from_a_services_extract_api() {
    for (id, path, reply) in [
        (
            "exa",
            "/contents",
            json!({ "results": [{ "title": "T", "url": "https://a.com/", "text": "body" }],
                    "statuses": [{ "id": "https://a.com/", "status": "success" }] }),
        ),
        (
            "ollama",
            "/api/web_fetch",
            json!({ "title": "T", "content": "body", "links": ["https://a.com/b"] }),
        ),
        (
            "tavily",
            "/extract",
            json!({ "results": [{ "url": "https://a.com/", "raw_content": "body" }],
                    "failed_results": [] }),
        ),
    ] {
        let server = server();
        server.fake.on(path, vec![(200, reply)]);
        let mut settings = settings(&[(id, &server.origin)]);
        settings.fetch = Some(id.into());
        let search = Search::new(&settings).unwrap();
        assert_eq!(search.fetches_from(), id);
        let page = search.fetch("a.com").await.unwrap();
        assert_eq!(page.content, "body", "{id}");
        assert!(
            server.fake.hits(path)[0].body.contains("https://a.com/"),
            "{id}"
        );
        // A private page is not named to a service either.
        let refused = search.fetch("http://10.0.0.1/").await.unwrap_err();
        assert_eq!(refused.kind, FailureKind::Request, "{id}");
        assert_eq!(server.fake.hits(path).len(), 1, "{id}");
    }
}

/// A page that could not be extracted is an error with an HTTP 200.
#[tokio::test]
async fn a_failed_extraction_is_an_error() {
    let server = server();
    server.fake.on(
        "/extract",
        vec![(
            200,
            json!({ "results": [], "failed_results": [{ "url": "u", "error": "e" }] }),
        )],
    );
    let mut settings = settings(&[("tavily", &server.origin)]);
    settings.fetch = Some("tavily".into());
    let failure = Search::new(&settings)
        .unwrap()
        .fetch("https://a.com/")
        .await
        .unwrap_err();
    assert_eq!(failure.kind, FailureKind::Refused);
}

#[test]
fn only_public_addresses_are_public() {
    for ip in [
        "0.0.0.0",
        "10.1.2.3",
        "100.64.0.1",
        "100.100.100.200",
        "127.0.0.1",
        "127.8.8.8",
        "168.63.129.16",
        "169.254.169.254",
        "172.16.0.1",
        "172.31.255.255",
        "192.0.0.192",
        "192.0.2.1",
        "192.168.1.1",
        "198.18.0.1",
        "224.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "64:ff9b::a9fe:a9fe",
        "fc00::1",
        "fd00:ec2::254",
        "fe80::1",
        "ff02::1",
        "2001::1",
        "2001:db8::1",
        "2002:7f00:1::",
    ] {
        assert!(!fetch::is_public(ip.parse().unwrap()), "{ip}");
    }
    for ip in [
        "1.1.1.1",
        "93.184.215.14",
        "100.128.0.1",
        "172.32.0.1",
        "192.169.0.1",
        "2606:4700:4700::1111",
        "2001:4860:4860::8888",
        "64:ff9b::101:101",
    ] {
        assert!(fetch::is_public(ip.parse().unwrap()), "{ip}");
    }
}

#[test]
fn a_url_that_can_only_be_local_or_is_no_page_is_refused() {
    for url in [
        "file:///etc/passwd",
        "ftp://a.com/",
        "gopher://a.com/",
        "http://localhost/",
        "localhost:17434/api/tags",
        "http://LOCALHOST./",
        "http://x.localhost/",
        "http://printer.local/",
        "http://metadata.google.internal/",
        "http://127.0.0.1/",
        "http://2130706433/",
        "http://0x7f.1/",
        "http://017700000001/",
        "http://[::1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://169.254.169.254/latest/meta-data/",
        "https://user:pass@a.com/",
        "https://user@a.com/",
        "http://",
        "",
    ] {
        let refused = fetch::public_url(url).unwrap_err();
        assert_eq!(refused.kind, FailureKind::Request, "{url}");
    }
    assert_eq!(
        fetch::public_url(" ollama.com/x ").unwrap().as_str(),
        "https://ollama.com/x"
    );
}

/// A fetcher for which 127.0.0.1, where the test's server is, is public and
/// everything else is judged as usual. `rebind.test` has a public and a
/// private address.
fn fetcher() -> fetch::Fetcher {
    let resolve =
        |host: String| -> futures::future::BoxFuture<'static, std::io::Result<Vec<IpAddr>>> {
            let found: Vec<IpAddr> = match host.as_str() {
                "page.test" => vec!["127.0.0.1".parse().unwrap()],
                "inside.test" => vec!["10.0.0.7".parse().unwrap()],
                "metadata.test" => vec!["169.254.169.254".parse().unwrap()],
                "rebind.test" => vec!["127.0.0.1".parse().unwrap(), "192.168.0.1".parse().unwrap()],
                _ => Vec::new(),
            };
            Box::pin(async move { Ok(found) })
        };
    fetch::Fetcher::with(Arc::new(resolve), |ip| {
        ip == IpAddr::from([127, 0, 0, 1]) || fetch::is_public(ip)
    })
    .unwrap()
}

/// Serves `respond` and returns `host:port` under the name `page.test`.
async fn pages(respond: fn(&str) -> axum::response::Response) -> String {
    let app = axum::Router::new()
        .fallback(move |req: axum::extract::Request| async move { respond(req.uri().path()) });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("page.test:{port}")
}

fn answer(status: u16, headers: &[(&str, &str)], body: Vec<u8>) -> axum::response::Response {
    let mut reply = axum::response::Response::builder().status(status);
    for (name, value) in headers {
        reply = reply.header(*name, *value);
    }
    reply.body(axum::body::Body::from(body)).unwrap()
}

#[tokio::test]
async fn a_page_is_fetched_and_read_through_redirects() {
    let at = pages(|path| match path {
        "/" => answer(302, &[("location", "/moved")], vec![]),
        "/moved" => answer(
            200,
            &[("content-type", "text/html; charset=iso-8859-1")],
            b"<title>T</title><p>caf\xe9 <a href='/x'>x</a>".to_vec(),
        ),
        "/meta" => answer(
            200,
            &[("content-type", "text/html")],
            b"<meta charset=\"windows-1252\"><p>caf\xe9".to_vec(),
        ),
        "/plain" => answer(200, &[("content-type", "text/plain")], b"<b>as is".to_vec()),
        "/large" => answer(200, &[("content-type", "text/plain")], vec![b'a'; 6 << 20]),
        _ => answer(404, &[], vec![]),
    })
    .await;
    let get = |path: &str| {
        let url = format!("http://{at}{path}");
        async move { fetcher().fetch(&url).await }
    };
    let page = get("/").await.unwrap();
    assert_eq!(page.title, "T");
    assert_eq!(page.content, format!("café [x](http://{at}/x)"));
    assert_eq!(page.links, [format!("http://{at}/x")]);
    assert_eq!(get("/meta").await.unwrap().content, "café");
    assert_eq!(get("/plain").await.unwrap().content, "<b>as is");
    assert_eq!(
        get("/large").await.unwrap().content.chars().count(),
        100_001
    );
    let missing = get("/none").await.unwrap_err();
    assert_eq!(missing.kind, FailureKind::Refused);
    assert!(missing.to_string().contains("404"), "{missing}");
}

/// The address is checked where the connection is made, for each hop.
#[tokio::test]
async fn a_name_or_redirect_that_leads_inside_is_refused() {
    for host in ["inside.test", "metadata.test", "rebind.test"] {
        let refused = fetcher()
            .fetch(&format!("http://{host}/"))
            .await
            .unwrap_err();
        assert_eq!(refused.kind, FailureKind::Request, "{host}: {refused}");
        assert!(
            refused.to_string().contains("not a public"),
            "{host}: {refused}"
        );
    }
    let at = pages(|path| {
        let to = match path {
            "/name" => "http://inside.test/",
            "/literal" => "http://169.254.169.254/latest/meta-data/",
            "/file" => "file:///etc/passwd",
            "/login" => "http://user:pass@page.test/",
            _ => "/loop",
        };
        answer(307, &[("location", to)], vec![])
    })
    .await;
    for path in ["/name", "/literal", "/file", "/login", "/loop"] {
        let refused = fetcher()
            .fetch(&format!("http://{at}{path}"))
            .await
            .unwrap_err();
        assert_eq!(refused.kind, FailureKind::Request, "{path}: {refused}");
    }
}

#[tokio::test]
async fn what_is_not_plain_text_is_refused() {
    let at = pages(|path| match path {
        "/image" => answer(200, &[("content-type", "image/png")], vec![1]),
        _ => answer(
            200,
            &[("content-type", "text/html"), ("content-encoding", "gzip")],
            vec![1],
        ),
    })
    .await;
    for (path, says) in [("/image", "image/png"), ("/gzip", "compressed")] {
        let refused = fetcher()
            .fetch(&format!("http://{at}{path}"))
            .await
            .unwrap_err();
        assert_eq!(refused.kind, FailureKind::Request);
        assert!(refused.to_string().contains(says), "{refused}");
    }
}
