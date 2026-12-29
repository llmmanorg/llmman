//! What inference requests did: outcomes, tokens and token timings, by
//! model and by where the request was sent.
//!
//! One map entry holds every series of a `(model, target)` pair, so a
//! request costs one lock and one lookup when it ends, and each fixed label
//! value is at 0 from the moment the pair exists.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

use super::{header, with_store, Histogram, Labels, Store, REGISTRY};
use crate::usage::Tokens;

/// The `model` of requests that never reached a model llmman knows. A client
/// can ask for any name, and each label value is a series for good.
pub(crate) const OTHER: &str = "other";

/// A cold load is part of the time to the first token, so up to an hour.
pub(super) const FIRST_TOKEN_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
    1800.0, 3600.0,
];

/// From 10,000 tokens per second down to one token in 2.5 s.
pub(super) const PER_TOKEN_BUCKETS: &[f64] = &[
    0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25,
    0.5, 1.0, 2.5,
];

/// How a request ended, known only once its reply has.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Ok,
    ClientError,
    NotFound,
    /// The client went away first.
    Cancelled,
    /// An error status, or a reply that broke after a 200.
    Failed,
    /// Turned away because a queue or a rate limit was full.
    Rejected,
}

impl Outcome {
    const ALL: [(Self, &'static str); 6] = [
        (Self::Ok, "ok"),
        (Self::ClientError, "client_error"),
        (Self::NotFound, "not_found"),
        (Self::Cancelled, "cancelled"),
        (Self::Failed, "failed"),
        (Self::Rejected, "rejected"),
    ];
}

/// Where a request was sent.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Route {
    Local,
    Peer,
    Hosted,
    /// Nowhere: it ended before a model was found for it.
    None,
}

impl Route {
    fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Peer => "peer",
            Self::Hosted => "hosted",
            Self::None => "none",
        }
    }
}

/// One finished request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Finished {
    pub(crate) model: String,
    pub(crate) route: Route,
    /// The client did not choose `model` freely, so it may become a label.
    pub(crate) known: bool,
    pub(crate) outcome: Outcome,
    /// What the engine reported, if anything.
    pub(crate) tokens: Option<Tokens>,
    /// It produced a reply and `tokens` is missing.
    pub(crate) without_usage: bool,
    pub(crate) first_token: Option<Duration>,
    pub(crate) per_token: Option<Duration>,
}

/// Every series of one `(model, route)`.
#[derive(Clone)]
pub(super) struct Series {
    outcomes: [u64; Outcome::ALL.len()],
    prompt: u64,
    cached: u64,
    generated: u64,
    without_usage: u64,
    first_token: Histogram,
    per_token: Histogram,
}

impl Default for Series {
    fn default() -> Self {
        Self {
            outcomes: Default::default(),
            prompt: 0,
            cached: 0,
            generated: 0,
            without_usage: 0,
            first_token: Histogram::new(FIRST_TOKEN_BUCKETS),
            per_token: Histogram::new(PER_TOKEN_BUCKETS),
        }
    }
}

pub(super) type All = BTreeMap<(String, Route), Series>;

fn record_into(store: &Mutex<Store>, done: Finished) {
    let Finished {
        model,
        route,
        known,
        outcome,
        tokens,
        without_usage,
        first_token,
        per_token,
    } = done;
    with_store(store, |s| {
        let mut key = (model, route);
        if !known && !s.inference.contains_key(&key) {
            // Unknown here and not loaded is a request that went nowhere.
            let route = match route {
                Route::Local => Route::None,
                route => route,
            };
            key = (OTHER.to_string(), route);
        }
        let series = s.inference.entry(key).or_default();
        series.outcomes[outcome as usize] += 1;
        if let Some(tokens) = tokens {
            series.prompt += tokens.input;
            series.cached += tokens.cache_read;
            series.generated += tokens.output;
        }
        series.without_usage += u64::from(without_usage);
        if let Some(elapsed) = first_token {
            series.first_token.observe(elapsed);
        }
        if let Some(elapsed) = per_token {
            series.per_token.observe(elapsed);
        }
    });
}

/// Records one request at the end of its reply.
pub(crate) fn record(done: Finished) {
    record_into(&REGISTRY, done);
}

pub(super) fn expect_into(store: &mut Store, model: &str) {
    store
        .inference
        .entry((model.to_string(), Route::Local))
        .or_default();
}

/// Emits the families of this module, in a fixed order.
pub(super) fn render(out: &mut String, all: &All) {
    // The pair no request needs a model for, there from the first scrape.
    let nowhere = (OTHER.to_string(), Route::None);
    let missing = (!all.contains_key(&nowhere)).then(|| (nowhere, Series::default()));
    let mut series: Vec<(Labels, &Series)> = all
        .iter()
        .chain(missing.as_ref().map(|(key, series)| (key, series)))
        .map(|((model, route), series)| {
            let labels = Labels::new(&[("model", model), ("target", route.as_str())]);
            (labels, series)
        })
        .collect();
    series.sort_by(|a, b| a.0.cmp(&b.0));

    let name = "llmman_inference_requests_total";
    header(
        out,
        name,
        "counter",
        "Finished inference requests, by outcome at the end of the reply.",
    );
    for (labels, series) in &series {
        for (outcome, label) in Outcome::ALL {
            let labels = labels.and("outcome", label);
            let value = series.outcomes[outcome as usize];
            out.push_str(&format!("{name}{} {value}\n", labels.braces()));
        }
    }
    type Count = fn(&Series) -> u64;
    let counters: [(&str, &str, Count); 4] = [
        (
            "llmman_prompt_tokens_total",
            "Prompt tokens engines reported, those read from cache included.",
            |s| s.prompt,
        ),
        (
            "llmman_cached_prompt_tokens_total",
            "Prompt tokens engines reported as read from cache.",
            |s| s.cached,
        ),
        (
            "llmman_generated_tokens_total",
            "Tokens engines reported as generated, reasoning included.",
            |s| s.generated,
        ),
        (
            "llmman_inference_requests_without_usage_total",
            "Inference requests with a reply that reported no token counts.",
            |s| s.without_usage,
        ),
    ];
    for (name, help, value) in counters {
        header(out, name, "counter", help);
        for (labels, series) in &series {
            out.push_str(&format!("{name}{} {}\n", labels.braces(), value(series)));
        }
    }
    type Pick = fn(&Series) -> &Histogram;
    let histograms: [(&str, &str, Pick); 2] = [
        (
            "llmman_time_to_first_token_seconds",
            "Time from llmman receiving a request to its first generated token, queueing and model load included.",
            |s| &s.first_token,
        ),
        (
            "llmman_time_per_output_token_seconds",
            "Mean time per generated token of each completed request, the prompt excluded.",
            |s| &s.per_token,
        ),
    ];
    for (name, help, pick) in histograms {
        header(out, name, "histogram", help);
        for (labels, series) in &series {
            pick(series).render(out, name, labels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(model: &str, route: Route, known: bool, outcome: Outcome) -> Finished {
        Finished {
            model: model.into(),
            route,
            known,
            outcome,
            tokens: None,
            without_usage: false,
            first_token: None,
            per_token: None,
        }
    }

    fn rendered(store: &Mutex<Store>) -> String {
        let mut out = String::new();
        render(&mut out, &with_store(store, |s| s.inference.clone()));
        out
    }

    #[test]
    fn a_finished_request_adds_what_its_engine_reported() {
        let store = Mutex::new(Store::new());
        for _ in 0..2 {
            let finished = Finished {
                tokens: Some(Tokens::new(10, 3, 0, 5)),
                first_token: Some(Duration::from_secs(700)),
                per_token: Some(Duration::from_micros(200)),
                ..done("m", Route::Local, true, Outcome::Ok)
            };
            record_into(&store, finished);
        }
        let rendered = rendered(&store);
        for line in [
            "llmman_inference_requests_total{model=\"m\",target=\"local\",outcome=\"ok\"} 2",
            "llmman_inference_requests_total{model=\"m\",target=\"local\",outcome=\"cancelled\"} 0",
            "llmman_prompt_tokens_total{model=\"m\",target=\"local\"} 20",
            "llmman_cached_prompt_tokens_total{model=\"m\",target=\"local\"} 6",
            "llmman_generated_tokens_total{model=\"m\",target=\"local\"} 10",
            "llmman_inference_requests_without_usage_total{model=\"m\",target=\"local\"} 0",
            // A load of many minutes and a token far below a millisecond.
            "llmman_time_to_first_token_seconds_bucket{model=\"m\",target=\"local\",le=\"600\"} 0",
            "llmman_time_to_first_token_seconds_bucket{model=\"m\",target=\"local\",le=\"1800\"} 2",
            "llmman_time_per_output_token_seconds_bucket{model=\"m\",target=\"local\",le=\"0.0001\"} 0",
            "llmman_time_per_output_token_seconds_bucket{model=\"m\",target=\"local\",le=\"0.00025\"} 2",
        ] {
            assert!(rendered.contains(&format!("{line}\n")), "{line} in\n{rendered}");
        }
    }

    /// A client chooses the name it asks for, so only one that was found
    /// becomes a label value.
    #[test]
    fn invented_names_share_one_series() {
        let store = Mutex::new(Store::new());
        for n in 0..100 {
            let name = format!("invented-{n}");
            record_into(&store, done(&name, Route::Local, false, Outcome::NotFound));
            record_into(&store, done(&name, Route::Peer, false, Outcome::NotFound));
        }
        // One that is there already keeps its own.
        record_into(&store, done("m", Route::Local, true, Outcome::Ok));
        record_into(&store, done("m", Route::Local, false, Outcome::Rejected));
        let keys = with_store(&store, |s| s.inference.keys().cloned().collect::<Vec<_>>());
        let key = |model: &str, route| (model.to_string(), route);
        assert_eq!(
            keys,
            [
                key("m", Route::Local),
                key(OTHER, Route::Peer),
                key(OTHER, Route::None)
            ]
        );
        let rendered = rendered(&store);
        assert!(!rendered.contains("invented"), "{rendered}");
        assert!(rendered.contains(
            "llmman_inference_requests_total{model=\"m\",target=\"local\",outcome=\"rejected\"} 1\n"
        ));
    }

    #[test]
    fn an_idle_daemon_shows_every_family_at_zero() {
        let store = Mutex::new(Store::new());
        let rendered = rendered(&store);
        for (_, outcome) in Outcome::ALL {
            let line = format!(
                "llmman_inference_requests_total{{model=\"other\",target=\"none\",outcome=\"{outcome}\"}} 0\n"
            );
            assert!(rendered.contains(&line), "{line}");
        }
    }

    /// `outcomes` is indexed by the discriminant.
    #[test]
    fn outcomes_are_listed_in_their_own_order() {
        for (n, (outcome, _)) in Outcome::ALL.into_iter().enumerate() {
            assert_eq!(outcome as usize, n);
        }
    }
}
