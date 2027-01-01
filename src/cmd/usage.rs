//! `llmman usage` — requests, tokens and cost from `crate::usage`'s
//! ledger, per model, provider, client, day, week, month or route. Reads
//! the file directly, as `llmman log` does.

use std::collections::HashMap;

use anyhow::Context;
use chrono::{DateTime, Local, NaiveDate, Utc, Weekday};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use super::log::{clean, patterns, window};
use crate::fmt::{money, nano_dollars};
use crate::usage::{hybrid_spend, local_day, LedgerLine, Tokens};

const AFTER_HELP: &str = "\
COST is US dollars at the catalog price when each request was made, or what
the provider says it charged where it does (OpenRouter, xAI). `-`
means no request in the row had a price (a local model, a peer, a catalog
gap), which is not free; a trailing `+` means only some did, so the
figure is a floor. Written by `llmman serve` unless LLMMAN_NOUSAGE is set.

Examples:
  llmman usage
  llmman usage --by day --since \"7 days ago\"
  llmman usage --total --json";

#[derive(Args, Debug)]
#[command(after_help = AFTER_HELP)]
pub struct UsageArgs {
    /// Count requests more recent than a specific date (RFC 3339,
    /// YYYY-MM-DD, "yesterday", or "2 hours ago")
    #[arg(long, visible_alias = "after", value_name = "DATE")]
    pub since: Option<String>,
    /// Count requests older than a specific date (same formats as --since)
    #[arg(long, visible_alias = "before", value_name = "DATE")]
    pub until: Option<String>,
    /// Limit to models matching the pattern (regular expression).
    /// Repeat to match any of several
    #[arg(long, value_name = "PATTERN")]
    pub model: Vec<String>,
    /// Limit to a provider id; `-` for local models and peers. Repeat to
    /// match any of several
    #[arg(long, value_name = "ID")]
    pub provider: Vec<String>,
    /// Limit to clients (User-Agent) matching the pattern. Repeatable
    #[arg(long, value_name = "PATTERN")]
    pub client: Vec<String>,
    /// Limit to routes matching the pattern. Repeatable
    #[arg(long, value_name = "PATTERN")]
    pub route: Vec<String>,
    /// Only show replies that hit a line or body limit
    #[arg(long)]
    pub limited: bool,
    /// Match the limiting patterns without regard to letter case
    #[arg(short = 'i', long = "regexp-ignore-case")]
    pub ignore_case: bool,
    /// One row per model, provider, client, route, or local day, week (from
    /// Monday) or month
    #[arg(long, value_enum, default_value_t = By::Model)]
    pub by: By,
    /// One row summing every matching request
    #[arg(long, conflicts_with = "by")]
    pub total: bool,
    /// Print the rows as JSON
    #[arg(long, conflicts_with = "raw")]
    pub json: bool,
    /// Print the matching ledger entries, one JSON object per line
    #[arg(long, conflicts_with_all = ["by", "total"])]
    pub raw: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum By {
    Model,
    Provider,
    Client,
    Day,
    Week,
    Month,
    Route,
}

impl By {
    fn label(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Provider => "provider",
            Self::Client => "client",
            Self::Day => "day",
            Self::Week => "week",
            Self::Month => "month",
            Self::Route => "route",
        }
    }
}

pub fn run(args: &UsageArgs) -> anyhow::Result<()> {
    let path = crate::usage::path()?;
    let mut entries: Vec<LedgerLine> = crate::promptlog::read_lines(&path)
        .with_context(|| format!("read usage ledger {}", path.display()))?;
    let was_empty = entries.is_empty();
    let note = match crate::config::hybrid() {
        Ok(policy) if !args.json && !args.raw => {
            hybrid_note(&entries, policy.daily_nano_usd, Local::now().date_naive())
        }
        _ => String::new(),
    };
    filter(&mut entries, args, Utc::now())?;
    if entries.is_empty() && !args.json && !args.raw {
        if was_empty {
            eprintln!(
                "No usage recorded yet. `llmman serve` records it unless LLMMAN_NOUSAGE is set."
            );
        } else {
            eprintln!("No recorded usage to show.");
        }
    }

    let out = if args.raw {
        let mut out = String::new();
        for entry in &entries {
            out.push_str(&serde_json::to_string(entry)?);
            out.push('\n');
        }
        out
    } else if args.total {
        let total = total(&entries);
        if args.json {
            format!(
                "{}\n",
                serde_json::to_string_pretty(&row_json(&total, None))?
            )
        } else {
            table(&[total], None) + &note
        }
    } else {
        let rows = group(&entries, args.by);
        if args.json {
            let rows: Vec<Value> = rows.iter().map(|r| row_json(r, Some(args.by))).collect();
            format!("{}\n", serde_json::to_string_pretty(&rows)?)
        } else {
            table(&rows, Some(args.by)) + &note
        }
    };
    crate::pager::emit("usage", &out, false)
}

/// Keep replies that hit a limit even if no token counts survived.
fn filter(
    entries: &mut Vec<LedgerLine>,
    args: &UsageArgs,
    now: DateTime<Utc>,
) -> anyhow::Result<()> {
    let in_window = window(args.since.as_deref(), args.until.as_deref(), now)?;
    let model = patterns(&args.model, args.ignore_case)?;
    let client = patterns(&args.client, args.ignore_case)?;
    let route = patterns(&args.route, args.ignore_case)?;
    entries.retain(|line| {
        if args.limited && !line.overflowed {
            return false;
        }
        let e = &line.entry;
        let matches = in_window(&e.time)
            && model.as_ref().is_none_or(|m| m.is_match(&e.model))
            && route.as_ref().is_none_or(|r| r.is_match(&e.route))
            && client
                .as_ref()
                .is_none_or(|c| e.client.as_deref().is_some_and(|ua| c.is_match(ua)))
            && (args.provider.is_empty()
                || args
                    .provider
                    .iter()
                    .any(|p| p == e.provider.as_deref().unwrap_or("-")));
        matches && (e.tokens.is_some() || line.overflowed)
    });
    Ok(())
}

/// A group's sums.
#[derive(Debug, Default, PartialEq)]
struct Row {
    key: String,
    /// A per-model row's provider column.
    provider: Option<String>,
    requests: u64,
    limited_replies: u64,
    tokens: Tokens,
    /// US dollars, over the `priced` requests.
    cost: f64,
    priced: u64,
}

impl Row {
    fn add(&mut self, line: &LedgerLine) {
        self.limited_replies += u64::from(line.overflowed);
        let e = &line.entry;
        let Some(tokens) = &e.tokens else {
            return;
        };
        self.requests += 1;
        self.tokens.add(tokens);
        if let Some(cost) = e.cost {
            self.cost += cost;
            self.priced += 1;
        }
    }
}

fn total(entries: &[LedgerLine]) -> Row {
    let mut row = Row::default();
    entries.iter().for_each(|line| row.add(line));
    row
}

/// Days, weeks and months in order, anything else most expensive first, unpriced last.
fn group(entries: &[LedgerLine], by: By) -> Vec<Row> {
    let mut rows: HashMap<(String, Option<String>), Row> = HashMap::new();
    for line in entries {
        let e = &line.entry;
        let key = match by {
            By::Model => (e.model.clone(), e.provider.clone()),
            By::Provider => (e.provider.clone().unwrap_or_else(|| "-".into()), None),
            By::Client => (e.client.clone().unwrap_or_else(|| "-".into()), None),
            By::Day => (period(&e.time, |day| day.to_string()), None),
            By::Week => (
                period(&e.time, |day| {
                    day.week(Weekday::Mon).first_day().to_string()
                }),
                None,
            ),
            By::Month => (period(&e.time, |day| day.format("%Y-%m").to_string()), None),
            By::Route => (e.route.clone(), None),
        };
        rows.entry(key.clone())
            .or_insert_with(|| Row {
                key: key.0,
                provider: key.1,
                ..Row::default()
            })
            .add(line);
    }
    let mut rows: Vec<Row> = rows.into_values().collect();
    if matches!(by, By::Day | By::Week | By::Month) {
        rows.sort_by(|a, b| a.key.cmp(&b.key));
    } else {
        rows.sort_by(|a, b| {
            (b.priced > 0)
                .cmp(&(a.priced > 0))
                .then(b.cost.total_cmp(&a.cost))
                .then(b.requests.cmp(&a.requests))
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.provider.cmp(&b.provider))
        });
    }
    rows
}

/// The key `name` gives the local calendar day of an RFC 3339 time.
fn period(time: &str, name: impl FnOnce(NaiveDate) -> String) -> String {
    local_day(time).map_or_else(|| "-".into(), name)
}

/// The line under the table when a daily cap is set: today's spend against
/// it, whatever the filters.
fn hybrid_note(entries: &[LedgerLine], cap: Option<u64>, today: NaiveDate) -> String {
    let Some(cap) = cap else {
        return String::new();
    };
    format!(
        "hybrid pairs spent {} of the {} daily cap today\n",
        nano_dollars(hybrid_spend(entries, today)),
        nano_dollars(cap)
    )
}

/// Aligned columns as `llmman providers` prints; `by` is `None` for the
/// `--total` row, which has no group column.
fn table(rows: &[Row], by: Option<By>) -> String {
    let mut lines: Vec<Vec<String>> = Vec::new();
    let mut header: Vec<String> = Vec::new();
    if let Some(by) = by {
        header.push(by.label().to_ascii_uppercase());
        if by == By::Model {
            header.push("PROVIDER".into());
        }
    }
    header.extend(["REQUESTS", "INPUT", "CACHED", "OUTPUT", "COST"].map(String::from));
    lines.push(header);
    let mut limited = 0;
    for row in rows {
        limited += row.limited_replies;
        // A group with no counts contributes only to the note in text mode.
        if by.is_some() && row.requests == 0 {
            continue;
        }
        let mut line = Vec::new();
        if let Some(by) = by {
            line.push(clean(&row.key));
            if by == By::Model {
                line.push(clean(row.provider.as_deref().unwrap_or("-")));
            }
        }
        line.push(row.requests.to_string());
        line.push(crate::fmt::human_count(row.tokens.input));
        line.push(crate::fmt::human_count(row.tokens.cache_read));
        line.push(crate::fmt::human_count(row.tokens.output));
        line.push(dollars(row));
        lines.push(line);
    }
    if limited != 0 {
        let noun = if limited == 1 { "reply" } else { "replies" };
        lines.push(vec![format!("{limited} {noun} hit a limit")]);
    }
    crate::fmt::columns(&lines, 4)
}

/// `-` for no price, not free (`$0.00`); `+` when only some had one.
fn dollars(row: &Row) -> String {
    if row.priced == 0 {
        return "-".into();
    }
    let partial = if row.priced < row.requests { "+" } else { "" };
    format!("{}{partial}", money(row.cost))
}

/// camelCase, as `verify --json`; `cost` is `null` without a price.
fn row_json(row: &Row, by: Option<By>) -> Value {
    let mut value = json!({
        "requests": row.requests,
        "limitedReplies": row.limited_replies,
        "inputTokens": row.tokens.input,
        "cacheReadTokens": row.tokens.cache_read,
        "cacheWriteTokens": row.tokens.cache_write,
        "outputTokens": row.tokens.output,
        "reasoningTokens": row.tokens.reasoning,
        "cost": (row.priced > 0).then_some(row.cost),
        "unpricedRequests": row.requests - row.priced,
    });
    if let Some(by) = by {
        value[by.label()] = json!(row.key);
        if by == By::Model {
            value["provider"] = json!(row.provider);
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usage::LedgerEntry;
    use clap::Parser;

    fn entry(time: &str, model: &str, provider: Option<&str>, cost: Option<f64>) -> LedgerLine {
        let entry = LedgerEntry {
            id: "0".repeat(40),
            time: time.into(),
            route: "/v1/messages".into(),
            model: model.into(),
            provider: provider.map(str::to_string),
            client: Some("claude-cli/1.0".into()),
            tokens: Some(Tokens::new(1_000, 800, 0, 100)),
            rate: None,
            cost,
        };
        LedgerLine {
            entry,
            overflowed: false,
            hybrid: None,
        }
    }

    fn ledger() -> Vec<LedgerLine> {
        vec![
            entry("2026-09-01T10:00:00Z", "qwen3:8b", None, None),
            entry(
                "2026-09-01T11:00:00Z",
                "llmman.provider/openrouter/deepseek/deepseek-v3",
                Some("openrouter"),
                Some(0.001),
            ),
            entry(
                "2026-09-02T10:00:00Z",
                "llmman.provider/openrouter/anthropic/claude-sonnet-4",
                Some("openrouter"),
                Some(1.5),
            ),
            entry(
                "2026-09-03T10:00:00Z",
                "llmman.provider/openrouter/anthropic/claude-sonnet-4",
                Some("openrouter"),
                Some(2.5),
            ),
        ]
    }

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: UsageArgs,
    }

    fn args(argv: &[&str]) -> UsageArgs {
        Cli::try_parse_from(std::iter::once("usage").chain(argv.iter().copied()))
            .unwrap()
            .args
    }

    #[test]
    fn rows_are_most_expensive_first_with_the_unpriced_last() {
        let rows = group(&ledger(), By::Model);
        let keys: Vec<&str> = rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "llmman.provider/openrouter/anthropic/claude-sonnet-4",
                "llmman.provider/openrouter/deepseek/deepseek-v3",
                "qwen3:8b"
            ]
        );
        assert_eq!(rows[0].requests, 2);
        assert_eq!(rows[0].tokens, Tokens::new(2_000, 1_600, 0, 200));
        assert!((rows[0].cost - 4.0).abs() < 1e-9);
        assert_eq!(rows[2].provider, None);

        let text = table(&rows, Some(By::Model));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0].split_whitespace().collect::<Vec<_>>(),
            ["MODEL", "PROVIDER", "REQUESTS", "INPUT", "CACHED", "OUTPUT", "COST"]
        );
        assert_eq!(
            lines[1].split_whitespace().collect::<Vec<_>>(),
            [
                "llmman.provider/openrouter/anthropic/claude-sonnet-4",
                "openrouter",
                "2",
                "2.0K",
                "1.6K",
                "200",
                "$4.00"
            ]
        );
        assert!(lines[2].ends_with("$0.0010"), "{}", lines[2]);
        assert!(lines[3].ends_with(" -"), "{}", lines[3]);
        assert_eq!(lines.len(), 4, "nothing after the last row");
        // Columns line up under their headers.
        let col = lines[0].find("REQUESTS").unwrap();
        assert!(lines[1..]
            .iter()
            .all(|l| l[col..].starts_with(char::is_numeric)));
    }

    #[test]
    fn an_unpriced_row_sorts_after_a_free_one() {
        let mut entries = vec![entry("2026-09-01T10:00:00Z", "free", Some("p"), Some(0.0))];
        entries.extend((0..3).map(|_| entry("2026-09-01T10:00:00Z", "local", None, None)));
        let keys: Vec<String> = group(&entries, By::Model)
            .into_iter()
            .map(|r| r.key)
            .collect();
        assert_eq!(keys, ["free", "local"]);
    }

    #[test]
    fn days_are_in_order_and_a_partly_priced_row_is_a_floor() {
        let mut entries = ledger();
        entries.push(entry(
            "2026-09-02T12:00:00Z",
            "llmman.provider/cohere/command",
            Some("cohere"),
            None,
        ));
        let rows = group(&entries, By::Day);
        assert!(rows.windows(2).all(|w| w[0].key < w[1].key));
        let by_provider = group(&entries, By::Provider);
        let keys: Vec<&str> = by_provider.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["openrouter", "-", "cohere"]);
        let everything = total(&entries);
        assert_eq!(everything.requests, 5);
        assert_eq!(dollars(&everything), "$4.00+");
    }

    #[test]
    fn weeks_start_on_monday_and_months_are_in_order() {
        // Noon local time, so that the day is the same in every time zone.
        let at = |day: &str, cost| {
            let noon = day.parse::<chrono::NaiveDate>().unwrap();
            let noon = noon.and_hms_opt(12, 0, 0).unwrap();
            let time = noon.and_local_timezone(chrono::Local).unwrap();
            entry(&time.to_rfc3339(), "m", Some("p"), cost)
        };
        let entries = [
            at("2027-01-03", Some(16.0)), // Sunday
            at("2026-09-07", Some(8.0)),  // Monday
            at("2026-09-06", None),       // Sunday
            at("2026-09-01", Some(2.0)),
            at("2026-08-31", Some(1.0)), // Monday
        ];
        let rows = |by| -> Vec<(String, String)> {
            group(&entries, by)
                .iter()
                .map(|row| (row.key.clone(), dollars(row)))
                .collect()
        };
        let want = |rows: &[(&str, &str)]| -> Vec<(String, String)> {
            rows.iter()
                .map(|(key, cost)| (key.to_string(), cost.to_string()))
                .collect()
        };
        assert_eq!(
            rows(By::Week),
            want(&[
                ("2026-08-31", "$3.00+"),
                ("2026-09-07", "$8.00"),
                ("2026-12-28", "$16.00"),
            ])
        );
        assert_eq!(
            rows(By::Month),
            want(&[
                ("2026-08", "$1.00"),
                ("2026-09", "$10.00+"),
                ("2027-01", "$16.00"),
            ])
        );

        for (by, name) in [(By::Week, "week"), (By::Month, "month")] {
            let rows = group(&entries, by);
            assert!(table(&rows, Some(by)).starts_with(&name.to_ascii_uppercase()));
            assert_eq!(row_json(&rows[0], Some(by))[name], rows[0].key);
        }
        let unreadable = [entry("?", "m", None, None)];
        assert_eq!(group(&unreadable, By::Week)[0].key, "-");
        assert_eq!(group(&unreadable, By::Month)[0].key, "-");
    }

    #[test]
    fn money_keeps_a_cheap_turn_visible_and_free_distinct_from_unknown() {
        assert_eq!(money(0.0), "$0.00");
        assert_eq!(money(0.00001), "<$0.0001");
        assert_eq!(money(0.0042), "$0.0042");
        assert_eq!(money(4.123), "$4.12");
        let unpriced = Row {
            requests: 3,
            ..Row::default()
        };
        assert_eq!(dollars(&unpriced), "-");
        let free = Row {
            requests: 3,
            priced: 3,
            ..Row::default()
        };
        assert_eq!(dollars(&free), "$0.00");
    }

    #[test]
    fn the_note_sets_todays_hybrid_spend_against_the_cap() {
        let mut entries = ledger();
        entries[2].hybrid = Some("queue".into());
        let today = local_day(&entries[2].entry.time).unwrap();
        assert_eq!(hybrid_note(&entries, None, today), "");
        assert_eq!(
            hybrid_note(&entries, Some(5_000_000_000), today),
            "hybrid pairs spent $1.50 of the $5.00 daily cap today\n"
        );
        let later = today + chrono::Days::new(2);
        assert_eq!(
            hybrid_note(&entries, Some(5_000_000_000), later),
            "hybrid pairs spent $0.00 of the $5.00 daily cap today\n"
        );
    }

    #[test]
    fn filters_combine() {
        let now = DateTime::parse_from_rfc3339("2026-09-04T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let kept = |argv: &[&str]| {
            let mut entries = ledger();
            filter(&mut entries, &args(argv), now).unwrap();
            entries.len()
        };
        assert_eq!(kept(&[]), 4);
        assert_eq!(kept(&["--provider", "-"]), 1);
        assert_eq!(kept(&["--provider", "openrouter"]), 3);
        assert_eq!(kept(&["--model", "SONNET", "-i"]), 2);
        assert_eq!(kept(&["--model", "sonnet", "--model", "qwen"]), 3);
        assert_eq!(kept(&["--since", "2026-09-02T00:00:00Z"]), 2);
        assert_eq!(kept(&["--before", "2026-09-02T00:00:00Z"]), 2);
        assert_eq!(kept(&["--since", "1 day ago"]), 1);
        assert_eq!(kept(&["--client", "^claude-cli/"]), 4);
        assert_eq!(kept(&["--client", "codex"]), 0);
        assert_eq!(kept(&["--route", "^/v1/messages$"]), 4);
        assert_eq!(kept(&["--route", "chat"]), 0);
    }

    #[test]
    fn limited_respects_the_provider_and_keeps_replies_without_usage() {
        let mut entries = ledger();
        entries[0].overflowed = true; // local
        entries[1].overflowed = true;
        entries[1].entry.tokens = None;
        entries[2].overflowed = true;

        let args = args(&["--limited", "--provider", "openrouter"]);
        filter(&mut entries, &args, Utc::now()).unwrap();

        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|line| line.overflowed));
        assert!(entries[0].entry.tokens.is_none());
        assert!(entries[1].entry.tokens.is_some());
    }

    #[test]
    fn limited_respects_both_ends_of_the_time_window() {
        let mut entries = ledger();
        for line in &mut entries {
            line.overflowed = true;
        }
        entries[1].entry.tokens = None;
        entries.insert(2, entry("2026-09-01T12:00:00Z", "ordinary", None, None));

        let since = "2026-09-01T11:00:00Z";
        let before = "2026-09-02T10:00:00Z";
        let args = args(&["--limited", "--since", since, "--before", before]);
        filter(&mut entries, &args, Utc::now()).unwrap();

        let times: Vec<_> = entries
            .iter()
            .map(|line| line.entry.time.as_str())
            .collect();
        assert_eq!(times, [since, before]);
    }

    #[test]
    fn limited_respects_both_client_and_route() {
        let mut entries = ledger();
        entries[0].overflowed = true;
        entries[0].entry.client = Some("other/1.0".into());
        entries[1].overflowed = true;
        entries[1].entry.route = "/v1/chat/completions".into();
        entries[2].overflowed = true;
        entries[2].entry.tokens = None;

        let args = args(&[
            "--limited",
            "--client",
            "^claude-cli/",
            "--route",
            "^/v1/messages$",
        ]);
        filter(&mut entries, &args, Utc::now()).unwrap();

        assert_eq!(entries.len(), 1);
        assert!(entries[0].entry.tokens.is_none());
    }

    #[test]
    fn an_overflow_without_a_report_counts_towards_limits_but_not_requests() {
        let mut entries = ledger();
        entries[0].entry.tokens = None;
        entries[0].overflowed = true;
        entries[1].overflowed = true;
        let now = Utc::now();
        filter(&mut entries, &args(&["--raw"]), now).unwrap();
        assert_eq!(entries.len(), 4);
        let raw = serde_json::to_value(&entries).unwrap();
        assert_eq!(raw[0]["overflowed"], true);
        assert_eq!(raw[0]["tokens"], Value::Null);
        assert_eq!(raw[1]["overflowed"], true);
        assert!(raw[2].get("overflowed").is_none());
        filter(&mut entries, &args(&[]), now).unwrap();
        let summary = total(&entries);
        assert_eq!(summary.requests, 3);
        assert_eq!(summary.limited_replies, 2);
        let rows = group(&entries, By::Model);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2].requests, 0);
        assert_eq!(rows[2].limited_replies, 1);
    }

    #[test]
    fn the_json_rows_name_their_group() {
        let rows = group(&ledger(), By::Model);
        let local = row_json(&rows[2], Some(By::Model));
        assert_eq!(local["model"], "qwen3:8b");
        assert!(local["provider"].is_null());
        assert!(local["cost"].is_null(), "unknown, not free");
        assert_eq!(local["unpricedRequests"], 1);
        assert_eq!(local["cacheReadTokens"], 800);
        let total = row_json(&total(&ledger()), None);
        assert!(total.get("model").is_none());
        assert_eq!(total["requests"], 4);
        assert_eq!(total["limitedReplies"], 0);
        let day = row_json(&group(&ledger(), By::Day)[0], Some(By::Day));
        assert!(day["day"].is_string() && day.get("provider").is_none());
    }

    #[test]
    fn total_and_raw_do_not_take_a_grouping() {
        let parse = |argv: &[&str]| {
            Cli::try_parse_from(std::iter::once("usage").chain(argv.iter().copied())).is_ok()
        };
        assert!(parse(&["--total", "--json"]));
        assert!(parse(&["--raw", "--model", "x"]));
        assert!(!parse(&["--total", "--by", "day"]));
        assert!(!parse(&["--raw", "--json"]));
        assert!(parse(&["--by", "week"]) && parse(&["--by", "month"]));
        assert!(!parse(&["--by", "year"]));
    }
}
