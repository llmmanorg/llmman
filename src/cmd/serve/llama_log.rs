//! llama-server says how much memory a model takes only at log level 4,
//! which also logs hundreds of other lines. llmman asks for that level
//! itself and hides what level 3, the default, would not have shown.

use std::borrow::Cow;

/// An environment variable and not `--log-verbosity`: older builds, where 4
/// is the debug level that logs prompts, do not know it and start as before.
pub(crate) const RAISED_LEVEL: (&str, &str) = ("LLAMA_ARG_LOG_VERBOSITY", "4");

/// Whether llmman sets [`RAISED_LEVEL`]: not when the user has set a log
/// option in `extra` (a split `LLMMAN_LLAMA_ARGS`) or, if `inherits_env`,
/// in the environment.
pub(crate) fn raises_level(extra: &[String], inherits_env: bool) -> bool {
    let flag = |arg: &String| {
        let name = arg.split('=').next().unwrap_or_default();
        ["-v", "-lv", "--verbose", "--verbosity"].contains(&name)
            || name.starts_with("--log-")
            || name.starts_with("--no-log-")
    };
    !extra.iter().any(flag)
        && !(inherits_env
            && std::env::vars_os().any(|(name, _)| name.to_str().is_some_and(is_log_var)))
}

/// Whether llama.cpp reads a log option from the variable `name`.
pub(super) fn is_log_var(name: &str) -> bool {
    name.starts_with("LLAMA_") && name.contains("_LOG_")
}

/// How the info lines start that are shown at the raised level: those the
/// default level logs for a start and for each request. Any other is
/// hidden, so what a later llama.cpp adds needs no change here.
const SHOWN: &[&str] = &[
    "loading model '",
    "llama threadpool init",
    "loaded multimodal model",
    "initializing, n_slots",
    "prompt sharing between slots is ",
    "model loaded",
    "listening on ",
    "selected slot by ",
    "processing task",
    "prompt processing, ",
    "n_gen = ",
    "prompt eval time = ",
    "eval time = ",
    "total time = ",
    "graphs reused = ",
    "graph reallocs = ",
    "draft acceptance = ",
    "stop processing: ",
];

/// Tells the lines that are there only for [`RAISED_LEVEL`]. Both levels
/// mark their lines `I`, so the text decides.
#[derive(Default)]
pub(super) struct Filter {
    /// The server has said it runs at the raised level.
    raised: bool,
    hiding: Hiding,
}

/// What was hidden last, for the lines of a message after its first.
#[derive(Default)]
enum Hiding {
    #[default]
    Nothing,
    Message,
    /// The example of the chat template, up to its closing quote.
    Example,
}

impl Filter {
    /// Whether to keep `line` from the log and the tail.
    pub(super) fn hides(&mut self, line: &str) -> bool {
        let line = without_colors(line);
        let Some((level, message)) = entry(&line) else {
            return self.hides_rest(&line);
        };
        let hides = self.raised && level == 'I' && !is_shown(message);
        self.raised |= message.contains("verbosity = 4 (");
        self.hiding = if !hides {
            Hiding::Nothing
        } else if message.contains("example_format: '") && !message.ends_with('\'') {
            Hiding::Example
        } else {
            Hiding::Message
        };
        hides
    }

    /// A line without a level. Anything can print one, an abort included,
    /// so only the known ones are hidden.
    fn hides_rest(&mut self, line: &str) -> bool {
        match self.hiding {
            Hiding::Nothing => false,
            Hiding::Message => {
                line.is_empty() || line.starts_with('\t') || line.starts_with("--- ")
            }
            Hiding::Example => {
                if line.ends_with('\'') {
                    self.hiding = Hiding::Message;
                }
                true
            }
        }
    }
}

/// Whether the text of `srv    load_model: …` or, after its ids, of
/// `slot      release: id  0 | task 0 | …` is in [`SHOWN`].
fn is_shown(message: &str) -> bool {
    let text = message.split_once(": ").map_or(message, |(_, text)| text);
    text.split(" | ")
        .any(|part| SHOWN.iter().any(|s| part.trim_start().starts_with(s)))
}

/// The level and message of `0.07.324.919 I sched_reserve: …`.
fn entry(line: &str) -> Option<(char, &str)> {
    let (time, rest) = line.split_once(' ')?;
    let is_time = time.contains('.') && time.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    let (level, message) = rest.split_once(' ')?;
    let mut level = level.chars();
    match (level.next(), level.next()) {
        (Some(level @ 'A'..='Z'), None) if is_time => Some((level, message)),
        _ => None,
    }
}

/// `line` without the colors llama-server adds on a terminal, which a
/// container has.
fn without_colors(line: &str) -> Cow<'_, str> {
    let mut parts = line.split("\x1b[");
    let first = parts.next().unwrap_or_default();
    if first.len() == line.len() {
        return Cow::Borrowed(line);
    }
    let rest = parts.map(|part| {
        let end = part.find(|c: char| c.is_ascii_alphabetic());
        end.map_or("", |end| &part[end + 1..])
    });
    Cow::Owned(std::iter::once(first).chain(rest).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same start and two requests, recorded at each level; long lists
    /// of model metadata are shortened.
    const LEVEL_3: &str = include_str!("../../testdata/llama-server-level-3.log");
    const LEVEL_4: &str = include_str!("../../testdata/llama-server-level-4.log");

    fn shown<'a>(lines: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
        let mut filter = Filter::default();
        let lines = lines.into_iter();
        lines.filter(|line| !filter.hides(line)).collect()
    }

    /// `line` without its time and numbers, which differ from run to run.
    fn words(line: &str) -> String {
        let line = line.split_once(' ').map_or(line, |(_, rest)| rest);
        let line = line.replace(|c: char| c.is_ascii_digit(), "");
        line.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn the_raised_level_shows_what_the_default_level_does() {
        assert!(LEVEL_4.lines().count() > 200);
        let (new, same): (Vec<_>, Vec<_>) = shown(LEVEL_4.lines()).into_iter().partition(|l| {
            // Logged before the server says its level.
            [
                "ggml_cuda_init: ",
                "  Device 0: ",
                "load_backend: ",
                "common_params_print_info: build",
            ]
            .iter()
            .any(|text| l.contains(text))
        });
        assert_eq!(new.len(), 6, "{new:#?}");
        let same: Vec<_> = same.into_iter().map(words).collect();
        let default: Vec<_> = LEVEL_3.lines().map(words).collect();
        assert_eq!(same, default);
    }

    #[test]
    fn a_server_that_did_not_raise_its_level_is_shown_in_full() {
        assert_eq!(shown(LEVEL_3.lines()).len(), LEVEL_3.lines().count());
        // One that does not say so.
        let silent = || LEVEL_4.lines().filter(|l| !l.contains("verbosity = "));
        assert_eq!(shown(silent()).len(), silent().count());
    }

    #[test]
    fn colors_change_nothing() {
        let colored: Vec<_> = LEVEL_4
            .lines()
            .map(|line| match entry(line) {
                Some((level, message)) => {
                    let time = line.split(' ').next().unwrap();
                    format!("\x1b[34m{time}\x1b[0m \x1b[32m{level} \x1b[0m{message}")
                }
                None => line.to_string(),
            })
            .collect();
        let colored = shown(colored.iter().map(String::as_str)).into_iter();
        let plain: Vec<_> = colored.map(without_colors).collect();
        assert_eq!(plain, shown(LEVEL_4.lines()));
    }

    #[test]
    fn only_info_is_hidden() {
        let start = "0.00.000.001 I cmn  common_param: common_params_print_info: verbosity = 4 (";
        let hidden = "0.00.000.002 I load_tensors: offloaded 25/25 layers to GPU";
        for line in [
            "0.00.000.003 E llama_model_load: error loading model: unable to allocate buffer",
            "0.00.000.003 W load_hparams: something is off",
            "ggml/src/ggml.c:1: GGML_ASSERT(a == b) failed",
            "llama-server: error while loading shared libraries: libggml.so",
            "0.00.000.003 I srv    load_model: loading model '/a | b: c.gguf'",
            // Newer than the recorded log.
            "0.00.000.003 I srv    load_model: prompt sharing between slots is enabled",
            // Only a long request logs these.
            "0.00.000.003 I slot print_timing: id  0 | task 7 | n_gen =    300, tg =  99.00 t/s",
            "0.00.000.003 I slot print_timing: id  0 | task 7 | prompt processing, n_tokens =   2048",
        ] {
            assert_eq!(shown([start, hidden, line]), [start, line]);
        }
        for line in [
            "0.00.000.003 I srv    load_model: a message of a later version",
            "0.00.000.003 I a message without a function",
        ] {
            assert_eq!(shown([start, line]), [start]);
        }
    }

    #[test]
    fn the_users_log_options_win() {
        let raises = |args: &str| {
            let args: Vec<_> = args.split(' ').map(String::from).collect();
            raises_level(&args, false)
        };
        assert!(raises(""));
        assert!(raises("--n-gpu-layers 10 --verbose-prompt"));
        for args in [
            "--log-verbosity 4",
            "--log-verbosity=2",
            "--verbosity 3",
            "-lv 1",
            "-v",
            "--log-disable",
            "--no-log-prefix",
        ] {
            assert!(!raises(args), "{args}");
        }
    }
}
