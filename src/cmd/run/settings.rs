//! What the flags of `run` set and `/set` changes: each is a field of the
//! chat request, sent as given, but for `verbose`.

use serde_json::{Map, Value};

use super::{variants, RunArgs, Think};

const COUNT_MAX: i64 = u32::MAX as i64;

/// The `options` the daemon reads, and for a whole number the least and the
/// most it takes. It drops anything else without an error.
const PARAMETERS: [(&str, Option<(i64, i64)>); 11] = [
    ("temperature", None),
    ("top_p", None),
    ("min_p", None),
    ("repeat_penalty", None),
    ("presence_penalty", None),
    ("frequency_penalty", None),
    ("top_k", Some((0, COUNT_MAX))),
    ("seed", Some((0, i64::MAX))),
    // -1 and -2 are no limit.
    ("num_predict", Some((-2, COUNT_MAX))),
    ("num_ctx", Some((1, COUNT_MAX))),
    ("num_thread", Some((1, COUNT_MAX))),
];
/// The one that takes text: a string, or a JSON array of them.
const STOP: &str = "stop";

#[derive(Debug, Clone, Default)]
pub(super) struct Settings {
    pub(super) system: Option<String>,
    pub(super) think: Option<Think>,
    pub(super) options: Map<String, Value>,
    pub(super) format: Option<Value>,
    pub(super) verbose: bool,
}

impl Settings {
    pub(super) fn from_args(args: &RunArgs) -> Self {
        let num_predict = args.num_predict.map(|n| ("num_predict".into(), n.into()));
        Self {
            system: None,
            think: Think::from_args(args),
            options: num_predict.into_iter().collect(),
            format: args.format.clone(),
            verbose: args.verbose,
        }
    }

    /// `/set ARGS`: a setting and its value. Without a value, `think` and
    /// `verbose` are turned on and the others go back to the model's default.
    pub(super) fn set(&mut self, args: &str) -> anyhow::Result<()> {
        let (name, value) = split_word(args);
        let given = Some(value).filter(|value| !value.is_empty());
        match name {
            "system" => self.system = given.map(str::to_string),
            "think" => {
                self.think = match value {
                    "" | "true" => Some(Think::Switch(true)),
                    "false" => Some(Think::Switch(false)),
                    "default" => None,
                    variant if variants().any(|v| v == variant) => {
                        Some(Think::from_variant(variant))
                    }
                    _ => anyhow::bail!(
                        "think is true, false, default, {}",
                        variants().collect::<Vec<_>>().join(", ")
                    ),
                }
            }
            "format" => {
                self.format = given
                    .map(parse_format)
                    .transpose()
                    .map_err(anyhow::Error::msg)?
            }
            "verbose" => {
                self.verbose = match value {
                    "" | "true" => true,
                    "false" => false,
                    _ => anyhow::bail!("verbose is true or false"),
                }
            }
            "parameter" => {
                let (name, value) = split_word(value);
                let parsed = parse_parameter(name, value)?;
                match parsed {
                    Some(value) => self.options.insert(name.to_string(), value),
                    None => self.options.remove(name),
                };
            }
            _ => anyhow::bail!("/set takes system, think, parameter, format or verbose; see /help"),
        }
        Ok(())
    }

    /// Every setting on a line, as it is sent.
    pub(super) fn show(&self) -> String {
        let json = |value: Option<Value>| value.map_or("default".into(), |v| v.to_string());
        let options = Some(&self.options).filter(|options| !options.is_empty());
        format!(
            "  system     {}\n  think      {}\n  parameter  {}\n  format     {}\n  verbose    {}\n",
            self.system.as_deref().unwrap_or("default"),
            json(self.think.as_ref().map(|think| serde_json::json!(think))),
            json(options.cloned().map(Value::Object)),
            json(self.format.clone()),
            self.verbose
        )
    }
}

/// The first word of `text`, and the rest without the space between.
pub(super) fn split_word(text: &str) -> (&str, &str) {
    let text = text.trim();
    let (word, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    (word, rest.trim_start())
}

/// `--format` and `/set format`: `json`, or a schema as a JSON object. The
/// daemon takes anything else as no format at all.
pub(super) fn parse_format(text: &str) -> Result<Value, String> {
    if text == "json" {
        return Ok(text.into());
    }
    match serde_json::from_str(text) {
        Ok(schema @ Value::Object(_)) => Ok(schema),
        Ok(_) => Err("want json or a JSON schema, which is an object".into()),
        Err(e) => Err(format!("want json or a JSON schema: {e}")),
    }
}

/// The value of an option; `None` without one.
fn parse_parameter(name: &str, text: &str) -> anyhow::Result<Option<Value>> {
    let range = PARAMETERS
        .iter()
        .find(|(known, _)| *known == name)
        .map(|(_, range)| *range);
    if range.is_none() && name != STOP {
        let names: Vec<_> = PARAMETERS.iter().map(|(name, _)| *name).collect();
        anyhow::bail!("a parameter is one of {}, {STOP}", names.join(", "));
    }
    if text.is_empty() {
        return Ok(None);
    }
    let parsed = serde_json::from_str::<Value>(text).ok();
    let Some(range) = range else {
        let is_text = |value: &Value| match value {
            Value::Array(items) => items.iter().all(Value::is_string),
            value => value.is_string(),
        };
        return Ok(Some(parsed.filter(is_text).unwrap_or_else(|| text.into())));
    };
    let Some((least, most)) = range else {
        let number = parsed.filter(Value::is_number);
        anyhow::ensure!(number.is_some(), "{name} is a number");
        return Ok(number);
    };
    let in_range = |v: &Value| v.as_i64().is_some_and(|n| (least..=most).contains(&n));
    let number = parsed.filter(in_range);
    anyhow::ensure!(
        number.is_some(),
        "{name} is a whole number from {least} to {most}"
    );
    Ok(number)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `/set` each of `lines`, all of which must be good.
    fn after(lines: &[&str]) -> Settings {
        let mut settings = Settings::default();
        for line in lines {
            settings
                .set(line)
                .unwrap_or_else(|e| panic!("{line}: {e:#}"));
        }
        settings
    }

    #[test]
    fn system_is_the_rest_of_the_input_and_goes_without_one() {
        let text = "Be terse.\n  Speak  French.";
        assert_eq!(
            after(&[&format!(" system  {text}\n")]).system.as_deref(),
            Some(text)
        );
        assert_eq!(after(&["system x", "system"]).system, None);
    }

    #[test]
    fn think_takes_a_switch_or_a_variant() {
        let think = |lines: &[&str]| json!(after(lines).think);
        assert_eq!(think(&["think"]), true);
        assert_eq!(think(&["think false"]), false);
        assert_eq!(think(&["think none"]), false);
        assert_eq!(think(&["think high"]), "high");
        assert_eq!(think(&["think high", "think default"]), Value::Null);
        let mut settings = after(&["think low"]);
        assert!(settings.set("think a lot").is_err());
        assert_eq!(json!(settings.think), "low", "an error changes nothing");
    }

    #[test]
    fn parameters_are_numbers_and_stop_is_text() {
        let options = after(&[
            "parameter temperature 0.2",
            "parameter top_p 1",
            "parameter seed 7",
            "parameter num_predict -1",
            "parameter stop END",
        ])
        .options;
        assert_eq!(
            Value::Object(options),
            json!({"temperature": 0.2, "top_p": 1, "seed": 7, "num_predict": -1, "stop": "END"})
        );
        for (text, stop) in [
            ("stop 42", json!("42")),
            ("stop \"\\n\"", json!("\n")),
            ("stop [\"a\", \"b c\"]", json!(["a", "b c"])),
            ("stop the end", json!("the end")),
        ] {
            assert_eq!(after(&[&format!("parameter {text}")]).options["stop"], stop);
        }
        assert!(after(&["parameter seed 7", "parameter seed"])
            .options
            .is_empty());

        for bad in [
            "",
            "temprature 1",
            "temperature hot",
            "temperature \"1\"",
            "top_k 1.5",
            "top_k 4294967296",
            "seed -1",
            "num_predict -3",
            "num_ctx 0",
            "num_thread 0",
        ] {
            let result = Settings::default().set(&format!("parameter {bad}"));
            assert!(result.is_err(), "{bad}");
        }
    }

    /// The daemon must read each name offered here (it reads the last two
    /// where it loads a model).
    #[test]
    fn every_parameter_is_one_the_daemon_reads() {
        let none = json!(crate::wire::ollama::options_to_oai(&None));
        for name in PARAMETERS.iter().map(|(name, _)| *name).chain([STOP]) {
            let value = parse_parameter(name, "3").unwrap().unwrap();
            let sent = json!(crate::wire::ollama::options_to_oai(&Some(
                json!({ name: value })
            )));
            assert_eq!(
                sent == none,
                ["num_ctx", "num_thread"].contains(&name),
                "{name}"
            );
        }
    }

    #[test]
    fn format_is_json_or_a_schema() {
        assert_eq!(after(&["format json"]).format, Some("json".into()));
        let schema = r#"{"type": "object",
            "properties": {"b": {"type": "string"}, "a": {}}}"#;
        assert_eq!(
            after(&[&format!("format {schema}")]).format,
            Some(serde_json::from_str(schema).unwrap())
        );
        assert_eq!(after(&["format json", "format"]).format, None);
        for bad in ["format xml", "format \"json\"", "format [1]", "format {"] {
            assert!(Settings::default().set(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn verbose_is_a_switch_and_an_unknown_setting_an_error() {
        assert!(after(&["verbose"]).verbose);
        assert!(!after(&["verbose", "verbose false"]).verbose);
        for bad in ["", "verbose maybe", "nonsense", "nonsense 1"] {
            assert!(Settings::default().set(bad).is_err(), "{bad}");
        }
    }
}
