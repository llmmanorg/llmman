//! `llmman launch codex`.

use std::path::{Path, PathBuf};

use anyhow::Context;
use toml_edit::{DocumentMut, Item};

use super::common;
use super::models::{write_transient, ModelEntry, ModelList};
use super::optimizer::Optimizer;
use super::sandbox::State;
use super::{exec_with_env, server, UNKNOWN_CONTEXT_WINDOW};

/// codex: a provider named `llmman` at our /v1 endpoint, set by `-c`
/// overrides, `api_key` as OPENAI_API_KEY and, for a launch with a model, a
/// catalog of the list (`-c model_catalog_json=`) that `/model` shows with
/// each model's reasoning levels. No `--profile`, which would run codex
/// without its shared background server.
pub(super) fn launch_codex(
    model: &str,
    api_key: &str,
    models: &ModelList,
    extra_args: &[String],
    optimizer: Optimizer,
) -> anyhow::Result<()> {
    let added = optimizer.addition("codex")?;
    let trusted = prepare_codex_config(extra_args)?;
    let catalog = if models.is_empty() {
        None
    } else {
        Some(write_transient(
            &codex_dir()?,
            "models",
            "json",
            &codex_model_catalog(models),
        )?)
    };

    // Regression: this used to pass a bare PathBuf::from("codex") straight
    // to exec_with_env instead of resolving it via find_on_path like every
    // other integration here does. That happened to work on Unix (bare
    // relative names go through $PATH search via execvp with no extension
    // needed), but on Windows, Command::status() calls CreateProcess
    // directly (not cmd.exe), which — unlike a shell — does not consult
    // PATHEXT to try .cmd/.bat alternatives for an extensionless name: it
    // only ever auto-appends a single ".exe". Since `npm install -g
    // @openai/codex` installs a "codex.cmd" shim on Windows, not a
    // "codex.exe", every real Windows codex launch failed with "program
    // not found" — a real E2E-verified failure, not a theoretical one.
    let bin =
        common::find_on_path_or_local_bin("codex").ok_or_else(|| super::not_installed("codex"))?;

    let args = codex_args(
        model,
        &server(),
        trusted.as_deref(),
        catalog.as_deref(),
        &added.args,
        extra_args,
    );

    if let Some(notice) = optimizer.notice("codex") {
        eprintln!("{notice}");
    }
    exec_with_env(&bin, &args, &[("OPENAI_API_KEY", api_key)])
}

/// What codex is run with: the model, llmman's `-c` overrides, an
/// optimizer's after them (so hdrm's proxy URL wins), then the caller's.
fn codex_args(
    model: &str,
    server: &str,
    trusted: Option<&Path>,
    catalog: Option<&Path>,
    added: &[String],
    extra_args: &[String],
) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    if !model.is_empty() {
        args.extend(["--model".to_string(), model.to_string()]);
    }
    let mut overrides = provider_overrides(server);
    overrides.extend(trusted.map(trust_override));
    overrides.extend(catalog.map(catalog_override));
    for setting in overrides {
        args.extend(["-c".to_string(), setting]);
    }
    args.extend_from_slice(added);
    args.extend_from_slice(extra_args);
    args
}

/// The model codex last ran: `model` in its config.
pub(super) fn remembered_model() -> Option<String> {
    let text = std::fs::read_to_string(codex_home().ok()?.join("config.toml")).ok()?;
    let doc: DocumentMut = text.parse().ok()?;
    doc.get("model")?.as_str().map(str::to_string)
}

const KEY: &str = "developer_instructions";

/// The `-c` value that sets codex's config `key` to the string `text`.
fn config_override(key: &str, text: &str) -> String {
    format!("{key}={}", toml_edit::Value::from(text))
}

/// The `-c` value that sets codex's `developer_instructions` to `text`.
pub(super) fn developer_instructions(text: &str) -> String {
    config_override(KEY, text)
}

/// The `-c` value that points codex's model catalog at `path`.
fn catalog_override(path: &Path) -> String {
    config_override("model_catalog_json", &path.display().to_string())
}

/// The `-c` value that points the `llmman` provider at `server`.
pub(super) fn server_override(server: &str) -> String {
    config_override("model_providers.llmman.base_url", &format!("{server}/v1"))
}

/// Whether a `-c`/`--config` before `--` sets `developer_instructions`.
fn sets_developer_instructions(extra_args: &[String]) -> bool {
    let args = super::before_terminator(extra_args);
    args.iter().enumerate().any(|(i, a)| {
        let setting = match a.as_str() {
            "-c" | "--config" => args.get(i + 1).map(String::as_str),
            _ => a.strip_prefix("--config=").or(a.strip_prefix("-c=")),
        };
        setting.is_some_and(|s| s.split('=').next().is_some_and(|k| k.trim() == KEY))
    })
}

/// What keeps `--optimizer cvmn` from working with codex: instructions of
/// the caller's, which the override would replace.
pub(super) fn cvmn_conflict(extra_args: &[String]) -> Option<&'static str> {
    let configured = codex_home().ok().is_some_and(|dir| {
        let profile = super::common::forwarded_value(extra_args, "--profile", "-p")
            .map(|name| format!("{name}.config.toml"));
        ["config.toml".to_string()]
            .into_iter()
            .chain(profile)
            .any(|name| {
                std::fs::read_to_string(dir.join(name))
                    .ok()
                    .and_then(|text| text.parse::<DocumentMut>().ok())
                    .is_some_and(|doc| doc.contains_key(KEY))
            })
    });
    (configured || sets_developer_instructions(extra_args)).then_some(
        "developer_instructions of your own: llmman's would replace them.\nRemove them, or launch without --optimizer.",
    )
}

/// Strips the `[profiles.llmman]` table an older llmman left in `config.toml`
/// (codex 0.134+ refuses to start with one), and returns the project to mark
/// trusted for this launch ([`codex_trust_root`], for [`trust_override`]),
/// unless `config.toml`, the old `llmman.config.toml` or the selected
/// `--profile`'s file already decides it or cannot be read: it may hold an
/// `untrusted` that is the user's to keep.
fn prepare_codex_config(extra_args: &[String]) -> anyhow::Result<Option<PathBuf>> {
    let dir = codex_home()?;
    let config_path = dir.join("config.toml");
    let files = TrustFiles::read(&dir, extra_args);
    if let Some(existing) = files.config.as_deref() {
        if existing.contains("[profiles.llmman]") {
            std::fs::write(&config_path, strip_legacy_llmman_profile(existing))?;
        }
    }
    Ok(codex_trust_root(extra_args)
        .filter(|_| !files.unreadable)
        .filter(|root| !decided_in_any(&files.texts(), root)))
}

/// The files in `~/.codex` that may already decide whether a project is
/// trusted.
struct TrustFiles {
    /// `config.toml`, which is also where a legacy profile is stripped.
    config: Option<String>,
    /// An older llmman's profile overlay: codex ignores it now, but a project
    /// decision in it is still the user's.
    overlay: Option<String>,
    /// The `--profile` the caller forwarded: codex merges its decisions over
    /// `config.toml`'s, and the trust override would replace them.
    profile: Option<String>,
    /// A file that is there and could not be read: it may hold a decision.
    unreadable: bool,
}

impl TrustFiles {
    fn read(dir: &Path, extra_args: &[String]) -> Self {
        let profile = super::common::forwarded_value(extra_args, "--profile", "-p")
            .map(|name| format!("{name}.config.toml"));
        let mut unreadable = false;
        let mut read = |name: &str| match std::fs::read_to_string(dir.join(name)) {
            Ok(text) => Some(text),
            Err(e) => {
                unreadable |= e.kind() != std::io::ErrorKind::NotFound;
                None
            }
        };
        let config = read("config.toml");
        let overlay = read("llmman.config.toml");
        let profile = profile.and_then(|name| read(&name));
        Self {
            config,
            overlay,
            profile,
            unreadable,
        }
    }

    fn texts(&self) -> [Option<&str>; 3] {
        [
            self.config.as_deref(),
            self.overlay.as_deref(),
            self.profile.as_deref(),
        ]
    }
}

/// Whether any of the config files' texts decides trust for `root`.
fn decided_in_any(configs: &[Option<&str>], root: &Path) -> bool {
    configs.iter().any(|text| decides_trust(*text, root))
}

/// Whether `config` (a codex config file's text) has a `trust_level` for
/// `root`, or does not parse and so may have one.
fn decides_trust(user_config: Option<&str>, root: &Path) -> bool {
    let Some(text) = user_config else {
        return false;
    };
    let Ok(doc) = text.parse::<DocumentMut>() else {
        return true;
    };
    doc.get("projects")
        .and_then(Item::as_table_like)
        .and_then(|projects| projects.get(&root.display().to_string()))
        .and_then(Item::as_table_like)
        .is_some_and(|project| project.contains_key("trust_level"))
}

/// The project codex would ask to trust: the repository `dir` is in, else
/// `dir` itself.
fn codex_project_root(dir: &Path) -> PathBuf {
    dir.ancestors()
        .find(|d| d.join(".git").exists())
        .unwrap_or(dir)
        .to_path_buf()
}

/// [`codex_project_root`] of the directory codex will run in: a forwarded
/// `--cd`/`-C` (relative to the working directory), else the working
/// directory. `None` when that directory is not there, as codex will refuse
/// to start in it.
fn codex_trust_root(extra_args: &[String]) -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    if let Some(cd) = super::common::forwarded_value(extra_args, "--cd", "-C") {
        dir = dir.join(cd);
    }
    if !dir.is_dir() {
        return None;
    }
    Some(codex_project_root(&codex_key_path(dir)))
}

/// `dir` as codex keys it: symlinks resolved, except on Windows, where
/// `canonicalize` gives a `\\?\` path codex does not use.
fn codex_key_path(dir: PathBuf) -> PathBuf {
    if cfg!(unix) {
        dir.canonicalize().unwrap_or(dir)
    } else {
        dir
    }
}

pub(super) fn codex_dir() -> anyhow::Result<PathBuf> {
    Ok(dirs::home_dir()
        .context("no home directory")?
        .join(".codex"))
}

/// The directory the launched codex reads its config from: `$CODEX_HOME` when the caller set it
/// (codex inherits it), else [`codex_dir`]. The trust decision is read there, not in `~/.codex`.
pub(super) fn codex_home() -> anyhow::Result<PathBuf> {
    codex_home_of(std::env::var_os("CODEX_HOME"))
}

fn codex_home_of(var: Option<std::ffi::OsString>) -> anyhow::Result<PathBuf> {
    match var.filter(|dir| !dir.is_empty()) {
        Some(dir) => Ok(PathBuf::from(dir)),
        None => codex_dir(),
    }
}

/// What a `--sandbox` shares: `dir` ([`codex_dir`]) first, since llmman writes the model list
/// there, and `home` ([`codex_home`]) when it is another directory.
pub(super) fn codex_state(dir: PathBuf, home: PathBuf) -> Vec<State> {
    let mut state = vec![State::Dir(dir)];
    let home = State::Dir(home);
    if !state.contains(&home) {
        state.push(home);
    }
    state
}

/// The `model_catalog_json` for the list, one entry per model. The other
/// fields are ones codex requires, valued as ollama's `buildCodexModelEntry`
/// does.
fn codex_model_catalog(models: &ModelList) -> String {
    let entries: Vec<serde_json::Value> = models.entries().iter().map(codex_model_entry).collect();
    serde_json::to_string_pretty(&serde_json::json!({ "models": entries }))
        .expect("codex catalog serializes")
        + "\n"
}

/// What codex calls a variant, if it has one: `none`, `minimal`, `low`,
/// `medium`, `high`, `xhigh`; `max` is none of them, and a switch-only
/// template's `thinking` is `medium` (see `spell_variant`).
fn codex_reasoning_levels(entry: &ModelEntry) -> Vec<&'static str> {
    let mut levels: Vec<&'static str> = Vec::new();
    for variant in entry.variants() {
        let spelled = super::spell_variant("codex", &variant).ok().and_then(|l| {
            ["none", "minimal", "low", "medium", "high", "xhigh"]
                .into_iter()
                .find(|c| *c == l)
        });
        if let Some(level) = spelled.filter(|l| !levels.contains(l)) {
            levels.push(level);
        }
    }
    levels
}

/// Whether codex may send `text.verbosity` to the model; see
/// [`crate::reasoning::accepts_verbosity`].
fn supports_verbosity(entry: &ModelEntry) -> bool {
    crate::reasoning::accepts_verbosity(entry.provider_id(), &entry.id)
}

/// One model's catalog entry: its shown name as `display_name`, its window,
/// its image input, its reasoning levels as presets and whether it takes a
/// verbosity.
fn codex_model_entry(entry: &ModelEntry) -> serde_json::Value {
    let input: &[&str] = if entry.vision {
        &["text", "image"]
    } else {
        &["text"]
    };
    let levels = codex_reasoning_levels(entry);
    let verbosity = supports_verbosity(entry);
    let presets: Vec<serde_json::Value> = levels
        .iter()
        .map(|level| serde_json::json!({ "effort": level, "description": level }))
        .collect();
    let mut model = serde_json::json!({
        "slug": entry.reference,
        "display_name": entry.shown(),
        // The catalog cannot omit the field, so codex guesses where every other
        // integration stays quiet.
        "context_window": entry.context_window.unwrap_or(UNKNOWN_CONTEXT_WINDOW),
        "shell_type": "default",
        "visibility": "list",
        "supported_in_api": true,
        "priority": 0,
        "truncation_policy": { "mode": "bytes", "limit": 10000 },
        "input_modalities": input,
        "base_instructions": "",
        "support_verbosity": verbosity,
        "default_verbosity": verbosity.then_some("low"),
        "supports_parallel_tool_calls": false,
        "supports_reasoning_summaries": false,
        "supported_reasoning_levels": presets,
        "experimental_supported_tools": [],
    });
    if let Some(default) = ["medium", "high", "low"]
        .into_iter()
        .find(|l| levels.contains(l))
    {
        model["default_reasoning_level"] = default.into();
    }
    model
}

/// The `-c` values that make codex use a provider of llmman's own at
/// `server`, rather than `openai_base_url` on codex's built-in one, which
/// codex treats as WebSocket-capable and so opened every session with five
/// failed `ws://` attempts (~6s of "Reconnecting...") before HTTP.
fn provider_overrides(server: &str) -> Vec<String> {
    let provider =
        |key: &str, value: toml_edit::Value| format!("model_providers.llmman.{key}={value}");
    vec![
        config_override("model_provider", "llmman"),
        provider("name", "llmman".into()),
        provider("base_url", format!("{server}/v1").into()),
        provider("env_key", "OPENAI_API_KEY".into()),
        provider("wire_api", "responses".into()),
        provider("supports_websockets", false.into()),
    ]
}

/// The `-c` value that marks `root` a trusted project, so codex does not ask
/// to trust it. It layers over `config.toml`'s other projects.
fn trust_override(root: &Path) -> String {
    use toml_edit::{InlineTable, Value};
    let mut project = InlineTable::new();
    project.insert("trust_level", "trusted".into());
    let mut projects = InlineTable::new();
    projects.insert(root.display().to_string(), Value::InlineTable(project));
    format!("projects={}", Value::InlineTable(projects))
}

/// Removes a `[profiles.llmman]` table (and everything up to the next
/// top-level `[...]` header or end of file) from `config.toml`'s text —
/// the shape an older llmman wrote there, now rejected by current codex.
/// Line-based rather than a real TOML parser: this only ever needs to
/// undo llmman's own prior output, not handle arbitrary user TOML.
fn strip_legacy_llmman_profile(existing: &str) -> String {
    let mut out = String::new();
    let mut skipping = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed == "[profiles.llmman]" {
            skipping = true;
            continue;
        }
        if skipping && trimmed.starts_with('[') {
            skipping = false;
        }
        if skipping {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test for the codex config bug described on
    /// `write_codex_config`'s own doc comment: an older llmman's
    /// `[profiles.llmman]` table (a format current codex refuses to load
    /// at all) must be fully removed, leaving everything else in
    /// `config.toml` untouched.
    #[test]
    fn strip_legacy_llmman_profile_removes_only_that_table() {
        let existing = "\
[some_other_setting]
foo = \"bar\"

[profiles.llmman]
openai_base_url = \"http://127.0.0.1:17434/v1\"

[profiles.other]
model = \"gpt-5\"
";
        let cleaned = strip_legacy_llmman_profile(existing);
        assert!(!cleaned.contains("[profiles.llmman]"));
        assert!(!cleaned.contains("openai_base_url"));
        assert!(cleaned.contains("[some_other_setting]"));
        assert!(cleaned.contains("foo = \"bar\""));
        assert!(cleaned.contains("[profiles.other]"));
        assert!(cleaned.contains("model = \"gpt-5\""));
    }

    #[test]
    fn strip_legacy_llmman_profile_is_a_no_op_without_the_legacy_table() {
        let existing = "[profiles.other]\nmodel = \"gpt-5\"\n";
        assert_eq!(strip_legacy_llmman_profile(existing), existing);
    }

    #[test]
    fn strip_legacy_llmman_profile_handles_the_table_at_end_of_file() {
        let existing = "[profiles.llmman]\nopenai_base_url = \"http://127.0.0.1:17434/v1\"\n";
        assert_eq!(strip_legacy_llmman_profile(existing), "");
    }

    #[test]
    fn the_provider_is_a_websocket_free_one_at_the_daemon_set_by_overrides() {
        let overrides = provider_overrides("http://127.0.0.1:17434");
        let mut doc = DocumentMut::new();
        for setting in &overrides {
            let (key, value) = setting.split_once('=').expect("key=value");
            let value: toml_edit::Value = value.parse().expect("a TOML value");
            // codex splits the key on dots, as this does.
            let mut table = doc.as_table_mut();
            let mut path = key.split('.').peekable();
            while let Some(part) = path.next() {
                if path.peek().is_none() {
                    table.insert(part, toml_edit::Item::Value(value.clone()));
                    break;
                }
                table = table
                    .entry(part)
                    .or_insert(toml_edit::table())
                    .as_table_mut()
                    .expect("a table");
            }
        }
        let profile: toml::Value = doc.to_string().parse().expect("valid TOML");
        assert_eq!(profile["model_provider"].as_str(), Some("llmman"));
        let provider = &profile["model_providers"]["llmman"];
        assert_eq!(
            provider["base_url"].as_str(),
            Some("http://127.0.0.1:17434/v1")
        );
        assert_eq!(provider["env_key"].as_str(), Some("OPENAI_API_KEY"));
        assert_eq!(provider["wire_api"].as_str(), Some("responses"));
        assert_eq!(provider["supports_websockets"].as_bool(), Some(false));
        assert!(
            profile.get("openai_base_url").is_none(),
            "the built-in openai provider is not the one in use"
        );
    }

    /// `--profile` made codex 0.172 print "Running without the shared
    /// background server: --profile requires embedded mode".
    #[test]
    fn codex_is_run_without_a_profile_and_the_optimizers_override_wins() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let added = args(&["-c", &server_override("http://127.0.0.1:9")]);
        let run = codex_args(
            "m",
            "http://127.0.0.1:17434",
            Some(Path::new("/work/repo")),
            Some(Path::new("/c/models.json")),
            &added,
            &args(&["exec", "hi"]),
        );
        assert_eq!(&run[..2], ["--model", "m"]);
        assert!(!run.iter().any(|a| a.contains("profile")), "{run:?}");
        let settings: Vec<&str> = run
            .windows(2)
            .filter(|w| w[0] == "-c")
            .map(|w| w[1].as_str())
            .collect();
        let at = |prefix: &str| settings.iter().position(|s| s.starts_with(prefix));
        assert!(at("model_provider=").is_some());
        assert!(at("projects=").is_some());
        assert!(at("model_catalog_json=").is_some());
        // Later wins in codex: the proxy's URL follows llmman's.
        let urls: Vec<&&str> = settings
            .iter()
            .filter(|s| s.starts_with("model_providers.llmman.base_url="))
            .collect();
        assert_eq!(urls.len(), 2, "{urls:?}");
        assert!(urls[0].contains("127.0.0.1:17434") && urls[1].contains("127.0.0.1:9"));
        assert_eq!(&run[run.len() - 2..], ["exec", "hi"]);
        // No model: none named; no trust or catalog: none set.
        let bare = codex_args("", "http://h", None, None, &[], &[]);
        assert!(!bare.iter().any(|a| a == "--model"));
        assert!(!bare.iter().any(|a| a.starts_with("projects=")));
        assert!(!bare.iter().any(|a| a.starts_with("model_catalog_json=")));
    }

    #[test]
    fn the_trust_override_marks_the_project_and_survives_any_path() {
        for path in ["/work/repo", "/home/we\"ird/my.project", "C:\\work\\repo"] {
            let setting = trust_override(Path::new(path));
            let doc: DocumentMut = setting.parse().expect("valid TOML");
            assert_eq!(
                doc["projects"][path]["trust_level"].as_str(),
                Some("trusted"),
                "{setting}"
            );
        }
    }

    /// A decision in `config.toml` is the user's: the override would beat it.
    #[test]
    fn a_decision_in_the_user_config_is_left_alone() {
        let root = Path::new("/work/repo");
        assert!(!decides_trust(None, root));
        assert!(!decides_trust(Some("model = \"m\"\n"), root));
        for level in ["untrusted", "trusted"] {
            let user = format!("[projects.\"/work/repo\"]\ntrust_level = \"{level}\"\n");
            assert!(decides_trust(Some(&user), root), "{level}");
        }
        // another project's entry, or a table without a level, decides nothing
        assert!(!decides_trust(
            Some("[projects.\"/work/other\"]\ntrust_level = \"untrusted\"\n"),
            root
        ));
        assert!(!decides_trust(
            Some("[projects.\"/work/repo\"]\nnote = \"mine\"\n"),
            root
        ));
        // may hold an `untrusted` that codex reads
        assert!(decides_trust(
            Some("[projects.\"/work/repo\"\ntrust_level = "),
            root
        ));
    }

    /// An `untrusted` an older llmman's overlay holds is kept, not overridden.
    #[test]
    fn a_decision_in_the_old_overlay_is_left_alone() {
        let root = Path::new("/work/repo");
        let overlay = "[projects.\"/work/repo\"]\ntrust_level = \"untrusted\"\n";
        assert!(decided_in_any(
            &[Some("model = \"m\"\n"), Some(overlay)],
            root
        ));
        assert!(decided_in_any(&[None, Some(overlay)], root));
        assert!(!decided_in_any(&[Some("model = \"m\"\n"), None], root));
    }

    /// The selected profile's file is read too: an `untrusted` only it holds
    /// is kept, and a file that cannot be read stops the automatic trust.
    #[test]
    fn a_decision_in_the_selected_profile_is_left_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let root = Path::new("/work/repo");
        std::fs::write(dir.join("config.toml"), "model = \"m\"\n").unwrap();
        std::fs::write(
            dir.join("work.config.toml"),
            "[projects.\"/work/repo\"]\ntrust_level = \"untrusted\"\n",
        )
        .unwrap();
        let args = |profile: &str| vec!["--profile".to_string(), profile.to_string()];

        let files = TrustFiles::read(dir, &args("work"));
        assert!(!files.unreadable);
        assert!(decided_in_any(&files.texts(), root));
        // Another profile, or none, decides nothing.
        let files = TrustFiles::read(dir, &args("play"));
        assert!(!files.unreadable);
        assert!(!decided_in_any(&files.texts(), root));
        assert!(!decided_in_any(&TrustFiles::read(dir, &[]).texts(), root));
        // The short flag names it too.
        let short = vec!["-p".to_string(), "work".to_string()];
        assert!(decided_in_any(&TrustFiles::read(dir, &short).texts(), root));

        // A profile file that is there and cannot be read may decide.
        std::fs::create_dir(dir.join("broken.config.toml")).unwrap();
        assert!(TrustFiles::read(dir, &args("broken")).unreadable);
    }

    /// The config the trust decision is read from is the one codex will load: an explicit
    /// `CODEX_HOME`, not `~/.codex`.
    #[test]
    fn trust_is_read_from_the_codex_home_the_caller_set() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("elsewhere");
        std::fs::create_dir(&home).unwrap();
        std::fs::write(
            home.join("config.toml"),
            "[projects.\"/work/repo\"]\ntrust_level = \"untrusted\"\n",
        )
        .unwrap();
        let dir = codex_home_of(Some(home.clone().into_os_string())).unwrap();
        assert_eq!(dir, home);
        let files = TrustFiles::read(&dir, &[]);
        assert!(decided_in_any(&files.texts(), Path::new("/work/repo")));
        // Unset or empty is the usual `~/.codex`.
        for unset in [None, Some(std::ffi::OsString::new())] {
            assert_eq!(codex_home_of(unset).unwrap(), codex_dir().unwrap());
        }
    }

    #[test]
    fn state_keeps_the_default_directory_beside_a_moved_one() {
        let dir = PathBuf::from("/h/.codex");
        assert_eq!(
            codex_state(dir.clone(), dir.clone()),
            [State::Dir(dir.clone())]
        );
        // The default stays first: `state_dir` puts the model list in the first one.
        assert_eq!(
            codex_state(dir.clone(), "/elsewhere".into()),
            [State::Dir(dir), State::Dir("/elsewhere".into())]
        );
    }

    #[test]
    fn project_root_is_the_enclosing_repository_else_the_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let sub = dir.join("repo/src/deep");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(dir.join("repo/.git")).unwrap();
        assert_eq!(codex_project_root(&sub), dir.join("repo"));
        assert_eq!(codex_project_root(&dir.join("repo")), dir.join("repo"));
        // a worktree's `.git` is a file
        std::fs::create_dir_all(dir.join("wt/sub")).unwrap();
        std::fs::write(dir.join("wt/.git"), "gitdir: ../elsewhere").unwrap();
        assert_eq!(codex_project_root(&dir.join("wt/sub")), dir.join("wt"));
    }

    /// `--cd`/`-C` makes codex run in another directory, which is the one
    /// it asks about, so that is the one to trust.
    #[test]
    fn trust_root_follows_a_forwarded_working_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let sub = dir.join("repo/src");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(dir.join("repo/.git")).unwrap();
        let repo = codex_key_path(dir.join("repo"));
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let sub = sub.display().to_string();
        for forwarded in [
            args(&["--cd", &sub]),
            args(&["-C", &sub]),
            args(&[&format!("--cd={sub}"), "--", "-C", "/elsewhere"]),
        ] {
            assert_eq!(codex_trust_root(&forwarded).as_deref(), Some(&*repo));
        }
        // a directory that is not there is not trusted
        let gone = dir.join("gone").display().to_string();
        assert_eq!(codex_trust_root(&args(&["-C", &gone])), None);
        // none forwarded: the working directory
        assert_eq!(
            codex_trust_root(&[]),
            codex_trust_root(&args(&["--", "-C", &gone]))
        );
        assert!(codex_trust_root(&[]).is_some());
    }

    fn row(reference: &str, window: Option<u64>, vision: bool, thinking: &[&str]) -> ModelEntry {
        ModelEntry {
            context_window: window,
            vision,
            thinking: Some(thinking.iter().map(|t| t.to_string()).collect()),
            ..ModelEntry::unlisted(reference)
        }
    }

    #[test]
    fn the_catalog_has_every_row_with_its_name_window_image_input_and_levels() {
        let models = ModelList::of(vec![
            row("docker.io/ai/m", Some(32768), true, &["none", "thinking"]),
            row(
                "llmman.provider/p/gpt",
                None,
                false,
                &["low", "high", "max"],
            ),
            row("llmman.provider/p/plain", Some(8192), false, &[]),
        ]);
        let catalog: serde_json::Value =
            serde_json::from_str(&codex_model_catalog(&models)).expect("valid JSON");
        let rows = catalog["models"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        let entry = &rows[0];
        assert_eq!(
            entry["input_modalities"],
            serde_json::json!(["text", "image"])
        );
        assert_eq!(entry["slug"], "docker.io/ai/m");
        assert_eq!(entry["display_name"], "m");
        assert_eq!(entry["context_window"], 32768);
        // A switch-only template's `thinking` is codex's `medium`.
        let efforts = |row: &serde_json::Value| -> Vec<String> {
            row["supported_reasoning_levels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l["effort"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(efforts(entry), ["none", "medium"]);
        assert_eq!(entry["default_reasoning_level"], "medium");
        // `max` is not a codex level; no window is codex's fallback.
        assert_eq!(efforts(&rows[1]), ["low", "high"]);
        assert_eq!(rows[1]["display_name"], "hosted: p/gpt");
        assert_eq!(rows[1]["context_window"], UNKNOWN_CONTEXT_WINDOW);
        assert_eq!(rows[1]["input_modalities"], serde_json::json!(["text"]));
        assert!(efforts(&rows[2]).is_empty());
        assert!(rows[2].get("default_reasoning_level").is_none());
        // Fields codex requires of an entry.
        for key in [
            "context_window",
            "shell_type",
            "visibility",
            "supported_in_api",
            "priority",
            "truncation_policy",
            "support_verbosity",
            "supported_reasoning_levels",
            "experimental_supported_tools",
        ] {
            for row in rows {
                assert!(row.get(key).is_some(), "missing {key}");
            }
        }
    }

    /// Hosted models other than OpenAI's answer HTTP 400 to `text.verbosity`,
    /// which codex sends whenever the catalog says the model takes it.
    #[test]
    fn only_openai_models_are_offered_a_verbosity() {
        let hosted = |provider: &str, id: &str| {
            ModelEntry::unlisted(&crate::providers::format_remote_ref(provider, id))
        };
        let catalog = |entries: Vec<ModelEntry>| -> Vec<serde_json::Value> {
            let json = codex_model_catalog(&ModelList::of(entries));
            serde_json::from_str::<serde_json::Value>(&json).unwrap()["models"]
                .as_array()
                .unwrap()
                .clone()
        };
        let rows = catalog(vec![
            hosted("acme", "gpt-5.1"),
            hosted("hosted", "o3-mini"),
            hosted("hosted", "o4-mini"),
            hosted("openai", "chatgpt-4o-latest"),
            hosted("acme", "llama-4"),
            hosted("acme", "claude-sonnet"),
            hosted("acme", "my-gpt-5"),
            ModelEntry::unlisted("qwen3.5:0.8b"),
        ]);
        let verbosity: Vec<(bool, Option<&str>)> = rows
            .iter()
            .map(|r| {
                (
                    r["support_verbosity"].as_bool().unwrap(),
                    r["default_verbosity"].as_str(),
                )
            })
            .collect();
        let on = (true, Some("low"));
        let off = (false, None);
        assert_eq!(verbosity, [on, on, on, on, off, off, off, off]);
        // null, not absent: codex omits the field for it.
        assert!(rows[4]["default_verbosity"].is_null());
    }

    #[test]
    fn the_catalog_is_passed_by_path_and_holds_no_credential() {
        let path = PathBuf::from("/home/we\"ird/.codex/llmman-models-1.json");
        let over = catalog_override(&path);
        assert!(over.starts_with("model_catalog_json="), "{over}");
        let value: toml::Value = over
            .replacen("model_catalog_json=", "x=", 1)
            .parse()
            .unwrap();
        assert_eq!(value["x"].as_str(), Some(path.to_str().unwrap()));
        let models = ModelList::of(vec![row("m", None, false, &[])]);
        assert!(!codex_model_catalog(&models).contains("key"));
    }

    #[test]
    fn developer_instructions_of_the_callers_are_seen_before_a_second_terminator() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(sets_developer_instructions(&args(&[
            "-c",
            "developer_instructions=\"x\""
        ])));
        assert!(sets_developer_instructions(&args(&[
            "--config=developer_instructions='x'"
        ])));
        // Text that only mentions the key is not a setting.
        assert!(!sets_developer_instructions(&args(&[
            "--cd",
            "/w/developer_instructions-demo",
            "exec",
            "explain developer_instructions"
        ])));
        assert!(!sets_developer_instructions(&args(&["-c", "model=\"m\""])));
        assert!(!sets_developer_instructions(&args(&[
            "exec",
            "--",
            "-c",
            "developer_instructions=x"
        ])));
    }

    #[test]
    fn the_override_for_developer_instructions_is_valid_toml_that_keeps_the_text() {
        let text = "Be brief.\nQuote: \"a\" and \\ and 'b'";
        let arg = developer_instructions(text);
        let doc: DocumentMut = arg.parse().unwrap();
        assert_eq!(doc["developer_instructions"].as_str(), Some(text));
    }
}
