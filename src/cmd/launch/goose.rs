//! `llmman launch goose`.
//!
//! The CLI. The desktop app is [`super::goose_desktop`].

use super::models::{write_transient, ModelEntry, ModelList};
use std::path::{Path, PathBuf};

use anyhow::Context;

use super::common::forwarded_model;
use super::goose_desktop::is_electron_bundle;
use super::{
    env_dir, exec_with_env, find_on_path_unless, has_forwarded_model_flag, server, xdg_dir,
};

/// The variable holding the provider's key: a name in the provider file,
/// never the key.
const GOOSE_KEY_ENV: &str = "LLMMAN_API_KEY";

/// goose: configured through the environment (which outranks `config.yaml`) plus one provider file
/// for the model list: goose takes a list only from a provider file declaring `models` with
/// `dynamic_models: false`, since `/v1/models` holds stored models alone. The file holds no key and
/// is removed when the launch ends. `OPENAI_HOST` is the bare origin, not a `/v1` URL: goose joins
/// it with `OPENAI_BASE_PATH`. Verified against goose 1.60.2.
pub(super) fn launch_goose(
    model: &str,
    api_key: &str,
    context_window: Option<u64>,
    max_output: Option<u32>,
    models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_goose().ok_or_else(|| super::not_installed("goose"))?;
    let host = server();
    let limits = GooseLimits::new("goose", model, extra_args, context_window, max_output)
        .yielding_to(|name| std::env::var(name));
    let env = goose_session_env(goose_config_dir(), model, api_key, models, &host, &limits);
    exec_with_env(&bin, extra_args, &env)
}

/// The provider goose lists the models under. goose registers every file in
/// its directory by this name, so each launch takes one of its own: two
/// launches at different daemons would otherwise replace each other.
fn goose_provider_id() -> &'static str {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(|| format!("llmman-{}", std::process::id()))
}

/// What goose is handed: a provider file in `config_dir` holding every model (removed when the
/// launch ends), or the plain `openai` provider where there is no list or no file can be seen (see
/// [`ModelList::goes_in_a_file`]). A file that cannot be written does not stop the launch: it says
/// so and starts on its one model.
pub(super) fn goose_session_env<'a>(
    config_dir: anyhow::Result<PathBuf>,
    model: &'a str,
    api_key: &'a str,
    models: &ModelList,
    host: &'a str,
    limits: &'a GooseLimits,
) -> Vec<(&'a str, &'a str)> {
    if !models.goes_in_a_file() {
        return goose_env(model, api_key, host, limits);
    }
    let written = config_dir.and_then(|dir| write_provider_file(&dir, models, host));
    env_after_writing(written, model, api_key, models, host, limits)
}

/// The window and reply ceiling goose is told of the one model it runs, in the variables it reads
/// them from; without them it assumes a window of its own for a model it does not know. With
/// several models only the provider file's rows carry a window, and goose takes no per-row ceiling:
/// these would apply to every row. Empty when the caller forwards another model, whose limits are
/// not these; a variable the caller set itself is theirs ([`Self::yielding_to`]).
#[derive(Default)]
pub(super) struct GooseLimits {
    context: Option<String>,
    output: Option<String>,
}

impl GooseLimits {
    pub(super) fn new(
        integration: &str,
        model: &str,
        extra_args: &[String],
        context_window: Option<u64>,
        max_output: Option<u32>,
    ) -> Self {
        if has_forwarded_model_flag(integration, extra_args)
            && forwarded_model(extra_args) != Some(model)
        {
            return Self::default();
        }
        let positive = |n: u64| (n > 0).then(|| n.to_string());
        Self {
            context: context_window.and_then(positive),
            output: max_output.and_then(|n| positive(n.into())),
        }
    }

    /// The caller's own value for each variable, as claude does for its limits: it wins, and is
    /// passed on because an image sandbox does not inherit the caller's environment.
    pub(super) fn yielding_to(
        mut self,
        caller: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Self {
        for (name, slot) in [
            ("GOOSE_CONTEXT_LIMIT", &mut self.context),
            ("GOOSE_MAX_TOKENS", &mut self.output),
        ] {
            match caller(name) {
                Ok(value) => *slot = Some(value),
                Err(std::env::VarError::NotUnicode(_)) => *slot = None,
                Err(std::env::VarError::NotPresent) => {}
            }
        }
        self
    }

    fn env(&self) -> impl Iterator<Item = (&str, &str)> {
        [
            ("GOOSE_CONTEXT_LIMIT", &self.context),
            ("GOOSE_MAX_TOKENS", &self.output),
        ]
        .into_iter()
        .filter_map(|(name, value)| value.as_deref().map(|v| (name, v)))
    }
}

fn write_provider_file(config_dir: &Path, models: &ModelList, host: &str) -> anyhow::Result<()> {
    let dir = config_dir.join("custom_providers");
    write_transient(
        &dir,
        "goose",
        "json",
        &goose_provider_document(goose_provider_id(), models, host).to_string(),
    )?;
    Ok(())
}

fn env_after_writing<'a>(
    written: anyhow::Result<()>,
    model: &'a str,
    api_key: &'a str,
    models: &ModelList,
    host: &'a str,
    limits: &'a GooseLimits,
) -> Vec<(&'a str, &'a str)> {
    match written {
        Ok(()) => {
            let mut env = goose_listed_env(goose_provider_id(), model, api_key);
            if !models.offers_choice() {
                env.extend(limits.env());
            }
            env
        }
        Err(error) => {
            eprintln!(
                "llmman: goose: cannot write its provider file ({error:#}); \
                 starting on {model} alone, without the model list"
            );
            goose_env(model, api_key, host, limits)
        }
    }
}

/// Split out so a test can assert what goose is handed: [`super::exec_with_env`]
/// never returns, so calling [`launch_goose`] would take the test runner
/// with it.
pub(super) fn goose_env<'a>(
    model: &'a str,
    api_key: &'a str,
    host: &'a str,
    limits: &'a GooseLimits,
) -> Vec<(&'a str, &'a str)> {
    let mut env = vec![
        ("GOOSE_PROVIDER", "openai"),
        ("OPENAI_API_KEY", api_key),
        ("OPENAI_HOST", host),
        ("OPENAI_BASE_PATH", "v1/chat/completions"),
    ];
    // Absent, not empty: goose reads "" as a model actually named "".
    if !model.is_empty() {
        env.push(("GOOSE_MODEL", model));
        env.extend(limits.env());
    }
    env
}

/// What goose is handed when the provider file carries the list: the
/// provider and its key, and the model it starts on.
fn goose_listed_env<'a>(
    provider: &'a str,
    model: &'a str,
    api_key: &'a str,
) -> Vec<(&'a str, &'a str)> {
    vec![
        ("GOOSE_PROVIDER", provider),
        (GOOSE_KEY_ENV, api_key),
        ("GOOSE_MODEL", model),
    ]
}

/// goose's own `custom_providers` parent: `$GOOSE_PATH_ROOT/config` when
/// that is absolute, else the XDG config home's `goose` (also on macOS),
/// or `%APPDATA%\Block\goose\config`.
pub(super) fn goose_config_dir() -> anyhow::Result<PathBuf> {
    if let Some(root) = env_dir("GOOSE_PATH_ROOT").filter(|p| p.is_absolute()) {
        return Ok(root.join("config"));
    }
    if cfg!(windows) {
        let appdata = roaming_app_data(
            env_dir("APPDATA"),
            dirs::config_dir,
            crate::config::home_dir,
        )
        .context("no application data directory")?;
        return Ok(appdata.join("Block").join("goose").join("config"));
    }
    let home = dirs::home_dir().context("no home directory")?;
    Ok(xdg_dir(&home, "XDG_CONFIG_HOME", ".config").join("goose"))
}

/// The Roaming application data directory the way goose finds it (via `etcetera`): `%APPDATA%`,
/// else the OS's answer, else `AppData\Roaming` under home. `dirs::config_dir` alone answers
/// nothing when `%USERPROFILE%` was moved to a directory with no `AppData`, where goose still
/// starts.
fn roaming_app_data(
    env: Option<PathBuf>,
    os: impl FnOnce() -> Option<PathBuf>,
    home: impl FnOnce() -> Option<PathBuf>,
) -> Option<PathBuf> {
    env.or_else(os)
        .or_else(|| home().map(|home| home.join("AppData").join("Roaming")))
}

/// The OpenAI-compatible provider goose reads the models from, one record per row. goose has no
/// display name apart from the name it sends (the `reference`), and takes no per-model variants,
/// output limit or tool flag.
fn goose_provider_document(provider: &str, models: &ModelList, host: &str) -> serde_json::Value {
    serde_json::json!({
        "name": provider,
        "engine": "openai",
        "display_name": "llmman",
        "description": "Every model llmman serves",
        "api_key_env": GOOSE_KEY_ENV,
        "requires_auth": true,
        "base_url": host,
        "base_path": "v1/chat/completions",
        "dynamic_models": false,
        "skip_canonical_filtering": true,
        "models": models.entries().iter().map(goose_model).collect::<Vec<_>>(),
    })
}

fn goose_model(entry: &ModelEntry) -> serde_json::Value {
    serde_json::json!({
        "name": entry.reference,
        "context_limit": entry.context_window,
        "supports_vision": entry.vision,
    })
}

/// The CLI, never the desktop app standing in for it: the unpacked zip's
/// executable answers to this name too — exactly on Linux, by case
/// elsewhere — and handing the GUI `goose run`'s arguments is
/// block/goose#4079 the other way round.
pub(super) fn find_goose() -> Option<PathBuf> {
    find_on_path_unless("goose", is_electron_bundle).or_else(|| goose_fallback(&dirs::home_dir()?))
}

/// goose's own installer target: `download_cli.sh` writes to
/// `$GOOSE_BIN_DIR` without putting it on `PATH`. Its default is
/// `$USERPROFILE/goose` on Windows (what `dirs::home_dir` returns there)
/// and `~/.local/bin` elsewhere; Windows probes both, since goose's
/// install instructions and this repo's CI pass the latter (v1.50.0).
pub(super) fn goose_fallback(home: &Path) -> Option<PathBuf> {
    let bin = if cfg!(windows) { "goose.exe" } else { "goose" };
    let mut candidates = Vec::new();
    if cfg!(windows) {
        candidates.push(home.join("goose").join(bin));
    }
    candidates.push(home.join(".local").join("bin").join(bin));
    // is_file, not exists: a directory of that name would be reported as
    // installed and then fail to spawn. Not the desktop app either: a
    // zip can be unpacked into the installer's own directory, and these
    // names match its executable — exactly on Linux, by case elsewhere.
    candidates
        .into_iter()
        .find(|p| p.is_file() && !is_electron_bundle(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The only configuration goose gets: a wrong or missing one sends
    /// the session to api.openai.com instead of the daemon. `OPENAI_HOST`
    /// is the bare origin — goose appends `OPENAI_BASE_PATH` itself, so a
    /// `/v1` here would request `/v1/v1/chat/completions`.
    #[test]
    fn goose_env_points_at_the_daemon_and_carries_the_key() {
        let limits = GooseLimits::default();
        let env = goose_env("m", "k", "http://127.0.0.1:17434", &limits);
        let get = |k| env.iter().find(|(n, _)| *n == k).map(|(_, v)| *v);
        assert_eq!(get("GOOSE_PROVIDER"), Some("openai"));
        assert_eq!(get("GOOSE_MODEL"), Some("m"));
        assert_eq!(get("OPENAI_API_KEY"), Some("k"));
        assert_eq!(get("OPENAI_HOST"), Some("http://127.0.0.1:17434"));
        assert_eq!(get("OPENAI_BASE_PATH"), Some("v1/chat/completions"));

        let env = goose_env("", "k", "http://127.0.0.1:17434", &limits);
        assert!(!env.iter().any(|(n, _)| *n == "GOOSE_MODEL"));
    }

    fn hosted(provider: &str, id: &str) -> ModelEntry {
        ModelEntry::unlisted(&format!("llmman.provider/{provider}/{id}"))
    }

    fn list() -> ModelList {
        let mut agent = hosted("alpha", "agent");
        agent.context_window = Some(200_000);
        agent.vision = true;
        ModelList::of(vec![
            ModelEntry::unlisted("qwen3.5:0.8b"),
            agent,
            hosted("beta", "agent"),
        ])
    }

    /// goose reads the list from the provider file, one record per row, and
    /// tells the models apart by the name it sends: the daemon's reference.
    #[test]
    fn the_provider_file_holds_every_row_and_no_key() {
        let doc = goose_provider_document("llmman-1", &list(), "http://127.0.0.1:17434");
        assert_eq!(doc["name"], "llmman-1");
        assert_eq!(doc["engine"], "openai");
        assert_eq!(doc["base_url"], "http://127.0.0.1:17434");
        assert_eq!(doc["base_path"], "v1/chat/completions");
        assert_eq!(doc["dynamic_models"], false);
        assert_eq!(doc["api_key_env"], "LLMMAN_API_KEY");
        let models = doc["models"].as_array().unwrap();
        let names: Vec<&str> = models.iter().map(|m| m["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            [
                "qwen3.5:0.8b",
                "llmman.provider/alpha/agent",
                "llmman.provider/beta/agent"
            ]
        );
        assert_eq!(models[1]["context_limit"], 200_000);
        assert_eq!(models[1]["supports_vision"], true);
        assert_eq!(models[0]["context_limit"], serde_json::Value::Null);
        assert_eq!(models[2]["supports_vision"], false);
        let text = doc.to_string();
        assert!(!text.contains("tok-secret") && doc.get("api_key").is_none());
    }

    /// goose is told the one model's window and reply ceiling, where it reads them from; a window
    /// nobody knows, or no ceiling (a local model's), is left to goose.
    #[test]
    fn goose_env_declares_the_one_models_limits() {
        fn get<'a>(env: &[(&str, &'a str)], k: &str) -> Option<&'a str> {
            env.iter().find(|(n, _)| *n == k).map(|(_, v)| *v)
        }
        let limits = GooseLimits::new("goose", "m", &[], Some(32_768), Some(4096));
        let env = goose_env("m", "k", "http://h", &limits);
        assert_eq!(get(&env, "GOOSE_CONTEXT_LIMIT"), Some("32768"));
        assert_eq!(get(&env, "GOOSE_MAX_TOKENS"), Some("4096"));
        for none in [
            GooseLimits::new("goose", "m", &[], None, None),
            GooseLimits::new("goose", "m", &[], Some(0), Some(0)),
        ] {
            let env = goose_env("m", "k", "http://h", &none);
            assert_eq!(get(&env, "GOOSE_CONTEXT_LIMIT"), None);
            assert_eq!(get(&env, "GOOSE_MAX_TOKENS"), None);
        }
        let some = GooseLimits::new("goose", "m", &[], Some(8192), None);
        let env = goose_env("m", "k", "http://h", &some);
        assert_eq!(get(&env, "GOOSE_CONTEXT_LIMIT"), Some("8192"));
        assert_eq!(get(&env, "GOOSE_MAX_TOKENS"), None);
        // Several rows carry their own windows: no global override.
        let env = env_after_writing(Ok(()), "m", "k", &list(), "http://h", &limits);
        assert_eq!(get(&env, "GOOSE_CONTEXT_LIMIT"), None);
        assert_eq!(get(&env, "GOOSE_MAX_TOKENS"), None);
    }

    /// One pulled model is a list of one: in the provider file like a longer list, with the limits
    /// that are its alone. No model, no file.
    #[test]
    fn a_list_of_one_gets_a_provider_file_and_keeps_its_limits() {
        let root = super::super::test_temp_dir("goose-one");
        let config = root.join("config");
        let one = ModelList::of(list().entries()[..1].to_vec());
        let limits = GooseLimits::new("goose", "m", &[], Some(32_768), Some(4096));
        let session = |models: &ModelList| {
            goose_session_env(Ok(config.clone()), "m", "k", models, "http://h", &limits)
        };

        let plain = goose_env("m", "k", "http://h", &limits);
        assert_eq!(session(&ModelList::default()), plain);
        assert!(!config.exists());

        let mut expected = goose_listed_env(goose_provider_id(), "m", "k");
        expected.extend([
            ("GOOSE_CONTEXT_LIMIT", "32768"),
            ("GOOSE_MAX_TOKENS", "4096"),
        ]);
        assert_eq!(session(&one), expected);
        let path = config
            .join("custom_providers")
            .join(format!("llmman-goose-{}.json", std::process::id()));
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            written,
            goose_provider_document(goose_provider_id(), &one, "http://h")
        );
        super::super::models::finish_file(&path);
        let _ = std::fs::remove_dir_all(root);
    }

    /// A limit the caller set itself is theirs, even with nothing of llmman's to declare.
    #[test]
    fn the_callers_own_limits_win() {
        let set = |name: &str| match name {
            "GOOSE_CONTEXT_LIMIT" => Ok("1000".to_string()),
            _ => Err(std::env::VarError::NotPresent),
        };
        let theirs = |l: GooseLimits| {
            let env = goose_env("m", "k", "http://h", &l);
            let get = |k| {
                env.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            };
            (get("GOOSE_CONTEXT_LIMIT"), get("GOOSE_MAX_TOKENS"))
        };
        let new = |window, output| GooseLimits::new("goose", "m", &[], window, output);
        let both = |l: GooseLimits| l.yielding_to(set);
        assert_eq!(
            theirs(both(new(Some(32_768), Some(4096)))),
            (Some("1000".into()), Some("4096".into()))
        );
        assert_eq!(theirs(both(new(None, None))), (Some("1000".into()), None));
        assert_eq!(
            theirs(
                new(Some(32_768), Some(4096)).yielding_to(|_| Err(std::env::VarError::NotPresent))
            ),
            (Some("32768".into()), Some("4096".into()))
        );
        let unreadable = |_: &str| Err(std::env::VarError::NotUnicode(Default::default()));
        assert_eq!(
            theirs(new(Some(32_768), Some(4096)).yielding_to(unreadable)),
            (None, None)
        );
    }

    /// A `--model` after `--` that is not the resolved one is a model these limits do not
    /// describe: goose is left to size it, on every path that takes the limits.
    #[test]
    fn a_forwarded_other_model_gets_no_limits() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let new = |integration, extra: &[&str]| {
            GooseLimits::new(integration, "m", &args(extra), Some(32_768), Some(4096))
        };
        let declared = |l: &GooseLimits| {
            let env = goose_env("m", "k", "http://h", l);
            env.iter().any(|(n, _)| *n == "GOOSE_CONTEXT_LIMIT")
        };
        assert!(declared(&new("goose", &[])));
        assert!(declared(&new("goose", &["--model", "m"])));
        assert!(declared(&new("goose", &["-m=m"])));
        assert!(declared(&new("goose", &["run", "--", "--model", "x"])));
        assert!(!declared(&new("goose", &["--model", "x"])));
        assert!(!declared(&new("goose", &["-m", "m", "-m", "x"])));
        assert!(!declared(&new("goose", &["--model=x"])));
        assert!(!declared(&new("goose", &["--model"])));
        // The desktop app takes no `--model`, so nothing replaces its model.
        assert!(declared(&new("goose-desktop", &["--model", "x"])));
        // Each way the one model's env is built carries the same rule.
        let none = new("goose", &["--model", "x"]);
        let one = ModelList::of(list().entries()[..1].to_vec());
        assert_eq!(
            env_after_writing(Ok(()), "m", "k", &one, "http://h", &none),
            goose_listed_env(goose_provider_id(), "m", "k")
        );
        let failed = Err(anyhow::anyhow!("no"));
        assert_eq!(
            env_after_writing(failed, "m", "k", &one, "http://h", &none),
            goose_env("m", "k", "http://h", &GooseLimits::default())
        );
    }

    /// goose is started on the first row, with the key in the variable the
    /// provider file names and no `OPENAI_*` left to point it elsewhere.
    #[test]
    fn goose_listed_env_selects_the_provider_and_the_starting_model() {
        let list = list();
        let start = list.start().unwrap().reference.as_str();
        let env = goose_listed_env("llmman-1", start, "tok-secret");
        let get = |k| env.iter().find(|(n, _)| *n == k).map(|(_, v)| *v);
        assert_eq!(get("GOOSE_PROVIDER"), Some("llmman-1"));
        assert_eq!(get("GOOSE_MODEL"), Some("qwen3.5:0.8b"));
        assert_eq!(get("LLMMAN_API_KEY"), Some("tok-secret"));
        assert!(!env.iter().any(|(n, _)| n.starts_with("OPENAI_")));
    }

    #[test]
    fn the_provider_file_is_private_and_found_in_goose_config_dir() {
        let root = super::super::test_temp_dir("goose-providers");
        let dir = root.join("config").join("custom_providers");
        let doc = goose_provider_document("llmman-1", &list(), "http://h");
        let path = write_transient(&dir, "goose", "json", &doc.to_string()).unwrap();
        assert_eq!(path.parent(), Some(dir.as_path()));
        let read: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(read, doc);
        super::super::models::finish_file(&path);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    /// goose on Windows takes `%APPDATA%` first, then the OS, then the home
    /// directory's `AppData\Roaming`; the provider file must go where it
    /// looks, and a missing answer from the OS must not stop the launch.
    #[test]
    fn the_roaming_app_data_is_found_the_way_goose_finds_it() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(
            roaming_app_data(p("env"), || p("os"), || p("home")),
            p("env")
        );
        assert_eq!(roaming_app_data(None, || p("os"), || p("home")), p("os"));
        assert_eq!(
            roaming_app_data(None, || None, || p("home")),
            Some(PathBuf::from("home").join("AppData").join("Roaming"))
        );
        assert_eq!(roaming_app_data(None, || None, || None), None);
    }

    /// A provider file goose's directory cannot take leaves goose on the
    /// plain `openai` provider and the one model, not a failed launch.
    #[test]
    fn a_provider_file_that_cannot_be_written_falls_back_to_the_plain_env() {
        let root = super::super::test_temp_dir("goose-no-dir");
        let blocker = root.join("file");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&blocker, b"x").unwrap();
        let written = write_provider_file(&blocker.join("config"), &list(), "http://h");
        assert!(written.is_err());
        let limits = GooseLimits::new("goose", "m", &[], Some(32_768), None);
        let env = env_after_writing(written, "m", "k", &list(), "http://h", &limits);
        assert_eq!(env, goose_env("m", "k", "http://h", &limits));
        assert!(env.contains(&("GOOSE_CONTEXT_LIMIT", "32768")));
        let written = write_provider_file(&root.join("config"), &list(), "http://h");
        assert!(written.is_ok());
        let env = env_after_writing(written, "m", "k", &list(), "http://h", &limits);
        assert_eq!(env, goose_listed_env(goose_provider_id(), "m", "k"));
        super::super::models::finish_file(
            &root
                .join("config")
                .join("custom_providers")
                .join(format!("llmman-goose-{}.json", std::process::id())),
        );
        let _ = std::fs::remove_dir_all(root);
    }

    /// `download_cli.sh`'s target is off `PATH` on a fresh shell, so this
    /// fallback is the one that fires for most installs — at every
    /// directory that installer writes to, Windows included.
    #[test]
    fn goose_fallback_finds_the_installers_target() {
        let name = if cfg!(windows) { "goose.exe" } else { "goose" };
        let dirs: &[&[&str]] = if cfg!(windows) {
            &[&["goose"], &[".local", "bin"]]
        } else {
            &[&[".local", "bin"]]
        };
        for (i, parts) in dirs.iter().enumerate() {
            let home = std::env::temp_dir().join(format!(
                "llmman-goose-{}-{}-{i}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let bin = parts.iter().fold(home.clone(), |p, part| p.join(part));
            std::fs::create_dir_all(&bin).unwrap();
            assert_eq!(goose_fallback(&home), None);
            let goose = bin.join(name);
            // A directory of that name is not the binary: returning it
            // would report goose as installed and then fail to spawn.
            std::fs::create_dir(&goose).unwrap();
            assert_eq!(goose_fallback(&home), None);
            std::fs::remove_dir(&goose).unwrap();
            std::fs::write(&goose, "").unwrap();
            assert_eq!(goose_fallback(&home), Some(goose));
            assert_eq!(goose_fallback(&home.join("nowhere")), None);
            let _ = std::fs::remove_dir_all(&home);
        }
    }
}
