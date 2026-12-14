//! `llmman launch pool`: Poolside's Pool in the standalone mode
//! `POOLSIDE_STANDALONE_BASE_URL` selects, which needs no `pool login`.

use std::path::{Path, PathBuf};

use super::common::{check_subcommand, daemon_no_proxy_env, forwarded_model};
use super::models::ModelList;
use super::sandbox::State;
use super::{env_dir, exec_with_env_removing, find_on_path, server};
use crate::{hybrid, providers};

const BASE_URL_ENV: &str = "POOLSIDE_STANDALONE_BASE_URL";
const API_KEY_ENV: &str = "POOLSIDE_API_KEY";
const MODEL_ENV: &str = "POOLSIDE_STANDALONE_MODEL";
const CONTEXT_LENGTH_ENV: &str = "POOLSIDE_STANDALONE_CONTEXT_LENGTH";

/// Pool's tenant-mode URL and token, which point at a Poolside deployment.
const POOL_ENV_TO_CLEAR: &[&str] = &["POOLSIDE_API_URL", "POOLSIDE_TOKEN"];

/// Pool's subcommands. A first argument that is none of these is a flag.
const POOL_SUBCOMMANDS: &[&str] = &[
    "acp",
    "completion",
    "config",
    "exec",
    "login",
    "logout",
    "mcp",
    "secrets",
    "update",
    "help",
];

/// The subcommands a launch runs besides the interactive session. Any other
/// is refused: it has no use for the standalone variables.
const LAUNCHED_SUBCOMMANDS: &[&str] = &["exec"];

/// Refuses a subcommand outside [`LAUNCHED_SUBCOMMANDS`], before the daemon
/// starts. Pool takes a subcommand only as its first argument.
pub(super) fn check_pool_args(extra_args: &[String]) -> anyhow::Result<()> {
    check_subcommand(
        "pool",
        "Pool's interactive session and `exec`",
        POOL_SUBCOMMANDS,
        LAUNCHED_SUBCOMMANDS,
        extra_args,
    )
}

/// The model goes in the environment because `pool exec` has no `-m`.
pub(super) fn launch_pool(
    model: &str,
    api_key: &str,
    context_window: Option<u64>,
    _models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_pool().ok_or_else(|| anyhow::anyhow!("pool is not installed"))?;
    let server = server();
    let forwarded = forwarded_model(extra_args);
    let (mut env, remove) = pool_env(model, api_key, context_window, &server, forwarded);
    env.extend(daemon_no_proxy_env(&server));
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    exec_with_env_removing(&bin, extra_args, &env, &remove)
}

/// `pool` on `PATH`, else in a directory Pool's installer puts it in: a shell
/// started before the install does not have that directory on `PATH` yet.
pub(super) fn find_pool() -> Option<PathBuf> {
    find_on_path("pool").or_else(|| {
        let file = if cfg!(windows) { "pool.exe" } else { "pool" };
        let home = crate::config::home_dir();
        pool_install_dirs(env_dir, home.as_deref(), cfg!(windows))
            .into_iter()
            .map(|dir| dir.join(file))
            .find(|bin| bin.is_file())
    })
}

/// The directories Pool's `install.sh` and `install.ps1` choose from, in
/// their order: `POOL_INSTALL_DIR`, then `$XDG_BIN_HOME` or `~/.local/bin`,
/// or on Windows `%LOCALAPPDATA%\Programs\pool\bin`. A relative variable is
/// skipped, since it would resolve against the working directory.
fn pool_install_dirs(
    env: impl Fn(&str) -> Option<PathBuf>,
    home: Option<&Path>,
    windows: bool,
) -> Vec<PathBuf> {
    let env = |key: &str| env(key).filter(|dir| dir.is_absolute());
    let mut dirs: Vec<PathBuf> = env("POOL_INSTALL_DIR").into_iter().collect();
    if windows {
        let local = env("LOCALAPPDATA").or_else(|| home.map(|h| h.join("AppData").join("Local")));
        dirs.extend(local.map(|dir| dir.join("Programs").join("pool").join("bin")));
    } else {
        dirs.extend(env("XDG_BIN_HOME"));
        dirs.extend(home.map(|h| h.join(".local").join("bin")));
    }
    dirs
}

/// A forwarded `-m`/`--model` goes in the model variable too, so Pool runs it
/// whether it reads the flag or the variable; with neither, Pool asks llmman
/// for a Poolside model.
fn pool_env(
    model: &str,
    api_key: &str,
    context_window: Option<u64>,
    server: &str,
    forwarded_model: Option<&str>,
) -> (Vec<(&'static str, String)>, Vec<&'static str>) {
    let mut env = vec![
        (BASE_URL_ENV, format!("{server}/v1")),
        (API_KEY_ENV, api_key.to_string()),
    ];
    let mut remove = POOL_ENV_TO_CLEAR.to_vec();
    if let Some(forwarded) = forwarded_model {
        env.push((MODEL_ENV, forwarded.to_string()));
        remove.push(CONTEXT_LENGTH_ENV);
    } else {
        if !model.is_empty() {
            env.push((MODEL_ENV, model.to_string()));
        }
        // The variable would override the window `/v1/models` gives a listed model.
        let unlisted = providers::is_remote_ref(model) || hybrid::is_hybrid_ref(model);
        match context_window.filter(|w| *w > 0 && unlisted) {
            Some(window) => env.push((CONTEXT_LENGTH_ENV, window.to_string())),
            None => remove.push(CONTEXT_LENGTH_ENV),
        }
    }
    (env, remove)
}

pub(super) fn pool_state(home: &Path, config: &Path, data: &Path, state: &Path) -> Vec<State> {
    // Pool documents `~/.config` but also reads `XDG_CONFIG_HOME`: grant both.
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut add = |dir: PathBuf| {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    add(home.join(".config").join("poolside"));
    add(config.join("poolside"));
    if cfg!(target_os = "macos") {
        add(home
            .join("Library")
            .join("Application Support")
            .join("poolside"));
        // Pool reads these, so when set they may hold its state instead.
        for (var, dir) in [("XDG_STATE_HOME", state), ("XDG_DATA_HOME", data)] {
            if env_dir(var).is_some() {
                add(dir.join("poolside"));
            }
        }
    } else if cfg!(windows) {
        let local = env_dir("LOCALAPPDATA").unwrap_or_else(|| home.join("AppData").join("Local"));
        add(local.join("poolside"));
    } else {
        add(state.join("poolside"));
        add(data.join("poolside"));
    }
    dirs.into_iter().map(State::Dir).collect()
}

#[cfg(test)]
mod tests {
    use super::super::has_forwarded_model_flag;
    use super::*;

    const SERVER: &str = "http://127.0.0.1:17434";

    fn get<'a>(env: &'a [(&'static str, String)], key: &str) -> Option<&'a str> {
        env.iter()
            .find(|(name, _)| *name == key)
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn env_points_pool_at_llmman_with_the_model() {
        let (env, remove) = pool_env("qwen3.5:0.8b", "secret", Some(40_960), SERVER, None);
        assert_eq!(get(&env, BASE_URL_ENV), Some("http://127.0.0.1:17434/v1"));
        assert_eq!(get(&env, API_KEY_ENV), Some("secret"));
        assert_eq!(get(&env, MODEL_ENV), Some("qwen3.5:0.8b"));
        assert_eq!(env.len(), 3);
        assert_eq!(
            remove,
            ["POOLSIDE_API_URL", "POOLSIDE_TOKEN", CONTEXT_LENGTH_ENV]
        );
    }

    #[test]
    fn a_provider_model_or_a_pair_carries_its_window() {
        let hosted = "llmman.provider/openai/gpt-5";
        let pair = hybrid::pair_with_local("qwen3.5:0.8b", hosted).unwrap();
        for model in [hosted, pair.as_str()] {
            let (env, remove) = pool_env(model, "k", Some(400_000), SERVER, None);
            assert_eq!(get(&env, CONTEXT_LENGTH_ENV), Some("400000"), "{model}");
            assert!(!remove.contains(&CONTEXT_LENGTH_ENV), "{model}");
            for window in [None, Some(0)] {
                let (env, remove) = pool_env(model, "k", window, SERVER, None);
                assert_eq!(get(&env, CONTEXT_LENGTH_ENV), None, "{model} {window:?}");
                assert!(remove.contains(&CONTEXT_LENGTH_ENV), "{model} {window:?}");
            }
        }
    }

    #[test]
    fn install_dirs_follow_the_installers_order() {
        let root = std::env::temp_dir();
        let home = root.join("home");
        let set = |key: &str| match key {
            "POOL_INSTALL_DIR" => Some(root.join("pool-dir")),
            "XDG_BIN_HOME" => Some(root.join("xdg-bin")),
            "LOCALAPPDATA" => Some(root.join("local")),
            _ => None,
        };
        assert_eq!(
            pool_install_dirs(set, Some(&home), false),
            [
                root.join("pool-dir"),
                root.join("xdg-bin"),
                home.join(".local").join("bin")
            ]
        );
        assert_eq!(
            pool_install_dirs(set, Some(&home), true),
            [
                root.join("pool-dir"),
                root.join("local").join("Programs").join("pool").join("bin")
            ]
        );
        assert_eq!(
            pool_install_dirs(|_| None, Some(&home), true),
            [home.join("AppData/Local/Programs/pool/bin")]
        );
    }

    #[test]
    fn install_dirs_skip_a_relative_variable() {
        let home = std::env::temp_dir().join("home");
        let relative = |_: &str| Some(PathBuf::from("rel"));
        assert_eq!(
            pool_install_dirs(relative, Some(&home), false),
            [home.join(".local").join("bin")]
        );
        assert_eq!(
            pool_install_dirs(relative, Some(&home), true),
            [home.join("AppData/Local/Programs/pool/bin")]
        );
    }

    #[test]
    fn a_forwarded_model_is_the_only_one_pool_sees() {
        let (env, remove) = pool_env(
            "qwen3.5:0.8b",
            "secret",
            Some(40_960),
            SERVER,
            Some("qwen3:0.6b"),
        );
        assert_eq!(get(&env, MODEL_ENV), Some("qwen3:0.6b"));
        assert_eq!(get(&env, CONTEXT_LENGTH_ENV), None);
        assert_eq!(get(&env, BASE_URL_ENV), Some("http://127.0.0.1:17434/v1"));
        assert!(!remove.contains(&MODEL_ENV), "{remove:?}");
        assert!(remove.contains(&CONTEXT_LENGTH_ENV), "{remove:?}");
    }

    #[test]
    fn the_forwarded_model_flag_takes_both_spellings() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(has_forwarded_model_flag("pool", &args(&["-m", "x"])));
        assert!(has_forwarded_model_flag("pool", &args(&["--model=x"])));
        assert!(!has_forwarded_model_flag(
            "pool",
            &args(&["exec", "-p", "hi"])
        ));
    }

    #[test]
    fn subcommands_other_than_exec_are_refused() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for ok in [
            &[][..],
            &["exec", "-p", "hi"],
            &["-m", "qwen3:0.6b"],
            &["--resume", "id"],
        ] {
            check_pool_args(&args(ok)).unwrap();
        }
        for sub in [
            "acp",
            "completion",
            "config",
            "login",
            "logout",
            "mcp",
            "secrets",
            "update",
            "help",
        ] {
            let error = check_pool_args(&args(&[sub])).unwrap_err().to_string();
            assert!(
                error.contains(&format!("run `pool {sub}` itself")),
                "{error}"
            );
        }
    }

    #[test]
    fn state_covers_the_config_and_this_platforms_state_dirs() {
        let home = Path::new("/h");
        let dirs = pool_state(
            home,
            &home.join(".config"),
            &home.join(".local/share"),
            &home.join(".local/state"),
        );
        assert_eq!(dirs[0], State::Dir(home.join(".config").join("poolside")));
        assert_eq!(
            dirs.iter().filter(|d| **d == dirs[0]).count(),
            1,
            "{dirs:?}"
        );
        if cfg!(target_os = "macos") {
            assert!(dirs.contains(&State::Dir(
                home.join("Library/Application Support/poolside")
            )));
        } else if !cfg!(windows) {
            assert!(dirs.contains(&State::Dir(home.join(".local/state/poolside"))));
            assert!(dirs.contains(&State::Dir(home.join(".local/share/poolside"))));
        }
    }

    #[test]
    fn state_keeps_the_default_config_beside_a_moved_one() {
        let home = Path::new("/h");
        let dirs = pool_state(
            home,
            Path::new("/xdg"),
            &home.join(".local/share"),
            &home.join(".local/state"),
        );
        assert!(dirs.contains(&State::Dir(home.join(".config/poolside"))));
        assert!(dirs.contains(&State::Dir(Path::new("/xdg/poolside").into())));
    }
}
