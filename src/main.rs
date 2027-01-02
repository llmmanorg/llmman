use clap::{CommandFactory, Parser, Subcommand};
use llmman::cmd::launch::CommandNotFound;
use llmman::{cmd, daemon, ffi, hostgpu};

// ---------------------------------------------------------------------------
// CLI definition
// ---------------------------------------------------------------------------

const AFTER_HELP: &str = "Examples:
  llmman run qwen3.8                      Chat with a model (downloads it first)
  llmman launch opencode --model qwen3.8  Start OpenCode with a local model
  llmman search qwen                      Find models, and see what fits this machine
  llmman list                             Show local models

Documentation: https://github.com/llmmanorg/llmman#readme";

#[derive(Parser, Debug)]
#[command(
    name = "llmman",
    about = "Run any agent on any model, models stored as OCI images",
    version = env!("LLMMAN_VERSION"),
    after_help = AFTER_HELP,
    propagate_version = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Launch an integration
    Launch(cmd::launch::LaunchArgs),
    /// Run a model interactively or with a one-shot prompt
    Run(Box<cmd::run::RunArgs>),
    /// Package model files into a local OCI image
    Build(cmd::build::BuildArgs),
    /// Log in to a container registry, HuggingFace or NVIDIA NGC
    Login(cmd::login::LoginArgs),
    /// Log out from a container registry, HuggingFace or NVIDIA NGC
    Logout(cmd::logout::LogoutArgs),
    /// Push a local image to a registry
    Push(cmd::push::PushArgs),
    /// Pull an image from a registry to the local store
    Pull(cmd::pull::PullArgs),
    /// Search for models on Docker Hub and Hugging Face
    Search(cmd::search::SearchArgs),
    /// Pull (if needed) and print a model's local path as JSON (internal,
    /// used by the vllm-llmman plugin)
    #[command(hide = true)]
    Resolve(cmd::resolve::ResolveArgs),
    /// Transfer an image directly from one location to another (e.g. HuggingFace to an OCI registry)
    Transfer(cmd::transfer::TransferArgs),
    /// Check a registry model's signatures against trusted public keys
    Verify(cmd::verify::VerifyArgs),
    /// Statically scan a model for hidden malware and payloads, without
    /// running anything
    ///
    /// MODEL is a .gguf or .safetensors file, a model directory (scanned
    /// recursively), or a model reference, resolved as `llmman show` does. A
    /// stored reference is scanned as it is (no signature check); an absent one
    /// is pulled under the `[verify]` policy unless `--no-pull`. Checks
    /// poisoned chat templates, bytes after the last tensor, data hidden in
    /// padding and zero-scale quantized blocks,
    /// appended ZIPs, pickle payloads and executables or remote code shipped
    /// next to the weights. It is a set of static heuristics, not proof that a
    /// model is safe.
    ///
    /// Exit status: 0 when no finding is at or above --fail-on, 1 when one is
    /// (or on a command error, reported as `Error:` on stderr).
    ///
    /// Example: llmman scan gemma4 --fail-on medium
    Scan(cmd::scan::ScanArgs),
    /// List locally stored images
    #[command(alias = "ls")]
    List(cmd::list::ListArgs),
    /// List models currently loaded by a running `llmman serve`
    Ps(cmd::ps::PsArgs),
    /// Find faster engine settings for a model on this machine
    Tune(cmd::tune::TuneArgs),
    /// Manage the settings `llmman tune` found
    Profile(cmd::profile::ProfileArgs),
    /// Show the prompts `llmman serve` has seen, newest first (like `git log`)
    Log(cmd::log::LogArgs),
    /// Show the tokens and cost of what `llmman serve` has served, per model
    Usage(cmd::usage::UsageArgs),
    /// List the hosted providers `--provider` can route to
    Providers(cmd::providers::ProvidersArgs),
    /// List the llama.cpp release assets any supported host would download
    /// (for mirroring them, see LLMMAN_LLAMA_CPP_REPO)
    LlamaCppAssets(cmd::llama_cpp_assets::LlamaCppAssetsArgs),
    /// Read and write llmman.conf settings
    Config(cmd::config::ConfigArgs),
    /// Print a shell completion script for llmman
    ///
    /// Example: llmman completion bash > ~/.local/share/bash-completion/completions/llmman
    Completion(cmd::completion::CompletionArgs),
    /// Write a man page for llmman and each of its commands (internal, used
    /// by the packages)
    #[command(hide = true)]
    Man(cmd::man::ManArgs),
    /// Copy a local image to a new reference
    Cp(cmd::cp::CpArgs),
    /// Remove a local image, freeing its blobs and extracted cache no
    /// longer referenced by any other model (set LLMMAN_NOPRUNE to skip)
    Rm(cmd::rm::RmArgs),
    /// Stop (unload) one or more running models
    Stop(cmd::stop::StopArgs),
    /// Pair a phone with `llmman serve`: a QR code with a one-time code
    Pair(cmd::pair::PairArgs),
    /// Show a local model's architecture, parameters, license, and template
    Show(cmd::show::ShowArgs),
    /// Start an inference server (Ollama, OpenAI, Anthropic compatible APIs)
    Serve(cmd::serve::ServeArgs),
    /// Print Kubernetes manifests that serve a model, for `kubectl apply`
    ///
    /// The model is mounted from an llmman-csi volume. Nothing is applied and
    /// no cluster is contacted.
    ///
    /// Example: llmman k8s qwen3.8:27b-nvfp4 --target llm-d --replicas 2
    K8s(cmd::k8s::K8sArgs),
    /// Run and operate llmman-hub, a deduplicating OCI and Hugging Face
    /// compatible model registry over an llmman store
    ///
    /// `hub serve` answers both the OCI Distribution API and the Hugging Face
    /// Hub API from one store, scans and signs every model, and speaks a chunk
    /// protocol `hub push` and `hub pull` use to move only what the other side
    /// lacks. `hub gc`, `fsck`, `reindex`, `stats` and `rescan` maintain it.
    ///
    /// Example: llmman hub serve --data-dir /srv/hub --sign-auto
    #[cfg(feature = "hub")]
    Hub(cmd::hub::HubArgs),
    /// The remote end of `llmman push|pull user@host:model` (internal: run
    /// through ssh, speaks a binary protocol on stdin and stdout)
    #[command(hide = true)]
    StoreServe(cmd::sshxfer::StoreServeArgs),
    /// Run a command and print its output compacted (internal, used by
    /// `launch --optimizer tk`)
    ///
    /// The command keeps this process's stdin, cwd and environment, and
    /// `llmman tk` exits with its status. Filters cover `git`, `cargo`, `go`,
    /// `pytest`, `npm|pnpm|yarn test`, `grep`, `rg` and `docker ps`; other
    /// commands only get a generic clean-up. Commands that ask for JSON,
    /// porcelain, a format or NUL separators, `cat`, and interactive commands
    /// run untouched, as does everything with LLMMAN_TK=off.
    ///
    /// Example: llmman tk git status
    #[command(hide = true)]
    Tk(cmd::tk::TkArgs),
    /// Probe the local host's GPU/accelerator support (internal diagnostic)
    #[command(hide = true)]
    GpuDiscover(cmd::gpu_discover::GpuDiscoverArgs),
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// [`Cli::parse_from`], with [`LAUNCH_HINT`] on a stray `launch` argument and
/// a model to try when `run` or `pull` got none.
fn parse_cli(args: Vec<std::ffi::OsString>) -> Cli {
    Cli::try_parse_from(&args).unwrap_or_else(|mut err| {
        add_launch_hint(&mut err, &args);
        add_model_hint(&mut err, &args);
        err.exit()
    })
}

const LAUNCH_HINT: &str = "the model is given once, with --model; arguments for the agent go \
                           after `--`, as in `llmman launch opencode --model <model> -- run hi`";

/// Adds [`LAUNCH_HINT`] to clap's "unexpected argument" error for `launch`.
fn add_launch_hint(err: &mut clap::Error, args: &[std::ffi::OsString]) {
    use clap::error::ErrorKind;
    if err.kind() == ErrorKind::UnknownArgument && args.get(1).is_some_and(|a| a == "launch") {
        add_tip(err, LAUNCH_HINT.into());
    }
}

/// Says which model to try, and how to find others, when `run` or `pull` got
/// no model.
fn add_model_hint(err: &mut clap::Error, args: &[std::ffi::OsString]) {
    use clap::error::ErrorKind;
    let Some(command @ ("run" | "pull")) = args.get(1).and_then(|a| a.to_str()) else {
        return;
    };
    if err.kind() == ErrorKind::MissingRequiredArgument {
        add_tip(
            err,
            format!(
                "try `llmman {command} qwen3.8`; `llmman list` shows the models you have, \
                 `llmman search <words>` finds more"
            ),
        );
    }
}

/// Adds `tip` to the ones clap already has for this error.
fn add_tip(err: &mut clap::Error, tip: String) {
    use clap::error::{ContextKind, ContextValue};
    let mut tips = match err.get(ContextKind::Suggested) {
        Some(ContextValue::StyledStrs(tips)) => tips.clone(),
        _ => Vec::new(),
    };
    tips.push(tip.into());
    err.insert(ContextKind::Suggested, ContextValue::StyledStrs(tips));
}

fn command_exit_code(command: &Commands, error: &anyhow::Error) -> i32 {
    if error.is::<CommandNotFound>() {
        return 127;
    }
    // A registry request can also fail with a connection reset. Only an ssh
    // transfer should report that as a lost link (exit 6).
    let remote = |reference: &str| matches!(cmd::sshxfer::remote_of(reference), Ok(Some(_)));
    let over_ssh = match command {
        Commands::Push(a) => remote(&a.reference),
        Commands::Pull(a) => remote(&a.reference),
        Commands::List(a) => a.reference.as_deref().is_some_and(remote),
        Commands::StoreServe(_) => true,
        _ => false,
    };
    if over_ssh {
        cmd::sshxfer::exit_code(error)
    } else {
        1
    }
}

fn main() {
    // Deliberately checked before anything else in this function — not a
    // documented subcommand (absent from `Commands`/`--help` on purpose)
    // and not routed through clap at all: this is `hostgpu::detect`'s own
    // internal re-exec target, isolating its real CUDA/HIP/Vulkan FFI
    // probing (see that module's doc comment) in a disposable child
    // process of exactly this same binary. See
    // `hostgpu::probe_subprocess_main`'s own doc comment for why that
    // isolation exists at all, and why this has to run before
    // `ffi::ensure_runtime_init`/`daemon::disable_std_handle_inheritance`
    // below: this child is meant to do nothing but the one raw probe and
    // exit, as fast and dependency-free as possible.
    if std::env::args_os().nth(1).as_deref()
        == Some(std::ffi::OsStr::new(hostgpu::PROBE_SUBPROCESS_ARG))
    {
        hostgpu::probe_subprocess_main();
    }

    // Before any of our threads or HTTP clients: it changes the environment.
    daemon::bypass_proxy_for_loopback();

    // Must happen before any other call into the `ffi` module, from every
    // process that links the Go shim in — both this CLI's own process and
    // the detached `llmman serve` daemon it spawns (a separate process,
    // with its own copy of the shim's Go runtime to bootstrap) each reach
    // this same `main()`. See ffi::ensure_runtime_init's own doc comment
    // for why this is necessary on Windows specifically.
    ffi::ensure_runtime_init();
    // As early as possible, before this process (directly, or via
    // daemon::ensure_server) can spawn anything else on Windows — see
    // daemon::disable_std_handle_inheritance's own doc comment for the
    // real E2E hang this fixes.
    daemon::disable_std_handle_inheritance();

    let cli = parse_cli(cmd::log::expand_count_shorthand(std::env::args_os()));
    // A bare `llmman` is a request for help, not a usage error: print it
    // and exit 0 rather than clap's 2 (package validators flag a non-zero
    // exit from a bare invocation as a broken install).
    let Some(command) = &cli.command else {
        Cli::command()
            .print_help()
            .expect("failed to write help to stdout");
        return;
    };
    // Before any command can create the data root; see `moved_data_root_note`.
    if let Some(note) = llmman::moved_data_root_note() {
        eprintln!("[llmman] {note}");
    }
    let result = match command {
        Commands::Launch(a) => cmd::launch::run(a),
        Commands::Run(a) => cmd::run::run(a),
        Commands::Build(a) => cmd::build::run(a),
        Commands::Login(a) => cmd::login::run(a),
        Commands::Logout(a) => cmd::logout::run(a),
        Commands::Push(a) => cmd::push::run(a),
        Commands::Pull(a) => cmd::pull::run(a),
        Commands::Search(a) => cmd::search::run(a),
        Commands::Resolve(a) => cmd::resolve::run(a),
        Commands::Transfer(a) => cmd::transfer::run(a),
        Commands::Verify(a) => cmd::verify::run(a),
        Commands::Scan(a) => cmd::scan::run(a),
        Commands::List(a) => cmd::list::run(a),
        Commands::Ps(a) => cmd::ps::run(a),
        Commands::Tune(a) => cmd::tune::run(a),
        Commands::Profile(a) => cmd::profile::run(a),
        Commands::Log(a) => cmd::log::run(a),
        Commands::Usage(a) => cmd::usage::run(a),
        Commands::Providers(a) => cmd::providers::run(a),
        Commands::LlamaCppAssets(a) => cmd::llama_cpp_assets::run(a),
        Commands::Config(a) => cmd::config::run(a),
        Commands::Completion(a) => cmd::completion::run(a, &Cli::command()),
        Commands::Man(a) => cmd::man::run(a, Cli::command()),
        Commands::Cp(a) => cmd::cp::run(a),
        Commands::Rm(a) => cmd::rm::run(a),
        Commands::Stop(a) => cmd::stop::run(a),
        Commands::Pair(a) => cmd::pair::run(a),
        Commands::Show(a) => cmd::show::run(a),
        Commands::Serve(a) => cmd::serve::run(a),
        Commands::K8s(a) => cmd::k8s::run(a),
        #[cfg(feature = "hub")]
        Commands::Hub(a) => cmd::hub::run(a),
        Commands::StoreServe(a) => cmd::sshxfer::store_serve(a),
        Commands::Tk(a) => cmd::tk::run(a),
        Commands::GpuDiscover(a) => cmd::gpu_discover::run(a),
    };
    if let Err(e) = result {
        match e.downcast_ref::<CommandNotFound>() {
            Some(missing) => eprintln!("llmman: {missing}"),
            None => eprintln!("Error: {:#}", e),
        }
        std::process::exit(command_exit_code(command, &e));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_level_help_shows_parseable_examples() {
        let mut cli = Cli::command();
        for help in [cli.render_help(), cli.render_long_help()] {
            let text = help.to_string();
            assert!(text.contains("llmman run qwen3.8"));
            let examples: Vec<_> = text
                .lines()
                .map(str::trim_start)
                .filter(|line| line.starts_with("llmman "))
                .collect();
            assert_eq!(examples.len(), 4);
            for line in examples {
                let (command, _) = line.split_once("  ").expect("example description");
                Cli::try_parse_from(command.split_whitespace()).unwrap();
            }
        }
        for sub in cli.get_subcommands_mut() {
            assert!(!sub.render_long_help().to_string().contains(AFTER_HELP));
        }
    }

    #[test]
    fn only_ssh_transfers_report_a_reset_as_a_lost_connection() {
        let reset = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
            .context("read response");
        for (argv, expected) in [
            (&["llmman", "scan", "127.0.0.1:5000/ai/foo:latest"][..], 1),
            (&["llmman", "push", "registry.example/ai/foo:latest"], 1),
            (&["llmman", "pull", "127.0.0.1:5000/ai/foo:latest"], 1),
            (&["llmman", "list"], 1),
            (&["llmman", "list", "foo:latest"], 1),
            (&["llmman", "push", "alice@host:foo"], 6),
            (&["llmman", "pull", "ssh://host/foo"], 6),
            (&["llmman", "list", "alice@host:"], 6),
            (&["llmman", "store-serve", "--stdio"], 6),
        ] {
            let command = Cli::try_parse_from(argv).unwrap().command.unwrap();
            assert_eq!(command_exit_code(&command, &reset), expected, "{argv:?}");
        }
    }

    #[test]
    fn a_missing_program_exits_as_in_a_shell_even_under_context() {
        let missing = anyhow::Error::new(CommandNotFound("claude")).context("launch");
        let command = Cli::try_parse_from(["llmman", "launch", "claude"]);
        let command = command.unwrap().command.unwrap();
        assert_eq!(command_exit_code(&command, &missing), 127);
    }

    #[test]
    fn a_stray_launch_argument_is_told_where_the_model_and_agent_arguments_go() {
        let args = |a: &[&str]| {
            a.iter()
                .map(Into::into)
                .collect::<Vec<std::ffi::OsString>>()
        };
        let launch = args(&[
            "llmman",
            "launch",
            "opencode",
            "--model",
            "qwen4",
            "unsloth/Qwen4-35B-A3B-GGUF",
        ]);
        let mut err = Cli::try_parse_from(&launch).unwrap_err();
        add_launch_hint(&mut err, &launch);
        let shown = err.to_string();
        assert!(shown.contains("unexpected argument"), "{shown}");
        assert!(
            shown.contains("with --model") && shown.contains("after `--`"),
            "{shown}"
        );
        // Other commands are left as clap says; a stray flag to launch gets the hint too.
        let pull = args(&["llmman", "pull", "a", "b"]);
        let mut err = Cli::try_parse_from(&pull).unwrap_err();
        add_launch_hint(&mut err, &pull);
        assert!(!err.to_string().contains("after `--`"));
        let flag = args(&["llmman", "launch", "opencode", "--bogus"]);
        let mut err = Cli::try_parse_from(&flag).unwrap_err();
        add_launch_hint(&mut err, &flag);
        assert!(err.to_string().contains("after `--`"));
    }

    #[test]
    fn run_and_pull_without_a_model_say_what_to_type() {
        let shown = |a: &[&str]| {
            let args: Vec<std::ffi::OsString> = a.iter().map(Into::into).collect();
            let mut err = Cli::try_parse_from(&args).unwrap_err();
            add_model_hint(&mut err, &args);
            assert_eq!(err.exit_code(), 2);
            err.to_string()
        };
        for command in ["run", "pull"] {
            let text = shown(&["llmman", command]);
            assert!(text.contains("required arguments"), "{text}");
            assert!(
                text.contains(&format!("try `llmman {command} qwen3.8`"))
                    && text.contains("llmman list")
                    && text.contains("llmman search"),
                "{text}"
            );
        }
        // Another mistake, or another command, is left as clap says.
        for args in [
            &["llmman", "run", "--nope"][..],
            &["llmman", "run", "qwen3.8", "--num-predict", "x"],
            &["llmman", "rm"],
        ] {
            let text = shown(args);
            assert!(!text.contains("llmman search"), "{text}");
        }
    }

    #[test]
    fn the_fetching_commands_take_hf_token_flags() {
        for argv in [
            &["llmman", "pull", "hf.co/o/r", "--hf-token", "hf_x"][..],
            &["llmman", "pull", "hf.co/o/r", "--hf-token", "-"],
            &["llmman", "run", "hf.co/o/r", "--hf-token-file", "/t"],
            &["llmman", "launch", "opencode", "--hf-token", "hf_x"],
            &[
                "llmman",
                "transfer",
                "hf.co/o/r",
                "r.io/o/r",
                "--hf-token-file",
                "/t",
            ],
        ] {
            Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        }
        assert!(Cli::try_parse_from(["llmman", "push", "m", "--hf-token", "a"]).is_err());
    }

    /// `tk` is an internal command: absent from the list, but it has its
    /// own `--help` and runs anything after its name.
    #[test]
    fn tk_is_hidden_from_the_main_help_but_has_its_own() {
        let help = Cli::command().render_help().to_string();
        assert!(
            !help.lines().any(|l| l.trim_start().starts_with("tk ")),
            "{help}"
        );
        assert!(help.lines().any(|l| l.trim_start().starts_with("launch ")));

        let err = Cli::command()
            .try_get_matches_from(["llmman", "tk", "--help"])
            .unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        assert!(err.to_string().contains("llmman tk git status"), "{err}");

        let parsed = Cli::try_parse_from(["llmman", "tk", "git", "diff", "--stat"]).unwrap();
        assert!(matches!(parsed.command, Some(Commands::Tk(_))));
    }
}
