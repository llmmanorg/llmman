//! `llmman tune`: measures a few engine settings for one model on this
//! machine and saves the fastest as a profile (`crate::tune`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, ensure, Context};
use clap::{Args, Parser};

use crate::bench::workload::{read_sessions, Source, Synthetic};
use crate::bench::Generation;
use crate::cmd::resolve::{pull_if_absent, Stored as InStore};
use crate::cmd::serve::ServeArgs;
use crate::modelpack::{resolve_model, ModelPath};
use crate::storage::oci::Descriptor;
use crate::tune::plan::{draft_max_tokens, Draft, Facts};
use crate::tune::rig::{load_average, ServeRig, Workload};
use crate::tune::search::{self, Failure, Outcome};
use crate::tune::{Candidate, Engine, Measured, Objective, Profile, Profiles, Settings, Stored};

#[derive(Args, Debug)]
pub struct TuneArgs {
    /// Model to tune; pulled if it is not here
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// What to make faster
    #[arg(long, value_enum, default_value_t)]
    pub objective: Objective,

    /// How many agents "several" is
    #[arg(long, value_name = "N", default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..=64))]
    pub concurrency: u16,

    /// Minutes to spend, nearly half of them on the last check of a slow model;
    /// the engine's defaults stay if nothing is found by then
    #[arg(long, value_name = "MINUTES", default_value_t = 90, value_parser = clap::value_parser!(u16).range(1..))]
    pub budget: u16,

    /// Try speculative decoding with this draft model, not with the one stored
    /// with the model, which is tried anyway; pulled if it is not here
    #[arg(long, value_name = "REFERENCE")]
    pub draft: Option<String>,

    /// Also try smaller KV cache types, which can change the model's output
    #[arg(long)]
    pub lossy_kv: bool,

    /// Measure with your own agent sessions: OpenAI chat-completions request
    /// bodies, one per line
    #[arg(long, value_name = "FILE")]
    pub sessions: Option<PathBuf>,

    /// The flags you give `llmman serve`, such as `-- --llama-cpp-version b1234`
    #[arg(last = true, value_name = "SERVE FLAGS")]
    pub serve_flags: Vec<String>,
}

/// `llmman serve`'s flags without the command.
#[derive(Parser)]
#[command(name = "llmman tune <MODEL> --", disable_help_flag = true)]
struct ServeFlags {
    #[command(flatten)]
    serve: ServeArgs,
}

/// The flags that choose the engines; none that would make the private
/// server something else than a server.
fn engine_flags(flags: &[String]) -> anyhow::Result<Vec<String>> {
    let program = std::iter::once("llmman tune <MODEL> --");
    let ServeFlags { serve } =
        ServeFlags::try_parse_from(program.chain(flags.iter().map(String::as_str)))?;
    ensure!(
        serve.model.is_none() && !serve.detach && !serve.pull_only && !serve.defer_runtime,
        "after `--` go only the flags of `llmman serve` that choose the engine"
    );
    Ok(serve
        .detached_child_args()
        .into_iter()
        .map(String::from)
        .collect())
}

pub fn run(args: &TuneArgs) -> anyhow::Result<()> {
    let serve_flags = engine_flags(&args.serve_flags)?;
    check_nothing_loaded()?;
    let source = match &args.sessions {
        Some(path) => Source::Recorded(read_sessions(path)?),
        // Smaller than the benchmark's own, to fit more rounds in the budget.
        None => Source::Synthetic(Synthetic {
            turns: 4,
            system_tokens: 2000,
            tool_tokens: 500,
            ..Default::default()
        }),
    };
    let (reference, desc, model) = local(&args.model)?;
    // Containers run on Linux only, where the engine does not depend on them.
    let Some(engine) = crate::cmd::serve::tuned::default_engine(&model, false) else {
        bail!("the engine that serves {reference} has no settings to tune");
    };
    let bundled = bundled_draft(&reference, &desc, &model)?;
    let draft_by_default =
        bundled.is_some() && crate::cmd::serve::tuned::uses_bundled_draft(engine);
    let draft = match args.draft.as_deref() {
        Some(named) => Some(draft(named)?),
        None => bundled,
    };
    let concurrency = usize::from(args.concurrency);
    let ladders = Facts::gather(
        engine,
        &model,
        draft,
        draft_by_default,
        concurrency,
        args.lossy_kv,
    )
    .ladders();
    let levels = search::levels(args.objective, concurrency);
    let check = search::check_levels(concurrency);
    let default = Candidate {
        engine,
        settings: Settings::default(),
    };

    let mut rig = ServeRig::new(Workload {
        // The manifest just looked at, should the tag move.
        model: crate::verify::pinned_reference(&reference, &desc),
        source,
        most_sessions: check.iter().copied().max().unwrap_or(1),
        generation: Generation {
            max_tokens: 96,
            temperature: 0.0,
            seed: Some(0),
            // llama-server fails a reply with a call that was forbidden, and
            // some models call a tool all the same.
            ignore_eos: engine != Engine::LlamaServer,
            tool_calls: engine == Engine::LlamaServer,
        },
        serve_flags,
    })?;
    eprintln!(
        "tuning {reference} for at most {} minutes; Ctrl-C stops it and changes nothing",
        args.budget
    );
    let budget = Duration::from_secs(60 * u64::from(args.budget));
    let outcome = rig
        .prepare(&default)
        .and_then(|()| search::run(&mut rig, &default, &ladders, &levels, &check, budget));
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(Failure::Stopped) => bail!("stopped; nothing was saved"),
        Err(Failure::Candidate(why) | Failure::ShortOfMemory(why)) => {
            bail!("cannot measure {reference}: {why}")
        }
    };
    let win = match outcome {
        Outcome::Improved(win) => win,
        other => {
            println!("{}", without_profile(&other));
            return Ok(());
        }
    };
    let key = rig
        .key(&win.candidate)
        .context("the winner was never loaded")?
        .clone();
    if rig.finish().is_err() {
        bail!("stopped; nothing was saved");
    }
    let measured = Measured {
        objective: args.objective,
        levels: win.levels,
        gain_percent: win.gain_percent,
        gain_at_least_percent: win.gain_at_least_percent,
        rounds: win.rounds,
        load_average: load_average(),
    };
    let stored = Stored {
        model: reference,
        pulled_from: None,
        profile: Profile::new(key, win.candidate.settings, measured)?,
    };
    Profiles::open()?.save(&stored)?;
    print!("{}", super::profile::describe(&stored));
    println!("\nSaved. `llmman serve` applies it from the next load on.");
    Ok(())
}

/// Why nothing was saved.
fn without_profile(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Improved(_) => "",
        Outcome::DefaultIsBest => {
            "Nothing tried was clearly better than the engine's defaults. Nothing was saved."
        }
        Outcome::TooNoisy => {
            "The rounds differ too much to tell: the machine is busy, or the gain depends on the text. Nothing was saved; try again when it is idle."
        }
        Outcome::ShortOfMemory => {
            "The machine kept running short of memory. Nothing was saved; try again when more is free."
        }
        Outcome::OutOfTime => {
            "Out of time before anything could be compared. Nothing was saved; try a larger --budget."
        }
    }
}

/// A model in the user's own daemon would take the memory and the time this
/// measures, and may not leave room for a second one.
fn check_nothing_loaded() -> anyhow::Result<()> {
    if !crate::daemon::connects_over_loopback() || !crate::daemon::server_answers()? {
        return Ok(());
    }
    let ps: serde_json::Value = crate::daemon::get_json("/api/ps")?;
    // A peer's models are on another machine.
    let loaded = ps["models"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["node"].is_null());
    if let Some(name) = loaded.and_then(|m| m["name"].as_str()) {
        bail!("{name} is loaded and would skew the measurements; `llmman stop {name}` first");
    }
    Ok(())
}

/// A model that is in the store or was just pulled, checked as for a load.
fn local(raw: &str) -> anyhow::Result<(String, Descriptor, ModelPath)> {
    let reference = crate::cmd::local_model(raw)?;
    let store: &Path = &crate::default_store()?;
    let cache = crate::default_cache()?;
    for dir in [store, &cache] {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let (mut notices, desc) = pull_if_absent(store, &reference, None, InStore::Verify)?;
    let (load_ref, more) = crate::cmd::serve::verify_layers_found(store, &reference, &desc)
        .with_context(|| format!("verify layers of {reference}"))?;
    notices.extend(more);
    for notice in notices {
        eprintln!("{notice}");
    }
    let model = resolve_model(store, &cache, &load_ref)
        .with_context(|| format!("resolve model {reference}"))?;
    Ok((reference, desc, model))
}

/// The draft model stored with the model, named by the model itself.
fn bundled_draft(
    reference: &str,
    desc: &Descriptor,
    model: &ModelPath,
) -> anyhow::Result<Option<Draft>> {
    let (store, cache) = (crate::default_store()?, crate::default_cache()?);
    let path = match crate::modelpack::resolve_bundled_draft(&store, &cache, &desc.digest) {
        Ok(Some(path)) if crate::shortnames::is_registry_or_hf_ref(reference) => path,
        Ok(_) => return Ok(None),
        Err(e) => {
            eprintln!("{reference}: its draft model is not tried: {e:#}");
            return Ok(None);
        }
    };
    let draft = match model {
        ModelPath::Gguf(..) => ModelPath::Gguf(path, None),
        _ => ModelPath::SafeTensors(path),
    };
    Ok(Some(Draft {
        max_tokens: draft_max_tokens(&draft),
        digest: desc.digest.clone(),
        reference: reference.into(),
    }))
}

fn draft(raw: &str) -> anyhow::Result<Draft> {
    // A profile is no use elsewhere if its draft is a file of this machine.
    let named = crate::cmd::local_model(raw)?;
    ensure!(
        crate::shortnames::is_registry_or_hf_ref(&named),
        "--draft {raw}: name it as a registry or Hugging Face reference"
    );
    let (reference, desc, model) = local(raw)?;
    Ok(Draft {
        max_tokens: draft_max_tokens(&model),
        digest: desc.digest,
        reference,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_flags_choose_an_engine_and_nothing_else() {
        let flags =
            |flags: &[&str]| engine_flags(&flags.iter().map(|f| f.to_string()).collect::<Vec<_>>());
        let version = ["--llama-cpp-version", "b1234"];
        let kept = flags(&[&["--runtime", "path"][..], &version].concat()).unwrap();
        assert_eq!(kept, ["--runtime", "path", "--llama-cpp-version", "b1234"]);
        for bad in [
            &["--detach"][..],
            &["--pull-only"],
            &["some-model"],
            &["some-model", "--port", "1"],
            &["--no-such-flag"],
        ] {
            assert!(flags(bad).is_err(), "{bad:?}");
        }
    }
}
