//! `llmman profile`: lists, removes and shares what `llmman tune` found.

use anyhow::{bail, ensure, Context};
use clap::{Args, Subcommand};

use crate::fmt::columns;
use crate::fsutil::ScratchDir;
use crate::storage::oci::{same_ref_name, Descriptor, Manifest};
use crate::storage::OciStore;
use crate::tune::{Hardware, Profile, Profiles, Stored, MAX_PROFILE_BYTES};

const PROFILE_TYPE: &str = "application/vnd.llmman.tuning-profile.v1+json";
const EMPTY_TYPE: &str = "application/vnd.oci.empty.v1+json";

#[derive(Args, Debug)]
pub struct ProfileArgs {
    #[command(subcommand)]
    pub command: ProfileCommand,
}

#[derive(Subcommand, Debug)]
pub enum ProfileCommand {
    /// List the profiles on this machine
    #[command(alias = "ls")]
    List,
    /// Show a model's profile: the settings and what was measured
    Show(ModelArgs),
    /// Delete a model's profile, which goes back to the engine's defaults
    Rm(ModelArgs),
    /// Push a model's profile to a registry
    Push(PushArgs),
    /// Pull a profile from a registry
    Pull(PullArgs),
}

#[derive(Args, Debug)]
pub struct ModelArgs {
    #[arg(value_name = "MODEL")]
    pub model: String,
}

#[derive(Args, Debug)]
pub struct PushArgs {
    #[arg(value_name = "MODEL")]
    pub model: String,

    /// Where to (e.g. registry.example.com/me/gemma4-profile:gpu)
    #[arg(value_name = "REFERENCE")]
    pub reference: String,

    /// Sign the pushed manifest with this PEM private key, as `llmman push` does
    #[arg(long, value_name = "PATH")]
    pub sign_key: Option<String>,
}

#[derive(Args, Debug)]
pub struct PullArgs {
    #[arg(value_name = "REFERENCE")]
    pub reference: String,

    /// Replace a profile measured on this machine
    #[arg(long)]
    pub force: bool,

    /// Accept a KV cache type that can change the model's output
    #[arg(long)]
    pub lossy_kv: bool,
}

pub fn run(args: &ProfileArgs) -> anyhow::Result<()> {
    match &args.command {
        ProfileCommand::List => list(),
        ProfileCommand::Show(args) => {
            let texts: Vec<String> = of_model(&args.model)?
                .iter()
                .map(|(_, stored)| describe(stored))
                .collect();
            print!("{}", texts.join("\n"));
            Ok(())
        }
        ProfileCommand::Rm(args) => {
            for (path, stored) in of_model(&args.model)? {
                std::fs::remove_file(&path)
                    .with_context(|| format!("remove {}", path.display()))?;
                println!("Removed the profile of {}", stored.model);
            }
            Ok(())
        }
        ProfileCommand::Push(args) => push(args),
        ProfileCommand::Pull(args) => pull(args),
    }
}

fn list() -> anyhow::Result<()> {
    let mut rows = vec![["MODEL", "ENGINE", "SETTINGS", "GAIN", "HERE"]
        .map(String::from)
        .to_vec()];
    for (_, stored) in Profiles::open()?.list()? {
        let Profile {
            key,
            settings,
            measured,
            ..
        } = &stored.profile;
        let here = if key.hardware == *Hardware::detect() {
            "yes"
        } else {
            "other hardware"
        };
        rows.push(vec![
            stored.model.clone(),
            key.engine.to_string(),
            settings.to_string(),
            format!("{:+.0}%", measured.gain_percent),
            here.into(),
        ]);
    }
    print!("{}", columns(&rows, 3));
    Ok(())
}

/// The profiles of `model`, by name or manifest digest; an error if none.
fn of_model(model: &str) -> anyhow::Result<Vec<(std::path::PathBuf, Stored)>> {
    let mut profiles = Profiles::open()?.list()?;
    let (name, digest) = identity(model);
    let is_of = |s: &Stored| same_ref_name(&s.model, &name) || s.profile.key.model == digest;
    profiles.retain(|(_, s)| is_of(s));
    if profiles.is_empty() {
        bail!("no profile of {name}; `llmman tune {model}` makes one");
    }
    Ok(profiles)
}

/// The name and the manifest digest of `model`, or what was typed for a
/// digest: a model whose profile is asked for may be gone from the store.
fn identity(model: &str) -> (String, String) {
    let name = crate::cmd::local_model(model).unwrap_or_else(|_| model.into());
    let digest = store()
        .and_then(|store| manifest_digest(&store, &name))
        .unwrap_or_else(|| model.into());
    (name, digest)
}

/// The model store, if there is one: a lookup must not create it.
fn store() -> Option<OciStore> {
    let path = crate::default_store().ok()?;
    if !path.join("oci-layout").exists() {
        return None;
    }
    OciStore::open(path).ok()
}

/// What `serve` finds a profile by. The name in one is only that of the tag
/// it was made with, or of none if it was pulled before the model.
fn manifest_digest(store: &OciStore, name: &str) -> Option<String> {
    Some(store.find(name).ok()?.digest)
}

/// A profile for a person to read.
pub(super) fn describe(stored: &Stored) -> String {
    let Profile {
        key,
        settings,
        measured,
        ..
    } = &stored.profile;
    let mut facts = vec![
        ("Model", format!("{} ({})", stored.model, key.model)),
        ("Engine", format!("{} ({})", key.engine, key.version)),
        ("Hardware", key.hardware.to_string()),
        ("Settings", settings.to_string()),
        (
            "Gain",
            format!(
                "{:+.1}% output speed, at least {:+.1}% ({}, {} rounds)",
                measured.gain_percent,
                measured.gain_at_least_percent,
                measured.objective,
                measured.rounds
            ),
        ),
    ];
    if let Some(from) = &stored.pulled_from {
        facts.push(("Pulled from", from.clone()));
    }
    let facts: Vec<Vec<String>> = facts
        .into_iter()
        .map(|(name, value)| vec![format!("{name}:"), value])
        .collect();
    let mut levels = vec![[
        "SESSIONS",
        "DEFAULT TOK/S",
        "TUNED TOK/S",
        "DEFAULT P95 TTFT",
        "TUNED P95 TTFT",
        "DEFAULT REPLY",
        "TUNED REPLY",
    ]
    .map(String::from)
    .to_vec()];
    levels.extend(measured.levels.iter().map(|l| {
        vec![
            l.sessions.to_string(),
            format!("{:.1}", l.default_toks_per_sec),
            format!("{:.1}", l.tuned_toks_per_sec),
            format!("{:.0} ms", l.default_ttft_p95_ms),
            format!("{:.0} ms", l.tuned_ttft_p95_ms),
            format!("{:.0} ms", l.default_reply_ms),
            format!("{:.0} ms", l.tuned_reply_ms),
        ]
    }));
    format!("{}\n{}", columns(&facts, 2), columns(&levels, 3))
}

fn push(args: &PushArgs) -> anyhow::Result<()> {
    let reference = registry_reference(&args.reference)?;
    let key = args
        .sign_key
        .as_deref()
        .map(crate::verify::check_signing_key)
        .transpose()?;
    let mut profiles = of_model(&args.model)?;
    // The tag may have been another model before.
    let (_, digest) = identity(&args.model);
    let is_current = |s: &Stored| s.profile.key.model == digest;
    if profiles.iter().any(|(_, s)| is_current(s)) {
        profiles.retain(|(_, s)| is_current(s));
    }
    if profiles.len() > 1 {
        profiles.retain(|(_, s)| s.profile.key.hardware == *Hardware::detect());
    }
    let [(_, stored)] = &profiles[..] else {
        bail!("no profile of {} for this machine", args.model);
    };
    let staging = ScratchDir::new("llmman-profile-")?;
    let digest = write_layout(staging.path(), &reference, &stored.profile)?;
    crate::ffi::push(utf8(staging.path())?, &reference)?;
    println!("Pushed {reference}");
    if let Some(key) = key {
        super::push::sign(&reference, &digest, &key)?;
    }
    Ok(())
}

fn pull(args: &PullArgs) -> anyhow::Result<()> {
    let reference = registry_reference(&args.reference)?;
    let guard = crate::verify::PullGuard::check(&reference)?;
    // One manifest from here on, whatever the tag does.
    let pinned =
        crate::verify::pin_to_digest(&reference, &crate::ffi::resolved_digest_of(&reference)?);
    let manifest: Manifest = serde_json::from_str(&crate::ffi::inspect_remote(&pinned)?)
        .with_context(|| format!("{reference} is not a tuning profile"))?;
    profile_layer(&manifest).with_context(|| format!("{reference} is not a tuning profile"))?;
    let staging = ScratchDir::new("llmman-profile-")?;
    crate::ffi::pull(&pinned, utf8(staging.path())?)?;
    let (digest, profile) = read_layout(staging.path(), &pinned)?;
    for notice in guard.confirm(&digest)? {
        eprintln!("{notice}");
    }
    let profiles = Profiles::open()?;
    let local = profiles.find(&profile.key.model, || profile.key.hardware.clone())?;
    let stored = Stored {
        model: model_name(&profile.key.model),
        pulled_from: Some(reference),
        profile,
    };
    accept(&stored, local.as_ref(), args.force, args.lossy_kv)?;
    profiles.save(&stored)?;
    print!("{}", describe(&stored));
    if stored.profile.key.hardware != *Hardware::detect() {
        println!("\nNot applied here: this machine is {}", Hardware::detect());
    }
    Ok(())
}

/// Whether a valid profile from a registry may take its place on this machine.
fn accept(
    pulled: &Stored,
    local: Option<&Stored>,
    force: bool,
    lossy_kv: bool,
) -> anyhow::Result<()> {
    if let Some(kv) = pulled.profile.settings.kv_cache_type {
        ensure!(
            lossy_kv,
            "this profile sets a {} KV cache, which can change the model's output; --lossy-kv accepts that",
            kv.as_str()
        );
    }
    ensure!(
        force || local.is_none_or(|local| local.pulled_from.is_some()),
        "this machine has its own measured profile of {}; --force replaces it",
        pulled.model
    );
    Ok(())
}

fn registry_reference(raw: &str) -> anyhow::Result<String> {
    crate::shortnames::validate_reference(raw)?;
    let reference = crate::shortnames::resolve(raw)?;
    ensure!(
        crate::verify::is_registry_reference(&reference),
        "{reference} is not a registry reference"
    );
    Ok(reference)
}

/// The name the store has for a manifest, else its digest.
fn model_name(digest: &str) -> String {
    let find = || {
        let id = crate::storage::oci::parse_id(digest)?;
        store()?.find_by_id(&id).ok()?
    };
    find().unwrap_or_else(|| digest.into())
}

fn utf8(path: &std::path::Path) -> anyhow::Result<&str> {
    path.to_str()
        .context("temp directory path is not valid UTF-8")
}

/// Writes `profile` as a one-layer artifact and returns its manifest digest.
fn write_layout(
    dir: &std::path::Path,
    reference: &str,
    profile: &Profile,
) -> anyhow::Result<String> {
    let store = OciStore::open(dir)?;
    let manifest = Manifest {
        schema_version: 2,
        media_type: "application/vnd.oci.image.manifest.v1+json".into(),
        artifact_type: Some(PROFILE_TYPE.into()),
        config: store.write_blob(EMPTY_TYPE, b"{}")?,
        layers: vec![store.write_blob(PROFILE_TYPE, &serde_json::to_vec_pretty(profile)?)?],
        annotations: None,
    };
    let desc = store.write_manifest(&manifest)?;
    let digest = desc.digest.clone();
    store.tag(desc, reference)?;
    Ok(digest)
}

fn read_layout(dir: &std::path::Path, reference: &str) -> anyhow::Result<(String, Profile)> {
    let store = OciStore::open(dir)?;
    let digest = store.find(reference)?.digest;
    let manifest = store.read_manifest(&digest)?;
    let layer = profile_layer(&manifest)?;
    Ok((digest, Profile::parse(&store.read_blob(&layer.digest)?)?))
}

/// The one layer of a profile artifact. Nothing larger is ever fetched.
fn profile_layer(manifest: &Manifest) -> anyhow::Result<&Descriptor> {
    let [layer] = &manifest.layers[..] else {
        bail!("it has {} layers, not 1", manifest.layers.len());
    };
    ensure!(
        layer.media_type == PROFILE_TYPE,
        "its layer is {:?}",
        layer.media_type
    );
    ensure!(
        layer.size <= MAX_PROFILE_BYTES && manifest.config.size <= MAX_PROFILE_BYTES,
        "it is larger than {MAX_PROFILE_BYTES} bytes"
    );
    Ok(layer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::{tests, Engine, KvCacheType, Settings};

    const REFERENCE: &str = "registry.example.com/me/profile:latest";

    fn profile() -> Profile {
        let settings = Settings {
            ubatch: Some(2048),
            ..Default::default()
        };
        tests::profile(Engine::LlamaServer, settings)
    }

    fn stored(pulled_from: Option<&str>) -> Stored {
        Stored {
            model: "docker.io/ai/m:latest".into(),
            pulled_from: pulled_from.map(String::from),
            profile: profile(),
        }
    }

    #[test]
    fn a_pushed_profile_reads_back_the_same() {
        let dir = tempfile::tempdir().unwrap();
        let digest = write_layout(dir.path(), REFERENCE, &profile()).unwrap();
        assert_eq!(
            read_layout(dir.path(), REFERENCE).unwrap(),
            (digest, profile())
        );
    }

    #[test]
    fn every_tag_of_a_model_leads_to_its_digest() {
        let dir = tempfile::tempdir().unwrap();
        let digest = write_layout(dir.path(), REFERENCE, &profile()).unwrap();
        let store = OciStore::open(dir.path()).unwrap();
        let other = "registry.example.com/me/profile:other";
        store.tag(store.find(REFERENCE).unwrap(), other).unwrap();
        for name in [REFERENCE, other] {
            assert_eq!(manifest_digest(&store, name).as_ref(), Some(&digest));
        }
        assert_eq!(
            manifest_digest(&store, "registry.example.com/me/no:v1"),
            None
        );
    }

    #[test]
    fn anything_but_one_small_profile_layer_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let digest = write_layout(dir.path(), REFERENCE, &profile()).unwrap();
        let good = OciStore::open(dir.path())
            .unwrap()
            .read_manifest(&digest)
            .unwrap();
        assert!(profile_layer(&good).is_ok());
        let refused = |change: fn(&mut Manifest)| {
            let mut manifest = good.clone();
            change(&mut manifest);
            profile_layer(&manifest).is_err()
        };
        assert!(refused(|m| m.layers.clear()));
        assert!(refused(|m| m.layers.push(m.layers[0].clone())));
        assert!(refused(
            |m| m.layers[0].media_type = "application/x-tar".into()
        ));
        assert!(refused(|m| m.layers[0].size = MAX_PROFILE_BYTES + 1));
        assert!(refused(|m| m.config.size = MAX_PROFILE_BYTES + 1));
    }

    #[test]
    fn a_pulled_profile_needs_consent_for_what_it_changes() {
        let pulled = stored(Some(REFERENCE));
        let here = stored(None);
        assert!(accept(&pulled, None, false, false).is_ok());
        assert!(accept(&pulled, Some(&pulled), false, false).is_ok());
        assert!(accept(&pulled, Some(&here), false, false).is_err());
        assert!(accept(&pulled, Some(&here), true, false).is_ok());

        let mut lossy = pulled;
        lossy.profile.settings.kv_cache_type = Some(KvCacheType::Q8);
        assert!(accept(&lossy, None, true, false).is_err());
        assert!(accept(&lossy, None, false, true).is_ok());
    }

    #[test]
    fn a_description_names_the_settings_and_the_numbers() {
        let stored = stored(Some(REFERENCE));
        let text = describe(&stored);
        assert!(
            text.contains(&stored.profile.settings.to_string()),
            "{text}"
        );
        assert!(text.contains(REFERENCE), "{text}");
        assert!(text.contains("TUNED P95 TTFT"), "{text}");
        assert!(text.contains("TUNED REPLY"), "{text}");
    }
}
