pub mod build;
pub mod config;
pub mod cp;
pub mod gpu_discover;
pub mod launch;
pub mod list;
pub mod llama_cpp_assets;
pub mod log;
pub mod login;
pub mod logout;
pub mod pair;
pub mod providers;
pub mod ps;
pub mod pull;
pub mod push;
pub mod resolve;
pub mod rm;
pub mod run;
pub mod scan;
pub mod search;
pub mod serve;
pub mod show;
pub mod stop;
pub mod tk;
pub mod transfer;
pub mod usage;
pub mod verify;

use crate::storage::oci::Named;

/// `raw` as the stored model a command acts on. A name the store holds is
/// that model; failing that, an ID (see [`crate::storage::oci::parse_id`])
/// is the one stored reference with that manifest digest, the way `docker`
/// falls back from a name to an ID prefix; anything else resolves as a name
/// ([`crate::shortnames::resolve`]). For an ID the result is pinned to its
/// digest (see [`Named::pinned`]), so the command acts on the content the ID
/// named even if the tag is pointed elsewhere meanwhile. A store that does
/// not exist is not created by looking in it.
pub fn local_reference(raw: &str) -> anyhow::Result<String> {
    Ok(local_model(raw)?.pinned())
}

/// [`local_reference`] before pinning: the name, and the digest an ID named.
/// `rm` and `cp` check the name against `LLMMAN_MODEL_DIRS`, and `launch`
/// hands the name to an agent that finds it in the daemon's model list.
pub fn local_model(raw: &str) -> anyhow::Result<Named> {
    lookup(raw, false)
}

/// [`local_model`] for `rm`: an ID is resolved only from a store read in
/// full, so a pointer that cannot be read never hides a second tag or
/// model the ID names and leaves the removal acting on the visible one.
pub fn local_model_to_remove(raw: &str) -> anyhow::Result<Named> {
    lookup(raw, true)
}

fn lookup(raw: &str, complete: bool) -> anyhow::Result<Named> {
    let resolved = crate::shortnames::resolve(raw);
    let as_name = |resolved: Result<String, _>| -> anyhow::Result<Named> {
        Ok(Named {
            name: resolved?,
            digest: None,
        })
    };
    let Some(id) = crate::storage::oci::parse_id(raw) else {
        return as_name(resolved);
    };
    // A model directory served under this name is a name too, and a name
    // wins over an ID: `rm` and `cp` refuse it, and `run` asks for it.
    if serve::mounted::MountedModels::lenient_from_env()
        .find(raw)
        .is_some()
    {
        return as_name(resolved);
    }
    let store_path = crate::default_store()?;
    if !store_path.join("oci-layout").exists() {
        return as_name(resolved);
    }
    let store = crate::storage::OciStore::open(&store_path)?;
    match store.find_name_or_id(resolved.as_deref().ok(), &id, complete)? {
        Some(named) => Ok(named),
        None => as_name(resolved),
    }
}
