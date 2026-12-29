pub mod build;
pub mod config;
pub mod cp;
pub mod gpu_discover;
pub mod hf_token;
#[cfg(feature = "hub")]
pub mod hub;
pub mod k8s;
pub mod launch;
pub mod list;
pub mod llama_cpp_assets;
pub mod log;
pub mod login;
pub mod logout;
pub mod pair;
pub mod profile;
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
pub mod sshxfer;
pub mod stop;
pub mod tk;
pub mod transfer;
pub mod tune;
pub mod usage;
pub mod verify;

/// `raw` as the stored model a command acts on: a name the store holds, else
/// the one stored tag an ID names (see [`crate::storage::OciStore::find_by_id`]),
/// else `raw` resolved as a name. Looking never creates the store.
pub fn local_model(raw: &str) -> anyhow::Result<String> {
    let name = local_model_with(raw, &crate::default_store)?;
    crate::sources::torrent::reference::remember_typed(raw, &name);
    Ok(name)
}

/// [`local_model`] against the store `store_path` names, which is only asked
/// for when `raw` could be an ID (so a plain name never creates a store).
pub fn local_model_with(
    raw: &str,
    store_path: &dyn Fn() -> anyhow::Result<std::path::PathBuf>,
) -> anyhow::Result<String> {
    let resolved = crate::shortnames::resolve(raw);
    let Some(id) = crate::storage::oci::parse_id(raw) else {
        return Ok(resolved?);
    };
    let store_path = store_path()?;
    if !store_path.join("oci-layout").exists() {
        return Ok(resolved?);
    }
    let store = crate::storage::OciStore::open(&store_path)?;
    if let Ok(name) = &resolved {
        match store.find(name) {
            Ok(_) => return Ok(name.clone()),
            Err(e) if e.is::<crate::storage::oci::NotFound>() => {}
            Err(e) => return Err(e),
        }
    }
    match store.find_by_id(&id)? {
        Some(name) => Ok(name),
        None => Ok(resolved?),
    }
}
