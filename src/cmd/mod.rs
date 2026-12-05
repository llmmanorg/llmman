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

/// `raw` as the stored model a command acts on. A name the store holds is
/// that model; failing that, an ID (see [`crate::storage::oci::parse_id`])
/// is the one stored reference with that manifest digest, the way `docker`
/// falls back from a name to an ID prefix; anything else resolves as a name
/// ([`crate::shortnames::resolve`]). A store that does not exist is not
/// created by looking in it.
pub fn local_reference(raw: &str) -> anyhow::Result<String> {
    let resolved = crate::shortnames::resolve(raw);
    let Some(id) = crate::storage::oci::parse_id(raw) else {
        return Ok(resolved?);
    };
    let store_path = crate::default_store()?;
    if !store_path.join("oci-layout").exists() {
        return Ok(resolved?);
    }
    let store = crate::storage::OciStore::open(&store_path)?;
    if let Ok(name) = &resolved {
        match store.find(name) {
            Err(e) if e.is::<crate::storage::oci::NotFound>() => {}
            // Held, or a damaged store the command itself will report.
            _ => return Ok(name.clone()),
        }
    }
    match store.find_by_id(&id)? {
        Some(reference) => Ok(reference),
        None => Ok(resolved?),
    }
}
