pub mod build;
pub mod completion;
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
pub mod man;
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

/// The Docker AI Models id that `raw` stands for, said on stderr: `glm-5.3` is
/// `zai-org/glm-5.3` there. Only for a plain name of a model that is not
/// stored, and only with a Docker login the daemon may spend. Starts the
/// daemon, unless the model is stored here.
pub fn docker_hosted(raw: &str) -> anyhow::Result<Option<String>> {
    use crate::{daemon, providers, shortnames};

    let Some(name) = shortnames::plain_name(raw) else {
        return Ok(None);
    };
    let local = local_model(raw)?;
    if stored_here(&local) {
        return Ok(None);
    }
    daemon::ensure_server("")?;
    if daemon::server_is_foreign()
        || !daemon::connects_securely()
        || daemon::show(&local)?.is_some()
    {
        return Ok(None);
    }
    // A daemon that predates the provider does not know it.
    let Ok(docker) = daemon::provider(providers::DOCKER, None) else {
        return Ok(None);
    };
    if !docker.key_usable {
        return Ok(None);
    }
    let id = hosted_as(name, &docker.models).map(str::to_string);
    if let Some(id) = &id {
        eprintln!(
            "[llmman] {name}: using {id} from {}; `llmman pull {name}` gets a local copy",
            docker.name
        );
    }
    Ok(id)
}

/// Whether this machine's store holds `reference`. Looking never creates it.
fn stored_here(reference: &str) -> bool {
    crate::default_store().is_ok_and(|path| {
        path.join("oci-layout").exists()
            && crate::storage::OciStore::open(&path)
                .is_ok_and(|store| store.find(reference).is_ok())
    })
}

/// The one chat model in `models` whose id, without its publisher, is `name`;
/// without one, the newest that is `name`, "-" and a release date.
fn hosted_as<'a>(name: &str, models: &'a [crate::daemon::ProviderModel]) -> Option<&'a str> {
    let (mut exact, mut dated) = (Vec::new(), Vec::new());
    for m in models.iter().filter(|m| m.answers_chat()) {
        let (publisher, model) = m.id.rsplit_once('/').unwrap_or(("", &m.id));
        if model.eq_ignore_ascii_case(name) {
            exact.push(m.id.as_str());
        } else if let Some((_, digits)) = model
            .rsplit_once('-')
            .filter(|(base, _)| base.eq_ignore_ascii_case(name))
        {
            let Some(date) = release_date(digits) else {
                continue;
            };
            // MMDD wraps at new year, so only the listing can order it.
            let age = match digits.len() {
                4 => m.created.filter(|&created| created > 0),
                _ => Some(date.into()),
            };
            dated.push(((publisher, digits.len()), age, m.id.as_str()));
        }
    }
    match (&exact[..], &dated[..]) {
        ([only], _) | ([], [(.., only)]) => Some(only),
        ([], [(kind, ..), ..]) if dated.iter().all(|(k, age, _)| k == kind && age.is_some()) => {
            let newest = dated.iter().map(|(_, age, _)| age).max()?;
            let mut newest = dated.iter().filter(|(_, age, _)| age == newest);
            let (.., only) = newest.next()?;
            newest.next().is_none().then_some(only)
        }
        _ => None,
    }
}

/// `digits` as YYYYMMDD when it is a valid MMDD, YYMMDD or YYYYMMDD date. An
/// MMDD gets the year 2000, a leap year.
fn release_date(digits: &str) -> Option<u32> {
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let date = match digits.len() {
        4 | 6 => 20_000_000 + digits.parse::<u32>().ok()?,
        8 => digits.parse().ok()?,
        _ => return None,
    };
    let year = i32::try_from(date / 10_000).ok()?;
    chrono::NaiveDate::from_ymd_opt(year, date / 100 % 100, date % 100).map(|_| date)
}

/// Where to look after a mistyped name, for [`with_not_found_hint`].
pub const LIST_HINT: &str = "`llmman list` shows the models you have.";

/// `err` with what to try next when it is the store's
/// [`NotFound`](crate::storage::oci::NotFound): the closest stored names and
/// the commands in `next`. Any other error is returned as it is.
pub fn with_not_found_hint(
    err: anyhow::Error,
    store: &crate::storage::OciStore,
    next: &str,
) -> anyhow::Error {
    let Some(crate::storage::oci::NotFound(name)) = err.downcast_ref() else {
        return err;
    };
    let stored = store.ref_names();
    let close = closest_names(name, stored.iter().map(String::as_str));
    let hint = if close.is_empty() {
        String::new()
    } else {
        format!("\nDid you mean {}?", close.join(", "))
    };
    anyhow::anyhow!("{err}{hint}\n{next}")
}

/// The at most three `stored` references `name` is most likely a slip for.
/// Only the model's own name has to be close, allowing about one edit per
/// three characters as provider suggestions do: a registry or a tag in common
/// says nothing about the model, and a differing one should not hide it. Among
/// equally close names, the closest whole reference comes first.
fn closest_names<'a>(name: &str, stored: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    use crate::providers::edit_distance;
    fn model(reference: &str) -> &str {
        // A path or URI has no tag, and may end in a slash.
        let repo = if crate::storage::oci::is_opaque(reference) {
            reference.trim_end_matches('/')
        } else {
            crate::storage::repo_name(reference)
        };
        repo.rsplit('/').next().unwrap_or(repo)
    }
    let name = name.to_ascii_lowercase();
    let mut ranked: Vec<(usize, usize, &str)> = stored
        .filter_map(|reference| {
            let known = reference.to_ascii_lowercase();
            let (a, b) = (model(&name), model(&known));
            let distance = edit_distance(a, b);
            (distance * 3 <= a.chars().count().max(b.chars().count()))
                .then(|| (distance, edit_distance(&name, &known), reference))
        })
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().take(3).map(|(.., r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{oci::NotFound, OciStore};

    /// The message for `name` in a store holding `stored`.
    fn hint(name: &str, stored: &[&str]) -> String {
        let dir = tempfile::tempdir().unwrap();
        let context = dir.path().join("context");
        std::fs::create_dir_all(&context).unwrap();
        std::fs::write(
            context.join("model.gguf"),
            crate::gguf::test_gguf_bytes_with(&[]),
        )
        .unwrap();
        let store = OciStore::open(dir.path().join("store")).unwrap();
        for reference in stored {
            store
                .build(&context, reference, &Default::default(), true)
                .unwrap();
        }
        with_not_found_hint(store.find(name).unwrap_err(), &store, LIST_HINT).to_string()
    }

    #[test]
    fn a_name_is_hosted_when_one_chat_model_has_it() {
        let models: Vec<crate::daemon::ProviderModel> = serde_json::from_value(serde_json::json!([
            { "id": "zai-org/glm-5.3", "chat": true },
            { "id": "zai-org/glm-5.3-flash", "chat": true },
            { "id": "a/twin", "chat": true },
            { "id": "b/twin", "chat": true },
            { "id": "a/embedder", "chat": false },
        ]))
        .unwrap();
        for (name, id) in [
            ("glm-5.3", Some("zai-org/glm-5.3")),
            ("GLM-5.3-Flash", Some("zai-org/glm-5.3-flash")),
            ("glm", None),
            ("twin", None),
            ("embedder", None),
        ] {
            assert_eq!(hosted_as(name, &models), id, "{name}");
        }
    }

    #[test]
    fn a_name_is_hosted_when_a_dated_chat_model_has_it() {
        // Each model's id and the listing's `created`.
        type Listed<'a> = &'a [(&'a str, Option<u64>)];
        let cases: &[(Listed, Option<&str>)] = &[
            (&[("a/m-1017", None)], Some("a/m-1017")),
            (&[("a/M-0229", None)], Some("a/M-0229")),
            (&[("a/m-261017", None)], Some("a/m-261017")),
            (&[("a/m-20261017", None)], Some("a/m-20261017")),
            // An exact match wins, and two of them are not settled by a date.
            (&[("a/m-1017", None), ("b/m", None)], Some("b/m")),
            (&[("a/m", None), ("b/m", None), ("a/m-1017", None)], None),
            // Another suffix, or no date.
            (&[("a/m-27b", None)], None),
            (&[("a/m-flash", None)], None),
            (&[("a/m-1m", None)], None),
            (&[("a/m-flash-1017", None)], None),
            (&[("a/m1017", None)], None),
            (&[("a/m-", None)], None),
            (&[("a/m-+101", None)], None),
            (&[("a/m-1317", None)], None),
            (&[("a/m-0230", None)], None),
            (&[("a/m-250229", None)], None),
            (&[("a/m-20261301", None)], None),
            (&[("a/m-2026101", None)], None),
            // Several: one publisher, one format.
            (&[("a/m-1017", None), ("b/m-1017", None)], None),
            (&[("a/m-261017", None), ("a/m-20261018", None)], None),
            (
                &[("a/m-251214", None), ("a/m-260105", None)],
                Some("a/m-260105"),
            ),
            (
                &[("a/m-20260105", None), ("a/m-20251214", None)],
                Some("a/m-20260105"),
            ),
            // MMDD is ordered by `created` alone.
            (&[("a/m-0105", None), ("a/m-1214", None)], None),
            (&[("a/m-0105", Some(2)), ("a/m-1214", None)], None),
            (&[("a/m-0105", Some(2)), ("a/m-1214", Some(0))], None),
            (&[("a/m-0105", Some(2)), ("a/m-1214", Some(2))], None),
            (
                &[("a/m-0105", Some(2)), ("a/m-1214", Some(1))],
                Some("a/m-0105"),
            ),
        ];
        for (listed, id) in cases {
            let models: Vec<crate::daemon::ProviderModel> = listed
                .iter()
                .map(|(id, created)| {
                    serde_json::from_value(serde_json::json!({
                        "id": id, "chat": true, "created": created,
                    }))
                    .unwrap()
                })
                .collect();
            assert_eq!(hosted_as("m", &models), *id, "{listed:?}");
        }
        let embedder = serde_json::json!([{ "id": "a/m-1017", "chat": false }]);
        assert_eq!(
            hosted_as("m", &serde_json::from_value::<Vec<_>>(embedder).unwrap()),
            None
        );
    }

    #[test]
    fn a_missing_model_is_answered_with_the_closest_stored_names() {
        let qwen = "docker.io/ai/qwen3:latest";
        let hf = "hf.co/unsloth/Qwen3-8B-GGUF:latest";
        let stored = [qwen, hf, "docker.io/ai/gemma4:latest"];
        for (typed, meant) in [
            // A slip in the tag, the name, and the registry or owner.
            ("docker.io/ai/qwen3:lates", qwen),
            ("docker.io/ai/qwn3:latest", qwen),
            ("hf.co/unslot/Qwen3-8B-GGUF:latest", hf),
            ("docker.io/ai/qwen3-8b-gguf", hf),
            ("docker.io/ai/qwen3@sha256:aaaa", qwen),
        ] {
            assert_eq!(
                hint(typed, &stored),
                format!("image not found: {typed}\nDid you mean {meant}?\n{LIST_HINT}")
            );
        }
    }

    #[test]
    fn a_missing_model_with_no_close_name_is_answered_without_one() {
        // The registry, owner and tag in common do not make a name close.
        for stored in [&["docker.io/ai/gemma4:latest"][..], &[]] {
            assert_eq!(
                hint("docker.io/ai/phi4:latest", stored),
                format!("image not found: docker.io/ai/phi4:latest\n{LIST_HINT}")
            );
        }
    }

    #[test]
    fn at_most_three_names_are_suggested_closest_first() {
        // Not in order of closeness; `a/qwen3:v3456` is close too, but fourth.
        let stored = ["a/qwen3:v3456", "a/qwen3:v345", "a/qwen3:v3", "a/qwen3:v12"];
        assert_eq!(
            closest_names("a/qwen3:v1", stored.into_iter()),
            ["a/qwen3:v12", "a/qwen3:v3", "a/qwen3:v345"]
        );
    }

    #[test]
    fn closeness_counts_characters_not_bytes() {
        // Two edits apart: too many for two characters, though not for the
        // six bytes they take.
        assert!(closest_names("a/模型", ["a/qw"].into_iter()).is_empty());
    }

    #[test]
    fn a_path_or_uri_is_compared_by_its_last_component() {
        let stored = [
            "s3://bucket/models/gemma4/",
            "s3://bucket/models/phi4-mini:v2",
            "/models/gemma4/",
        ];
        let close = |name| closest_names(name, stored.into_iter());
        // The empty text after a trailing slash is not a name in common.
        assert!(close("s3://bucket/models/phi4/").is_empty());
        assert!(close("/models/phi4/").is_empty());
        // Nor is what follows a `:` a tag.
        assert!(close("s3://bucket/models/phi4-mini:experimental").is_empty());
        assert_eq!(close("s3://bucket/models/gema4/"), [stored[0], stored[2]]);
        assert_eq!(close("/models/gema4"), [stored[2], stored[0]]);
    }

    #[test]
    fn only_a_missing_model_gets_a_hint() {
        let dir = tempfile::tempdir().unwrap();
        let store = OciStore::open(dir.path()).unwrap();
        let other = with_not_found_hint(anyhow::anyhow!("disk full"), &store, LIST_HINT);
        assert_eq!(other.to_string(), "disk full");
        let missing = with_not_found_hint(NotFound("m".into()).into(), &store, LIST_HINT);
        assert_ne!(missing.to_string(), "image not found: m");
    }
}
