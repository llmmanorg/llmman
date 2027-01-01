//! Reading what a provider says about its models.
//!
//! A hosted provider lists its models over HTTP: OpenAI-compatible ones at
//! `GET <base>/models`, Anthropic at the same path with a cursor, Bedrock at
//! two control-plane paths. This module reads the bodies and sends nothing;
//! the caller fetches within its own bounds. Reading is forgiving, since a
//! listing is a hint: `{"data": [...]}`, `{"models": [...]}` or a bare array;
//! a field of the wrong type is ignored; an entry with no usable id, or past
//! [`MAX_MODELS`], is skipped and counted; a listing with entries but none
//! usable is an error.
//!
//! ```
//! use llmman::providers::listing::{decode, openai_entry};
//!
//! let body = br#"{"data":[{"id":"llama3.2","owned_by":"acme"},{"object":"model"}]}"#;
//! let listing = decode(body, openai_entry).unwrap();
//! assert_eq!(listing.models[0].id, "llama3.2");
//! assert_eq!(listing.models[0].owner.as_deref(), Some("acme"));
//! assert_eq!(listing.skipped, 1);
//! ```

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer};
use serde_json::Value;

/// Entries read from one listing; the rest are counted as skipped.
pub const MAX_MODELS: usize = 2048;

/// The longest model id accepted, in bytes.
pub const MAX_ID_BYTES: usize = 200;

/// The longest display name or owner kept, in characters.
const MAX_LABEL_CHARS: usize = 256;

/// What a model reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Modality {
    Text,
    Image,
}

/// One model a provider listed, with whatever else the entry said.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listed {
    pub id: String,
    pub display_name: Option<String>,
    pub owner: Option<String>,
    /// Creation time, seconds since the epoch.
    pub created: Option<u64>,
    pub input: Option<BTreeSet<Modality>>,
    pub output: Option<BTreeSet<Modality>>,
    pub context_length: Option<u64>,
    pub max_output: Option<u64>,
}

/// The models a body listed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listing {
    pub models: Vec<Listed>,
    /// Entries that were unusable, or came after [`MAX_MODELS`].
    pub skipped: usize,
}

/// Why a body is no listing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalid {
    /// Not JSON.
    Json,
    /// JSON that is not a listing, or a listing with no usable entry.
    Shape,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Envelope {
    Data { data: Vec<Value> },
    Models { models: Vec<Value> },
    Array(Vec<Value>),
}

fn records(body: &[u8]) -> Result<Vec<Value>, Invalid> {
    let envelope: Envelope = serde_json::from_slice(body).map_err(|error| {
        if error.is_data() {
            Invalid::Shape
        } else {
            Invalid::Json
        }
    })?;
    Ok(match envelope {
        Envelope::Data { data } => data,
        Envelope::Models { models } => models,
        Envelope::Array(values) => values,
    })
}

/// Reads a listing body, each entry with `entry`.
pub fn decode(body: &[u8], entry: impl Fn(Value) -> Option<Listed>) -> Result<Listing, Invalid> {
    let records = records(body)?;
    let total = records.len();
    let listing = collect(records, entry);
    if total > 0 && listing.models.is_empty() {
        return Err(Invalid::Shape);
    }
    Ok(listing)
}

/// The usable entries of `records`, up to [`MAX_MODELS`]; the rest are counted.
fn collect(records: Vec<Value>, entry: impl Fn(Value) -> Option<Listed>) -> Listing {
    let mut listing = Listing::default();
    for value in records {
        let model = (listing.models.len() < MAX_MODELS).then(|| entry(value));
        match model.flatten() {
            Some(model) => listing.models.push(model),
            None => listing.skipped += 1,
        }
    }
    listing
}

#[derive(Deserialize)]
struct OpenAiModel {
    #[serde(default, deserialize_with = "optional_string")]
    id: Option<String>,
    #[serde(default, deserialize_with = "optional_string")]
    name: Option<String>,
    #[serde(default, deserialize_with = "optional_string")]
    display_name: Option<String>,
    #[serde(default, rename = "displayName", deserialize_with = "optional_string")]
    display_name_camel: Option<String>,
    #[serde(default, deserialize_with = "optional_string")]
    owned_by: Option<String>,
    #[serde(default, deserialize_with = "optional_string")]
    owner: Option<String>,
    #[serde(default, deserialize_with = "optional_u64")]
    created: Option<u64>,
}

#[derive(Deserialize)]
struct LimitsModel {
    #[serde(flatten)]
    common: OpenAiModel,
    #[serde(default, deserialize_with = "optional_string_array")]
    input_modalities: Option<Vec<String>>,
    #[serde(default, deserialize_with = "optional_string_array")]
    output_modalities: Option<Vec<String>>,
    #[serde(default, deserialize_with = "optional_u64")]
    context_length: Option<u64>,
    #[serde(default, deserialize_with = "optional_u64")]
    max_output_tokens: Option<u64>,
    #[serde(default)]
    architecture: Value,
    #[serde(default)]
    top_provider: Value,
}

/// `value` trimmed and cut to [`MAX_LABEL_CHARS`]; `None` when empty or
/// `excluded` (a display name that only repeats the id).
fn label(value: Option<String>, excluded: &str) -> Option<String> {
    value
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty() && value != excluded)
        .map(|value| value.chars().take(MAX_LABEL_CHARS).collect())
}

fn common(model: OpenAiModel) -> Option<Listed> {
    let id = model.id.or_else(|| model.name.clone())?.trim().to_owned();
    if id.is_empty() || id.len() > MAX_ID_BYTES {
        return None;
    }
    Some(Listed {
        display_name: label(
            model
                .display_name
                .or(model.display_name_camel)
                .or(model.name),
            &id,
        ),
        owner: label(model.owned_by.or(model.owner), ""),
        created: model.created,
        id,
        ..Listed::default()
    })
}

/// An OpenAI model entry: `id` (or `name`), a display name, an owner and a
/// creation time.
pub fn openai_entry(value: Value) -> Option<Listed> {
    serde_json::from_value::<OpenAiModel>(value)
        .ok()
        .and_then(common)
}

/// An OpenAI model entry that also states `input_modalities`,
/// `output_modalities`, `context_length` and `max_output_tokens`, as Baseten's
/// does, or puts them where OpenRouter does, as Docker's does: the modalities
/// under `architecture`, the output limit in `top_provider` as
/// `max_completion_tokens`. A zero limit is no limit.
pub fn limits_entry(value: Value) -> Option<Listed> {
    let model = serde_json::from_value::<LimitsModel>(value).ok()?;
    let mut listed = common(model.common)?;
    let nested = |key: &str| optional_string_array(model.architecture.get(key)?).ok()?;
    listed.input = model
        .input_modalities
        .or_else(|| nested("input_modalities"))
        .map(|values| modalities(&values, false));
    listed.output = model
        .output_modalities
        .or_else(|| nested("output_modalities"))
        .map(|values| modalities(&values, false));
    listed.context_length = model.context_length.filter(|value| *value > 0);
    listed.max_output = model
        .max_output_tokens
        .or_else(|| model.top_provider.get("max_completion_tokens")?.as_u64())
        .filter(|value| *value > 0);
    Some(listed)
}

/// The modalities named in `values`: `text` and `image`, spelled in lower
/// case, or in upper case when `upper`. Others are not modelled.
fn modalities(values: &[String], upper: bool) -> BTreeSet<Modality> {
    values
        .iter()
        .filter_map(|value| match (upper, value.as_str()) {
            (false, "text") | (true, "TEXT") => Some(Modality::Text),
            (false, "image") | (true, "IMAGE") => Some(Modality::Image),
            _ => None,
        })
        .collect()
}

fn optional_string<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    Ok(Option::<Value>::deserialize(deserializer)?
        .and_then(|value| value.as_str().map(str::to_owned)))
}

fn optional_u64<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<u64>, D::Error> {
    Ok(Option::<Value>::deserialize(deserializer)?.and_then(|value| value.as_u64()))
}

fn optional_string_array<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error> {
    Ok(Option::<Value>::deserialize(deserializer)?
        .and_then(|value| value.as_array().cloned())
        .map(|values| {
            values
                .into_iter()
                .filter_map(|value| value.as_str().map(str::to_owned))
                .collect()
        }))
}

/// One page of a listing, and the cursor of the next.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Page {
    pub models: Vec<Listed>,
    pub skipped: usize,
    /// What to ask for next; `None` on the last page.
    pub next: Option<String>,
}

/// A page of Anthropic's listing (`GET /v1/models`): OpenAI model entries,
/// and `last_id` as the `after_id` of the next page while `has_more`.
pub fn anthropic_page(body: &[u8]) -> Result<Page, Invalid> {
    #[derive(Deserialize)]
    struct Cursor {
        #[serde(default)]
        has_more: bool,
        last_id: Option<String>,
    }
    let listing = decode(body, openai_entry)?;
    let cursor: Cursor = serde_json::from_slice(body).map_err(|_| Invalid::Shape)?;
    Ok(Page {
        models: listing.models,
        skipped: listing.skipped,
        next: cursor.last_id.filter(|_| cursor.has_more),
    })
}

/// Amazon Bedrock's control plane lists inference profiles, the ids a
/// request names, and foundation models, with their modalities.
pub mod bedrock {
    use super::*;

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct ProfilePage {
        #[serde(default)]
        inference_profile_summaries: Vec<Value>,
        next_token: Option<String>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FoundationPage {
        #[serde(default)]
        model_summaries: Vec<Value>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct InferenceProfile {
        inference_profile_id: String,
        inference_profile_name: Option<String>,
        status: Option<String>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FoundationModel {
        model_id: String,
        model_name: Option<String>,
        provider_name: Option<String>,
        input_modalities: Option<Vec<String>>,
        output_modalities: Option<Vec<String>>,
    }

    fn usable(id: &str) -> bool {
        !id.is_empty() && id.len() <= MAX_ID_BYTES && id.trim() == id
    }

    fn entry(value: Value) -> Option<Listed> {
        if let Ok(profile) = serde_json::from_value::<InferenceProfile>(value.clone()) {
            if profile
                .status
                .as_deref()
                .is_some_and(|status| status != "ACTIVE")
                || !usable(&profile.inference_profile_id)
            {
                return None;
            }
            return Some(Listed {
                id: profile.inference_profile_id,
                display_name: profile.inference_profile_name,
                ..Listed::default()
            });
        }
        let model = serde_json::from_value::<FoundationModel>(value).ok()?;
        usable(&model.model_id).then(|| Listed {
            id: model.model_id,
            display_name: model.model_name,
            owner: model.provider_name,
            input: model
                .input_modalities
                .as_deref()
                .map(|values| modalities(values, true)),
            output: model
                .output_modalities
                .as_deref()
                .map(|values| modalities(values, true)),
            ..Listed::default()
        })
    }

    fn read(values: Vec<Value>, next: Option<String>) -> Page {
        let Listing { models, skipped } = collect(values, entry);
        Page {
            models,
            skipped,
            next,
        }
    }

    /// A page of `GET /inference-profiles`: only active profiles, and
    /// `nextToken` as the `nextToken` of the next page.
    pub fn profiles(body: &[u8]) -> Result<Page, Invalid> {
        let page: ProfilePage = serde_json::from_slice(body).map_err(|_| Invalid::Shape)?;
        Ok(read(page.inference_profile_summaries, page.next_token))
    }

    /// `GET /foundation-models`, which is not paged.
    pub fn foundation_models(body: &[u8]) -> Result<Page, Invalid> {
        let page: FoundationPage = serde_json::from_slice(body).map_err(|_| Invalid::Shape)?;
        Ok(read(page.model_summaries, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn openai(body: &[u8]) -> Result<Listing, Invalid> {
        decode(body, openai_entry)
    }

    #[test]
    fn reads_every_envelope() {
        let data = openai(
            br#"{"data":[{"id":"unreviewed-model"},{"id":"gemma4:31b","owned_by":"ollama"}]}"#,
        )
        .unwrap();
        assert_eq!(data.models[1].id, "gemma4:31b");
        assert_eq!(data.models[1].owner.as_deref(), Some("ollama"));
        let models = openai(br#"{"models":[{"name":"named","displayName":"Named"}]}"#).unwrap();
        assert_eq!(models.models[0].id, "named");
        assert_eq!(models.models[0].display_name.as_deref(), Some("Named"));
        assert_eq!(openai(br#"[{"id":"bare"}]"#).unwrap().models[0].id, "bare");
    }

    #[test]
    fn skips_unusable_entries_and_rejects_a_listing_of_nothing_else() {
        let mixed = br#"{"data":[{"id":"llama3.2"},{"id":""},{"object":"model"},42,{"id":"embedding-model","digest":7}]}"#;
        let listing = openai(mixed).unwrap();
        let ids: Vec<_> = listing.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["llama3.2", "embedding-model"]);
        assert_eq!(listing.skipped, 3);
        assert_eq!(
            openai(br#"{"data":[{"id":""},{"object":"model"},42]}"#),
            Err(Invalid::Shape)
        );
        assert_eq!(openai(br#"{"data":[]}"#).unwrap(), Listing::default());
        assert_eq!(openai(b"not json"), Err(Invalid::Json));
        assert_eq!(openai(br#"{"other":1}"#), Err(Invalid::Shape));
        let long = format!(
            r#"{{"data":[{{"id":"{}"}},{{"id":"ok"}}]}}"#,
            "x".repeat(MAX_ID_BYTES + 1)
        );
        assert_eq!(openai(long.as_bytes()).unwrap().skipped, 1);
    }

    #[test]
    fn entries_past_the_bound_are_skipped() {
        let entries: Vec<String> = (0..MAX_MODELS + 3)
            .map(|n| format!(r#"{{"id":"m{n}"}}"#))
            .collect();
        let body = format!(r#"{{"data":[{}]}}"#, entries.join(","));
        let listing = openai(body.as_bytes()).unwrap();
        assert_eq!((listing.models.len(), listing.skipped), (MAX_MODELS, 3));
    }

    #[test]
    fn a_display_name_that_repeats_the_id_is_dropped_and_labels_are_bounded() {
        let long = "n".repeat(MAX_LABEL_CHARS + 10);
        let body = format!(
            r#"{{"data":[{{"id":"a","name":"a","owned_by":" acme "}},{{"id":"b","display_name":"{long}"}}]}}"#
        );
        let listing = openai(body.as_bytes()).unwrap();
        assert_eq!(listing.models[0].display_name, None);
        assert_eq!(listing.models[0].owner.as_deref(), Some("acme"));
        assert_eq!(
            listing.models[1]
                .display_name
                .as_deref()
                .map(|n| n.chars().count()),
            Some(MAX_LABEL_CHARS)
        );
    }

    const LIMITS: &[u8] = br#"{"data":[{"id":"openai/gpt-oss-120b","input_modalities":["text","image"],"output_modalities":["text"],"context_length":131072,"max_output_tokens":8192,"ignored_capability":"admin"}]}"#;

    #[test]
    fn limits_entries_carry_modalities_and_limits() {
        let listing = decode(LIMITS, limits_entry).unwrap();
        assert_eq!(listing.skipped, 0);
        let model = &listing.models[0];
        assert_eq!(model.id, "openai/gpt-oss-120b");
        assert_eq!(model.input, Some([Modality::Text, Modality::Image].into()));
        assert_eq!(model.output, Some([Modality::Text].into()));
        assert_eq!(
            (model.context_length, model.max_output),
            (Some(131_072), Some(8192))
        );
        let nested = br#"{"data":[{"id":"zai-org/glm-5.3","architecture":{"input_modalities":["text","image"]},"context_length":1048576,"top_provider":{"max_completion_tokens":262144}}]}"#;
        let model = &decode(nested, limits_entry).unwrap().models[0];
        assert_eq!(model.input, Some([Modality::Text, Modality::Image].into()));
        assert_eq!(
            (model.context_length, model.max_output),
            (Some(1_048_576), Some(262_144))
        );
        let zero = br#"{"data":[{"id":"m","context_length":0,"max_output_tokens":0}]}"#;
        let model = &decode(zero, limits_entry).unwrap().models[0];
        assert_eq!((model.context_length, model.max_output), (None, None));
    }

    #[test]
    fn openai_entries_ignore_the_limits_fields() {
        let body = br#"{"data":[{"id":"gpt-5","input_modalities":["image"],"output_modalities":[],"context_length":1}]}"#;
        let model = &openai(body).unwrap().models[0];
        assert_eq!(
            (
                model.input.as_ref(),
                model.output.as_ref(),
                model.context_length
            ),
            (None, None, None)
        );
    }

    #[test]
    fn anthropic_pages_name_the_next_cursor() {
        let first = anthropic_page(
            br#"{"data":[{"type":"model","id":"claude-a","display_name":"Claude A","created_at":"2026-01-01T00:00:00Z"}],"has_more":true,"last_id":"claude-a"}"#,
        )
        .unwrap();
        assert_eq!(first.models[0].display_name.as_deref(), Some("Claude A"));
        assert_eq!(first.next.as_deref(), Some("claude-a"));
        let last = anthropic_page(
            br#"{"data":[{"id":"claude-b"}],"has_more":false,"last_id":"claude-b"}"#,
        )
        .unwrap();
        assert_eq!(last.next, None);
        assert_eq!(anthropic_page(b"[]"), Err(Invalid::Shape));
        assert_eq!(anthropic_page(b"nope"), Err(Invalid::Json));
    }

    #[test]
    fn bedrock_profiles_are_active_ones_and_models_state_modalities() {
        let page = bedrock::profiles(
            br#"{"inferenceProfileSummaries":[
                {"inferenceProfileId":"us.anthropic.claude-a","inferenceProfileName":"Claude A","status":"ACTIVE"},
                {"inferenceProfileId":"us.old","status":"RETIRED"},
                {"inferenceProfileId":" padded "},
                {"other":1}],"nextToken":"t2"}"#,
        )
        .unwrap();
        assert_eq!(page.next.as_deref(), Some("t2"));
        assert_eq!(page.skipped, 3);
        assert_eq!(page.models.len(), 1);
        assert_eq!(page.models[0].id, "us.anthropic.claude-a");
        assert_eq!(page.models[0].display_name.as_deref(), Some("Claude A"));
        let models = bedrock::foundation_models(
            br#"{"modelSummaries":[{"modelId":"amazon.nova","modelName":"Nova","providerName":"Amazon","inputModalities":["TEXT","IMAGE","SPEECH"],"outputModalities":["TEXT"]}]}"#,
        )
        .unwrap();
        let nova = &models.models[0];
        assert_eq!(nova.owner.as_deref(), Some("Amazon"));
        assert_eq!(nova.input, Some([Modality::Text, Modality::Image].into()));
        assert_eq!(nova.output, Some([Modality::Text].into()));
        assert_eq!(models.next, None);
        assert_eq!(bedrock::profiles(b"[]"), Err(Invalid::Shape));
    }
}
