//! `llmman launch kilo`.
//!
//! Kilo CLI is built on OpenCode and reads the same config, from variables
//! of its own, so most of this is [`super::opencode`]'s.

use std::path::PathBuf;

use super::models::ModelList;
use super::opencode::{
    find_opencode_or_fork, opencode_config, opencode_variants, run_with_config, start_name,
};
use super::{server, Thinking};

/// Kilo: a JSON config via KILO_CONFIG_CONTENT pointing at our /v1 endpoint,
/// with the model's thinking variants, its window and, for a vision model,
/// image input. The user's own config file is not changed.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_kilo(
    model: &str,
    api_key: &str,
    thinking: Option<&Thinking>,
    vision: bool,
    context_window: Option<u64>,
    max_output: Option<u32>,
    models: &ModelList,
    extra_args: &[String],
) -> anyhow::Result<()> {
    let bin = find_kilo().ok_or_else(|| super::not_installed("kilo"))?;
    let effective_model = if model.is_empty() { "default" } else { model };
    let config = opencode_config(
        &server(),
        effective_model,
        &start_name(models, effective_model),
        api_key,
        &opencode_variants(thinking),
        None,
        vision,
        context_window,
        max_output,
    );
    run_with_config(
        &bin,
        "kilo",
        &[
            ("KILO_CONFIG_CONTENT", &config),
            // A running `kilo daemon` has neither this launch's config nor its sandbox.
            ("KILO_NO_DAEMON", "1"),
        ],
        "KILO_CONFIG",
        effective_model,
        models,
        extra_args,
    )
}

/// Finds Kilo on `PATH`, then where its installers put it.
pub(super) fn find_kilo() -> Option<PathBuf> {
    find_opencode_or_fork("kilo")
}
