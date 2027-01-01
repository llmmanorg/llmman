//! Whether this daemon can run a model that is not stored yet, asked before
//! the download rather than at the load after it. It only refuses what the
//! load would refuse: when in doubt, the pull goes ahead.

use std::future::Future;
use std::time::Duration;

use anyhow::anyhow;

use super::backend::{self, GgufEngine, SafetensorsEngine};
use super::runtime::Runtime;
use super::AppState;
use crate::hf::pull::Contents;
use crate::hf::ClassifiedRef;
use crate::modelpack::ModelFormat;

/// How long to wait for an engine that is still being set up: enough to find
/// that there is none, not for its download, which the pull runs beside.
const ENGINE_WAIT: Duration = Duration::from_secs(5);

/// `Err` says why no engine here can run `model`. Nothing is checked for a
/// stored model, which its load judges.
pub(super) async fn check(
    state: &AppState,
    model: &str,
    hf_token: Option<&str>,
) -> anyhow::Result<()> {
    let on_path = |name: &str| crate::find_on_path(name).is_some();
    check_with(state, model, hf_token, crate::hf::hf_endpoint, on_path).await
}

/// [`check`] with the Hub's endpoint and the lookup on `PATH` given.
async fn check_with(
    state: &AppState,
    model: &str,
    hf_token: Option<&str>,
    endpoint: impl Fn(&str) -> String,
    on_path: impl Fn(&str) -> bool,
) -> anyhow::Result<()> {
    if super::stored(&state.0.store_path, model).is_some() {
        return Ok(());
    }
    let source = crate::hf::classify(model).await;
    // A Hub that does not answer is the pull's to report.
    let contents = match &source {
        ClassifiedRef::Hf(reference) => crate::hf::pull::contents(reference, &endpoint, hf_token)
            .await
            .unwrap_or(Contents::Other),
        _ => Contents::Other,
    };
    if contents == Contents::Safetensors {
        let Err(mut e) = check_safetensors(state, model, on_path).await else {
            return Ok(());
        };
        if let ClassifiedRef::Hf(reference) = &source {
            if let Some(gguf) = crate::hf::pull::gguf_repo(reference, &endpoint, hf_token).await {
                e = anyhow!("{e:#}. {gguf} has GGUF files: llmman run {gguf}");
            }
        }
        return Err(e);
    }
    let daemon = state.clone();
    let engine = async move { daemon.0.runtime.resolve().await };
    let Some(Err(e)) = within(ENGINE_WAIT, engine).await else {
        return Ok(());
    };
    let gguf = contents == Contents::Gguf
        || match source {
            ClassifiedRef::Other(reference) => match registry_format(reference).await {
                Some(ModelFormat::SafeTensors) => {
                    return check_safetensors(state, model, on_path).await
                }
                format => format == Some(ModelFormat::Gguf),
            },
            _ => false,
        };
    let ds4 = match backend::gguf_engine_from_env() {
        GgufEngine::Ds4 => true,
        GgufEngine::Auto => on_path("ds4-server"),
        GgufEngine::LlamaServer => false,
    };
    let safetensors = backend::use_mlx_for_safetensors() || on_path("vllm") || on_path("sglang");
    if ds4 || (!gguf && safetensors) {
        return Ok(());
    }
    let state = state.clone();
    let speech =
        tokio::task::spawn_blocking(move || state.0.runtime.cpu_container_may_run()).await?;
    if speech {
        return Ok(());
    }
    Err(e)
}

/// What `setup` comes to, `None` if it takes longer than `wait`: it goes on
/// then, for the load.
async fn within<T: Send + 'static>(
    wait: Duration,
    setup: impl Future<Output = anyhow::Result<T>> + Send + 'static,
) -> Option<anyhow::Result<T>> {
    let done = tokio::time::timeout(wait, tokio::spawn(setup)).await.ok()?;
    Some(done.unwrap_or_else(|e| Err(e.into())))
}

/// The format of a registry's model, from its manifest; `None` if unknown.
async fn registry_format(reference: String) -> Option<ModelFormat> {
    let manifest = tokio::task::spawn_blocking(move || crate::ffi::inspect_remote(&reference))
        .await
        .ok()?
        .ok()?;
    crate::modelpack::manifest_format(&serde_json::from_str(&manifest).ok()?)
}

/// `Err` if safetensors have no engine here: neither a container runtime, nor
/// mlx-lm, nor vLLM or SGLang on `PATH`, of which a setting may ask for one.
async fn check_safetensors(
    state: &AppState,
    model: &str,
    on_path: impl Fn(&str) -> bool,
) -> anyhow::Result<()> {
    let asked = backend::safetensors_engine_from_env();
    let (engine, binary) = match asked {
        SafetensorsEngine::Sglang => ("SGLang", "sglang"),
        _ => ("vLLM", "vllm"),
    };
    // The model's tuning profile may ask for SGLang.
    let sglang = asked == SafetensorsEngine::Auto && on_path("sglang");
    if backend::use_mlx_for_safetensors() || on_path(binary) || sglang {
        return Ok(());
    }
    let daemon = state.clone();
    let ociman = async move { daemon.0.runtime.ociman().await };
    match within(ENGINE_WAIT, ociman).await {
        None | Some(Ok(Some(_))) => return Ok(()),
        Some(Ok(None)) => {}
        // `auto` without llama.cpp has no container either.
        Some(Err(_)) if state.0.runtime.requested() == Runtime::Auto => {}
        Some(Err(e)) => return Err(e),
    }
    let mut message = format!(
        "{model} has no GGUF files, so it needs {engine}, and {binary} is not on the PATH of \
         llmman serve. Install {engine}"
    );
    if cfg!(target_os = "linux") {
        message.push_str(", or run llmman serve with --runtime docker");
    }
    Err(anyhow!(message))
}

#[cfg(test)]
mod tests {
    use super::super::runtime::{Lazy, Resolved};
    use super::super::test_support::test_inner;
    use super::*;
    use crate::llama_release::LlamaPin;
    use std::sync::Arc;

    /// A daemon with an empty store whose `--runtime path` finds `llama_server`.
    fn state(dir: &tempfile::TempDir, llama_server: bool) -> AppState {
        let mut inner = test_inner(dir.path().join("store"));
        let known = llama_server.then(|| Resolved::Local {
            source: Runtime::Path,
            bin: "/x/llama-server".into(),
        });
        inner.runtime = Lazy::new(Runtime::Path, LlamaPin::Latest, true, known);
        AppState(Arc::new(inner))
    }

    /// A Hub with `acme/<repo>` for each of `repos`, holding one file each.
    async fn hub(repos: &[(&str, &str)]) -> String {
        let mut routes = Vec::new();
        for (repo, file) in repos {
            let files = serde_json::json!([{"type": "file", "path": file, "size": 1}]);
            routes.push((format!("/api/models/acme/{repo}"), b"{}".to_vec()));
            routes.push((
                format!("/api/models/acme/{repo}/tree/main"),
                files.to_string().into_bytes(),
            ));
        }
        crate::hf::mock_routes(routes).await.0
    }

    /// `check` of `hf.co/acme/<repo>` with `binaries` on `PATH`: its error.
    async fn refusal(
        endpoint: &str,
        repo: &str,
        llama_server: bool,
        binaries: &[&str],
    ) -> Option<String> {
        let dir = tempfile::tempdir().unwrap();
        check_with(
            &state(&dir, llama_server),
            &format!("hf.co/acme/{repo}"),
            None,
            |_| endpoint.to_string(),
            |name| binaries.contains(&name),
        )
        .await
        .err()
        .map(|e| format!("{e:#}"))
    }

    // On macOS mlx-lm runs safetensors.
    #[cfg(not(target_os = "macos"))]
    #[tokio::test]
    async fn safetensors_without_vllm_are_refused_and_only_an_existing_gguf_is_suggested() {
        let hub = hub(&[
            ("m", "model.safetensors"),
            ("m-GGUF", "m-Q4_K_M.gguf"),
            ("lone", "model.safetensors"),
            ("empty", "model.safetensors"),
            ("empty-GGUF", "README.md"),
        ])
        .await;
        let err = refusal(&hub, "m", true, &[]).await.unwrap();
        assert!(
            err.starts_with("hf.co/acme/m has no GGUF files, so it needs vLLM"),
            "{err}"
        );
        assert!(err.ends_with("llmman run acme/m-GGUF"), "{err}");
        for repo in ["lone", "empty"] {
            let err = refusal(&hub, repo, true, &[]).await.unwrap();
            assert!(err.contains("needs vLLM"), "{err}");
            assert!(!err.contains("-GGUF"), "{err}");
        }
        // vLLM or SGLang serves it, whether or not llama.cpp works.
        for (llama_server, engine) in [(true, "vllm"), (false, "vllm"), (true, "sglang")] {
            assert_eq!(refusal(&hub, "m", llama_server, &[engine]).await, None);
        }
    }

    /// A setup that takes long is not waited for, and is not cut off either.
    #[tokio::test]
    async fn a_long_setup_goes_on_beside_the_pull() {
        let (finish, wait) = tokio::sync::oneshot::channel::<()>();
        let (done, finished) = tokio::sync::oneshot::channel();
        let setup = async move {
            wait.await?;
            let _ = done.send(());
            Ok(())
        };
        assert!(within(Duration::from_millis(10), setup).await.is_none());
        finish.send(()).unwrap();
        finished.await.unwrap();
        let failed = within(ENGINE_WAIT, async { Err::<(), _>(anyhow!("none")) }).await;
        assert_eq!(failed.unwrap().unwrap_err().to_string(), "none");
    }

    #[tokio::test]
    async fn a_gguf_is_refused_only_when_no_engine_for_it_starts() {
        if crate::find_on_path("llama-server").is_some() {
            return; // `--runtime path` would find it.
        }
        let hub = hub(&[("m-GGUF", "m-Q4_K_M.gguf")]).await;
        assert_eq!(refusal(&hub, "m-GGUF", true, &[]).await, None);
        // vLLM is no help for a GGUF.
        for binaries in [&[][..], &["vllm"]] {
            let err = refusal(&hub, "m-GGUF", false, binaries).await.unwrap();
            assert!(err.contains("no llama-server on PATH"), "{err}");
        }
        assert_eq!(refusal(&hub, "m-GGUF", false, &["ds4-server"]).await, None);
        // Unknown contents: any engine may be the one it needs, on macOS mlx-lm.
        let refused = refusal(&hub, "gone", false, &[]).await.is_some();
        assert_eq!(refused, !backend::use_mlx_for_safetensors());
        assert_eq!(refusal(&hub, "gone", false, &["vllm"]).await, None);
    }
}
