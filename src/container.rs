//! Runs `llama-server` (or, for a safetensors model, `vllm serve`) inside
//! a container (Linux only, via `--runtime docker|podman`, and the first
//! thing the default `--runtime auto` tries) instead of as a local
//! process, auto-selecting the matching
//! `ghcr.io/ggml-org/llama.cpp:server-<backend>` image for whatever GPU
//! acceleration the host actually has — see
//! <https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md> for
//! the full image list and their `docker run` flags, which
//! [`GpuBackend::engine_args`] mirrors for the subset detected here. The
//! same host probe picks the vLLM image (`vllm/vllm-openai`,
//! `vllm/vllm-openai-rocm` or `vllm/vllm-openai-cpu`, per architecture) —
//! see [`VllmBackend`] — and SGLang's `lmsysorg/sglang` ([`VllmBackend::sglang_image_ref`]).
//!
//! This is the same problem ggml's own dynamic backend loading
//! (`GGML_BACKEND_DL=ON`, `ggml_backend_load_all` in
//! `ggml/src/ggml-backend-reg.cpp`) solves for shared libraries — given
//! several installed backend libraries, pick the best one for this
//! machine at runtime — except there's no shared library to load and
//! score here, just one container image to run, so detection below is a
//! fixed container-image priority order (CUDA > ROCm > Vulkan > CPU) rather than a
//! numeric score.
//!
//! Host GPU detection itself (the real CUDA Driver/HIP runtime/OpenCL/Vulkan API
//! probing) is entirely [`crate::hostgpu::detect`]'s job, shared with the
//! local (non-container) `llama-server` binary path in
//! `crate::llama_release` — this module only adds the mapping from that
//! one shared [`HostGpu`] result to *which container image and
//! `--device`/`--gpus` flags* to run, which `crate::hostgpu` has no
//! reason to know about.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::ValueEnum;

use crate::cmd::serve::llama_log;
use crate::hostgpu::{self, HostGpu};
use crate::llama_release::LlamaPin;

pub(crate) mod identity;

/// Container engine to run the picked image with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "lower")]
pub enum ContainerManager {
    Docker,
    Podman,
}

impl ContainerManager {
    pub fn binary(self) -> &'static str {
        match self {
            ContainerManager::Docker => "docker",
            ContainerManager::Podman => "podman",
        }
    }

    /// Whether `--runtime auto` should try this engine: its CLI is on
    /// `PATH`, `<cli> info` answers within [`PROBE_TIMEOUT`] (a wedged
    /// daemon socket can hang it), and when [`GpuBackend::engine_args`]
    /// will pass `--gpus`, the NVIDIA Container Toolkit is present. `Err`
    /// says why not, for the log. An explicit `--runtime docker|podman`
    /// skips this and lets the engine report its own errors.
    pub fn probe(self) -> Result<()> {
        self.probe_with(true)
    }

    /// [`probe`](Self::probe) for a worker that runs the CPU image
    /// ([`SPEECH_BACKEND`]) and passes no GPU through: the toolkit is not
    /// required, so a host whose GPU probe skipped containers for
    /// llama-server can still run that worker in one.
    pub fn probe_cpu_only(self) -> Result<()> {
        self.probe_with(false)
    }

    fn probe_with(self, require_gpu_toolkit: bool) -> Result<()> {
        let cli = self.binary();
        if crate::find_on_path(cli).is_none() {
            anyhow::bail!("{cli} is not on PATH");
        }
        info_probe(cli, PROBE_TIMEOUT)?;
        let wants_gpus = detect_backend().engine_args().iter().any(|a| a == "--gpus");
        gpu_gate(require_gpu_toolkit, wants_gpus, cli, || {
            nvidia_toolkit_present(self)
        })
    }
}

/// Runs `<cli> info`, draining stderr while it runs so a full pipe cannot
/// block it, and reading what was captured once it exits. A process it
/// left running cannot hold the probe open past the grace period.
fn info_probe(cli: &str, timeout: Duration) -> Result<()> {
    let mut cmd = std::process::Command::new(cli);
    cmd.arg("info")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    let mut child = crate::childproc::spawn(&mut cmd).with_context(|| format!("run {cli} info"))?;
    // Start reading before waiting: a CLI that fills stderr must not block.
    let stderr = child.stderr.take().map(crate::tk::Reader::spawn);
    let status =
        wait_with_timeout(&mut child, timeout).with_context(|| format!("run {cli} info"))?;
    let Some(status) = status else {
        bail!("{cli} info did not answer within {timeout:?}");
    };
    if status.success() {
        return Ok(());
    }
    let deadline = Instant::now() + crate::tk::PIPE_GRACE;
    let (stderr, _) = stderr.map_or_else(|| (String::new(), true), |r| r.finish(deadline));
    bail!("{}", info_failure(cli, &stderr))
}

/// The toolkit rule of [`ContainerManager::probe`]: when the detected
/// backend wants `--gpus` and the run would need it, the NVIDIA Container
/// Toolkit must be present. A CPU-only run (`require_gpu_toolkit` false)
/// passes whatever the host has; `toolkit_present` is only consulted when
/// the rule applies.
fn gpu_gate(
    require_gpu_toolkit: bool,
    wants_gpus: bool,
    cli: &str,
    toolkit_present: impl FnOnce() -> bool,
) -> Result<()> {
    if require_gpu_toolkit && wants_gpus && !toolkit_present() {
        anyhow::bail!(
            "an NVIDIA GPU was detected but no NVIDIA Container Toolkit for {cli} \
             (`{cli} run --gpus all` would fail); install it: \
             https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
        );
    }
    Ok(())
}

/// Pick the most useful line from a failed container CLI's stderr (permission
/// denied first, then an `error`-prefixed line, then the first non-empty
/// line), and report whether it was a permission error.
fn stderr_detail(stderr: &str) -> (Option<&str>, bool) {
    let mut lines = stderr.lines().map(str::trim);
    let denied = lines
        .clone()
        .find(|line| line.to_ascii_lowercase().contains("permission denied"));
    let detail = denied
        .or_else(|| lines.clone().find(|line| starts_with_error(line)))
        .or_else(|| lines.find(|line| !line.is_empty()));
    (detail, denied.is_some())
}

fn append_docker_group_hint(message: &mut String, cli: &str, denied: bool) {
    if denied && cli == "docker" {
        message.push_str(
            "; you may need to join the docker group (see \
             https://docs.docker.com/engine/install/linux-postinstall/)",
        );
    }
}

/// The message for a failed `<cli> info` probe: include the useful stderr
/// line and point Docker's permission error at the docker group setup.
fn info_failure(cli: &str, stderr: &str) -> String {
    let (detail, denied) = stderr_detail(stderr);
    let mut message = match detail {
        Some(line) => format!("{cli} info failed (is its daemon running?): {line}"),
        None => format!("{cli} info failed (is its daemon running?)"),
    };
    append_docker_group_hint(&mut message, cli, denied);
    message
}

/// Whether a failed `<cli> image inspect` stderr means the image simply is
/// not present locally (rather than a daemon or permission error).
fn is_missing_image(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("no such image")
        || lower.contains("no such object")
        || lower.contains("image not known")
        || lower.contains("image not found")
}

/// The message for a failed `<cli> image inspect` call that was not simply a
/// missing image.
fn inspect_failure(cli: &str, image: &str, stderr: &str) -> String {
    let (detail, denied) = stderr_detail(stderr);
    let mut message = match detail {
        Some(line) => format!("{cli} image inspect {image} failed: {line}"),
        None => format!("{cli} image inspect {image} failed"),
    };
    append_docker_group_hint(&mut message, cli, denied);
    message
}

/// Whether `line` starts with the word `error`, so Docker's trailing
/// "errors pretty printing info" is not taken as the failure line.
fn starts_with_error(line: &str) -> bool {
    line.to_ascii_lowercase()
        .strip_prefix("error")
        .is_some_and(|rest| {
            rest.chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric())
        })
}

/// How long [`ContainerManager::probe`] waits on `docker info`/`podman
/// info` before treating the engine as unusable, and [`image_id`] on an
/// `image inspect`.
const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Runs `cmd`, killing it after `timeout` (`Ok(None)`); `std::process`
/// has no deadline of its own.
fn run_with_timeout(
    mut cmd: std::process::Command,
    timeout: std::time::Duration,
) -> Result<Option<std::process::ExitStatus>> {
    let mut child = crate::childproc::spawn(&mut cmd)?;
    wait_with_timeout(&mut child, timeout)
}

/// [`run_with_timeout`] for an already spawned `child`, whose pipes the
/// caller drains afterwards.
pub(crate) fn wait_with_timeout(
    child: &mut std::process::Child,
    timeout: std::time::Duration,
) -> Result<Option<std::process::ExitStatus>> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Heuristic for the NVIDIA Container Toolkit, in any shape it comes in:
/// its hook/CLI on `PATH`, a generated CDI spec, or (docker) an `nvidia`
/// runtime registered with the daemon.
fn nvidia_toolkit_present(ociman: ContainerManager) -> bool {
    if [
        "nvidia-container-runtime-hook",
        "nvidia-container-toolkit",
        "nvidia-ctk",
    ]
    .iter()
    .any(|b| crate::find_on_path(b).is_some())
    {
        return true;
    }
    if ["/etc/cdi/nvidia.yaml", "/var/run/cdi/nvidia.yaml"]
        .iter()
        .any(|p| Path::new(p).exists())
    {
        return true;
    }
    if ociman == ContainerManager::Docker {
        let runtimes = crate::childproc::output(std::process::Command::new("docker").args([
            "info",
            "--format",
            "{{range $k, $v := .Runtimes}}{{$k}} {{end}}",
        ]))
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
        if runtimes.split_whitespace().any(|r| r == "nvidia") {
            return true;
        }
    }
    false
}

/// Container GPU backends this module can run with a matching
/// `ghcr.io/ggml-org/llama.cpp:server-*` image for. Deliberately a subset
/// of every tag llama.cpp publishes (musa/intel/openvino are skipped): as
/// of writing, rocm/vulkan images are amd64-only upstream and cuda/vulkan
/// support arm64 too — see docs/docker.md for the authoritative list if
/// more get added here later. OpenCL is intentionally absent: llama.cpp's
/// OpenCL release is a Windows ARM64 Adreno binary, not a published Linux
/// container image, and this module is used only for Linux containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuBackend {
    Cpu,
    Cuda12,
    Cuda13,
    Rocm,
    Vulkan,
}

impl GpuBackend {
    /// The `server-<suffix>` part of the image tag; Cpu has no suffix.
    fn image_tag(self) -> &'static str {
        match self {
            GpuBackend::Cpu => "server",
            GpuBackend::Cuda12 => "server-cuda",
            GpuBackend::Cuda13 => "server-cuda13",
            GpuBackend::Rocm => "server-rocm",
            GpuBackend::Vulkan => "server-vulkan",
        }
    }

    /// The full `ghcr.io/ggml-org/llama.cpp:<tag>` reference. A pinned
    /// release selects its versioned tag (e.g. `server-b9994` instead of
    /// the floating `server`) — ghcr.io/ggml-org/llama.cpp publishes a
    /// versioned tag alongside every floating one, built from the same
    /// release. Which pin is cmd::serve's decision (`LlamaPin::Default`
    /// unless `--llama-cpp-version` says otherwise); `Latest` is the
    /// floating tag. The implicit default also carries the `@sha256:<hex>`
    /// digest CI resolved for this image when it built the binary
    /// (`llama_release::IMAGE_DIGESTS`), so a re-tagged image upstream
    /// cannot change what runs; an explicit version, even the default's
    /// own tag, and `latest` stay tag-only, and so does a build without
    /// digests.
    fn image_ref(self, pin: &LlamaPin) -> String {
        self.image_ref_with(pin, crate::llama_release::IMAGE_DIGESTS)
    }

    /// [`image_ref`](Self::image_ref) over `digests`, in
    /// `llama_release::IMAGE_DIGESTS`'s format.
    fn image_ref_with(self, pin: &LlamaPin, digests: &str) -> String {
        let tag = self.image_tag();
        match pin {
            LlamaPin::Latest => format!("ghcr.io/ggml-org/llama.cpp:{tag}"),
            LlamaPin::Explicit(v) => format!("ghcr.io/ggml-org/llama.cpp:{tag}-{v}"),
            LlamaPin::Default => {
                let release = crate::llama_release::default_release();
                let mut image = format!("ghcr.io/ggml-org/llama.cpp:{tag}-{release}");
                if let Some(digest) = crate::llama_release::image_digest_in(digests, tag) {
                    image.push('@');
                    image.push_str(digest);
                }
                image
            }
        }
    }

    /// Extra `docker run`/`podman run` arguments needed to see the host's
    /// GPU from inside the container, matching docs/docker.md's own
    /// examples for each backend (CUDA: "Docker With CUDA"; ROCm/Vulkan:
    /// the SYCL section's `--device /dev/dri` pattern, extended for ROCm
    /// with the `/dev/kfd` compute device and `video` group every ROCm
    /// container image's own documentation asks for).
    fn engine_args(self) -> Vec<String> {
        match self {
            GpuBackend::Cpu => vec![],
            GpuBackend::Cuda12 | GpuBackend::Cuda13 => vec!["--gpus".into(), "all".into()],
            GpuBackend::Rocm => vec![
                "--device".into(),
                "/dev/kfd".into(),
                "--device".into(),
                "/dev/dri".into(),
                "--group-add".into(),
                "video".into(),
            ],
            GpuBackend::Vulkan => {
                let mut args = Vec::new();
                if Path::new("/dev/dri").exists() {
                    args.extend(["--device", "/dev/dri"].map(String::from));
                }
                // NVIDIA's Vulkan ICD comes from the container toolkit
                if Path::new("/dev/nvidiactl").exists() {
                    args.extend(
                        ["--gpus", "all", "-e", "NVIDIA_DRIVER_CAPABILITIES=all"].map(String::from),
                    );
                }
                args
            }
        }
    }
}

/// Detects the best available GPU backend by delegating to
/// [`crate::hostgpu::detect`] (real CUDA Driver/HIP/OpenCL/Vulkan API
/// probing — see that module) and mapping its result onto which
/// `ghcr.io/ggml-org/llama.cpp` image to run. This doesn't verify the
/// container engine itself is configured to pass a GPU through: for an
/// explicit `--runtime docker|podman`, `docker run --gpus all` surfaces
/// that misconfiguration directly and clearly enough on its own; only
/// `--runtime auto`, which has to decide whether to try the engine at
/// all, adds a heuristic ([`ContainerManager::probe`]).
pub(crate) fn detect_backend() -> GpuBackend {
    backend_from_hostgpu(hostgpu::detect())
}

/// The image the speech worker runs in, whatever the host has: it
/// computes on the CPU, and a GPU image would ask the engine for devices
/// it may not pass through. The spawn arm and `--pull-only` both read it.
pub(crate) const SPEECH_BACKEND: GpuBackend = GpuBackend::Cpu;

/// Pure mapping from [`HostGpu`] to the available container [`GpuBackend`], split out from
/// [`detect_backend`] so the CUDA 12-vs-13 image split (llama.cpp's own
/// CUDA Dockerfile split between the `cuda`/`cuda12` tag, built against
/// CUDA_VERSION 12.8.1, and `cuda13`, 13.4.1 — see docs/docker.md) can be
/// tested directly without needing real GPU hardware. `HostGpu::Metal`
/// has no container image (Docker/Podman GPU passthrough isn't a macOS
/// concept, and container runtimes are rejected on non-Linux before this is ever
/// called — see `cmd::serve::serve_async`). `HostGpu::Opencl` also falls back
/// to CPU here because there is no OpenCL container image; it remains a real
/// backend in [`crate::llama_release`] for the local Windows ARM64 binary.
fn backend_from_hostgpu(gpu: HostGpu) -> GpuBackend {
    match gpu {
        HostGpu::Cuda { major } if major >= 13 => GpuBackend::Cuda13,
        HostGpu::Cuda { .. } => GpuBackend::Cuda12,
        HostGpu::Rocm => GpuBackend::Rocm,
        HostGpu::Vulkan => GpuBackend::Vulkan,
        HostGpu::Metal | HostGpu::None | HostGpu::Opencl => GpuBackend::Cpu,
    }
}

/// The architectures vLLM publishes images for. Its Docker Hub tags spell
/// the architecture out (unlike llama.cpp's multi-arch manifests), so the
/// host architecture is part of the image choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostArch {
    X86_64,
    Aarch64,
}

impl HostArch {
    /// From `std::env::consts::ARCH`; `None` for anything without an image.
    fn parse(arch: &str) -> Option<HostArch> {
        match arch {
            "x86_64" => Some(HostArch::X86_64),
            "aarch64" => Some(HostArch::Aarch64),
            _ => None,
        }
    }

    fn detect() -> Result<HostArch> {
        HostArch::parse(std::env::consts::ARCH).with_context(|| {
            format!(
                "vLLM publishes no container image for {} hosts (only x86_64 and aarch64)",
                std::env::consts::ARCH
            )
        })
    }
}

/// The vLLM release whose images run by default: the repo-root `VLLM_RELEASE`
/// pin, which CI checks has every image picked here.
pub(crate) fn default_vllm_release() -> &'static str {
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/VLLM_RELEASE")).trim()
}

/// The vLLM image family for a host — derived from [`GpuBackend`] so both
/// engines share the one [`crate::hostgpu::detect`] probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VllmBackend {
    /// `vllm/vllm-openai`'s `-cu129` tags, for a CUDA 12 driver.
    Cuda12,
    /// `vllm/vllm-openai`'s default (CUDA 13) tags.
    Cuda13,
    /// `vllm/vllm-openai-rocm`: amd64 only upstream.
    Rocm,
    /// `vllm/vllm-openai-cpu`: also what a Vulkan-only host gets, since
    /// vLLM has no Vulkan backend.
    Cpu,
}

impl VllmBackend {
    fn from_gpu(backend: GpuBackend) -> VllmBackend {
        match backend {
            GpuBackend::Cuda12 => VllmBackend::Cuda12,
            GpuBackend::Cuda13 => VllmBackend::Cuda13,
            GpuBackend::Rocm => VllmBackend::Rocm,
            GpuBackend::Cpu | GpuBackend::Vulkan => VllmBackend::Cpu,
        }
    }

    /// This host's backend, from the shared GPU probe.
    fn detect() -> VllmBackend {
        VllmBackend::from_gpu(detect_backend())
    }

    /// The image for a safetensors `engine`. `vllm_image` (`--vllm-image`)
    /// replaces [`ContainerEngine::Vllm`]'s, verbatim, without needing a
    /// supported architecture; no other engine's.
    fn engine_image(
        self,
        engine: ContainerEngine,
        version: Option<&str>,
        vllm_image: Option<&str>,
    ) -> Result<String> {
        if let (ContainerEngine::Vllm, Some(image)) = (engine, vllm_image) {
            return Ok(image.to_string());
        }
        let arch = HostArch::detect()?;
        match engine {
            ContainerEngine::Vllm => self.image_ref(arch, version),
            ContainerEngine::VllmOmni => self.omni_image_ref(arch, version),
            ContainerEngine::Sglang => self.sglang_image_ref(arch, version),
            ContainerEngine::LlamaServer | ContainerEngine::Speech => {
                anyhow::bail!("llama-server and speech containers go through spawn")
            }
        }
    }

    /// The `docker.io/`-qualified image (so podman doesn't prompt for a
    /// registry): `<version>-<arch>`, the ROCm one without the architecture.
    /// `version` replaces [`default_vllm_release`]. Arch spellings are Docker
    /// Hub's: the GPU image says `aarch64`, the CPU image `arm64`.
    fn image_ref(self, arch: HostArch, version: Option<&str>) -> Result<String> {
        let v = version.unwrap_or(match self {
            // Upstream has published no `-cu129` image since v0.32.0.
            VllmBackend::Cuda12 => "latest",
            _ => default_vllm_release(),
        });
        let (repo, suffix) = match (self, arch) {
            (VllmBackend::Rocm, HostArch::X86_64) => {
                return Ok(format!("docker.io/vllm/vllm-openai-rocm:{v}"))
            }
            (VllmBackend::Rocm, HostArch::Aarch64) => anyhow::bail!(
                "an AMD GPU was detected, but vllm/vllm-openai-rocm has no aarch64 image \
                 (set LLMMAN_LLM_LIBRARY=cpu to run vllm/vllm-openai-cpu instead)"
            ),
            (VllmBackend::Cuda12, HostArch::X86_64) => ("vllm-openai", "x86_64-cu129"),
            (VllmBackend::Cuda12, HostArch::Aarch64) => ("vllm-openai", "aarch64-cu129"),
            (VllmBackend::Cuda13, HostArch::X86_64) => ("vllm-openai", "x86_64"),
            (VllmBackend::Cuda13, HostArch::Aarch64) => ("vllm-openai", "aarch64"),
            (VllmBackend::Cpu, HostArch::X86_64) => ("vllm-openai-cpu", "x86_64"),
            (VllmBackend::Cpu, HostArch::Aarch64) => ("vllm-openai-cpu", "arm64"),
        };
        Ok(format!("docker.io/vllm/{repo}:{v}-{suffix}"))
    }

    /// The `vllm/vllm-omni` image for a Diffusers-layout model: CUDA only,
    /// `<version>-{x86_64,aarch64}`; `version` is vLLM-Omni's release.
    fn omni_image_ref(self, arch: HostArch, version: Option<&str>) -> Result<String> {
        let v = version.unwrap_or("latest");
        let suffix = match (self, arch) {
            (VllmBackend::Cuda12 | VllmBackend::Cuda13, HostArch::X86_64) => "x86_64",
            (VllmBackend::Cuda12 | VllmBackend::Cuda13, HostArch::Aarch64) => "aarch64",
            (VllmBackend::Rocm, _) => anyhow::bail!(
                "an AMD GPU was detected, but vllm/vllm-omni publishes only CUDA images \
                 (install vllm-omni locally and use --runtime path to serve this model)"
            ),
            (VllmBackend::Cpu, _) => anyhow::bail!(
                "no CUDA GPU was detected, and vllm/vllm-omni publishes only CUDA images"
            ),
        };
        Ok(format!("docker.io/vllm/vllm-omni:{v}-{suffix}"))
    }

    /// The `lmsysorg/sglang` image (multi-arch, no arch suffix): `<v>`
    /// for CUDA 13 (`latest` floating), `<v>-cu129` for CUDA 12 (retired
    /// upstream after v0.5.19). ROCm tags name a ROCm release and a GPU
    /// family (`v0.5.19-rocm700-mi30x`) with no floating alias, so
    /// `version` must be the whole tag. The CPU
    /// (`-xeon`) images need Intel AMX and flags llmman does not pass.
    fn sglang_image_ref(self, arch: HostArch, version: Option<&str>) -> Result<String> {
        let v = version.unwrap_or("latest");
        let tag = match (self, arch) {
            (VllmBackend::Cuda13, _) => v.to_string(),
            (VllmBackend::Cuda12, _) => format!("{v}-cu129"),
            (VllmBackend::Rocm, HostArch::X86_64) => version.map(str::to_string).context(
                "an AMD GPU was detected, but lmsysorg/sglang publishes no floating ROCm \
                     tag: pass the whole tag for your GPU family as --sglang-version \
                     (e.g. v0.5.19-rocm700-mi30x; see hub.docker.com/r/lmsysorg/sglang/tags)",
            )?,
            (VllmBackend::Rocm, HostArch::Aarch64) => anyhow::bail!(
                "an AMD GPU was detected, but lmsysorg/sglang publishes no aarch64 ROCm image"
            ),
            (VllmBackend::Cpu, _) => anyhow::bail!(
                "no CUDA or ROCm GPU was detected, and lmsysorg/sglang's CPU images (`-xeon`) \
                 need Intel AMX and launch flags llmman does not pass (install sglang \
                 locally and drop --ociman, or unset LLMMAN_SAFETENSORS_ENGINE to use vllm)"
            ),
        };
        Ok(format!("docker.io/lmsysorg/sglang:{tag}"))
    }

    /// GPU passthrough plus what vLLM's deployment docs ask for: `--ipc=host`
    /// (its workers share tensors over `/dev/shm`) and, for the CPU image,
    /// `SYS_NICE` and an unconfined seccomp profile for NUMA thread binding.
    fn engine_args(self) -> Vec<String> {
        let mut args = match self {
            VllmBackend::Cuda12 | VllmBackend::Cuda13 => GpuBackend::Cuda12.engine_args(),
            VllmBackend::Rocm => GpuBackend::Rocm.engine_args(),
            VllmBackend::Cpu => vec![
                "--security-opt".into(),
                "seccomp=unconfined".into(),
                "--cap-add".into(),
                "SYS_NICE".into(),
            ],
        };
        args.push("--ipc=host".into());
        args
    }
}

/// Which engine's image a container run is for; cmd::serve knows this from
/// the model's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerEngine {
    /// `ghcr.io/ggml-org/llama.cpp` (GGUF and diffusion models).
    LlamaServer,
    /// `vllm/vllm-openai`, `-rocm` or `-cpu` (safetensors).
    Vllm,
    /// `vllm/vllm-omni` (Diffusers-layout safetensors: `vllm serve --omni`).
    VllmOmni,
    /// `lmsysorg/sglang` (safetensors, `LLMMAN_SAFETENSORS_ENGINE=sglang`).
    Sglang,
    /// `ghcr.io/ggml-org/llama.cpp`'s CPU image, running this binary's
    /// speech worker over a bind mount ([`spawn_mediagen`] with
    /// [`SPEECH_BACKEND`]) for a Canary GGUF.
    Speech,
}

/// The image [`spawn`] / [`spawn_engine`] would run here for `engine`:
/// `llama_pin` selects the llama.cpp images, `version` and `vllm_image`
/// the others.
fn image_for(
    engine: ContainerEngine,
    llama_pin: &LlamaPin,
    version: Option<&str>,
    vllm_image: Option<&str>,
) -> Result<String> {
    match engine {
        ContainerEngine::LlamaServer => Ok(detect_backend().image_ref(llama_pin)),
        ContainerEngine::Speech => Ok(SPEECH_BACKEND.image_ref(llama_pin)),
        _ => VllmBackend::detect().engine_image(engine, version, vllm_image),
    }
}

/// Exactly which image `engine` runs here, for a tuning profile: its name and
/// tag without the registry and path, which may be private, and its digest.
/// Fails when the image is not here yet.
pub(crate) fn image_identity(
    ociman: ContainerManager,
    engine: ContainerEngine,
    llama_pin: &LlamaPin,
    version: Option<&str>,
    vllm_image: Option<&str>,
) -> Result<String> {
    let image = image_for(engine, llama_pin, version, vllm_image)?;
    if let Some(identity) = pinned_image_identity(&image) {
        return Ok(identity);
    }
    let Some(id) = image_id(ociman.binary(), &image)? else {
        bail!(
            "image {image} is not here yet; `{} pull {image}` gets it",
            ociman.binary()
        );
    };
    Ok(format!("{}@{id}", image_name(&image)))
}

/// The ID of a local image; `None` when it is not here.
fn image_id(cli: &str, image: &str) -> Result<Option<String>> {
    use std::io::Read;

    let mut cmd = std::process::Command::new(cli);
    cmd.args(["image", "inspect", "--format", "{{.Id}}", image])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let context = || format!("run {cli} image inspect");
    let mut child = crate::childproc::spawn(&mut cmd).with_context(context)?;
    // Start reading before waiting: a CLI that fills stderr must not block.
    let stderr = child.stderr.take().map(crate::tk::Reader::spawn);
    let status = wait_with_timeout(&mut child, PROBE_TIMEOUT)?;
    let Some(status) = status else {
        bail!("{cli} image inspect did not answer within {PROBE_TIMEOUT:?}");
    };
    if !status.success() {
        let deadline = Instant::now() + crate::tk::PIPE_GRACE;
        let (stderr, _) = stderr.map_or_else(|| (String::new(), true), |r| r.finish(deadline));
        if is_missing_image(&stderr) {
            return Ok(None);
        }
        bail!("{}", inspect_failure(cli, image, &stderr));
    }
    // Read at the end: an ID always fits in the pipe.
    let mut id = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_to_string(&mut id).with_context(context)?;
    }
    let id = id.trim();
    Ok((!id.is_empty()).then(|| id.to_string()))
}

/// [`pull_image`], unless the image is here.
pub(crate) fn pull_missing_image(
    ociman: ContainerManager,
    engine: ContainerEngine,
    llama_pin: &LlamaPin,
    version: Option<&str>,
    vllm_image: Option<&str>,
) -> Result<()> {
    let image = image_for(engine, llama_pin, version, vllm_image)?;
    if image_id(ociman.binary(), &image)?.is_some() {
        return Ok(());
    }
    pull_image(ociman, engine, llama_pin, version, vllm_image)
}

fn image_name(image: &str) -> &str {
    let name = image.split('@').next().unwrap_or(image);
    name.rsplit('/').next().unwrap_or(name)
}

fn pinned_image_identity(image: &str) -> Option<String> {
    let (_, digest) = image.split_once('@')?;
    Some(format!("{}@{digest}", image_name(image)))
}

/// Runs `llama-server` inside a container: `docker run --rm --init -t`
/// (or `podman run` with the same flags), auto-selecting the image for
/// whatever [`detect_backend`] found. Returns the running child process
/// (the attached `docker`/`podman` CLI itself, not the container), with
/// its stdout/stderr piped for the caller to relay and tail.
///
/// This runs *attached* (no `-d`) specifically so it can be managed like
/// a normal child process: `--init` runs a real init (tini) as the
/// container's PID 1, so SIGTERM forwarded to it (e.g. via `docker stop`,
/// or the CLI's own signal forwarding while attached) is actually
/// delivered with default disposition and terminates the container
/// promptly — a bare `sleep`/`llama-server` running *as* PID 1 (no
/// `--init`) does not get default signal handling at all, a well-known
/// Linux PID-1 gotcha, and was verified live to leave the container
/// running indefinitely after being sent SIGTERM. `--rm` then cleans up
/// the stopped container automatically. `-t` allocates a pseudo-tty so
/// the containerized process's own output behaves like a normal
/// interactive process (typically line-buffered) instead of block image
/// buffered as it would through a plain pipe — deliberately *not* paired
/// with `-i`: `-i` needs an actual open, readable stdin to attach, which
/// fails ("cannot attach stdin to a TTY-enabled container because stdin
/// is not a terminal") when combined with `-t` and this process's own
/// stdin isn't a real terminal — the common case, since `llmman serve`
/// itself is normally daemonized with stdin closed (see daemon.rs).
///
/// Pulls the image [`spawn`] or [`spawn_engine`] would run for `engine` on
/// this host, with the pull's own progress output (a real `docker pull`/
/// `podman pull` progress bar — not something llmman re-implements)
/// inherited directly to this process's stdout/stderr. `llama_pin` is
/// `--llama-cpp-version` as settled for the llama.cpp images, `version`
/// the other engines' pin (`--vllm-version` / `--sglang-version`), if
/// any, and `vllm_image` is `--vllm-image`.
///
/// `spawn`'s underlying `docker run`/`podman run` would pull an image that
/// isn't already cached locally on its own, but silently and without any
/// visible progress from the caller's perspective (its own stdio is
/// redirected to a log file when started detached — see daemon.rs and
/// cmd::serve). So `cmd::serve` calls this itself before serving (and
/// `--pull-only` stops right after it), rather than relying on `spawn`'s
/// own implicit pull; under `--runtime auto` a failed pull is also what
/// moves it on to the next engine.
///
/// A pull that fails, offline for example, is an error only when the image
/// is not here yet.
pub fn pull_image(
    ociman: ContainerManager,
    engine: ContainerEngine,
    llama_pin: &LlamaPin,
    version: Option<&str>,
    vllm_image: Option<&str>,
) -> Result<()> {
    let image = image_for(engine, llama_pin, version, vllm_image)?;
    pull_or_use_local(ociman.binary(), &image)
}

fn pull_or_use_local(cli: &str, image: &str) -> Result<()> {
    use std::io::Write;

    let header = format!("[llmman] {cli}: pulling {image}...");
    eprintln!("{header}");
    let (success, reason) = match pull_progress_sink() {
        Some((mut sink, cols)) => {
            let _ = write!(sink, "{header}\r\n");
            let run = run_on_pty(cli, &["pull", image], cols, &mut sink)?;
            (run.success, run.last_line)
        }
        None => {
            let status =
                crate::childproc::status(std::process::Command::new(cli).args(["pull", image]))
                    .with_context(|| format!("run {cli} pull {image}"))?;
            (status.success(), None)
        }
    };
    if !success {
        if matches!(image_id(cli, image), Ok(Some(_))) {
            let notice = format!("[llmman] {cli}: pull failed, using the local {image}");
            eprintln!("{notice}");
            if let Some((mut sink, _)) = pull_progress_sink() {
                let _ = write!(sink, "{notice}\r\n");
            }
            return Ok(());
        }
        anyhow::bail!(
            "{cli} pull {image} failed{}",
            reason.map(|l| format!(": {l}")).unwrap_or_default()
        );
    }
    Ok(())
}

/// The download marker's status while [`pull_image`] runs; the client
/// keys on it to show the pull's output.
pub const PULL_STATUS: &str = "pulling the llama.cpp container image";

/// The download marker's status while [`verify_llama_server_runs`] starts
/// the pulled image (up to `VERIFY_TIMEOUT`).
pub const VERIFY_STATUS: &str = "checking that the llama.cpp container starts";

/// Set by `daemon::ensure_server` on the daemon it spawns for a terminal:
/// a file the client replays to its terminal, and that terminal's width.
/// The daemon's stdio is a log file, where `docker pull`/`podman pull`
/// print no progress, so [`pull_image`] runs them on a pty of that width
/// and appends what they draw to the file.
pub const PULL_PROGRESS_FILE_ENV: &str = "LLMMAN_PULL_PROGRESS_FILE";
pub const PULL_PROGRESS_COLS_ENV: &str = "LLMMAN_PULL_PROGRESS_COLS";

/// The file and width from those variables. `None` (pull on inherited
/// stdio) if unset or the file is gone: the client removes it when it
/// stops listening, so a later pull, like a lazy retry, goes to the log.
fn pull_progress_sink() -> Option<(std::fs::File, u16)> {
    let path = std::env::var_os(PULL_PROGRESS_FILE_ENV)?;
    let cols = std::env::var(PULL_PROGRESS_COLS_ENV)
        .ok()?
        .parse::<u16>()
        .ok()
        .filter(|c| *c > 0)?;
    // Append-only across pulls, so the client's offset stays valid.
    let file = std::fs::OpenOptions::new().append(true).open(path).ok()?;
    Some((file, cols))
}

struct PtyRun {
    success: bool,
    /// See [`last_output_line`].
    last_line: Option<String>,
}

/// Runs `program` on a pty of `cols` columns, writing what it draws to
/// `sink`. Sink errors are ignored: the pty must still be drained or the
/// program would block.
fn run_on_pty(
    program: &str,
    args: &[&str],
    cols: u16,
    sink: &mut dyn std::io::Write,
) -> Result<PtyRun> {
    use portable_pty::{native_pty_system, CommandBuilder, PtySize};
    use std::io::Read;

    let pair = native_pty_system()
        .openpty(PtySize {
            rows: 24,
            cols,
            pixel_width: 0,
            pixel_height: 0,
        })
        .context("open a pty")?;
    let mut cmd = CommandBuilder::new(program);
    cmd.args(args);
    // The pty makes the child a session leader: its group is its pid.
    let (mut child, _tracked) = crate::childproc::launch(
        || {
            pair.slave
                .spawn_command(cmd)
                .with_context(|| format!("run {program}"))
        },
        |child| child.process_id(),
    )?;
    // Held open, the slave would keep the reader from seeing EOF.
    drop(pair.slave);
    let mut reader = pair
        .master
        .try_clone_reader()
        .context("read from the pty")?;
    const TAIL: usize = 4096;
    let mut tail = Vec::new();
    let mut buf = [0u8; 8192];
    // Ends when the program exits: Linux reports the closed slave as an
    // error after handing over what was buffered.
    while let Ok(n @ 1..) = reader.read(&mut buf) {
        let _ = sink.write_all(&buf[..n]);
        tail.extend_from_slice(&buf[..n]);
        if tail.len() > TAIL {
            tail.drain(..tail.len() - TAIL);
        }
    }
    let status = child.wait().with_context(|| format!("wait on {program}"))?;
    // The master stays open until here: closing it hangs the program up.
    drop(pair.master);
    Ok(PtyRun {
        success: status.success(),
        last_line: last_output_line(&tail),
    })
}

/// The last non-empty line of terminal output, control sequences removed:
/// a failed pull's reason, for the error (and so the daemon's log).
fn last_output_line(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(bytes);
    let mut plain = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            // CSI: parameter bytes, then one final byte in `@`..=`~`.
            '\x1b' => {
                if chars.next() == Some('[') {
                    for n in chars.by_ref() {
                        if ('@'..='~').contains(&n) {
                            break;
                        }
                    }
                }
            }
            '\r' | '\n' => plain.push('\n'),
            c if c.is_control() => {}
            c => plain.push(c),
        }
    }
    plain
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .map(str::to_owned)
}

/// How long [`verify_llama_server_runs`] waits for its container.
const VERIFY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Runs `llama-server --version` in the llama.cpp image [`spawn`] would
/// run, with the same GPU passthrough: `<cli> info` answering does not
/// mean the engine can start a container (rootless podman without a
/// reachable systemd fails every `run` in crun), and `--runtime auto`
/// must not settle on an engine every model load would then fail on.
/// The engine's own error goes to stderr, like [`pull_image`]'s progress.
pub(crate) fn verify_llama_server_runs(
    ociman: ContainerManager,
    backend: GpuBackend,
    pin: &LlamaPin,
    hardened: bool,
) -> Result<()> {
    let cli = ociman.binary();
    let name = format!(
        "llmman-verify-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    // The verify run mounts nothing, so no owner to read as: the
    // daemon's own ids, as a model load of a store it owns would get.
    let user = hardened
        .then(|| HardenedUser::resolve(ociman, None))
        .flatten();
    let mut cmd = std::process::Command::new(cli);
    cmd.args(verify_args(backend, pin, &name, hardened, user.as_ref()))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null());
    let engine_args = backend.engine_args();
    let suffix = if hardened {
        format!(
            "; {}",
            hardened_note(
                &hardened_flags(&engine_args, &llama_tmpfs(&engine_args), user.as_ref()),
                None,
                user.as_ref(),
            )
        )
    } else {
        String::new()
    };
    // Covers the run and its cleanup: a stop waits for it.
    let _cleanup = crate::childproc::cleanup();
    let outcome =
        run_with_timeout(cmd, VERIFY_TIMEOUT).with_context(|| format!("run {cli} run"))?;
    if outcome.is_some_and(|status| status.success()) {
        return Ok(());
    }
    // A killed (timed out or stopped) CLI leaves its container running;
    // --rm only acts once the container exits. Not registered: this has to
    // run while the daemon is stopping too.
    let mut rm = std::process::Command::new(cli);
    rm.args(["rm", "-f", &name])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Ok(mut child) = rm.spawn() {
        let _ = wait_with_timeout(&mut child, PROBE_TIMEOUT);
    }
    match outcome {
        Some(status) => {
            anyhow::bail!("{cli} could not start a llama.cpp container ({status}){suffix}")
        }
        None => anyhow::bail!(
            "{cli} did not start a llama.cpp container within {VERIFY_TIMEOUT:?}{suffix}"
        ),
    }
}

/// The GPU passthrough, GPU-visibility environment and `hardened` flags
/// match what [`spawn`] serves with.
fn verify_args(
    backend: GpuBackend,
    pin: &LlamaPin,
    name: &str,
    hardened: bool,
    user: Option<&HardenedUser>,
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "run".into(),
        "--rm".into(),
        "--init".into(),
        "--name".into(),
        name.into(),
    ];
    let engine_args = backend.engine_args();
    if hardened {
        args.extend(hardened_flags(
            &engine_args,
            &llama_tmpfs(&engine_args),
            user,
        ));
    }
    args.extend(engine_args);
    args.extend(forwarded_env_args(&[]));
    args.push(backend.image_ref(pin));
    args.push("--version".into());
    args
}

/// The flag [`LlamaOptions::embeddings`] and [`LlamaOptions::reranking`]
/// start llama-server with. `--reranking` covers `--embeddings` and sets the
/// pooling `/v1/rerank` needs, so a reranker gets it alone.
pub(crate) fn pooling_flag(embeddings: bool, reranking: bool) -> Option<&'static str> {
    match (reranking, embeddings) {
        (true, _) => Some("--reranking"),
        (false, true) => Some("--embeddings"),
        (false, false) => None,
    }
}

/// Every `llama-server` knob `cmd::serve` resolves once per load and
/// forwards identically to both a local child
/// (`cmd::serve::backend::spawn_llama_server`) and a containerized one ([`spawn`]).
/// One struct rather than seven repeated positional parameters, so
/// adding a flag is a single edit that can't reach only one backend.
#[derive(Debug, Clone, Copy)]
pub struct LlamaOptions<'a> {
    /// The loopback port llama-server binds, published out of the
    /// container as `127.0.0.1:<port>:<port>`.
    pub port: u16,

    /// `--ctx-size`. `None` leaves it unset, falling back to the model's
    /// own `n_ctx_train` — see `cmd::serve::config::context_length_from_env`'s
    /// doc comment for what this does and doesn't guarantee.
    pub ctx_size: Option<u32>,

    /// `--flash-attn <mode>`. `None` falls back to llama-server's own
    /// `auto` — see `cmd::serve::config::flash_attention_from_env`.
    pub flash_attention: Option<&'a str>,

    /// `--cache-type-k`/`--cache-type-v <type>` (both set together).
    /// `None` falls back to llama-server's own `f16` — see
    /// `cmd::serve::config::kv_cache_type_from_env`.
    pub kv_cache_type: Option<&'a str>,

    /// `--context-shift` when true, `--no-context-shift` when false —
    /// always passed explicitly, never left to the default. See
    /// `cmd::serve::config::supports_context_shift`.
    pub context_shift: bool,

    /// `--split-mode <mode>`. `None` falls back to llama-server's own
    /// `layer` — see `cmd::serve::config::sched_spread_from_env`.
    pub split_mode: Option<&'a str>,

    /// `--parallel <n>`. `None` falls back to llama-server's own `auto`
    /// (four slots) — see `cmd::serve::config::effective_num_parallel`.
    pub num_parallel: Option<u32>,

    /// `--embeddings`: an embedding model (see
    /// `cmd::serve::config::embedding_model_ctx`) gets 501 on `/v1/embeddings`
    /// without it.
    pub embeddings: bool,

    /// `--reranking`, in place of `--embeddings`: a reranker (see
    /// [`crate::gguf::Info::is_reranker`]) gets 501 on `/v1/rerank` without it.
    pub reranking: bool,

    /// `-b`/`-ub`, for an embedding or decision model (see
    /// `cmd::serve::config::whole_prompt_batch`): llama-server needs a whole
    /// input in one ubatch. Per-slot, not the `num_parallel`-scaled `ctx_size`.
    pub batch_size: Option<u32>,

    /// `--threads <n>`: a request's Ollama `options.num_thread`, else the
    /// derived default, half the CPUs above 8 (see `cmd::serve::ensure_model`'s
    /// `request_threads` and `cmd::serve::config::threads_from_env_or_host`).
    /// Forwarded into the container too, since `cpus` gives it the same
    /// CPU budget the value was derived from. An explicit
    /// LLAMA_ARG_THREADS leaves this `None` and reaches the container via
    /// LLAMA_CPP_ENV_PASSTHROUGH_VARS instead.
    pub threads: Option<u32>,

    /// `--cpus <n>` on the container: the daemon's own CPU limit, `Some`
    /// only when one binds (see `cmd::serve::config::container_cpu_limit`).
    /// Snapshotted at startup together with `threads`, so the two
    /// always agree.
    pub cpus: Option<f64>,

    /// [`hardened_args`] on the container (no effect on a local child);
    /// on unless `--no-hardened`.
    pub hardened: bool,

    /// `--model-draft <path>`: a tuning profile's draft model.
    pub draft: Option<&'a Path>,

    /// A tuning profile's flags, then the split `LLMMAN_LLAMA_ARGS`, after
    /// every flag above.
    pub extra_args: &'a [String],
}

/// The container is named and stopped by name (see [`Container`]), which
/// dropping the result does too: signalling the attached `docker run`
/// client does not stop it.
///
/// `llama_cpp_version` selects the image's release tag, and the digest
/// at the default (see [`GpuBackend::image_ref`]).
///
/// `opts` carries every `llama-server` flag this forwards into the
/// container — see [`LlamaOptions`].
///
/// `mmproj_path`, when given, forwards `--mmproj <path>`, mounted as its
/// own `/mmproj` read-only volume (it's extracted into a different cache
/// directory than `model_path`, so it can't share that mount).
pub fn spawn(
    ociman: ContainerManager,
    model_path: &Path,
    mmproj_path: Option<&Path>,
    llama_cpp_version: &LlamaPin,
    opts: LlamaOptions<'_>,
) -> Result<Container> {
    let backend = detect_backend();
    let image = backend.image_ref(llama_cpp_version);
    eprintln!(
        "[llmman] {}: detected {:?}, using image {:?}",
        ociman.binary(),
        backend,
        image
    );
    let (model_dir, model_file) = mount_split(model_path, "model")?;
    let mmproj = mmproj_path.map(|p| mount_split(p, "mmproj")).transpose()?;
    let draft = opts.draft.map(|p| mount_split(p, "draft")).transpose()?;
    let user = opts
        .hardened
        .then(|| HardenedUser::resolve(ociman, Some(Path::new(&model_dir))))
        .flatten();
    let args = llama_run_args(
        backend,
        image,
        &model_dir,
        &model_file,
        mmproj.as_ref().map(|(d, f)| (d.as_str(), f.as_str())),
        draft.as_ref().map(|(d, f)| (d.as_str(), f.as_str())),
        crate::cmd::serve::LLAMA_CPP_ENV_PASSTHROUGH_VARS,
        opts,
        user.as_ref(),
    );
    run(ociman, args)
}

/// A file's bind-mount source directory (see [`mount_source`]) and its
/// UTF-8 file name, for `-v <dir>:/x:ro` plus `/x/<file>`.
fn mount_split(path: &Path, what: &str) -> Result<(String, String)> {
    let dir = path
        .parent()
        .with_context(|| format!("{what} path has no parent directory"))?;
    let file = path
        .file_name()
        .and_then(|n| n.to_str())
        .with_context(|| format!("{what} path has no valid UTF-8 filename"))?;
    Ok((mount_source(dir)?, file.to_owned()))
}

/// [`spawn`]'s argv, split out so the flags are testable without an
/// engine. `mmproj` is the mmproj's `(mount dir, file name)`, mounted
/// as its own `/mmproj` volume, and `draft` the same for the draft model.
/// `user` is the [`HardenedUser`] the caller resolved for the store, if any.
#[allow(clippy::too_many_arguments)]
fn llama_run_args(
    backend: GpuBackend,
    image: String,
    model_dir: &str,
    model_file: &str,
    mmproj: Option<(&str, &str)>,
    draft: Option<(&str, &str)>,
    passthrough_vars: &[&str],
    opts: LlamaOptions<'_>,
    user: Option<&HardenedUser>,
) -> Vec<String> {
    let LlamaOptions {
        port,
        ctx_size,
        flash_attention,
        kv_cache_type,
        context_shift,
        split_mode,
        num_parallel,
        embeddings,
        reranking,
        batch_size,
        threads,
        cpus,
        hardened,
        draft: _,
        extra_args,
    } = opts;
    let engine_args = backend.engine_args();
    let tmpfs = llama_tmpfs(&engine_args);
    let mut args = run_args(
        engine_args,
        port,
        passthrough_vars,
        cpus,
        hardened,
        user,
        &tmpfs,
    );
    if llama_log::raises_level(extra_args, false) {
        let (var, level) = llama_log::RAISED_LEVEL;
        args.push("-e".into());
        args.push(format!("{var}={level}"));
    }
    args.push("-v".into());
    args.push(format!("{model_dir}:/models:ro"));
    if let Some((dir, _)) = mmproj {
        args.push("-v".into());
        args.push(format!("{dir}:/mmproj:ro"));
    }
    if let Some((dir, _)) = draft {
        args.push("-v".into());
        args.push(format!("{dir}:{ENGINE_DRAFT_DIR}:ro"));
    }
    args.push(image);
    args.extend([
        "-m".into(),
        format!("/models/{model_file}"),
        "--port".into(),
        port.to_string(),
        "--host".into(),
        "0.0.0.0".into(),
    ]);
    if let Some((_, file)) = mmproj {
        args.push("--mmproj".into());
        args.push(format!("/mmproj/{file}"));
    }
    if let Some((_, file)) = draft {
        args.push("--model-draft".into());
        args.push(format!("{ENGINE_DRAFT_DIR}/{file}"));
    }
    if let Some(n) = ctx_size {
        args.push("--ctx-size".into());
        args.push(n.to_string());
    }
    if let Some(mode) = flash_attention {
        args.push("--flash-attn".into());
        args.push(mode.to_string());
    }
    if let Some(t) = kv_cache_type {
        args.push("--cache-type-k".into());
        args.push(t.to_string());
        args.push("--cache-type-v".into());
        args.push(t.to_string());
    }
    args.push(
        if context_shift {
            "--context-shift"
        } else {
            "--no-context-shift"
        }
        .into(),
    );
    if let Some(mode) = split_mode {
        args.push("--split-mode".into());
        args.push(mode.to_string());
    }
    if let Some(n) = num_parallel {
        args.push("--parallel".into());
        args.push(n.to_string());
    }
    if let Some(flag) = pooling_flag(embeddings, reranking) {
        args.push(flag.into());
    }
    if let Some(n) = batch_size {
        args.push("-b".into());
        args.push(n.to_string());
        args.push("-ub".into());
        args.push(n.to_string());
    }
    // Pairs with `--cpus` (see run_args): a quota alone leaves
    // autodetection starting a thread per host core.
    if let Some(n) = threads {
        args.push("--threads".into());
        args.push(n.to_string());
    }
    args.extend(extra_args.iter().cloned());
    args
}

/// The `run` prefix every container here starts with: attached with an
/// init, the port published, the daemon's CPU limit forwarded as
/// `--cpus` (`cpus`), the GPU passed through (`engine_args`), and the
/// GPU-visibility env vars plus the engine's own `passthrough_vars`
/// forwarded (`docker run` does not inherit the environment). `-e NAME`
/// without a value: the engine copies it from our environment, so a
/// secret (`VLLM_API_KEY`) never appears in argv or the debug log.
///
/// `cpus`: the container is a sibling of the daemon in its own cgroup
/// (under dockerd or the rootless user slice), so a quota on `llmman
/// serve` never reaches it on its own, and all of the CPU work would
/// run unlimited behind a capped proxy (llmmanorg/llmman#324). `None`
/// (no limit binds) adds nothing. It is a CFS quota even when the
/// daemon's limit is an affinity mask: the budget is what matters, and
/// it is the one form both engines share.
///
/// `hardened`: [`hardened_args`] with `tmpfs`, between the prefix and
/// `engine_args` so an engine's own `--cap-add`/`--security-opt` lands
/// after the drop, then `user`'s [`HardenedUser::args`] (its
/// `--group-add`s only when `engine_args` passes a device). `false` adds
/// nothing, `user` included.
fn run_args(
    engine_args: Vec<String>,
    port: u16,
    passthrough_vars: &[&str],
    cpus: Option<f64>,
    hardened: bool,
    user: Option<&HardenedUser>,
    tmpfs: &[&str],
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "run".into(),
        "--rm".into(),
        "--init".into(),
        "-t".into(),
        "-p".into(),
        format!("127.0.0.1:{port}:{port}"),
    ];
    if let Some(n) = cpus {
        args.push("--cpus".into());
        args.push(n.to_string());
    }
    if hardened {
        args.extend(hardened_flags(&engine_args, tmpfs, user));
    }
    args.extend(engine_args);
    args.extend(forwarded_env_args(passthrough_vars));
    args
}

/// The writable paths a hardened `llama-server` container needs on the
/// CPU; [`llama_tmpfs`] adds the driver caches when a GPU is passed.
const LLAMA_TMPFS: &[&str] = &["/tmp"];

/// The GPU drivers' shader cache root inside the image, as root: Mesa
/// RADV writes `~/.cache/mesa_shader_cache` and MIOpen `~/.cache/miopen`.
const GPU_CACHE_TMPFS: &str = "/root/.cache";

/// [`LLAMA_TMPFS`] plus [`GPU_CACHE_TMPFS`] when `engine_args` passes a
/// GPU ([`passes_devices`]), so the Vulkan and ROCm shader caches work
/// for the run instead of failing on the read-only rootfs. A numeric
/// `--user` ([`HardenedUser`]) needs nothing more: its
/// [`HARDENED_USER_ENV`] already points `XDG_CACHE_HOME` under the `/tmp`
/// tmpfs, and the extra mount is harmless.
fn llama_tmpfs(engine_args: &[String]) -> Vec<&'static str> {
    let mut tmpfs = LLAMA_TMPFS.to_vec();
    if passes_devices(engine_args) {
        tmpfs.push(GPU_CACHE_TMPFS);
    }
    tmpfs
}

/// The vLLM variables naming a directory it writes at run time: the IPC
/// socket directory of its multiprocessing mode, its download and
/// compile cache root, and its config root (the usage-stats file). Each
/// gets a [`vllm_scratch_tmpfs`] mount under hardening.
pub(crate) const VLLM_SCRATCH_VARS: [&str; 3] =
    ["VLLM_RPC_BASE_PATH", "VLLM_CACHE_ROOT", "VLLM_CONFIG_ROOT"];

/// The `--tmpfs` value for a forwarded scratch variable `name` (one of
/// [`VLLM_SCRATCH_VARS`]) set to `value`: under hardening the rootfs is
/// read-only, so the directory must be writable or vLLM fails at start
/// or on every request. `None` when the variable is unset or already
/// under one of `tmpfs_roots` ([`ENGINE_TMPFS`]); `Some("<value>:exec")`
/// for another absolute path, cleaned of repeated slashes and `.`
/// segments so two spellings of one directory dedupe (the runtimes clean
/// the path and refuse a duplicate); `Err` for a relative or empty value,
/// which vLLM would resolve against its working directory on the
/// read-only rootfs, for one containing `:` or `,`, which `--tmpfs` would
/// read as mount options, for one with a `..` segment, which could
/// resolve under a `tmpfs_roots` entry after the check here said it did
/// not, for `/` itself, and for one under [`ENGINE_MODEL_DIR`], which is
/// mounted read-only.
pub(crate) fn vllm_scratch_tmpfs(
    name: &str,
    value: Option<&str>,
    tmpfs_roots: &[&str],
) -> Result<Option<String>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !value.starts_with('/') {
        return Err(format!(
            "{name} must be an absolute path under hardening, got {value:?}; \
             unset it or pass --no-hardened"
        ));
    }
    // `--tmpfs` splits the path from its options at ':' (podman at every
    // ':') and the options at ',', so either character would be read as
    // options or truncate the mount.
    if value.contains([':', ',']) || value.split('/').any(|s| s == "..") {
        return Err(format!(
            "{name} must not contain ':', ',' or a '..' segment under hardening, \
             got {value:?}; unset it or pass --no-hardened"
        ));
    }
    let segments: Vec<&str> = value
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    if segments.is_empty() {
        return Err(format!(
            "{name} must not be the root directory under hardening, got {value:?}; \
             unset it or pass --no-hardened"
        ));
    }
    let path = format!("/{}", segments.join("/"));
    let under = |root: &str| {
        path == root
            || path
                .strip_prefix(root)
                .is_some_and(|rest| rest.starts_with('/'))
    };
    if under(ENGINE_MODEL_DIR) {
        return Err(format!(
            "{name} must not point under {ENGINE_MODEL_DIR}, the read-only model mount, \
             got {value:?}; unset it or point it elsewhere"
        ));
    }
    let mounted = tmpfs_roots.iter().any(|root| under(root));
    Ok((!mounted).then(|| format!("{path}:exec")))
}

/// The [`vllm_scratch_tmpfs`] mounts of [`VLLM_SCRATCH_VARS`] (each read
/// through `env`) in list order, one per distinct path: two variables
/// pointing at the same directory share a mount, as podman refuses a
/// duplicate mount destination. Empty when not `hardened`, where the
/// rootfs is writable, or when the forwarded prefix (`env_prefix`, from
/// [`ContainerEngine::launcher`]) is not `VLLM_`: the variables never
/// reach an SGLang container, so it neither needs a mount nor can fail
/// on a value. The first malformed value fails the whole list.
fn engine_scratch_tmpfs(
    env_prefix: &str,
    hardened: bool,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Vec<String>, String> {
    let mut mounts = Vec::new();
    if !hardened || env_prefix != "VLLM_" {
        return Ok(mounts);
    }
    for name in VLLM_SCRATCH_VARS {
        if let Some(mount) = vllm_scratch_tmpfs(name, env(name).as_deref(), ENGINE_TMPFS)? {
            if !mounts.contains(&mount) {
                mounts.push(mount);
            }
        }
    }
    Ok(mounts)
}

/// Where a vLLM or SGLang container sees the model directory (read-only).
const ENGINE_MODEL_DIR: &str = "/models";

/// Where any engine's container sees the draft model's directory (read-only).
pub(crate) const ENGINE_DRAFT_DIR: &str = "/draft";

/// The writable paths a hardened vLLM or SGLang container needs: the
/// vLLM cache root and RPC sockets (`/root/.cache`, `/tmp`), Triton's
/// kernel cache (`/root/.triton`) and vLLM's usage-stats file
/// (`/root/.config`). The last two go beyond the task's `/tmp` and
/// `/root/.cache`: Triton and vLLM's usage reporter write them on a
/// read-only rootfs and would abort the first request otherwise.
const ENGINE_TMPFS: &[&str] = &["/tmp", "/root/.cache", "/root/.triton", "/root/.config"];

/// Whether `engine_args` passes a GPU through with `--gpus` (the NVIDIA
/// toolkit path).
fn passes_gpus(engine_args: &[String]) -> bool {
    engine_args.iter().any(|a| a == "--gpus")
}

/// Whether `engine_args` passes any GPU through: `--gpus` or a
/// `--device` node (ROCm's `/dev/kfd`, Vulkan's `/dev/dri`). Wider than
/// [`passes_gpus`], which gates only the `--read-only` skip (the crun
/// hook bug is NVIDIA's).
fn passes_devices(engine_args: &[String]) -> bool {
    engine_args.iter().any(|a| a == "--gpus" || a == "--device")
}

/// The uid a hardened container reads the store as, when the image's
/// root cannot. `--cap-drop all` removes CAP_DAC_OVERRIDE, so the
/// container's root reads a `0700` store directory or `0600` blob (umask
/// 077) only when it *is* the owner. The rule, per
/// [`identity::Identity`]:
///
/// - rootful docker on Linux: the daemon's root is the host's, so
///   `--user <uid>:<gid>` of the mounted store's owner (the daemon's own
///   ids when it is not readable, or nothing is mounted) makes the
///   container the owner;
/// - rootless docker on Linux: container uid 0 already maps to the host
///   user, so `--user 0:0` keeps it there (a host uid would be remapped
///   to a subordinate id and own nothing), and no `--group-add`: a host
///   gid would be remapped the same way, so `device_gids` is left empty;
/// - rootless podman (`euid != 0`): root in the container is the invoking
///   user by default, so no `--user`;
/// - rootful podman (`euid == 0`): there is no daemon, llmman itself is
///   root, so the store it wrote is root's and container root (host
///   root) owns it; a store another user owns (`LLMMAN_MODELS` pointing
///   at one) is left to the ACL hint in [`hardened_note`] rather than
///   mapped, since nothing here says which of its users should run;
/// - Docker Desktop and non-unix hosts: no `--user`.
///
/// A numeric `--user` has no `/etc/passwd` entry in the image, so docker
/// gives it `HOME=/` and no supplementary groups: `--group-add` with the
/// numeric host gid of each GPU node (the image's group *names* resolve
/// against its own `/etc/group`, so ROCm's `--group-add video` may name
/// another gid) keeps the devices readable, and `HOME` and the XDG and
/// Triton cache roots move under the `/tmp` tmpfs so vLLM, Triton, Mesa
/// and MIOpen do not write to the read-only root. `/dev/nvidia*` nodes
/// are out of scope: the NVIDIA toolkit injects them behind `--gpus`,
/// world-readable (`0666`) as the driver creates them, so a `0660` node
/// a site chmod'ed is not covered by [`device_gids`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HardenedUser {
    pub(crate) uid: u32,
    pub(crate) gid: u32,
    /// Host gids of the existing GPU device nodes, sorted and deduplicated.
    pub(crate) device_gids: Vec<u32>,
}

impl HardenedUser {
    /// The rule above for the host, with `mounted` the store or cache
    /// directory the container will read (`None` mounts nothing).
    pub(crate) fn resolve(ociman: ContainerManager, mounted: Option<&Path>) -> Option<Self> {
        let linux = cfg!(target_os = "linux");
        let rootless =
            ociman == ContainerManager::Docker && linux && identity::docker_is_rootless();
        let identity =
            identity::Identity::from_parts(Some(ociman), linux, rootless, identity::user_ids());
        Self::from_parts(
            &identity,
            rootless,
            mounted.and_then(path_owner),
            device_gids(),
        )
    }

    /// The pure mapping behind [`HardenedUser::resolve`]: `identity` as
    /// [`identity::Identity::from_parts`] gave it, `owner` the mounted
    /// directory's `(uid, gid)` when readable, `device_gids` from
    /// [`device_gids`]. `rootless` pins the docker `0:0` case, where the
    /// host owner must not override it and the device gids are dropped.
    pub(crate) fn from_parts(
        identity: &identity::Identity,
        rootless: bool,
        owner: Option<(u32, u32)>,
        device_gids: Vec<u32>,
    ) -> Option<Self> {
        match *identity {
            identity::Identity::User { uid, gid } => {
                let (uid, gid, device_gids) = if rootless {
                    (uid, gid, Vec::new())
                } else {
                    let (uid, gid) = owner.unwrap_or((uid, gid));
                    (uid, gid, device_gids)
                };
                Some(Self {
                    uid,
                    gid,
                    device_gids,
                })
            }
            identity::Identity::Image | identity::Identity::KeepId => None,
        }
    }

    /// The `run` flags: `--user`, a `--group-add` per device gid when
    /// `devices` are passed, and the cache roots under `/tmp`.
    fn args(&self, devices: bool) -> Vec<String> {
        let mut args = vec![
            "--user".to_string(),
            identity::Identity::user_arg(self.uid, self.gid),
        ];
        if devices {
            args.extend(
                self.device_gids
                    .iter()
                    .flat_map(|gid| ["--group-add".to_string(), gid.to_string()]),
            );
        }
        args.extend(
            HARDENED_USER_ENV
                .iter()
                .flat_map(|pair| ["-e".to_string(), pair.to_string()]),
        );
        args
    }
}

/// The environment a numeric `--user` gets so every cache lands on the
/// `/tmp` tmpfs: `HOME` (docker's default for an unknown uid is `/`),
/// vLLM's and Mesa's cache root, vLLM's and MIOpen's config root and
/// Triton's kernel cache. `USER` and `LOGNAME` are set because vLLM calls
/// `getpass.getuser()`, which raises for a uid with no passwd entry once
/// both are unset.
const HARDENED_USER_ENV: &[&str] = &[
    "HOME=/tmp",
    "XDG_CACHE_HOME=/tmp/.cache",
    "XDG_CONFIG_HOME=/tmp/.config",
    "TRITON_CACHE_DIR=/tmp/.triton",
    "USER=llmman",
    "LOGNAME=llmman",
];

/// `(uid, gid)` owning `path`, when readable.
#[cfg(unix)]
fn path_owner(path: &Path) -> Option<(u32, u32)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.uid(), meta.gid()))
}

#[cfg(not(unix))]
fn path_owner(_path: &Path) -> Option<(u32, u32)> {
    None
}

/// The host gid of each existing GPU device node a backend passes:
/// `/dev/kfd` (ROCm) and `/dev/dri/renderD*`, `/dev/dri/card*` (ROCm,
/// Vulkan); sorted and deduplicated.
#[cfg(unix)]
fn device_gids() -> Vec<u32> {
    use std::os::unix::fs::MetadataExt;
    let mut nodes = vec![std::path::PathBuf::from("/dev/kfd")];
    if let Ok(dir) = std::fs::read_dir("/dev/dri") {
        nodes.extend(dir.flatten().map(|e| e.path()).filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD") || n.starts_with("card"))
        }));
    }
    let mut gids: Vec<u32> = nodes
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.gid())
        .collect();
    gids.sort_unstable();
    gids.dedup();
    gids
}

#[cfg(not(unix))]
fn device_gids() -> Vec<u32> {
    Vec::new()
}

/// Whether the daemon runs on Linux, where the container engine may sit
/// behind SELinux: the `linux` of [`hardened_args`].
const LINUX: bool = cfg!(target_os = "linux");

/// The hardened block of a `run` argv: [`hardened_args`] for
/// `engine_args` (read-only unless they pass `--gpus`) and `tmpfs` on
/// this host, then `user`'s flags ([`HardenedUser::args`], with the
/// device groups when `engine_args` pass a device).
fn hardened_flags(
    engine_args: &[String],
    tmpfs: &[&str],
    user: Option<&HardenedUser>,
) -> Vec<String> {
    let mut args = hardened_args(!passes_gpus(engine_args), LINUX, tmpfs);
    if let Some(user) = user {
        args.extend(user.args(passes_devices(engine_args)));
    }
    args
}

/// The suffix a hardened container's failure carries, so one that exits
/// only because of the flags (a store written with umask 077 is
/// unreadable once `--cap-drop all` removes CAP_DAC_OVERRIDE from the
/// container's root) names them and the fixes: `flags` the hardened
/// part of the argv the container was run with ([`hardened_flags`], plus
/// the [`engine_scratch_tmpfs`] mounts when any were added), `mounted`
/// the store or cache directory it read (`None` for a run mounting
/// nothing), and `user` the `--user` the run carried: a non-root uid
/// gets a `setfacl` hint granting that uid read access; no `--user` or
/// uid 0 (which rootless docker maps to the host user) is told the path
/// must be readable by the user the container runs as.
pub(crate) fn hardened_note(
    flags: &[String],
    mounted: Option<&str>,
    user: Option<&HardenedUser>,
) -> String {
    let fix = match (mounted, user) {
        (Some(path), Some(HardenedUser { uid, .. })) if *uid != 0 => {
            format!("setfacl -R -m u:{uid}:rX {path} lets the container read it as uid {uid}, and ")
        }
        (Some(path), _) => {
            format!("{path} must be readable by the user the container runs as, and ")
        }
        (None, _) => String::new(),
    };
    format!(
        "started hardened ({}); {fix}--no-hardened turns these flags off",
        flags.join(" ")
    )
}

/// Which hardened container a [`spawn_hardened_note`] describes: vLLM
/// ([`spawn_engine`] with a `VLLM_` prefix) mounts [`ENGINE_TMPFS`] plus
/// the [`engine_scratch_tmpfs`] and follows the host backend's `--gpus`;
/// SGLang the same without the scratch tmpfs; a llama.cpp container
/// ([`spawn`], or [`spawn_mediagen`] with the detected backend) mounts
/// [`LLAMA_TMPFS`] and follows the same probe; the speech worker
/// ([`spawn_mediagen`] with [`SPEECH_BACKEND`]) never passes a GPU, so
/// it is read-only on every host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HardenedSpawn {
    LlamaServer,
    Speech,
    Vllm,
    Sglang,
}

impl HardenedSpawn {
    /// [`hardened_note`] with the flags [`run_args`] applied for this
    /// container on a host whose probe returned `host`, run as `user`
    /// ([`HardenedUser::resolve`]), with `scratch_tmpfs` the
    /// [`engine_scratch_tmpfs`] mounts (used by [`HardenedSpawn::Vllm`]
    /// only), reading `mounted`.
    fn note(
        self,
        host: GpuBackend,
        user: Option<&HardenedUser>,
        scratch_tmpfs: &[String],
        mounted: &str,
    ) -> String {
        let mut flags = match self {
            Self::Vllm | Self::Sglang => hardened_flags(
                &VllmBackend::from_gpu(host).engine_args(),
                ENGINE_TMPFS,
                user,
            ),
            Self::LlamaServer => {
                let engine_args = host.engine_args();
                hardened_flags(&engine_args, &llama_tmpfs(&engine_args), user)
            }
            Self::Speech => {
                let engine_args = SPEECH_BACKEND.engine_args();
                hardened_flags(&engine_args, &llama_tmpfs(&engine_args), user)
            }
        };
        if self == Self::Vllm {
            for tmpfs in scratch_tmpfs {
                flags.extend(["--tmpfs".to_string(), tmpfs.clone()]);
            }
        }
        hardened_note(&flags, Some(mounted), user)
    }
}

/// [`hardened_note`] for a container `ociman` started on this host,
/// naming the flags `spawn` was run with (`--read-only` follows the
/// backend the container was given at spawn time, not only the host
/// probe; the `--user` block is resolved again for `mounted`, the
/// directory the spawn mounted and resolved its own `--user` against;
/// the scratch tmpfs follow [`VLLM_SCRATCH_VARS`] as [`spawn_engine`]
/// read them, a malformed value dropping that run's list).
pub(crate) fn spawn_hardened_note(
    spawn: HardenedSpawn,
    ociman: ContainerManager,
    mounted: &Path,
) -> String {
    let user = HardenedUser::resolve(ociman, Some(mounted));
    let scratch_tmpfs =
        engine_scratch_tmpfs("VLLM_", true, |name| std::env::var(name).ok()).unwrap_or_default();
    spawn.note(
        detect_backend(),
        user.as_ref(),
        &scratch_tmpfs,
        &mounted.display().to_string(),
    )
}

/// The hardened `run` flags: every capability dropped, no privilege
/// gain through setuid binaries, (`linux`) no SELinux labelling, and
/// (`read_only`) a read-only rootfs with a tmpfs on each of `tmpfs`.
/// Each tmpfs gets `exec`: docker and podman both mount `--tmpfs`
/// `noexec` by default, and vLLM's inductor and Triton load compiled
/// `.so` files out of their caches.
///
/// `--security-opt label=disable` lets a container on an SELinux host
/// read the read-only model and store mounts without relabelling the
/// user's files (`:z`), as the launch sandbox does (`docs/sandbox.md`,
/// SELinux). It goes on docker and podman alike, as there.
///
/// `read_only` is off for a container that passes `--gpus`: crun before
/// 1.26 applies the read-only remount before the NVIDIA toolkit's
/// createContainer hooks write `/etc` and `/usr/lib64`
/// (NVIDIA/nvidia-container-toolkit#2131, containers/crun#1924).
pub(crate) fn hardened_args(read_only: bool, linux: bool, tmpfs: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "--cap-drop".into(),
        "all".into(),
        "--security-opt".into(),
        "no-new-privileges".into(),
    ];
    if linux {
        args.extend(["--security-opt".into(), "label=disable".into()]);
    }
    if read_only {
        args.push("--read-only".into());
    }
    args.extend(
        tmpfs
            .iter()
            .flat_map(|path| ["--tmpfs".to_string(), format!("{path}:exec")]),
    );
    args
}

/// `-e NAME` for each GPU-visibility variable and each of
/// `passthrough_vars` set in our environment.
fn forwarded_env_args(passthrough_vars: &[&str]) -> Vec<String> {
    crate::cmd::serve::GPU_VISIBLE_DEVICE_VARS
        .iter()
        .chain(passthrough_vars)
        .filter(|var| std::env::var_os(var).is_some())
        .flat_map(|var| ["-e".to_string(), var.to_string()])
        .collect()
}

impl ContainerEngine {
    /// The safetensors engines' image, launcher (`--entrypoint`, then
    /// argv ahead of the serve flags) and the env-var prefix forwarded
    /// into the container; `None` for llama-server (see [`spawn`]).
    /// `--entrypoint` is explicit because a `--vllm-image` may have another
    /// one, `vllm/vllm-omni`'s is empty and `lmsysorg/sglang`'s a shell;
    /// `python3 -m sglang.launch_server` is SGLang's own Docker recipe.
    fn launcher(self) -> Option<(&'static [&'static str], &'static str)> {
        match self {
            ContainerEngine::LlamaServer | ContainerEngine::Speech => None,
            ContainerEngine::Vllm | ContainerEngine::VllmOmni => Some((&["vllm"], "VLLM_")),
            ContainerEngine::Sglang => {
                Some((&["python3", "-m", "sglang.launch_server"], "SGLANG_"))
            }
        }
    }
}

/// The safetensors counterpart of [`spawn`]: `engine` (`Vllm`, `VllmOmni`
/// or `Sglang`) serving a directory mounted at `/models`, in the image
/// [`VllmBackend`] picks for it. `serve_args` builds the argv after the
/// launcher from the in-container model dir and bind address. The
/// engine's own env vars (`VLLM_*` / `SGLANG_*`) are forwarded, as a local
/// child would inherit them, plus the Hub token variables. `vllm_image`
/// is `--vllm-image`; the GPU flags still follow the host probe. `draft` is
/// a draft model's directory, mounted at [`ENGINE_DRAFT_DIR`].
#[allow(clippy::too_many_arguments)]
pub fn spawn_engine(
    ociman: ContainerManager,
    engine: ContainerEngine,
    model_dir: &Path,
    draft: Option<&Path>,
    version: Option<&str>,
    vllm_image: Option<&str>,
    port: u16,
    cpus: Option<f64>,
    hardened: bool,
    serve_args: impl FnOnce(&str, &str) -> Vec<String>,
) -> Result<Container> {
    let backend = VllmBackend::detect();
    let image = backend.engine_image(engine, version, vllm_image)?;
    let Some((launcher, env_prefix)) = engine.launcher() else {
        unreachable!("LlamaServer and Speech bailed above");
    };
    eprintln!(
        "[llmman] {}: detected {:?}, using image {:?}",
        ociman.binary(),
        backend,
        image
    );
    let model_dir = mount_source(model_dir)?;
    let vars: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| {
            k.starts_with(env_prefix) || matches!(k.as_str(), "HF_TOKEN" | "HUGGING_FACE_HUB_TOKEN")
        })
        .collect();
    let vars: Vec<&str> = vars.iter().map(String::as_str).collect();
    let scratch_tmpfs = engine_scratch_tmpfs(env_prefix, hardened, |name| std::env::var(name).ok())
        .map_err(anyhow::Error::msg)?;
    let user = hardened
        .then(|| HardenedUser::resolve(ociman, Some(Path::new(&model_dir))))
        .flatten();
    let mut prefix = run_args(
        backend.engine_args(),
        port,
        &vars,
        cpus,
        hardened,
        user.as_ref(),
        ENGINE_TMPFS,
    );
    if let Some(dir) = draft {
        let dir = mount_source(dir)?;
        prefix.extend(["-v".into(), format!("{dir}:{ENGINE_DRAFT_DIR}:ro")]);
    }
    let mut container = run(
        ociman,
        engine_run_args(
            prefix,
            &scratch_tmpfs,
            image.clone(),
            launcher,
            &model_dir,
            serve_args,
        ),
    )?;
    container.image = Some(image);
    Ok(container)
}

/// A bind-mount source: absolute (a relative `-v` source is a named
/// volume to the engine, and `LLMMAN_MODELS` may be relative) and UTF-8.
fn mount_source(dir: &Path) -> Result<String> {
    let dir = dir
        .canonicalize()
        .with_context(|| format!("resolving {}", dir.display()))?;
    dir.to_str()
        .map(str::to_owned)
        .with_context(|| format!("{} is not valid UTF-8", dir.display()))
}

/// [`spawn_engine`]'s argv after [`run_args`]'s `run` prefix, split out
/// so the ordering (`scratch_tmpfs` from [`engine_scratch_tmpfs`], then
/// `-v`/`--entrypoint` before the image, the launcher's rest and serve
/// flags after) is testable without an engine.
fn engine_run_args(
    mut args: Vec<String>,
    scratch_tmpfs: &[String],
    image: String,
    launcher: &[&str],
    model_dir: &str,
    serve_args: impl FnOnce(&str, &str) -> Vec<String>,
) -> Vec<String> {
    for tmpfs in scratch_tmpfs {
        args.extend(["--tmpfs".to_string(), tmpfs.clone()]);
    }
    args.extend([
        "-v".into(),
        format!("{model_dir}:{ENGINE_MODEL_DIR}:ro"),
        "--entrypoint".into(),
        launcher[0].into(),
        image,
    ]);
    args.extend(launcher[1..].iter().map(|a| a.to_string()));
    args.extend(serve_args(ENGINE_MODEL_DIR, "0.0.0.0"));
    args
}

fn run(ociman: ContainerManager, args: Vec<String>) -> Result<Container> {
    run_via(ociman.binary().into(), args)
}

/// [`run`] with the runtime CLI given as a path, so a test can stand in
/// for it. `args` starts with `run`; the container gets a name of our own
/// choosing right after it, which is how [`Container`] reaches it later.
fn run_via(cli: PathBuf, mut args: Vec<String>) -> Result<Container> {
    debug_assert_eq!(args.first().map(String::as_str), Some("run"));
    let name = container_name();
    args.splice(1..1, ["--name".to_string(), name.clone()]);
    crate::debug_log!("spawning {} {}", cli.display(), args.join(" "));
    // Piped, not inherited, so cmd::serve can tail the container's
    // startup output (an OOM abort, a missing library, ...) exactly as it
    // does a local llama-server's. With `-t` the CLI merges the
    // container's stdout+stderr onto its own stdout, CRLF-terminated.
    let child = tokio::process::Command::new(&cli)
        .args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn {} {}", cli.display(), args.join(" ")))?;
    Ok(Container {
        child,
        cli,
        name,
        image: None,
        create_wait: CREATE_WAIT,
        unconfirmed: false,
        stop: StopState::Running,
    })
}

/// A name no other container of this daemon, or of an earlier one that
/// left a container behind, carries.
fn container_name() -> String {
    static SEQ: AtomicU32 = AtomicU32::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    format!(
        "llmman-{}-{}-{nanos:x}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

/// A container started by `<cli> run`: the attached CLI process, which
/// derefs to its [`tokio::process::Child`] for the output and the exit
/// status, and the container's name.
///
/// The CLI is only a client of the container runtime. Signalling it (or
/// killing it, which cannot be forwarded at all) does not reliably stop
/// the container, which the runtime's daemon owns and which keeps its
/// memory until it is told to stop by name. So the container is stopped
/// and removed by name ([`Container::stop`]), and dropping a `Container`
/// does the same without waiting, so no way of discarding a backend
/// (eviction, an expired keep-alive, a failed start, a request that gave
/// up, the daemon exiting) can leave one running.
pub struct Container {
    child: tokio::process::Child,
    cli: PathBuf,
    name: String,
    /// The image of an engine [`spawn_engine`] started.
    image: Option<String>,
    create_wait: Duration,
    /// A stop that could not confirm the container gone.
    unconfirmed: bool,
    stop: StopState,
}

enum StopState {
    Running,
    Stopping(std::thread::JoinHandle<bool>),
    Gone,
}

impl std::ops::Deref for Container {
    type Target = tokio::process::Child;
    fn deref(&self) -> &Self::Target {
        &self.child
    }
}

impl std::ops::DerefMut for Container {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.child
    }
}

impl Drop for Container {
    fn drop(&mut self) {
        self.begin_stop();
    }
}

/// How long the runtime lets the engine shut down after SIGTERM before it
/// kills it.
const STOP_GRACE_SECS: &str = "10";
/// How long a stop keeps looking for a container the CLI has not created
/// yet.
const CREATE_WAIT: Duration = Duration::from_secs(10);
/// How long, after that, a container that never showed up is still watched
/// for: a runtime may finish a slow create (an image pull) later.
const LATE_CREATE_WAIT: Duration = Duration::from_secs(300);
const LATE_CREATE_POLL: Duration = Duration::from_secs(2);
/// How long a `stop` may take before it is killed: the grace period plus
/// slack. A stalled CLI cannot hang an unload or the daemon's shutdown.
const STOP_TIMEOUT: Duration = Duration::from_secs(12);
/// How long the forced removal may take.
const RM_TIMEOUT: Duration = Duration::from_secs(3);
/// The most one container's cleanup takes, retries included. The daemon
/// waits this long at exit, so a stalled `stop` still leaves time for the
/// removal.
pub(crate) const CLEANUP_BUDGET: Duration = Duration::from_secs(15);
/// Stops under way, for [`wait_for_stops`].
static STOPS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

struct InFlight;

impl InFlight {
    fn new() -> Self {
        STOPS_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        InFlight
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        STOPS_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Waits, up to `timeout`, for every stop started by a dropped or stopped
/// [`Container`] to finish. The daemon calls it before exiting, since a
/// stop runs on a thread of its own.
pub fn wait_for_stops(timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while STOPS_IN_FLIGHT.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
}

impl Container {
    pub fn image(&self) -> Option<&str> {
        self.image.as_deref()
    }

    /// The container's name, for the runtime's own commands.
    #[cfg(all(test, unix))]
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Whether a stop failed to confirm the container gone: its client is
    /// dead, but the container may still run.
    pub(crate) fn cleanup_unconfirmed(&self) -> bool {
        self.unconfirmed
    }

    /// Starts stopping and removing the container on a thread of its own,
    /// once; returns at once.
    fn begin_stop(&mut self) {
        if !matches!(self.stop, StopState::Running) {
            return;
        }
        // Until when the container may still appear: the runtime can finish
        // a create after its client is gone.
        let retry_until = match self.child.try_wait() {
            // Ends a create that is still in flight; the loop below finds
            // whatever it already made.
            Ok(None) => {
                let _ = self.child.start_kill();
                Instant::now() + self.create_wait
            }
            // A client killed by a signal may have left its request behind.
            Ok(Some(status)) if status.code().is_none() => Instant::now() + self.create_wait,
            _ => Instant::now(),
        };
        let (cli, name) = (self.cli.clone(), self.name.clone());
        let in_flight = InFlight::new();
        let (thread_cli, thread_name) = (cli.clone(), name.clone());
        let handle = std::thread::Builder::new()
            .name("container-stop".into())
            .spawn(move || {
                let _in_flight = in_flight;
                remove_container(&thread_cli, &thread_name, retry_until)
            });
        self.stop = match handle {
            Ok(handle) => StopState::Stopping(handle),
            // A thread that cannot be had is no reason to leave the container.
            Err(_) => Self::settled(remove_container(&cli, &name, retry_until)),
        };
    }

    fn settled(gone: bool) -> StopState {
        if gone {
            StopState::Gone
        } else {
            StopState::Running
        }
    }

    /// Stops the container and waits until it is gone, then reaps the CLI
    /// process, so the memory is free when this returns. Fails when the
    /// runtime cannot confirm the container is gone; it may still hold its
    /// memory, and the next `stop` or the drop tries again.
    pub async fn stop(&mut self) -> Result<()> {
        self.begin_stop();
        match std::mem::replace(&mut self.stop, StopState::Running) {
            StopState::Stopping(handle) => {
                let gone = tokio::task::spawn_blocking(move || handle.join().unwrap_or(false))
                    .await
                    .unwrap_or(false);
                self.stop = Self::settled(gone);
            }
            other => self.stop = other,
        }
        // The CLI exits with its container; this reaps it, and ends one
        // whose container never came up.
        let _ = self.child.kill().await;
        self.unconfirmed = !matches!(self.stop, StopState::Gone);
        anyhow::ensure!(
            !self.unconfirmed,
            "could not confirm that container {} is gone",
            self.name
        );
        Ok(())
    }
}

/// Stops `name` (SIGTERM to the engine, then SIGKILL after
/// [`STOP_GRACE_SECS`]) and removes it. The container is `--rm`, so the
/// runtime removes it by itself once it exits; the forced removal is for
/// one that was created and never started, or whose removal hung. Both
/// fail for a container that no longer exists, which is the goal reached,
/// so a failure is only retried until `retry_until`, while the CLI that
/// creates the container may not have yet. The whole cleanup stays within
/// [`CLEANUP_BUDGET`]. Returns whether the container is confirmed gone; one
/// that never appeared while its create may be in flight is then watched
/// for by [`reap_late_container`].
fn remove_container(cli: &Path, name: &str, retry_until: Instant) -> bool {
    let creating = retry_until > Instant::now();
    let end = Instant::now() + CLEANUP_BUDGET;
    let left = || end.saturating_duration_since(Instant::now());
    loop {
        // Whatever `stop` takes, the removal keeps its time.
        let stop_timeout = STOP_TIMEOUT.min(left().saturating_sub(RM_TIMEOUT));
        let stopped = runtime_ok(
            cli,
            &["stop", "--time", STOP_GRACE_SECS, name],
            stop_timeout,
        );
        let removed = runtime_ok(cli, &["rm", "--force", name], RM_TIMEOUT.min(left()));
        if stopped == Some(true) || removed == Some(true) {
            return true;
        }
        // The CLI itself will not run, and said so.
        if stopped.is_none() {
            return false;
        }
        if Instant::now() >= retry_until {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    // Both commands fail for a container that is gone and for a runtime
    // that cannot be reached; only a listing that comes back empty tells
    // them apart.
    let gone = confirmed_gone(cli, name, Duration::from_secs(2).min(left()));
    if !gone {
        eprintln!("[llmman] warning: could not confirm that container {name} is gone");
    } else if creating {
        reap_late_container(cli, name);
    }
    gone
}

/// Removes, on a thread of its own, a container that appears within
/// [`LATE_CREATE_WAIT`]: killing the CLI does not stop a runtime that has the
/// create in hand. Like any stop, the daemon waits for it at exit, up to
/// [`CLEANUP_BUDGET`].
fn reap_late_container(cli: &Path, name: &str) {
    let (cli, name, in_flight) = (cli.to_owned(), name.to_owned(), InFlight::new());
    let _ = std::thread::Builder::new()
        .name("container-late-reap".into())
        .spawn(move || {
            let _in_flight = in_flight;
            let until = Instant::now() + LATE_CREATE_WAIT;
            while Instant::now() < until {
                std::thread::sleep(LATE_CREATE_POLL);
                if container_listed(&cli, &name, Duration::from_secs(2)) == Some(true)
                    && remove_container(&cli, &name, Instant::now())
                {
                    return;
                }
            }
        });
}

/// Whether the runtime lists a container called `name`; `None` when it does
/// not answer.
fn container_listed(cli: &Path, name: &str, timeout: Duration) -> Option<bool> {
    let filter = format!("name=^{name}$");
    match runtime_output(
        cli,
        &["ps", "--all", "--quiet", "--filter", &filter],
        timeout,
    ) {
        Some((true, out)) => Some(!out.trim().is_empty()),
        _ => None,
    }
}

/// Whether the runtime answers and lists no container called `name`.
fn confirmed_gone(cli: &Path, name: &str, timeout: Duration) -> bool {
    container_listed(cli, name, timeout) == Some(false)
}

/// Whether `<cli> <args>` succeeded; `None` when it could not be run, which
/// is logged. The command is killed after `timeout` and reported as failed.
/// Not a [`crate::childproc`] child: those are refused once the daemon is
/// stopping, which is when this matters most. Its own process group, so a
/// Ctrl-C in the daemon's terminal does not cut it short.
fn runtime_ok(cli: &Path, args: &[&str], timeout: Duration) -> Option<bool> {
    runtime_output(cli, args, timeout).map(|(ok, _)| ok)
}

/// [`runtime_ok`], with what the command printed on stdout.
fn runtime_output(cli: &Path, args: &[&str], timeout: Duration) -> Option<(bool, String)> {
    let mut cmd = std::process::Command::new(cli);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    let warn = |what: &dyn std::fmt::Display| {
        eprintln!(
            "[llmman] warning: {} {} {what}",
            cli.display(),
            args.join(" ")
        );
    };
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            warn(&format_args!("failed: {e}"));
            return None;
        }
    };
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = std::io::Read::read_to_string(&mut stdout, &mut out);
                }
                return Some((status.success(), out));
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) => {
                warn(&"timed out");
                let _ = child.kill();
                let _ = child.wait();
                return Some((false, String::new()));
            }
            Err(e) => {
                warn(&format_args!("failed: {e}"));
                return None;
            }
        }
    }
}

/// Runs this binary as `model_ref`'s backend (`llmman serve MODEL --port
/// PORT`: the media backend of a diffusion model, the speech worker of a
/// Canary GGUF) inside the image [`spawn`] would use: it carries the
/// ggml/llama libraries (in `/app`, next to `llama-server`), and for CUDA
/// the runtime too. The binary, store and cache are bind-mounted read-only
/// at their host paths. The image's glibc must be at least the host's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_mediagen(
    ociman: ContainerManager,
    backend: GpuBackend,
    model_ref: &str,
    store_path: &Path,
    cache_path: &Path,
    llama_cpp_version: &LlamaPin,
    port: u16,
    cpus: Option<f64>,
    hardened: bool,
) -> Result<Container> {
    let image = backend.image_ref(llama_cpp_version);
    eprintln!(
        "[llmman] {}: {:?} backend, using image {:?} for {model_ref}'s worker",
        ociman.binary(),
        backend,
        image
    );
    let exe = std::env::current_exe().context("locating the llmman binary")?;
    let utf8 = |p: &Path| -> Result<String> {
        p.to_str()
            .map(str::to_owned)
            .with_context(|| format!("{} is not valid UTF-8", p.display()))
    };
    let (exe, store, cache) = (utf8(&exe)?, utf8(store_path)?, utf8(cache_path)?);
    let user = hardened
        .then(|| HardenedUser::resolve(ociman, Some(store_path)))
        .flatten();
    let args = mediagen_run_args(
        backend,
        image,
        &exe,
        &store,
        &cache,
        model_ref,
        port,
        cpus,
        hardened,
        user.as_ref(),
    );
    run(ociman, args)
}

/// [`spawn_mediagen`]'s full argv, split out so the worker's mounts, env
/// and hardened block are testable without an engine.
#[allow(clippy::too_many_arguments)]
fn mediagen_run_args(
    backend: GpuBackend,
    image: String,
    exe: &str,
    store: &str,
    cache: &str,
    model_ref: &str,
    port: u16,
    cpus: Option<f64>,
    hardened: bool,
    user: Option<&HardenedUser>,
) -> Vec<String> {
    let passthrough = [
        crate::cmd::serve::LLAMA_CPP_ENV_PASSTHROUGH_VARS,
        crate::cmd::serve::MEDIAGEN_ENV_PASSTHROUGH_VARS,
    ]
    .concat();
    let engine_args = backend.engine_args();
    let tmpfs = llama_tmpfs(&engine_args);
    let mut args = run_args(
        engine_args,
        port,
        &passthrough,
        cpus,
        hardened,
        user,
        &tmpfs,
    );
    args.extend([
        "-v".into(),
        format!("{exe}:/usr/local/bin/llmman:ro"),
        "-v".into(),
        format!("{store}:{store}:ro"),
        "-v".into(),
        format!("{cache}:{cache}:ro"),
        "-e".into(),
        format!("LLMMAN_MODELS={store}"),
        "-e".into(),
        "PATH=/app:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
        "--entrypoint".into(),
        "/usr/local/bin/llmman".into(),
        image,
        "serve".into(),
        model_ref.into(),
        "--port".into(),
        port.to_string(),
        "--host".into(),
        "0.0.0.0".into(),
        // The image's /app/llama-server, not a download inside it.
        "--runtime".into(),
        "path".into(),
    ]);
    args
}

/// A stand-in container runtime CLI for tests, as a script in a directory
/// of its own: it records every command line, and its `run` starts a
/// "container" (a `sleep`) that outlives the client, as a real one does,
/// until `stop` or `rm` is given its name.
#[cfg(all(test, unix))]
pub(crate) mod fake_runtime {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    pub(crate) struct FakeRuntime {
        dir: PathBuf,
    }

    const SCRIPT: &str = r#"#!/bin/sh
dir=$(dirname "$0")
echo "$*" >> "$dir/commands.log"
case "$1" in
  run)
    # `run --name <name> ...`
    name=$3
    # The daemon creates it even if the client is killed meanwhile.
    (
      sleep "$(cat "$dir/create-delay" 2>/dev/null || echo 0)"
      sleep 300 &
      echo $! > "$dir/$name.pid"
    ) &
    touch "$dir/$name.client"
    wait
    # The attached client lives as long as its container.
    while [ -f "$dir/$name.pid" ]; do sleep 0.05; done
    ;;
  ps)
    for name; do :; done
    name=${name#name=^}
    name=${name%\$}
    if [ -f "$dir/unreachable" ]; then
      echo "Cannot connect to the daemon" >&2
      exit 1
    fi
    [ -f "$dir/$name.pid" ] && echo abc123
    exit 0
    ;;
  stop|rm)
    for name; do :; done
    if [ -f "$dir/unreachable" ]; then
      echo "Cannot connect to the daemon" >&2
      exit 1
    fi
    if [ ! -f "$dir/$name.pid" ]; then
      echo "Error: No such container: $name" >&2
      exit 1
    fi
    [ "$1" = stop ] && sleep "$(cat "$dir/stop-delay" 2>/dev/null || echo 0)"
    kill "$(cat "$dir/$name.pid")"
    rm -f "$dir/$name.pid"
    echo "$name" >> "$dir/killed.log"
    ;;
  pull)
    [ ! -f "$dir/unreachable" ]
    ;;
  image)
    # `image inspect --format {{.Id}} <image>`
    [ "$5" = local-image ] && echo sha256:abc123
    ;;
esac
"#;

    impl FakeRuntime {
        pub(crate) fn new(test: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "llmman-fake-runtime-{test}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let cli = dir.join("docker");
            std::fs::write(&cli, SCRIPT).unwrap();
            std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
            // A fork in another test while the script was open for writing
            // leaves it "text file busy" to exec for a moment.
            for attempt in 0.. {
                match std::process::Command::new(&cli).arg("version").status() {
                    Ok(_) => break,
                    Err(e) if e.raw_os_error() == Some(26) && attempt < 100 => {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(e) => panic!("the fake runtime will not run: {e}"),
                }
            }
            let _ = std::fs::remove_file(dir.join("commands.log"));
            Self { dir }
        }

        pub(crate) fn cli(&self) -> PathBuf {
            self.dir.join("docker")
        }

        /// Points `container` at a runtime CLI that does not exist, so its
        /// stop cannot be confirmed.
        pub(crate) fn lose_cli(container: &mut Container) {
            container.cli = PathBuf::from("/nonexistent/llmman-fake-runtime");
        }

        /// Makes every `ps` and `pull` fail, as with a daemon that is down.
        pub(crate) fn make_unreachable(&self) {
            std::fs::write(self.dir.join("unreachable"), "").unwrap();
        }

        /// How long `stop` takes to end its container.
        pub(crate) fn stop_delay(&self, secs: u32) {
            std::fs::write(self.dir.join("stop-delay"), secs.to_string()).unwrap();
        }

        /// How long `run` takes to create its container.
        pub(crate) fn create_delay(&self, secs: u32) {
            std::fs::write(self.dir.join("create-delay"), secs.to_string()).unwrap();
        }

        /// `<cli> run` the way [`run`] does it.
        pub(crate) fn run(&self) -> Container {
            run_via(
                self.dir.join("docker"),
                ["run", "--rm", "--init", "-t", "image"]
                    .map(String::from)
                    .to_vec(),
            )
            .unwrap()
        }

        /// The commands the runtime has been given, one line each.
        pub(crate) fn commands(&self) -> Vec<String> {
            std::fs::read_to_string(self.dir.join("commands.log"))
                .unwrap_or_default()
                .lines()
                .map(str::to_owned)
                .collect()
        }

        /// The containers that `stop` or `rm` ended.
        pub(crate) fn ended_containers(&self) -> Vec<String> {
            std::fs::read_to_string(self.dir.join("killed.log"))
                .unwrap_or_default()
                .lines()
                .map(str::to_owned)
                .collect()
        }

        fn container_pid(&self, name: &str) -> Option<u32> {
            std::fs::read_to_string(self.dir.join(format!("{name}.pid")))
                .ok()?
                .trim()
                .parse()
                .ok()
        }

        /// Waits until the client has asked for the container.
        pub(crate) fn requested(&self, container: &Container) {
            let marker = self.dir.join(format!("{}.client", container.name()));
            let deadline = Instant::now() + Duration::from_secs(30);
            while !marker.exists() {
                assert!(Instant::now() < deadline, "the client never ran");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        /// Waits for the container to be started, and returns its pid.
        pub(crate) fn started(&self, container: &Container) -> u32 {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                if let Some(pid) = self.container_pid(container.name()) {
                    return pid;
                }
                assert!(Instant::now() < deadline, "the container never started");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    impl Drop for FakeRuntime {
        fn drop(&mut self) {
            for entry in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "pid") {
                    if let Some(pid) = std::fs::read_to_string(&path)
                        .ok()
                        .and_then(|s| s.trim().parse::<i32>().ok())
                    {
                        // SAFETY: a pid this test's fake runtime started.
                        unsafe { libc::kill(pid, libc::SIGKILL) };
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Whether the process is gone, or only a zombie waiting to be reaped.
    pub(crate) fn ended(pid: u32) -> bool {
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            return stat
                .rsplit(')')
                .next()
                .is_some_and(|rest| rest.trim_start().starts_with('Z'));
        }
        // SAFETY: signal 0 only checks that the pid exists.
        unsafe { libc::kill(pid as i32, 0) != 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An explicit `--llama-cpp-version <tag>`.
    fn pin(tag: &str) -> LlamaPin {
        LlamaPin::Explicit(tag.to_owned())
    }

    #[test]
    fn last_output_line_drops_control_sequences_and_redraws() {
        let out = b"Pulling\r\n\x1b[1A\x1b[2K\rabc: Downloading  1MB/3MB\r\x1b[1B\x1b[1A\x1b[2K\rError response from daemon: denied \r\n\r\n";
        assert_eq!(
            last_output_line(out).as_deref(),
            Some("Error response from daemon: denied")
        );
        assert_eq!(last_output_line(b"\x1b[2K\r\n"), None);
        assert_eq!(last_output_line(b""), None);
    }

    /// A pty is a terminal to the program on it, of the width asked for,
    /// and everything it prints reaches the sink, carriage returns and all.
    #[cfg(unix)]
    #[test]
    fn run_on_pty_gives_the_program_a_terminal_and_relays_its_output() {
        let mut sink = Vec::new();
        let run = run_on_pty(
            "sh",
            &[
                "-c",
                "test -t 1 && stty size; printf 'half\\rdone\\n'; echo 'boom: nope' >&2; exit 3",
            ],
            97,
            &mut sink,
        )
        .unwrap();
        let text = String::from_utf8_lossy(&sink);
        assert!(text.contains("24 97"), "got: {text:?}");
        assert!(text.contains("half\rdone"), "got: {text:?}");
        assert!(!run.success);
        assert_eq!(run.last_line.as_deref(), Some("boom: nope"));
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_pull_falls_back_to_the_local_image() {
        let runtime = fake_runtime::FakeRuntime::new("pull");
        let cli = runtime.cli();
        let cli = cli.to_str().unwrap();
        pull_or_use_local(cli, "local-image").unwrap();
        assert_eq!(runtime.commands(), ["pull local-image"]);
        runtime.make_unreachable();
        pull_or_use_local(cli, "local-image").unwrap();
        let err = pull_or_use_local(cli, "new-image").unwrap_err();
        assert!(err.to_string().contains("pull new-image failed"), "{err:#}");
    }

    #[cfg(unix)]
    #[test]
    fn run_on_pty_reports_success() {
        let mut sink = Vec::new();
        let run = run_on_pty("sh", &["-c", "echo ok"], 80, &mut sink).unwrap();
        assert!(run.success);
        assert_eq!(run.last_line.as_deref(), Some("ok"));
    }

    #[test]
    fn run_on_pty_reports_a_missing_program() {
        let err = run_on_pty("llmman-no-such-program", &[], 80, &mut Vec::new());
        assert!(err.is_err());
    }

    #[test]
    fn cuda_major_12_picks_cuda12_image() {
        assert_eq!(
            backend_from_hostgpu(HostGpu::Cuda { major: 12 }),
            GpuBackend::Cuda12
        );
        assert_eq!(GpuBackend::Cuda12.image_tag(), "server-cuda");
    }

    #[test]
    fn cuda_major_13_picks_cuda13_image() {
        assert_eq!(
            backend_from_hostgpu(HostGpu::Cuda { major: 13 }),
            GpuBackend::Cuda13
        );
        assert_eq!(GpuBackend::Cuda13.image_tag(), "server-cuda13");
    }

    #[test]
    fn cuda_major_above_13_still_picks_cuda13_image() {
        // No cuda14+ image exists yet -- a future driver reporting a
        // higher major version should still bucket into the newer of the
        // two published images rather than falling back to cuda12.
        assert_eq!(
            backend_from_hostgpu(HostGpu::Cuda { major: 14 }),
            GpuBackend::Cuda13
        );
    }

    #[test]
    fn non_cuda_hostgpu_variants_map_to_their_matching_backend() {
        assert_eq!(backend_from_hostgpu(HostGpu::Rocm), GpuBackend::Rocm);
        assert_eq!(backend_from_hostgpu(HostGpu::Opencl), GpuBackend::Cpu);
        assert_eq!(backend_from_hostgpu(HostGpu::Vulkan), GpuBackend::Vulkan);
        assert_eq!(backend_from_hostgpu(HostGpu::None), GpuBackend::Cpu);
        assert_eq!(backend_from_hostgpu(HostGpu::Metal), GpuBackend::Cpu);
    }

    #[test]
    fn image_tags_match_docs_docker_md() {
        assert_eq!(GpuBackend::Cpu.image_tag(), "server");
        assert_eq!(GpuBackend::Cuda12.image_tag(), "server-cuda");
        assert_eq!(GpuBackend::Cuda13.image_tag(), "server-cuda13");
        assert_eq!(GpuBackend::Rocm.image_tag(), "server-rocm");
        assert_eq!(GpuBackend::Vulkan.image_tag(), "server-vulkan");
    }

    /// A GPU host without the toolkit refuses the engine for llama-server
    /// and accepts it for the CPU-only worker; without a GPU, or with the
    /// toolkit, both pass and the toolkit is not even looked for.
    #[test]
    fn the_cpu_only_probe_passes_where_the_toolkit_alone_refuses() {
        let err = gpu_gate(true, true, "docker", || false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("NVIDIA Container Toolkit"), "{err}");
        assert!(
            err.contains(
                "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
            ),
            "{err}"
        );
        gpu_gate(false, true, "docker", || false).unwrap();
        gpu_gate(true, true, "docker", || true).unwrap();
        gpu_gate(true, false, "docker", || {
            unreachable!("no GPU, no toolkit check")
        })
        .unwrap();
        gpu_gate(false, false, "docker", || {
            unreachable!("no GPU, no toolkit check")
        })
        .unwrap();
    }

    #[test]
    fn info_failure_explains_a_permission_error() {
        let stderr = "some warning\n\
            permission denied while trying to connect to the Docker daemon socket\n\
            errors pretty printing info\n";
        let message = info_failure("docker", stderr);
        assert!(
            message.contains(
                "docker info failed (is its daemon running?): permission denied while trying to connect to the Docker daemon socket"
            ),
            "{message}"
        );
        assert!(message.contains("docker group"), "{message}");
        assert!(
            message.contains("https://docs.docker.com/engine/install/linux-postinstall/"),
            "{message}"
        );
        assert!(!message.contains("some warning"), "{message}");
        // Podman has no such group.
        assert!(!info_failure("podman", stderr).contains("docker group"));
        assert!(
            !message.contains("errors pretty printing info"),
            "{message}"
        );
    }

    #[test]
    fn info_failure_prefers_an_error_line_then_the_first_line() {
        let message = info_failure(
            "docker",
            "warning\nError response from daemon: something failed\nanother line\n",
        );
        assert!(
            message.contains("Error response from daemon: something failed"),
            "{message}"
        );
        assert!(!message.contains("warning"), "{message}");

        let message = info_failure(
            "docker",
            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. \
             Is the docker daemon running?\nerrors pretty printing info\n",
        );
        assert!(
            message.contains("Cannot connect to the Docker daemon"),
            "{message}"
        );
        assert!(
            !message.contains("errors pretty printing info"),
            "{message}"
        );
        assert!(!message.contains("docker group"), "{message}");
    }

    #[test]
    fn info_failure_without_stderr_keeps_the_daemon_hint() {
        assert_eq!(
            info_failure("docker", ""),
            "docker info failed (is its daemon running?)"
        );
        assert_eq!(
            info_failure("podman", " \n\n"),
            "podman info failed (is its daemon running?)"
        );
    }

    #[cfg(unix)]
    fn script_cli(test: &str, body: &str) -> String {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "llmman-info-probe-{test}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("docker");
        std::fs::write(
            &path,
            format!("#!/bin/sh\nif [ \"$1\" = version ]; then exit 0; fi\n{body}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        for attempt in 0.. {
            match std::process::Command::new(&path).arg("version").output() {
                Ok(_) => break,
                Err(e) if e.raw_os_error() == Some(26) && attempt < 100 => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(e) => panic!("the fake CLI will not run: {e}"),
            }
        }
        path.to_string_lossy().into_owned()
    }

    /// A probe that writes more stderr than a pipe holds before exiting is
    /// drained while it runs, instead of blocking until the timeout.
    #[cfg(unix)]
    #[test]
    fn info_probe_drains_a_large_stderr_while_the_cli_runs() {
        let cli = script_cli(
            "drain",
            "yes noise | head -c 200000 >&2\n\
             echo 'permission denied while trying to connect to the daemon' >&2\n\
             exit 1",
        );
        let err = info_probe(&cli, Duration::from_secs(2))
            .unwrap_err()
            .to_string();
        assert!(err.contains("permission denied"), "{err}");
    }

    /// A descendant of the CLI can keep stderr open after the CLI exits;
    /// the probe still returns what was read within the grace period.
    #[cfg(unix)]
    #[test]
    fn info_probe_does_not_wait_for_a_descendant_holding_stderr() {
        let cli = script_cli(
            "descendant",
            "(sleep 10) &\necho 'Cannot connect to the Docker daemon' >&2\nexit 1",
        );
        let start = Instant::now();
        let err = info_probe(&cli, Duration::from_secs(2))
            .unwrap_err()
            .to_string();
        assert!(err.contains("Cannot connect to the Docker daemon"), "{err}");
        assert!(
            start.elapsed() < Duration::from_secs(4),
            "{:?}",
            start.elapsed()
        );
    }

    /// Invalid UTF-8 on stderr still leaves the readable diagnostic.
    #[cfg(unix)]
    #[test]
    fn info_probe_reads_invalid_utf8_stderr_lossily() {
        let cli = script_cli(
            "utf8",
            "printf 'bad \\377 bytes: permission denied\\n' >&2\nexit 1",
        );
        let err = info_probe(&cli, Duration::from_secs(2))
            .unwrap_err()
            .to_string();
        assert!(err.contains("permission denied"), "{err}");
    }

    /// Whatever GPU this host has, the speech worker's image is the CPU
    /// one, pinned like the others.
    #[test]
    fn speech_image_is_the_cpu_image_on_any_host() {
        assert_eq!(
            image_for(ContainerEngine::Speech, &pin("b9994"), None, None).unwrap(),
            GpuBackend::Cpu.image_ref(&pin("b9994"))
        );
        assert_eq!(
            image_for(ContainerEngine::Speech, &LlamaPin::Latest, None, None).unwrap(),
            GpuBackend::Cpu.image_ref(&LlamaPin::Latest)
        );
        assert_eq!(
            image_for(ContainerEngine::Speech, &LlamaPin::Default, None, None).unwrap(),
            GpuBackend::Cpu.image_ref(&LlamaPin::Default)
        );
    }

    #[test]
    fn image_ref_uses_floating_tag_for_latest() {
        assert_eq!(
            GpuBackend::Cpu.image_ref(&LlamaPin::Latest),
            "ghcr.io/ggml-org/llama.cpp:server"
        );
        assert_eq!(
            GpuBackend::Cuda13.image_ref(&LlamaPin::Latest),
            "ghcr.io/ggml-org/llama.cpp:server-cuda13"
        );
    }

    #[test]
    fn image_ref_pins_to_the_given_version() {
        assert_eq!(
            GpuBackend::Cpu.image_ref(&pin("b9994")),
            "ghcr.io/ggml-org/llama.cpp:server-b9994"
        );
        assert_eq!(
            GpuBackend::Cuda13.image_ref(&pin("b9994")),
            "ghcr.io/ggml-org/llama.cpp:server-cuda13-b9994"
        );
    }

    /// Only the implicit default is pulled by digest: the same tag named
    /// on the command line, `latest` and any other release stay tag-only,
    /// as does the default when the build carried no digest for the image.
    #[test]
    fn image_ref_adds_the_digest_only_for_the_implicit_default() {
        let release = crate::llama_release::default_release();
        let digest = "sha256:e3032ea0712da96dec820c770626385de4322dd06619fb5829256a504bbc9375";
        let digests = format!("server={digest}");
        assert_eq!(
            GpuBackend::Cpu.image_ref_with(&LlamaPin::Default, &digests),
            format!("ghcr.io/ggml-org/llama.cpp:server-{release}@{digest}")
        );
        assert_eq!(
            GpuBackend::Cpu.image_ref_with(&pin(release), &digests),
            format!("ghcr.io/ggml-org/llama.cpp:server-{release}")
        );
        assert_eq!(
            GpuBackend::Cpu.image_ref_with(&pin("b9994"), &digests),
            "ghcr.io/ggml-org/llama.cpp:server-b9994"
        );
        assert_eq!(
            GpuBackend::Cpu.image_ref_with(&LlamaPin::Latest, &digests),
            "ghcr.io/ggml-org/llama.cpp:server"
        );
        // No entry for this image, and no list at all.
        assert_eq!(
            GpuBackend::Cuda13.image_ref_with(&LlamaPin::Default, &digests),
            format!("ghcr.io/ggml-org/llama.cpp:server-cuda13-{release}")
        );
        assert_eq!(
            GpuBackend::Cpu.image_ref_with(&LlamaPin::Default, ""),
            format!("ghcr.io/ggml-org/llama.cpp:server-{release}")
        );
    }

    #[test]
    fn cpu_backend_has_no_extra_engine_args() {
        assert!(GpuBackend::Cpu.engine_args().is_empty());
    }

    #[test]
    fn cuda_backend_requests_all_gpus() {
        assert_eq!(GpuBackend::Cuda12.engine_args(), vec!["--gpus", "all"]);
        assert_eq!(GpuBackend::Cuda13.engine_args(), vec!["--gpus", "all"]);
    }

    #[test]
    fn rocm_backend_mounts_kfd_and_dri() {
        let args = GpuBackend::Rocm.engine_args();
        assert_eq!(
            args,
            vec![
                "--device",
                "/dev/kfd",
                "--device",
                "/dev/dri",
                "--group-add",
                "video"
            ]
        );
    }

    #[test]
    fn vulkan_backend_passes_the_devices_the_host_has() {
        let args = GpuBackend::Vulkan.engine_args();
        assert_eq!(
            args.contains(&"/dev/dri".to_string()),
            Path::new("/dev/dri").exists()
        );
        assert_eq!(
            args.contains(&"--gpus".to_string()),
            Path::new("/dev/nvidiactl").exists()
        );
    }

    #[test]
    fn container_manager_binary_names() {
        assert_eq!(ContainerManager::Docker.binary(), "docker");
        assert_eq!(ContainerManager::Podman.binary(), "podman");
    }

    #[test]
    fn host_arch_parses_only_the_two_architectures_vllm_ships() {
        assert_eq!(HostArch::parse("x86_64"), Some(HostArch::X86_64));
        assert_eq!(HostArch::parse("aarch64"), Some(HostArch::Aarch64));
        assert_eq!(HostArch::parse("s390x"), None);
        assert_eq!(HostArch::parse("riscv64"), None);
        assert_eq!(HostArch::parse(""), None);
    }

    #[test]
    fn cuda_12_hosts_get_the_cu129_vllm_image() {
        assert_eq!(
            VllmBackend::from_gpu(GpuBackend::Cuda12),
            VllmBackend::Cuda12
        );
        assert_eq!(
            VllmBackend::from_gpu(GpuBackend::Cuda13),
            VllmBackend::Cuda13
        );
        assert_eq!(
            VllmBackend::Cuda12
                .image_ref(HostArch::X86_64, None)
                .unwrap(),
            "docker.io/vllm/vllm-openai:latest-x86_64-cu129"
        );
        assert_eq!(
            VllmBackend::Cuda12
                .image_ref(HostArch::Aarch64, Some("v0.28.0"))
                .unwrap(),
            "docker.io/vllm/vllm-openai:v0.28.0-aarch64-cu129"
        );
    }

    #[test]
    fn vulkan_host_runs_the_vllm_cpu_image() {
        assert_eq!(VllmBackend::from_gpu(GpuBackend::Vulkan), VllmBackend::Cpu);
        assert_eq!(VllmBackend::from_gpu(GpuBackend::Cpu), VllmBackend::Cpu);
        assert_eq!(VllmBackend::from_gpu(GpuBackend::Rocm), VllmBackend::Rocm);
    }

    #[test]
    fn vllm_image_refs_match_docker_hub_tag_spellings() {
        assert_eq!(
            VllmBackend::Cuda13
                .image_ref(HostArch::X86_64, Some("latest"))
                .unwrap(),
            "docker.io/vllm/vllm-openai:latest-x86_64"
        );
    }

    #[test]
    fn vllm_runs_the_pinned_release_by_default() {
        let pin = default_vllm_release();
        let numbers: Vec<&str> = pin.strip_prefix('v').expect(pin).split('.').collect();
        assert_eq!(numbers.len(), 3, "{pin}");
        assert!(numbers.iter().all(|n| n.parse::<u32>().is_ok()), "{pin}");
        for (backend, arch, image) in [
            (
                VllmBackend::Cuda13,
                HostArch::X86_64,
                "vllm-openai:{pin}-x86_64",
            ),
            (
                VllmBackend::Cuda13,
                HostArch::Aarch64,
                "vllm-openai:{pin}-aarch64",
            ),
            (
                VllmBackend::Rocm,
                HostArch::X86_64,
                "vllm-openai-rocm:{pin}",
            ),
            (
                VllmBackend::Cpu,
                HostArch::X86_64,
                "vllm-openai-cpu:{pin}-x86_64",
            ),
            (
                VllmBackend::Cpu,
                HostArch::Aarch64,
                "vllm-openai-cpu:{pin}-arm64",
            ),
        ] {
            assert_eq!(
                backend.image_ref(arch, None).unwrap(),
                format!("docker.io/vllm/{}", image.replace("{pin}", pin))
            );
        }
    }

    #[test]
    fn vllm_image_override_is_verbatim_and_for_plain_vllm_only() {
        let img = Some("dhi.io/vllm-openai:0.32");
        let backend = VllmBackend::Cuda13;
        // No `docker.io/`, arch suffix or version pin.
        assert_eq!(
            backend
                .engine_image(ContainerEngine::Vllm, Some("v0.11.0"), img)
                .unwrap(),
            "dhi.io/vllm-openai:0.32"
        );
        // Arch-independent: other engines keep their own repos.
        for (engine, repo) in [
            (ContainerEngine::VllmOmni, "vllm/vllm-omni:"),
            (ContainerEngine::Sglang, "lmsysorg/sglang:"),
        ] {
            let image = backend.engine_image(engine, None, img).unwrap();
            assert!(image.contains(repo), "{image}");
        }
    }

    #[test]
    fn vllm_image_ref_pins_to_the_given_version() {
        assert_eq!(
            VllmBackend::Cuda13
                .image_ref(HostArch::X86_64, Some("v0.11.0"))
                .unwrap(),
            "docker.io/vllm/vllm-openai:v0.11.0-x86_64"
        );
        assert_eq!(
            VllmBackend::Cuda13
                .image_ref(HostArch::Aarch64, Some("v0.11.0"))
                .unwrap(),
            "docker.io/vllm/vllm-openai:v0.11.0-aarch64"
        );
        assert_eq!(
            VllmBackend::Cpu
                .image_ref(HostArch::Aarch64, Some("v0.11.0"))
                .unwrap(),
            "docker.io/vllm/vllm-openai-cpu:v0.11.0-arm64"
        );
        assert_eq!(
            VllmBackend::Rocm
                .image_ref(HostArch::X86_64, Some("v0.35.0"))
                .unwrap(),
            "docker.io/vllm/vllm-openai-rocm:v0.35.0"
        );
    }

    #[test]
    fn rocm_vllm_has_no_aarch64_image() {
        let err = VllmBackend::Rocm
            .image_ref(HostArch::Aarch64, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("vllm/vllm-openai-rocm"), "{err}");
        assert!(err.contains("LLMMAN_LLM_LIBRARY=cpu"), "{err}");
    }

    #[test]
    fn vllm_omni_image_refs_match_docker_hub_tag_spellings() {
        // hub.docker.com/r/vllm/vllm-omni/tags: latest-x86_64, latest-aarch64,
        // v0.28.0-x86_64, ... — one CUDA build, no -cu129 variant.
        for cuda in [VllmBackend::Cuda12, VllmBackend::Cuda13] {
            assert_eq!(
                cuda.omni_image_ref(HostArch::X86_64, None).unwrap(),
                "docker.io/vllm/vllm-omni:latest-x86_64"
            );
            assert_eq!(
                cuda.omni_image_ref(HostArch::Aarch64, None).unwrap(),
                "docker.io/vllm/vllm-omni:latest-aarch64"
            );
            assert_eq!(
                cuda.omni_image_ref(HostArch::Aarch64, Some("v0.28.0"))
                    .unwrap(),
                "docker.io/vllm/vllm-omni:v0.28.0-aarch64"
            );
        }
    }

    #[test]
    fn vllm_omni_has_only_cuda_images() {
        let err = VllmBackend::Rocm
            .omni_image_ref(HostArch::X86_64, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("vllm/vllm-omni"), "{err}");
        assert!(err.contains("--runtime"), "{err}");
        let err = VllmBackend::Cpu
            .omni_image_ref(HostArch::X86_64, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("CUDA"), "{err}");
    }

    #[test]
    fn sglang_image_refs_match_docker_hub_tag_spellings() {
        // hub.docker.com/r/lmsysorg/sglang/tags: multi-arch `latest`,
        // `v0.5.19`, `latest-cu129`, `v0.5.19-cu129` — no arch suffix.
        for arch in [HostArch::X86_64, HostArch::Aarch64] {
            assert_eq!(
                VllmBackend::Cuda13.sglang_image_ref(arch, None).unwrap(),
                "docker.io/lmsysorg/sglang:latest"
            );
            assert_eq!(
                VllmBackend::Cuda13
                    .sglang_image_ref(arch, Some("v0.5.19"))
                    .unwrap(),
                "docker.io/lmsysorg/sglang:v0.5.19"
            );
            assert_eq!(
                VllmBackend::Cuda12.sglang_image_ref(arch, None).unwrap(),
                "docker.io/lmsysorg/sglang:latest-cu129"
            );
            assert_eq!(
                VllmBackend::Cuda12
                    .sglang_image_ref(arch, Some("v0.5.19"))
                    .unwrap(),
                "docker.io/lmsysorg/sglang:v0.5.19-cu129"
            );
        }
    }

    #[test]
    fn sglang_rocm_image_is_the_whole_pinned_tag_or_nothing() {
        assert_eq!(
            VllmBackend::Rocm
                .sglang_image_ref(HostArch::X86_64, Some("v0.5.19-rocm700-mi30x"))
                .unwrap(),
            "docker.io/lmsysorg/sglang:v0.5.19-rocm700-mi30x"
        );
        let err = VllmBackend::Rocm
            .sglang_image_ref(HostArch::X86_64, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--sglang-version"), "{err}");
        assert!(err.contains("rocm700-mi30x"), "{err}");
        let err = VllmBackend::Rocm
            .sglang_image_ref(HostArch::Aarch64, Some("v0.5.19-rocm700-mi30x"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("aarch64"), "{err}");
    }

    #[test]
    fn sglang_has_no_cpu_image_here() {
        for arch in [HostArch::X86_64, HostArch::Aarch64] {
            let err = VllmBackend::Cpu
                .sglang_image_ref(arch, Some("v0.5.19"))
                .unwrap_err()
                .to_string();
            assert!(err.contains("xeon"), "{err}");
            assert!(err.contains("LLMMAN_SAFETENSORS_ENGINE"), "{err}");
        }
    }

    #[test]
    fn sglang_run_args_launch_the_module_after_the_image_and_flags_after_that() {
        let (launcher, _) = ContainerEngine::Sglang.launcher().unwrap();
        let args = engine_run_args(
            run_args(
                VllmBackend::Cuda13.engine_args(),
                30000,
                &[],
                None,
                false,
                None,
                &[],
            ),
            &[],
            "docker.io/lmsysorg/sglang:latest".into(),
            launcher,
            "/cache/abc/model",
            |dir: &str, host: &str| {
                vec![
                    "--model-path".into(),
                    dir.into(),
                    "--host".into(),
                    host.into(),
                ]
            },
        );
        let image = args
            .iter()
            .position(|a| a == "docker.io/lmsysorg/sglang:latest")
            .expect("image present");
        assert_eq!(&args[image - 2..image], &["--entrypoint", "python3"]);
        assert_eq!(
            &args[image + 1..],
            &[
                "-m",
                "sglang.launch_server",
                "--model-path",
                "/models",
                "--host",
                "0.0.0.0"
            ]
        );
    }

    #[test]
    fn vllm_engine_args_add_ipc_host_on_top_of_gpu_passthrough() {
        assert_eq!(
            VllmBackend::Cuda13.engine_args(),
            vec!["--gpus", "all", "--ipc=host"]
        );
        let rocm = VllmBackend::Rocm.engine_args();
        assert!(
            rocm.starts_with(&GpuBackend::Rocm.engine_args()),
            "{rocm:?}"
        );
        assert_eq!(rocm.last().map(String::as_str), Some("--ipc=host"));
    }

    #[test]
    fn vllm_cpu_engine_args_grant_what_its_numa_thread_binding_needs() {
        assert_eq!(
            VllmBackend::Cpu.engine_args(),
            vec![
                "--security-opt",
                "seccomp=unconfined",
                "--cap-add",
                "SYS_NICE",
                "--ipc=host"
            ]
        );
    }

    #[test]
    fn vllm_run_args_put_the_mount_and_entrypoint_before_the_image_and_serve_after() {
        let (launcher, _) = ContainerEngine::Vllm.launcher().unwrap();
        let args = engine_run_args(
            run_args(
                VllmBackend::Cuda13.engine_args(),
                8000,
                &[],
                None,
                false,
                None,
                &[],
            ),
            &[],
            "docker.io/vllm/vllm-openai:latest-x86_64".into(),
            launcher,
            "/cache/abc/model",
            |dir: &str, host: &str| {
                vec![
                    "serve".into(),
                    dir.into(),
                    "--host".into(),
                    host.into(),
                    "--served-model-name".into(),
                    "m".into(),
                ]
            },
        );
        let image = args
            .iter()
            .position(|a| a == "docker.io/vllm/vllm-openai:latest-x86_64")
            .expect("image present");
        let before = &args[..image];
        assert!(before.contains(&"--gpus".to_string()), "{before:?}");
        assert!(before.contains(&"--ipc=host".to_string()), "{before:?}");
        assert!(
            before.contains(&"/cache/abc/model:/models:ro".to_string()),
            "{before:?}"
        );
        assert_eq!(&before[before.len() - 2..], &["--entrypoint", "vllm"]);
        assert_eq!(
            &args[image + 1..],
            &[
                "serve",
                "/models",
                "--host",
                "0.0.0.0",
                "--served-model-name",
                "m"
            ]
        );
    }

    #[test]
    fn run_args_forward_only_the_requested_passthrough_vars() {
        const VAR: &str = "LLMMAN_TEST_RUN_ARGS_PASSTHROUGH";
        std::env::set_var(VAR, "1");
        let args = run_args(vec![], 8080, &[], None, false, None, &[]);
        assert_eq!(
            &args[..6],
            &["run", "--rm", "--init", "-t", "-p", "127.0.0.1:8080:8080"]
        );
        assert!(!args.contains(&VAR.to_string()), "{args:?}");
        let args = run_args(vec![], 8080, &[VAR], None, false, None, &[]);
        assert!(args.windows(2).any(|w| w == ["-e", VAR]), "{args:?}");
        // The value stays out of argv (it may be a secret).
        assert!(!args.iter().any(|a| a.starts_with(&format!("{VAR}="))));
    }

    #[test]
    fn verify_runs_the_served_image_with_its_gpu_passthrough() {
        for (backend, image) in [
            (GpuBackend::Cpu, "ghcr.io/ggml-org/llama.cpp:server-b9994"),
            (
                GpuBackend::Cuda13,
                "ghcr.io/ggml-org/llama.cpp:server-cuda13-b9994",
            ),
        ] {
            let args = verify_args(backend, &pin("b9994"), "llmman-verify-1", false, None);
            assert_eq!(
                &args[..5],
                ["run", "--rm", "--init", "--name", "llmman-verify-1"]
            );
            let at = args.iter().position(|a| a == image).expect("image present");
            let mut between = backend.engine_args();
            between.extend(forwarded_env_args(&[]));
            assert_eq!(&args[5..at], between.as_slice(), "{backend:?}");
            assert_eq!(&args[at + 1..], ["--version"]);
        }
    }

    /// `args[prefix_len..]` starts with [`hardened_args`] for `tmpfs`
    /// and continues with `engine_args`.
    fn assert_hardened_between(
        args: &[String],
        prefix_len: usize,
        read_only: bool,
        tmpfs: &[&str],
        engine_args: &[String],
    ) {
        let mut expected = hardened_args(read_only, LINUX, tmpfs);
        expected.extend(engine_args.iter().cloned());
        assert_eq!(
            &args[prefix_len..prefix_len + expected.len()],
            expected.as_slice(),
            "{args:?}"
        );
    }

    fn user(device_gids: &[u32]) -> HardenedUser {
        HardenedUser {
            uid: 1000,
            gid: 1000,
            device_gids: device_gids.to_vec(),
        }
    }

    #[test]
    fn hardened_user_follows_the_engine_the_owner_and_rootlessness() {
        use identity::Identity;
        let me = Identity::User {
            uid: 1000,
            gid: 1000,
        };
        // Rootful docker: the mounted store's owner wins over the daemon's ids.
        assert_eq!(
            HardenedUser::from_parts(&me, false, Some((1001, 1002)), vec![44]),
            Some(HardenedUser {
                uid: 1001,
                gid: 1002,
                device_gids: vec![44]
            })
        );
        // No readable owner (or nothing mounted): the daemon's own ids.
        assert_eq!(
            HardenedUser::from_parts(&me, false, None, vec![]),
            Some(user(&[]))
        );
        // Rootless docker: `0:0` is the host user; the host owner must not
        // remap it, and host gids would be subordinate ids, so none are added.
        let root = Identity::User { uid: 0, gid: 0 };
        assert_eq!(
            HardenedUser::from_parts(&root, true, Some((1000, 1000)), vec![44]),
            Some(HardenedUser {
                uid: 0,
                gid: 0,
                device_gids: vec![]
            })
        );
        // Rootless podman and the image's own user: no `--user`.
        assert_eq!(
            HardenedUser::from_parts(&Identity::KeepId, false, Some((1000, 1000)), vec![44]),
            None
        );
        assert_eq!(
            HardenedUser::from_parts(&Identity::Image, false, Some((1000, 1000)), vec![44]),
            None
        );
    }

    #[test]
    fn hardened_user_args_add_the_user_device_groups_and_tmp_caches() {
        // Devices passed: one numeric `--group-add` per host gid.
        assert_eq!(
            user(&[44, 993]).args(true),
            [
                "--user",
                "1000:1000",
                "--group-add",
                "44",
                "--group-add",
                "993",
                "-e",
                "HOME=/tmp",
                "-e",
                "XDG_CACHE_HOME=/tmp/.cache",
                "-e",
                "XDG_CONFIG_HOME=/tmp/.config",
                "-e",
                "TRITON_CACHE_DIR=/tmp/.triton",
                "-e",
                "USER=llmman",
                "-e",
                "LOGNAME=llmman",
            ]
        );
        // No devices: no `--group-add`, even with gids resolved.
        let cpu = user(&[44]).args(false);
        assert!(!cpu.contains(&"--group-add".to_string()), "{cpu:?}");
        assert_eq!(&cpu[..2], ["--user", "1000:1000"]);
        assert_eq!(cpu.len(), 2 + 2 * HARDENED_USER_ENV.len());
        // Rootless docker's `0:0`.
        let root = HardenedUser {
            uid: 0,
            gid: 0,
            device_gids: vec![],
        };
        assert_eq!(&root.args(true)[..2], ["--user", "0:0"]);
    }

    #[test]
    fn passes_devices_covers_device_nodes_while_the_read_only_skip_is_gpus_only() {
        for (backend, gpus, devices) in [
            (GpuBackend::Cpu, false, false),
            (GpuBackend::Cuda13, true, true),
            (GpuBackend::Rocm, false, true),
        ] {
            let engine_args = backend.engine_args();
            assert_eq!(passes_gpus(&engine_args), gpus, "{backend:?}");
            assert_eq!(passes_devices(&engine_args), devices, "{backend:?}");
            // `--read-only` is skipped only behind `--gpus`: ROCm's
            // `--device` nodes keep the read-only rootfs.
            let args = run_args(engine_args, 8080, &[], None, true, None, LLAMA_TMPFS);
            assert_eq!(
                args.contains(&"--read-only".to_string()),
                !gpus,
                "{backend:?}: {args:?}"
            );
        }
    }

    #[test]
    fn hardened_user_lands_after_the_block_and_before_the_engine_args_in_every_builder() {
        let gpu_user = user(&[44, 993]);
        // ROCm: `--device` nodes, so the device groups come along, ahead of the
        // engine's own `--group-add video`.
        let engine_args = GpuBackend::Rocm.engine_args();
        let args = run_args(
            engine_args.clone(),
            8080,
            &[],
            None,
            true,
            Some(&gpu_user),
            LLAMA_TMPFS,
        );
        let mut expected = hardened_args(true, LINUX, LLAMA_TMPFS);
        expected.extend(gpu_user.args(true));
        expected.extend(engine_args);
        assert_eq!(
            &args[6..6 + expected.len()],
            expected.as_slice(),
            "{args:?}"
        );
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(at("--user") < at("--device"), "{args:?}");
        assert!(at("--group-add") < at("--device"), "{args:?}");
        // CPU: no device, so `--user` and the caches but no `--group-add`.
        let args = run_args(
            GpuBackend::Cpu.engine_args(),
            8080,
            &[],
            None,
            true,
            Some(&gpu_user),
            LLAMA_TMPFS,
        );
        assert!(
            args.windows(2).any(|w| w == ["--user", "1000:1000"]),
            "{args:?}"
        );
        assert!(!args.contains(&"--group-add".to_string()), "{args:?}");
        assert!(
            args.windows(2).any(|w| w == ["-e", "HOME=/tmp"]),
            "{args:?}"
        );
        // `--no-hardened` drops the user with the block.
        let args = run_args(
            GpuBackend::Cpu.engine_args(),
            8080,
            &[],
            None,
            false,
            Some(&gpu_user),
            LLAMA_TMPFS,
        );
        assert!(!args.contains(&"--user".to_string()), "{args:?}");
        assert!(!args.iter().any(|a| a == "HOME=/tmp"), "{args:?}");
        // The verify run and the worker take the same value.
        let args = verify_args(
            GpuBackend::Cuda13,
            &LlamaPin::Latest,
            "v",
            true,
            Some(&gpu_user),
        );
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(
            at("--cap-drop") < at("--user") && at("--user") < at("--gpus"),
            "{args:?}"
        );
        assert!(
            args.windows(2).any(|w| w == ["--group-add", "44"]),
            "{args:?}"
        );
        let args = verify_args(GpuBackend::Cuda13, &LlamaPin::Latest, "v", true, None);
        assert!(!args.contains(&"--user".to_string()), "{args:?}");
        let args = mediagen_run_args(
            GpuBackend::Cpu,
            "image".into(),
            "/usr/bin/llmman",
            "/store",
            "/cache",
            "a-model",
            8090,
            None,
            true,
            Some(&user(&[])),
        );
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(at("--user") < at("-v"), "{args:?}");
        assert_eq!(args[at("--user") + 1], "1000:1000");
    }

    #[test]
    fn hardened_note_names_the_flags_and_the_opt_out() {
        assert_eq!(
            hardened_note(&hardened_args(true, false, LLAMA_TMPFS), None, Some(&user(&[]))),
            "started hardened (--cap-drop all --security-opt no-new-privileges --read-only --tmpfs /tmp:exec); --no-hardened turns these flags off"
        );
        assert_eq!(
            hardened_note(&hardened_args(false, false, LLAMA_TMPFS), Some("/srv/store"), Some(&user(&[]))),
            "started hardened (--cap-drop all --security-opt no-new-privileges --tmpfs /tmp:exec); setfacl -R -m u:1000:rX /srv/store lets the container read it as uid 1000, and --no-hardened turns these flags off"
        );
    }

    #[test]
    fn hardened_note_without_a_user_or_as_root_names_the_image_user() {
        let image_user = "started hardened (--cap-drop all --security-opt no-new-privileges --tmpfs /tmp:exec); /srv/store must be readable by the user the container runs as, and --no-hardened turns these flags off";
        assert_eq!(
            hardened_note(
                &hardened_args(false, false, LLAMA_TMPFS),
                Some("/srv/store"),
                None
            ),
            image_user
        );
        let root = HardenedUser {
            uid: 0,
            gid: 0,
            device_gids: vec![],
        };
        assert_eq!(
            hardened_note(
                &hardened_args(false, false, LLAMA_TMPFS),
                Some("/srv/store"),
                Some(&root)
            ),
            image_user
        );
    }

    #[test]
    fn speech_worker_note_is_read_only_on_a_gpu_host() {
        for host in [GpuBackend::Cuda13, GpuBackend::Vulkan] {
            let speech = HardenedSpawn::Speech.note(host, None, &[], "/srv/store");
            assert!(speech.contains("--read-only"), "{host:?}: {speech}");
            assert_eq!(
                speech,
                hardened_note(
                    &hardened_args(true, LINUX, &llama_tmpfs(&SPEECH_BACKEND.engine_args())),
                    Some("/srv/store"),
                    None
                )
            );
            assert!(
                speech.contains("/srv/store must be readable by the user the container runs as"),
                "{speech}"
            );
            let llama = HardenedSpawn::LlamaServer.note(host, None, &[], "/srv/store");
            assert_eq!(
                llama.contains("--read-only"),
                !passes_gpus(&host.engine_args()),
                "{host:?}: {llama}"
            );
            let vllm = HardenedSpawn::Vllm.note(host, None, &[], "/srv/store");
            assert!(vllm.contains("/root/.triton:exec"), "{host:?}: {vllm}");
        }
    }

    #[test]
    fn spawn_note_carries_the_user_block_and_the_scratch_tmpfs_the_argv_had() {
        let gpu_user = user(&[44]);
        let scratch = ["/run/vllm:exec".to_string(), "/var/vllm:exec".to_string()];
        // ROCm passes `--device`, so the note has the group too; the
        // scratch tmpfs land after the user block, in list order, as in
        // `engine_run_args`.
        let vllm =
            HardenedSpawn::Vllm.note(GpuBackend::Rocm, Some(&gpu_user), &scratch, "/srv/store");
        let expected = format!(
            "started hardened ({} --user 1000:1000 --group-add 44 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache -e XDG_CONFIG_HOME=/tmp/.config -e TRITON_CACHE_DIR=/tmp/.triton -e USER=llmman -e LOGNAME=llmman --tmpfs /run/vllm:exec --tmpfs /var/vllm:exec); setfacl -R -m u:1000:rX /srv/store lets the container read it as uid 1000, and --no-hardened turns these flags off",
            hardened_args(true, LINUX, ENGINE_TMPFS).join(" ")
        );
        assert_eq!(vllm, expected);
        // SGLang never gets the scratch tmpfs; the CPU backend passes no device.
        let sglang =
            HardenedSpawn::Sglang.note(GpuBackend::Cpu, Some(&gpu_user), &scratch, "/srv/store");
        assert!(!sglang.contains("/run/vllm"), "{sglang}");
        assert!(!sglang.contains("--group-add"), "{sglang}");
        assert!(sglang.contains("--user 1000:1000 -e HOME=/tmp"), "{sglang}");
        // The verify run's note is the same block for its argv.
        let engine_args = GpuBackend::Rocm.engine_args();
        let flags = hardened_flags(&engine_args, &llama_tmpfs(&engine_args), Some(&gpu_user));
        let verify = verify_args(
            GpuBackend::Rocm,
            &LlamaPin::Latest,
            "x",
            true,
            Some(&gpu_user),
        );
        assert_eq!(&verify[5..5 + flags.len()], flags.as_slice(), "{verify:?}");
    }

    #[test]
    fn hardened_args_drop_caps_and_mount_each_tmpfs() {
        assert_eq!(
            hardened_args(true, false, &["/tmp", "/root/.cache"]),
            [
                "--cap-drop",
                "all",
                "--security-opt",
                "no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:exec",
                "--tmpfs",
                "/root/.cache:exec",
            ]
        );
        let gpu = hardened_args(false, false, &["/tmp"]);
        assert!(!gpu.contains(&"--read-only".to_string()), "{gpu:?}");
        assert_eq!(
            &gpu[..4],
            ["--cap-drop", "all", "--security-opt", "no-new-privileges"]
        );
        assert_eq!(&gpu[4..], ["--tmpfs", "/tmp:exec"]);
    }

    /// On Linux the block also disables SELinux labelling, right after
    /// `no-new-privileges` so the rest keeps its shape; elsewhere the
    /// flag is absent.
    #[test]
    fn hardened_args_disable_selinux_labelling_on_linux_only() {
        assert_eq!(
            hardened_args(true, true, &["/tmp"]),
            [
                "--cap-drop",
                "all",
                "--security-opt",
                "no-new-privileges",
                "--security-opt",
                "label=disable",
                "--read-only",
                "--tmpfs",
                "/tmp:exec",
            ]
        );
        let other = hardened_args(true, false, &["/tmp"]);
        assert!(!other.contains(&"label=disable".to_string()), "{other:?}");
        assert_eq!(
            hardened_args(false, true, &[]),
            [
                "--cap-drop",
                "all",
                "--security-opt",
                "no-new-privileges",
                "--security-opt",
                "label=disable",
            ]
        );
    }

    #[test]
    fn hardened_llama_container_is_read_only_on_cpu_but_not_behind_gpus() {
        let opts = |hardened| LlamaOptions {
            port: 8080,
            ctx_size: None,
            flash_attention: None,
            kv_cache_type: None,
            context_shift: true,
            split_mode: None,
            num_parallel: None,
            embeddings: false,
            reranking: false,
            batch_size: None,
            threads: None,
            cpus: Some(2.0),
            hardened,
            draft: None,
            extra_args: &[],
        };
        let argv = |backend: GpuBackend, hardened| {
            llama_run_args(
                backend,
                backend.image_ref(&LlamaPin::Latest),
                "/cache/blobs",
                "sha256-abc",
                None,
                None,
                &[],
                opts(hardened),
                None,
            )
        };
        // `run --rm --init -t -p ADDR --cpus 2`, then the hardened block.
        let args = argv(GpuBackend::Cpu, true);
        assert_hardened_between(&args, 8, true, LLAMA_TMPFS, &GpuBackend::Cpu.engine_args());
        let image = args.iter().position(|a| a.starts_with("ghcr.io/")).unwrap();
        assert!(
            args[..image].contains(&"--read-only".to_string()),
            "{args:?}"
        );
        let args = argv(GpuBackend::Cuda13, true);
        assert_hardened_between(
            &args,
            8,
            false,
            &llama_tmpfs(&GpuBackend::Cuda13.engine_args()),
            &GpuBackend::Cuda13.engine_args(),
        );
        assert!(!args.contains(&"--read-only".to_string()), "{args:?}");
        assert!(
            args.windows(2).any(|w| w == ["--cap-drop", "all"]),
            "{args:?}"
        );
        assert!(
            args.windows(2).any(|w| w == ["--tmpfs", "/tmp:exec"]),
            "{args:?}"
        );
        assert!(args.windows(2).any(|w| w == ["--gpus", "all"]), "{args:?}");
        // Off: nothing of the block appears.
        let args = argv(GpuBackend::Cpu, false);
        assert!(
            !args
                .iter()
                .any(|a| a == "--cap-drop" || a == "--read-only" || a == "--tmpfs"),
            "{args:?}"
        );
    }

    #[test]
    fn hardened_engine_containers_keep_their_own_grants_after_the_drop() {
        let serve =
            |dir: &str, host: &str| vec!["serve".into(), dir.into(), "--host".into(), host.into()];
        let (vllm, _) = ContainerEngine::Vllm.launcher().unwrap();
        let (sglang, _) = ContainerEngine::Sglang.launcher().unwrap();
        for (backend, launcher, read_only) in [
            (VllmBackend::Cpu, vllm, true),
            (VllmBackend::Cuda13, vllm, false),
            (VllmBackend::Cuda13, sglang, false),
        ] {
            let engine_args = backend.engine_args();
            let args = engine_run_args(
                run_args(
                    engine_args.clone(),
                    8000,
                    &[],
                    None,
                    true,
                    None,
                    ENGINE_TMPFS,
                ),
                &[],
                "image:tag".into(),
                launcher,
                "/cache/abc/model",
                serve,
            );
            // `run --rm --init -t -p ADDR`, then the hardened block, then the engine's own flags.
            assert_hardened_between(&args, 6, read_only, ENGINE_TMPFS, &engine_args);
            assert_eq!(
                args.contains(&"--read-only".to_string()),
                read_only,
                "{args:?}"
            );
            assert_eq!(
                args.iter().filter(|a| *a == "--tmpfs").count(),
                ENGINE_TMPFS.len()
            );
            assert!(args.contains(&"--ipc=host".to_string()), "{args:?}");
            let image = args.iter().position(|a| a == "image:tag").unwrap();
            assert_eq!(&args[image - 2..image - 1], &["--entrypoint"]);
        }
        // `--no-hardened`: no part of the block, for either launcher.
        for launcher in [vllm, sglang] {
            let args = engine_run_args(
                run_args(
                    VllmBackend::Cuda13.engine_args(),
                    8000,
                    &[],
                    None,
                    false,
                    None,
                    &[],
                ),
                &[],
                "image:tag".into(),
                launcher,
                "/cache/abc/model",
                serve,
            );
            for flag in ["--cap-drop", "--security-opt", "--read-only", "--tmpfs"] {
                assert!(!args.contains(&flag.to_string()), "{args:?}");
            }
        }
        // vLLM CPU: `--cap-add SYS_NICE` and the seccomp opt-out come after `--cap-drop all`.
        let args = run_args(
            VllmBackend::Cpu.engine_args(),
            8000,
            &[],
            None,
            true,
            None,
            ENGINE_TMPFS,
        );
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(at("--cap-drop") < at("--cap-add"), "{args:?}");
        assert_eq!(args[at("--cap-add") + 1], "SYS_NICE");
        assert!(args.contains(&"seccomp=unconfined".to_string()), "{args:?}");
    }

    #[test]
    fn hardened_verify_runs_with_the_same_block_as_spawn() {
        for (backend, read_only) in [(GpuBackend::Cpu, true), (GpuBackend::Cuda13, false)] {
            let args = verify_args(backend, &pin("b9994"), "llmman-verify-1", true, None);
            assert_eq!(
                &args[..5],
                ["run", "--rm", "--init", "--name", "llmman-verify-1"]
            );
            assert_hardened_between(
                &args,
                5,
                read_only,
                &llama_tmpfs(&backend.engine_args()),
                &backend.engine_args(),
            );
            let at = args
                .iter()
                .position(|a| a == &backend.image_ref(&pin("b9994")))
                .unwrap();
            assert_eq!(&args[at + 1..], ["--version"]);
        }
    }

    fn worker_args(backend: GpuBackend, hardened: bool) -> Vec<String> {
        mediagen_run_args(
            backend,
            backend.image_ref(&pin("b9994")),
            "/usr/bin/llmman",
            "/store",
            "/cache",
            "a-model",
            8090,
            None,
            hardened,
            None,
        )
    }

    #[test]
    fn worker_run_args_mount_the_binary_store_and_cache_read_only_then_serve() {
        // The media worker (CPU and CUDA) and the speech worker share
        // this shape; `--no-hardened` carries no hardened flag.
        for backend in [GpuBackend::Cpu, GpuBackend::Cuda12, SPEECH_BACKEND] {
            let args = worker_args(backend, false);
            let engine_args = backend.engine_args();
            assert_eq!(
                &args[..6],
                ["run", "--rm", "--init", "-t", "-p", "127.0.0.1:8090:8090"]
            );
            assert_eq!(&args[6..6 + engine_args.len()], engine_args.as_slice());
            for flag in ["--cap-drop", "--read-only", "--tmpfs"] {
                assert!(!args.contains(&flag.to_string()), "{backend:?}: {args:?}");
            }
            let image = backend.image_ref(&pin("b9994"));
            let at = args.iter().position(|a| a == &image).unwrap();
            assert_eq!(
                &args[at - 12..at],
                [
                    "-v",
                    "/usr/bin/llmman:/usr/local/bin/llmman:ro",
                    "-v",
                    "/store:/store:ro",
                    "-v",
                    "/cache:/cache:ro",
                    "-e",
                    "LLMMAN_MODELS=/store",
                    "-e",
                    "PATH=/app:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                    "--entrypoint",
                    "/usr/local/bin/llmman",
                ]
            );
            assert_eq!(
                &args[at + 1..],
                [
                    "serve",
                    "a-model",
                    "--port",
                    "8090",
                    "--host",
                    "0.0.0.0",
                    "--runtime",
                    "path"
                ]
            );
        }
    }

    #[test]
    fn worker_run_args_forward_the_asr_cpu_switch() {
        std::env::set_var("LLMMAN_ASR_CPU", "1");
        let args = worker_args(SPEECH_BACKEND, false);
        std::env::remove_var("LLMMAN_ASR_CPU");
        assert!(
            args.windows(2).any(|w| w == ["-e", "LLMMAN_ASR_CPU"]),
            "{args:?}"
        );
    }

    #[test]
    fn hardened_workers_drop_caps_and_otherwise_match_the_opt_out() {
        for (backend, read_only) in [
            (GpuBackend::Cpu, true),
            (GpuBackend::Cuda12, false),
            (SPEECH_BACKEND, true),
        ] {
            let args = worker_args(backend, true);
            let tmpfs = llama_tmpfs(&backend.engine_args());
            assert_hardened_between(&args, 6, read_only, &tmpfs, &backend.engine_args());
            // Only the hardened flags differ from the `--no-hardened` argv.
            let mut off = worker_args(backend, false);
            off.splice(6..6, hardened_args(read_only, LINUX, &tmpfs));
            assert_eq!(args, off, "{backend:?}");
        }
    }

    #[test]
    fn cpus_is_forwarded_as_a_run_flag_only_when_a_limit_binds() {
        let args = run_args(vec![], 8080, &[], None, false, None, &[]);
        assert!(!args.contains(&"--cpus".to_string()), "{args:?}");
        let args = run_args(
            vec!["--gpus".into(), "all".into()],
            8080,
            &[],
            Some(2.0),
            false,
            None,
            &[],
        );
        let cpus = args.iter().position(|a| a == "--cpus").unwrap();
        assert_eq!(args[cpus + 1], "2");
        // A `run` flag: before the engine args, image and engine argv.
        assert!(cpus < args.iter().position(|a| a == "--gpus").unwrap());
        // A fractional cgroup quota is kept, not rounded to a whole CPU.
        let args = run_args(vec![], 8080, &[], Some(0.5), false, None, &[]);
        assert!(args.windows(2).any(|w| w == ["--cpus", "0.5"]), "{args:?}");
    }

    #[test]
    fn llama_container_gets_cpus_before_the_image_and_threads_after() {
        let opts = |threads, cpus| LlamaOptions {
            port: 8080,
            ctx_size: None,
            flash_attention: None,
            kv_cache_type: None,
            context_shift: true,
            split_mode: None,
            num_parallel: None,
            embeddings: false,
            reranking: false,
            batch_size: None,
            threads,
            cpus,
            hardened: false,
            draft: None,
            extra_args: &[],
        };
        let image = "ghcr.io/ggml-org/llama.cpp:server";
        let argv = |o| {
            llama_run_args(
                GpuBackend::Cpu,
                image.into(),
                "/cache/blobs",
                "sha256-abc",
                None,
                None,
                &[],
                o,
                None,
            )
        };
        let args = argv(opts(Some(2), Some(2.0)));
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(at("--cpus") < at(image), "{args:?}");
        assert!(at(image) < at("--threads"), "{args:?}");
        assert_eq!(args[at("--cpus") + 1], "2");
        assert_eq!(args[at("--threads") + 1], "2");
        let args = argv(opts(None, None));
        assert!(
            !args.iter().any(|a| a == "--cpus" || a == "--threads"),
            "{args:?}"
        );
    }

    #[test]
    fn llama_container_gets_the_draft_model_read_only() {
        let opts = LlamaOptions {
            port: 8080,
            ctx_size: None,
            flash_attention: None,
            kv_cache_type: None,
            context_shift: true,
            split_mode: None,
            num_parallel: None,
            embeddings: false,
            reranking: false,
            batch_size: None,
            threads: None,
            cpus: None,
            hardened: false,
            draft: None,
            extra_args: &[],
        };
        let args = llama_run_args(
            GpuBackend::Cpu,
            "ghcr.io/ggml-org/llama.cpp:server".into(),
            "/cache/blobs",
            "sha256-abc",
            None,
            Some(("/cache/drafts", "sha256-def")),
            &[],
            opts,
            None,
        );
        let has = |pair: [&str; 2]| args.windows(2).any(|w| w == pair);
        assert!(has(["-v", "/cache/drafts:/draft:ro"]), "{args:?}");
        assert!(has(["--model-draft", "/draft/sha256-def"]), "{args:?}");
    }

    #[test]
    fn llama_container_gets_reranking_in_place_of_embeddings() {
        let args = |embeddings, reranking| {
            let opts = LlamaOptions {
                port: 8080,
                ctx_size: None,
                flash_attention: None,
                kv_cache_type: None,
                context_shift: true,
                split_mode: None,
                num_parallel: None,
                embeddings,
                reranking,
                batch_size: None,
                threads: None,
                cpus: None,
                hardened: false,
                draft: None,
                extra_args: &[],
            };
            let args = llama_run_args(
                GpuBackend::Cpu,
                "ghcr.io/ggml-org/llama.cpp:server".into(),
                "/cache/blobs",
                "sha256-abc",
                None,
                None,
                &[],
                opts,
                None,
            );
            let pooling = |arg: &String| matches!(arg.as_str(), "--embeddings" | "--reranking");
            args.into_iter().filter(pooling).collect::<Vec<_>>()
        };
        assert_eq!(args(false, false), [""; 0]);
        assert_eq!(args(true, false), ["--embeddings"]);
        // A reranker is a pooling model too, and gets the one flag.
        assert_eq!(args(true, true), ["--reranking"]);
        assert_eq!(args(false, true), ["--reranking"]);
    }

    #[test]
    fn an_image_identity_leaves_out_the_registry() {
        let digest = format!("sha256:{}", "a".repeat(64));
        assert_eq!(
            pinned_image_identity(&format!("registry.example.com:5000/me/vllm:v1@{digest}")),
            Some(format!("vllm:v1@{digest}"))
        );
        assert_eq!(pinned_image_identity("vllm/vllm-openai:v1"), None);
        assert_eq!(image_name("vllm/vllm-openai:v1"), "vllm-openai:v1");
    }

    #[test]
    fn llama_container_ends_with_the_extra_args() {
        let opts = LlamaOptions {
            port: 8080,
            ctx_size: None,
            flash_attention: None,
            kv_cache_type: None,
            context_shift: true,
            split_mode: None,
            num_parallel: None,
            embeddings: false,
            reranking: false,
            batch_size: None,
            threads: Some(2),
            cpus: None,
            hardened: false,
            draft: None,
            extra_args: &["--slot-prompt-similarity".into(), "0.5".into()],
        };
        let args = llama_run_args(
            GpuBackend::Cpu,
            "ghcr.io/ggml-org/llama.cpp:server".into(),
            "/cache/blobs",
            "sha256-abc",
            None,
            None,
            &[],
            opts,
            None,
        );
        assert_eq!(
            args[args.len() - 4..],
            ["--threads", "2", "--slot-prompt-similarity", "0.5"]
        );
        let env = args.iter().position(|a| a == "LLAMA_ARG_LOG_VERBOSITY=4");
        let env = env.expect("the level that logs the memory");
        assert_eq!(args[env - 1], "-e");
        assert!(args[env..].iter().any(|a| a.starts_with("ghcr.io/")));

        // The user's own level wins.
        let user = ["--log-verbosity".into(), "3".into()];
        let args = llama_run_args(
            GpuBackend::Cpu,
            "ghcr.io/ggml-org/llama.cpp:server".into(),
            "/cache/blobs",
            "sha256-abc",
            None,
            None,
            &[],
            LlamaOptions {
                extra_args: &user,
                ..opts
            },
            None,
        );
        assert!(!args.iter().any(|a| a.contains("LOG_VERBOSITY")));
        assert_eq!(args[args.len() - 2..], user);
    }

    #[test]
    fn vllm_containers_get_cpus_too() {
        let (launcher, _) = ContainerEngine::Vllm.launcher().unwrap();
        let args = engine_run_args(
            run_args(
                VllmBackend::Cpu.engine_args(),
                8000,
                &[],
                Some(3.0),
                false,
                None,
                &[],
            ),
            &[],
            "docker.io/vllm/vllm-openai-cpu:latest-x86_64".into(),
            launcher,
            "/cache/abc/model",
            |dir: &str, host: &str| vec!["serve".into(), dir.into(), "--host".into(), host.into()],
        );
        assert!(args.windows(2).any(|w| w == ["--cpus", "3"]), "{args:?}");
    }

    /// Exercises real end-to-end backend detection (via
    /// `crate::hostgpu::detect`'s own real hardware probing — see that
    /// module's own real-hardware test) against whatever GPU is actually
    /// present on the machine running the test. Run explicitly with
    /// `cargo test --bin llmman -- --ignored --nocapture
    /// detect_backend_reports_this_hosts_real_hardware`.
    #[test]
    #[ignore = "result depends on this host's actual GPU/driver setup"]
    fn detect_backend_reports_this_hosts_real_hardware() {
        let backend = detect_backend();
        println!(
            "container::detect_backend() -> {backend:?} ({})",
            backend.image_ref(&LlamaPin::Latest)
        );
    }
    #[test]
    fn gpu_llama_containers_get_the_shader_cache_tmpfs() {
        let opts = LlamaOptions {
            port: 8080,
            ctx_size: None,
            flash_attention: None,
            kv_cache_type: None,
            context_shift: true,
            split_mode: None,
            num_parallel: None,
            embeddings: false,
            reranking: false,
            batch_size: None,
            threads: None,
            cpus: None,
            hardened: true,
            draft: None,
            extra_args: &[],
        };
        let argv = |backend: GpuBackend| {
            llama_run_args(
                backend,
                backend.image_ref(&LlamaPin::Latest),
                "/cache/blobs",
                "sha256-abc",
                None,
                None,
                &[],
                opts,
                None,
            )
        };
        let cache = |args: &[String]| {
            args.windows(2)
                .filter(|w| w == &["--tmpfs", "/root/.cache:exec"])
                .count()
        };
        // ROCm's `--device /dev/kfd`: the cache tmpfs, ahead of the image.
        let args = argv(GpuBackend::Rocm);
        assert!(args.contains(&"/dev/kfd".to_string()), "{args:?}");
        let image = args.iter().position(|a| a.starts_with("ghcr.io/")).unwrap();
        assert_eq!(cache(&args[..image]), 1, "{args:?}");
        assert_eq!(cache(&args[image..]), 0, "{args:?}");
        // Vulkan's `--device /dev/dri` (built by hand: the backend's argv
        // depends on the host's /dev).
        let vulkan = ["--device", "/dev/dri"].map(String::from);
        assert_eq!(llama_tmpfs(&vulkan), ["/tmp", "/root/.cache"]);
        let args = run_args(
            vulkan.to_vec(),
            8080,
            &[],
            None,
            true,
            None,
            &llama_tmpfs(&vulkan),
        );
        assert_eq!(cache(&args), 1, "{args:?}");
        assert!(args.contains(&"--read-only".to_string()), "{args:?}");
        // No device: `/tmp` only.
        let args = argv(GpuBackend::Cpu);
        assert_eq!(cache(&args), 0, "{args:?}");
        assert_eq!(
            args.iter().filter(|a| *a == "--tmpfs").count(),
            1,
            "{args:?}"
        );
        assert_eq!(llama_tmpfs(&GpuBackend::Cpu.engine_args()), ["/tmp"]);
        // The verify run follows the same rule.
        let args = verify_args(GpuBackend::Rocm, &LlamaPin::Latest, "v", true, None);
        assert_eq!(cache(&args), 1, "{args:?}");
        let args = verify_args(GpuBackend::Cpu, &LlamaPin::Latest, "v", true, None);
        assert_eq!(cache(&args), 0, "{args:?}");
    }

    #[test]
    fn vllm_scratch_tmpfs_mounts_an_absolute_path_outside_the_engine_tmpfs() {
        for (value, expected) in [
            (None, Ok(None)),
            (Some("/run/vllm"), Ok(Some("/run/vllm:exec".to_string()))),
            (Some("/tmp/vllm"), Ok(None)),
            (Some("/tmp"), Ok(None)),
            (Some("/root/.cache/rpc"), Ok(None)),
            // A sibling that merely shares the prefix is not under the root.
            (Some("/tmpfs"), Ok(Some("/tmpfs:exec".to_string()))),
            (Some("relative/path"), Err(())),
            (Some(""), Err(())),
            // `--tmpfs` would read the tail as mount options.
            (Some("/run/rpc:rw"), Err(())),
            (Some("/run/rpc,exec"), Err(())),
            // A `..` segment could land under a tmpfs root after the check.
            (Some("/run/../tmp/rpc"), Err(())),
            (Some("/run/.."), Err(())),
            // Dots inside a name are not a segment.
            (Some("/run/..rpc"), Ok(Some("/run/..rpc:exec".to_string()))),
            // Other spellings of one directory clean to the same mount.
            (Some("/run/vllm/"), Ok(Some("/run/vllm:exec".to_string()))),
            (Some("//run//vllm"), Ok(Some("/run/vllm:exec".to_string()))),
            (Some("/run/./vllm"), Ok(Some("/run/vllm:exec".to_string()))),
            (Some("/./tmp/vllm"), Ok(None)),
            // The root and the read-only model mount are not scratch roots.
            (Some("/"), Err(())),
            (Some("///"), Err(())),
            (Some("/."), Err(())),
            (Some("/models"), Err(())),
            (Some("/./models/cache"), Err(())),
            (Some("//models//cache"), Err(())),
            // A sibling that merely shares the prefix is not under it.
            (Some("/models2"), Ok(Some("/models2:exec".to_string()))),
        ] {
            for name in VLLM_SCRATCH_VARS {
                let got = vllm_scratch_tmpfs(name, value, ENGINE_TMPFS);
                match &expected {
                    Ok(expected) => assert_eq!(got, Ok(expected.clone()), "{name} {value:?}"),
                    Err(()) => {
                        let err = got.expect_err(&format!("{name} {value:?}"));
                        assert!(err.contains(name), "{err}");
                        assert!(err.contains(&format!("{:?}", value.unwrap())), "{err}");
                    }
                }
            }
        }
        // The cache and config roots default under `/root/.cache` and
        // `/root/.config` (or `/tmp` under `--user`), which the engine
        // tmpfs already cover; only another location gets its own mount.
        for (name, under) in [
            ("VLLM_CACHE_ROOT", "/root/.cache/vllm"),
            ("VLLM_CONFIG_ROOT", "/root/.config/vllm"),
            ("VLLM_CACHE_ROOT", "/tmp/.cache/vllm"),
        ] {
            assert_eq!(
                vllm_scratch_tmpfs(name, Some(under), ENGINE_TMPFS),
                Ok(None)
            );
        }
        let err = vllm_scratch_tmpfs("VLLM_CACHE_ROOT", Some("cache"), ENGINE_TMPFS).unwrap_err();
        assert!(err.starts_with("VLLM_CACHE_ROOT must"), "{err}");
        assert!(!err.contains("VLLM_RPC_BASE_PATH"), "{err}");
    }

    #[test]
    fn engine_scratch_tmpfs_mounts_each_distinct_scratch_root_in_list_order() {
        let (_, prefix) = ContainerEngine::Vllm.launcher().unwrap();
        let all = |name: &str| {
            Some(match name {
                "VLLM_RPC_BASE_PATH" => "/run/vllm".to_string(),
                "VLLM_CACHE_ROOT" => "/var/cache/vllm".to_string(),
                "VLLM_CONFIG_ROOT" => "/etc/vllm".to_string(),
                _ => unreachable!("{name}"),
            })
        };
        assert_eq!(
            engine_scratch_tmpfs(prefix, true, all),
            Ok(vec![
                "/run/vllm:exec".to_string(),
                "/var/cache/vllm:exec".to_string(),
                "/etc/vllm:exec".to_string(),
            ])
        );
        // Two variables on one directory share a mount, a trailing slash
        // included.
        let shared = |name: &str| match name {
            "VLLM_CACHE_ROOT" => Some("/var/vllm".to_string()),
            "VLLM_CONFIG_ROOT" => Some("/var/vllm/".to_string()),
            _ => None,
        };
        assert_eq!(
            engine_scratch_tmpfs(prefix, true, shared),
            Ok(vec!["/var/vllm:exec".to_string()])
        );
        let dotted = |name: &str| match name {
            "VLLM_CACHE_ROOT" => Some("/var/vllm".to_string()),
            "VLLM_CONFIG_ROOT" => Some("/var/./vllm".to_string()),
            _ => None,
        };
        assert_eq!(
            engine_scratch_tmpfs(prefix, true, dotted),
            Ok(vec!["/var/vllm:exec".to_string()])
        );
        // The read-only model mount is not a scratch root.
        let err =
            vllm_scratch_tmpfs("VLLM_CACHE_ROOT", Some("/models/cache"), ENGINE_TMPFS).unwrap_err();
        assert!(
            err.contains("VLLM_CACHE_ROOT") && err.contains("/models"),
            "{err}"
        );
        // A malformed value anywhere in the list fails it.
        let bad_cache = |name: &str| match name {
            "VLLM_RPC_BASE_PATH" => Some("/run/vllm".to_string()),
            "VLLM_CACHE_ROOT" => Some("cache".to_string()),
            _ => None,
        };
        let err = engine_scratch_tmpfs(prefix, true, bad_cache).unwrap_err();
        assert!(err.contains("VLLM_CACHE_ROOT"), "{err}");
    }

    #[test]
    fn engine_scratch_tmpfs_only_applies_to_a_hardened_vllm_container() {
        let only_rpc = |value: &'static str| {
            move |name: &str| (name == "VLLM_RPC_BASE_PATH").then(|| value.to_string())
        };
        let relative = only_rpc("relative/path");
        let absolute = only_rpc("/run/vllm");
        for engine in [ContainerEngine::Vllm, ContainerEngine::VllmOmni] {
            let (_, prefix) = engine.launcher().unwrap();
            assert_eq!(
                engine_scratch_tmpfs(prefix, true, absolute),
                Ok(vec!["/run/vllm:exec".to_string()])
            );
            assert!(engine_scratch_tmpfs(prefix, true, relative).is_err());
            assert_eq!(engine_scratch_tmpfs(prefix, false, relative), Ok(vec![]));
        }
        // SGLang never receives the variables, so neither value matters.
        let (_, prefix) = ContainerEngine::Sglang.launcher().unwrap();
        assert_eq!(engine_scratch_tmpfs(prefix, true, absolute), Ok(vec![]));
        assert_eq!(engine_scratch_tmpfs(prefix, true, relative), Ok(vec![]));
    }

    #[test]
    fn engine_run_args_mount_the_scratch_tmpfs_before_the_model() {
        let (launcher, prefix) = ContainerEngine::Vllm.launcher().unwrap();
        let engine_args = VllmBackend::Cpu.engine_args();
        let scratch = engine_scratch_tmpfs(prefix, true, |name| match name {
            "VLLM_RPC_BASE_PATH" => Some("/run/vllm".to_string()),
            "VLLM_CACHE_ROOT" => Some("/var/cache/vllm".to_string()),
            _ => None,
        })
        .unwrap();
        let args = engine_run_args(
            run_args(engine_args, 8000, &[], None, true, None, ENGINE_TMPFS),
            &scratch,
            "image:tag".into(),
            launcher,
            "/cache/abc/model",
            |dir, host| vec!["serve".into(), dir.into(), "--host".into(), host.into()],
        );
        let at = |flag: &str| args.iter().position(|a| a == flag).unwrap();
        assert!(
            args.windows(2).any(|w| w == ["--tmpfs", "/run/vllm:exec"]),
            "{args:?}"
        );
        assert!(
            at("/run/vllm:exec") < at("/var/cache/vllm:exec"),
            "{args:?}"
        );
        assert!(at("/var/cache/vllm:exec") < at("-v"), "{args:?}");
        assert_eq!(
            args.iter().filter(|a| *a == "--tmpfs").count(),
            ENGINE_TMPFS.len() + scratch.len()
        );
        assert_eq!(scratch.len(), 2);
        // SGLang gets no scratch tmpfs (see `engine_scratch_tmpfs`): only
        // the engine's own.
        let (launcher, prefix) = ContainerEngine::Sglang.launcher().unwrap();
        let scratch =
            engine_scratch_tmpfs(prefix, true, |_| Some("/run/vllm".to_string())).unwrap();
        let args = engine_run_args(
            run_args(
                VllmBackend::Cpu.engine_args(),
                8000,
                &[],
                None,
                true,
                None,
                ENGINE_TMPFS,
            ),
            &scratch,
            "image:tag".into(),
            launcher,
            "/cache/abc/model",
            |dir, host| vec!["serve".into(), dir.into(), "--host".into(), host.into()],
        );
        assert!(!args.iter().any(|a| a == "/run/vllm:exec"), "{args:?}");
        assert_eq!(
            args.iter().filter(|a| *a == "--tmpfs").count(),
            ENGINE_TMPFS.len()
        );
    }

    #[cfg(unix)]
    mod stop {
        use super::super::fake_runtime::{ended, FakeRuntime};
        use super::super::*;

        #[tokio::test]
        async fn run_names_each_container_right_after_the_subcommand() {
            let runtime = FakeRuntime::new("names");
            let (a, b) = (runtime.run(), runtime.run());
            runtime.started(&a);
            runtime.started(&b);
            assert_ne!(a.name(), b.name());
            let commands = runtime.commands();
            for container in [&a, &b] {
                let want = format!("run --name {} --rm --init -t image", container.name());
                assert!(commands.contains(&want), "{want:?} not in {commands:?}");
            }
        }

        #[tokio::test]
        async fn stopping_a_container_ends_it_by_name_before_returning() {
            let runtime = FakeRuntime::new("stop");
            let mut container = runtime.run();
            let pid = runtime.started(&container);
            container.stop().await.unwrap();
            assert!(ended(pid), "the container is still running");
            let name = container.name().to_owned();
            let commands = runtime.commands();
            assert!(
                commands.contains(&format!("stop --time {STOP_GRACE_SECS} {name}")),
                "{commands:?}"
            );
            assert!(
                commands.contains(&format!("rm --force {name}")),
                "{commands:?}"
            );
            assert!(
                container.try_wait().unwrap().is_some(),
                "the CLI process is left unreaped"
            );
        }

        /// What eviction and `llmman stop` used to do to a container: the
        /// CLI is signalled and killed, and the container goes on.
        #[tokio::test]
        async fn killing_the_cli_alone_leaves_the_container_running() {
            let runtime = FakeRuntime::new("cli-only");
            let mut container = runtime.run();
            let pid = runtime.started(&container);
            container.kill().await.unwrap();
            assert!(!ended(pid), "the fake runtime does not model a client");
            container.stop().await.unwrap();
            assert!(ended(pid));
        }

        #[tokio::test]
        async fn dropping_a_container_stops_it() {
            let runtime = FakeRuntime::new("drop");
            let container = runtime.run();
            let pid = runtime.started(&container);
            drop(container);
            wait_for_stops(Duration::from_secs(30));
            assert!(ended(pid), "the container is still running");
        }

        #[tokio::test]
        async fn a_container_is_stopped_once_however_it_is_discarded() {
            let runtime = FakeRuntime::new("once");
            let mut container = runtime.run();
            runtime.started(&container);
            container.stop().await.unwrap();
            container.stop().await.unwrap();
            drop(container);
            wait_for_stops(Duration::from_secs(30));
            let stops = runtime
                .commands()
                .iter()
                .filter(|c| c.starts_with("stop "))
                .count();
            assert_eq!(stops, 1, "{:?}", runtime.commands());
        }

        /// A backend discarded while its CLI is still creating the
        /// container (a request that gave up, a failed start) must not
        /// leave it behind to appear a moment later.
        #[tokio::test]
        async fn a_container_still_being_created_is_stopped_when_it_appears() {
            let runtime = FakeRuntime::new("creating");
            runtime.create_delay(1);
            let container = runtime.run();
            runtime.requested(&container);
            let name = container.name().to_owned();
            drop(container);
            wait_for_stops(Duration::from_secs(30));
            assert_eq!(
                runtime.ended_containers(),
                [name],
                "{:?}",
                runtime.commands()
            );
        }

        /// A client killed by a signal, as when a load is abandoned, does
        /// not prove that the runtime has not got its request.
        #[tokio::test]
        async fn a_container_created_after_its_client_was_killed_is_stopped() {
            let runtime = FakeRuntime::new("killed-client");
            runtime.create_delay(1);
            let mut container = runtime.run();
            runtime.requested(&container);
            let name = container.name().to_owned();
            container.kill().await.unwrap();
            container.stop().await.unwrap();
            assert_eq!(
                runtime.ended_containers(),
                [name],
                "{:?}",
                runtime.commands()
            );
        }

        /// A create that outlasts the cleanup's own wait still ends up
        /// stopped, instead of running with no owner.
        #[tokio::test]
        async fn a_container_created_after_the_cleanup_gave_up_is_still_stopped() {
            let runtime = FakeRuntime::new("late-create");
            runtime.create_delay(2);
            let mut container = runtime.run();
            container.create_wait = Duration::from_millis(200);
            runtime.requested(&container);
            let name = container.name().to_owned();
            container.stop().await.unwrap();
            assert!(runtime.ended_containers().is_empty());
            tokio::task::spawn_blocking(|| wait_for_stops(Duration::from_secs(30)))
                .await
                .unwrap();
            assert_eq!(
                runtime.ended_containers(),
                [name],
                "{:?}",
                runtime.commands()
            );
        }

        #[tokio::test]
        async fn gone_is_told_from_unreachable_and_present() {
            let runtime = FakeRuntime::new("confirm");
            let container = runtime.run();
            let name = container.name().to_owned();
            runtime.started(&container);
            let wait = Duration::from_secs(10);
            assert!(!confirmed_gone(&runtime.cli(), &name, wait));
            assert!(confirmed_gone(&runtime.cli(), "other", wait));
            runtime.make_unreachable();
            assert!(!confirmed_gone(&runtime.cli(), "other", wait));
            assert!(!confirmed_gone(
                Path::new("/nonexistent/cli"),
                "other",
                wait
            ));
        }

        /// A stop the runtime cannot confirm is an error, and the container
        /// is stopped by a later attempt.
        #[tokio::test]
        async fn a_stop_that_cannot_be_confirmed_fails_and_can_be_retried() {
            let runtime = FakeRuntime::new("unconfirmed");
            let mut container = runtime.run();
            let pid = runtime.started(&container);
            let cli = std::mem::replace(&mut container.cli, PathBuf::from("/nonexistent/cli"));
            assert!(container.stop().await.is_err());
            assert!(!ended(pid), "the container was never told to stop");
            container.cli = cli;
            container.stop().await.unwrap();
            assert!(ended(pid));
        }

        #[test]
        fn a_stalled_runtime_command_is_killed() {
            let started = Instant::now();
            let ok = runtime_ok(Path::new("sleep"), &["30"], Duration::from_millis(200));
            assert_eq!(ok, Some(false));
            assert!(started.elapsed() < Duration::from_secs(10));
        }

        #[test]
        fn a_missing_runtime_is_not_retried_forever() {
            let started = Instant::now();
            let gone = remove_container(
                Path::new("/nonexistent/llmman-fake-runtime"),
                "x",
                Instant::now() + CREATE_WAIT,
            );
            assert!(!gone);
            assert!(started.elapsed() < Duration::from_secs(5));
        }
    }

    #[cfg(unix)]
    #[test]
    fn image_id_returns_none_when_missing_and_drains_stderr_on_failure() {
        let missing = script_cli(
            "inspect-missing",
            "echo 'Error response from daemon: No such image: img:latest' >&2\nexit 1",
        );
        assert_eq!(image_id(&missing, "img:latest").unwrap(), None);

        let denied = script_cli(
            "inspect-denied",
            "yes noise | head -c 200000 >&2\n\
             echo 'permission denied while trying to connect to the daemon' >&2\n\
             exit 1",
        );
        let err = image_id(&denied, "img:latest").unwrap_err().to_string();
        assert!(err.contains("permission denied"), "{err}");

        let ok = script_cli("inspect-ok", "echo 'sha256:abc123'");
        assert_eq!(
            image_id(&ok, "img:latest").unwrap().as_deref(),
            Some("sha256:abc123")
        );
    }

    #[test]
    fn image_inspect_recognizes_missing_images() {
        for stderr in [
            "Error response from daemon: No such image: vllm/vllm-openai:v1",
            "Error: No such object: ghcr.io/ggml-org/llama.cpp:server",
            "Error: ghcr.io/ggml-org/llama.cpp:server: image not known",
            "image not found",
        ] {
            assert!(is_missing_image(stderr), "{stderr}");
        }
        for stderr in [
            "permission denied while trying to connect to the Docker daemon socket",
            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
            "dial unix /var/run/docker.sock: connect: no such file or directory",
            "",
        ] {
            assert!(!is_missing_image(stderr), "{stderr}");
        }
    }

    #[test]
    fn inspect_failure_includes_stderr_and_docker_group_hint_only_for_docker() {
        let down = inspect_failure(
            "docker",
            "img:latest",
            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
        );
        assert!(
            down.contains("docker image inspect img:latest failed:"),
            "{down}"
        );
        assert!(down.contains("Cannot connect"), "{down}");
        assert!(!down.contains("docker group"), "{down}");

        let docker_denied = inspect_failure(
            "docker",
            "img:latest",
            "permission denied while trying to connect",
        );
        assert!(
            docker_denied.contains("permission denied"),
            "{docker_denied}"
        );
        assert!(docker_denied.contains("docker group"), "{docker_denied}");

        let podman_denied = inspect_failure("podman", "img:latest", "permission denied");
        assert!(
            podman_denied.contains("permission denied"),
            "{podman_denied}"
        );
        assert!(!podman_denied.contains("docker group"), "{podman_denied}");

        assert_eq!(
            inspect_failure("docker", "img:latest", "   \n"),
            "docker image inspect img:latest failed"
        );
    }
}
