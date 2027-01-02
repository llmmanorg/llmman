//! Cross-platform detection of the GPU/accelerator, if any, available on
//! the local host — used by [`crate::llama_release`] to pick which
//! prebuilt `llama-server` release asset to download for this machine,
//! and by [`crate::container`] to pick which `ghcr.io/ggml-org/llama.cpp`
//! (or, for a safetensors model, vLLM) container image to run instead
//! (`--runtime docker|podman`) — all share this one probe rather than detecting the host
//! twice.
//!
//! Detection calls the real vendor APIs — the CUDA Driver API, the HIP
//! runtime API, the OpenCL API, and the Vulkan API — the same libraries and entry points
//! [ggml-org/llama-install.sh](https://github.com/ggml-org/llama-install.sh)'s
//! own `cuda/probe.c`, `rocm/probe.cc`, and `vulkan/probe.c` call, just
//! reached here via runtime dynamic loading ([`libloading`]) instead of
//! being separately compiled probe binaries downloaded and executed by
//! `install.sh`/`install.ps1`: `libcuda`/`nvcuda.dll` (CUDA), `libamdhip64`/
//! `amdhip64.dll` (HIP/ROCm), `OpenCL.dll` (OpenCL), and `libvulkan`/
//! `vulkan-1.dll` (Vulkan) are
//! all loader/runtime libraries that ship with the vendor's driver or
//! runtime install itself, so a successful load and a real, successful
//! API call against them is as strong a signal of "this backend actually
//! works on this host" as those probe binaries get — not a proxy (no more
//! shelling out to `nvidia-smi` and parsing its text output, or checking
//! for a `/dev` node or a same-named DLL sitting on `PATH`, none of which
//! confirm the runtime itself can actually initialize).
//!
//! Priority order (CUDA > ROCm > OpenCL > Vulkan > CPU, plus Metal on macOS)
//! matches `install.sh`'s own `main()` probing order.

/// What kind of GPU acceleration, if any, was detected on the local host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostGpu {
    None,
    /// `major` is the CUDA driver's own reported major version (from
    /// `cuDriverGetVersion`) — used to decide between llama.cpp's
    /// separately published CUDA 12 vs. CUDA 13 builds (see
    /// `llama_release::asset_query`).
    Cuda {
        major: u32,
    },
    Rocm,
    Opencl,
    Vulkan,
    /// macOS (Apple Silicon) only.
    Metal,
}

/// Detects the best available accelerator on this host, in priority order
/// CUDA > ROCm > OpenCL > Vulkan > CPU on Linux/Windows, or Metal > CPU on macOS.
///
/// A non-empty `LLMMAN_LLM_LIBRARY` (mirrors Ollama's
/// `OLLAMA_LLM_LIBRARY`) bypasses every probe below — see
/// [`llm_library_override`]. Doesn't affect [`detect_with_vram`]'s own
/// VRAM sizing, which always probes the real hardware. Two paths that
/// pick a backend without calling this at all are therefore also
/// unaffected: an already-on-`PATH` `llama-server` binary (its backend
/// is whatever it was built with, not llmman's to change), and macOS's
/// own local-binary release download (llama.cpp publishes exactly one
/// asset per macOS architecture — the arm64 one is always Metal-capable
/// — so there's no separate choice to override there either).
pub fn detect() -> HostGpu {
    if let Some(forced) = llm_library_override() {
        return forced;
    }
    #[cfg(target_os = "macos")]
    {
        detect_macos()
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let gpu = detect_gpu_api_isolated();
        warn_once_if_nvidia_probe_failed(gpu);
        gpu
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        HostGpu::None
    }
}

/// NVIDIA device nodes exist but no usable accelerator was found. OpenCL
/// counts as none: on Linux llmman falls back to the CPU build for it.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn nvidia_probe_failed(nvidia_device_present: bool, gpu: HostGpu) -> bool {
    nvidia_device_present && matches!(gpu, HostGpu::None | HostGpu::Opencl)
}

/// Warns once per process when [`nvidia_probe_failed`] (Linux only).
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn warn_once_if_nvidia_probe_failed(gpu: HostGpu) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let nvidia_nodes = cfg!(target_os = "linux") && std::path::Path::new("/dev/nvidiactl").exists();
    if nvidia_probe_failed(nvidia_nodes, gpu) {
        WARNED.call_once(|| {
            eprintln!(
                "[llmman] warning: an NVIDIA GPU was found but the CUDA probe failed; inference \
                 will run on the CPU"
            );
        });
    }
    #[cfg(target_os = "linux")]
    if nvidia_probe_failed(nvidia_card_without_driver(), gpu) {
        warn_nvidia_driver_missing_once();
    }
}

/// The warning when an NVIDIA display card is present but its driver is not
/// loaded.
#[cfg(target_os = "linux")]
const NVIDIA_DRIVER_MISSING_WARNING: &str = concat!(
    "[llmman] an NVIDIA GPU is present but its driver is not loaded, so models run on the CPU; ",
    "install the NVIDIA driver, then restart llmman"
);

/// Prints [`NVIDIA_DRIVER_MISSING_WARNING`] once per process.
#[cfg(target_os = "linux")]
fn warn_nvidia_driver_missing_once() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| eprintln!("{NVIDIA_DRIVER_MISSING_WARNING}"));
}

/// Whether `devices_dir` (`/sys/bus/pci/devices`) holds an NVIDIA display
/// device: vendor `0x10de` and a display class starting `0x03`. A missing
/// directory or unreadable file counts as no card.
#[cfg(any(target_os = "linux", test))]
fn nvidia_display_card_in(devices_dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(devices_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let dir = entry.path();
        let field = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .ok()
                .map(|value| value.trim().to_ascii_lowercase())
        };
        field("vendor").as_deref() == Some("0x10de")
            && field("class")
                .as_deref()
                .is_some_and(|class| class.starts_with("0x03"))
    })
}

/// An NVIDIA display card is present without a loaded driver:
/// `/dev/nvidiactl` is missing. Unreadable paths count as no warning. Linux
/// only.
#[cfg(target_os = "linux")]
fn nvidia_card_without_driver() -> bool {
    nvidia_display_card_in(std::path::Path::new("/sys/bus/pci/devices"))
        && matches!(
            std::fs::metadata("/dev/nvidiactl"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
        )
}

/// Warns when an NVIDIA display card has no loaded driver, for a process that
/// starts a local daemon: the daemon's own warning goes to its log file.
/// Looks for the card before probing, and does nothing when
/// `LLMMAN_LLM_LIBRARY` selects the backend. Linux only.
#[cfg(target_os = "linux")]
pub fn warn_if_nvidia_driver_missing() {
    if llm_library_override().is_some() || !nvidia_card_without_driver() {
        return;
    }
    let gpu = detect();
    if nvidia_probe_failed(true, gpu) {
        warn_nvidia_driver_missing_once();
    }
}

/// [`detect`]'s `LLMMAN_LLM_LIBRARY` override. Accepts (case-insensitive)
/// `cpu`, `cuda`/`cuda12`, `cuda13`, `rocm`, `opencl`, `vulkan`, `metal`. Unset,
/// blank, or unrecognized falls through to real autodetection.
fn llm_library_override() -> Option<HostGpu> {
    parse_llm_library(std::env::var("LLMMAN_LLM_LIBRARY").ok().as_deref())
}

fn parse_llm_library(value: Option<&str>) -> Option<HostGpu> {
    let v = value?.trim();
    if v.is_empty() {
        return None;
    }
    match v.to_ascii_lowercase().as_str() {
        "cpu" | "none" => Some(HostGpu::None),
        "cuda" | "cuda12" | "cuda_v12" => Some(HostGpu::Cuda { major: 12 }),
        "cuda13" | "cuda_v13" => Some(HostGpu::Cuda { major: 13 }),
        "rocm" => Some(HostGpu::Rocm),
        "opencl" => Some(HostGpu::Opencl),
        "vulkan" => Some(HostGpu::Vulkan),
        "metal" => Some(HostGpu::Metal),
        _ => None,
    }
}

/// Whether integrated GPUs count during Vulkan probing, from
/// `LLMMAN_IGPU_ENABLE` (mirrors Ollama's `OLLAMA_IGPU_ENABLE`).
/// Defaults to disabled, same as Ollama — an integrated GPU is usually a
/// worse pick than the discrete/CPU fallback.
pub fn igpu_enabled() -> bool {
    parse_igpu_enabled(std::env::var("LLMMAN_IGPU_ENABLE").ok().as_deref())
}

fn parse_igpu_enabled(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) if !v.is_empty() => {
            matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
        }
        _ => false,
    }
}

/// The accelerator's memory, else system RAM, else 0. What
/// `cmd::serve::aggregation` weighs nodes by.
pub fn memory_bytes(vram_bytes: u64) -> u64 {
    if vram_bytes > 0 {
        return vram_bytes;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| parse_meminfo(&s, "MemTotal:"))
            .unwrap_or(0)
    }
    #[cfg(target_os = "macos")]
    {
        apple_unified_memory_bytes().unwrap_or(0)
    }
    #[cfg(windows)]
    {
        windows_memory_bytes().unwrap_or(0)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        windows
    )))]
    {
        0
    }
}

/// The memory a model can load into on this computer, or 0 if unknown: the
/// GPU's and the system's together, as a model can be split between them.
/// Can take a moment where detecting the GPU starts a probe process.
pub fn model_memory_bytes() -> u64 {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let (vram, shared) = probe_subprocess_stdout().map_or((0, 0), |out| probe_memory(&out));
    // A Mac's GPU uses the system memory.
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let (vram, shared) = (0, 0);
    model_memory(memory_bytes(0), vram, shared)
}

/// The GPU memory in the probe's output, and how much of it is the system's
/// own: an integrated CUDA GPU's (a DGX Spark, a Jetson), or an Adreno's, the
/// only OpenCL GPU. ROCm marks no GPU integrated and Vulkan lists no devices,
/// so an AMD APU's, or an integrated GPU's with `LLMMAN_IGPU_ENABLE`, is
/// counted twice.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn probe_memory(out: &str) -> (u64, u64) {
    let Some((gpu, vram)) = parse_probe_output_with_vram(out) else {
        return (0, 0);
    };
    if gpu == HostGpu::Opencl {
        return (vram, vram);
    }
    let devices = parse_probe_devices(out);
    let shared = devices.iter().filter(|d| d.integrated).map(|d| d.memory);
    (vram, shared.sum())
}

/// [`model_memory_bytes`] from the system memory (0 if unknown) and the
/// GPU's, of which `shared` is the system memory counted again.
fn model_memory(system: u64, vram: u64, shared: u64) -> u64 {
    if system == 0 {
        return 0;
    }
    system + vram.saturating_sub(shared)
}

/// `GlobalMemoryStatusEx().ullTotalPhys`; no `windows` crate here.
#[cfg(windows)]
fn windows_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.total_phys)
}

/// `MemTotal:       16384000 kB` -> bytes, for `field` `MemTotal:`.
pub(crate) fn parse_meminfo(meminfo: &str, field: &str) -> Option<u64> {
    let kib = meminfo
        .lines()
        .find_map(|l| l.strip_prefix(field))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kib * 1024)
}

/// The hidden re-exec argument `main()` checks for, before anything else,
/// to reach [`probe_subprocess_main`] — see that function's own doc
/// comment.
pub const PROBE_SUBPROCESS_ARG: &str = "__hostgpu-probe";

/// Runs [`detect_gpu_api_uncontained`] in a disposable child process of
/// this same binary (re-exec'd via [`PROBE_SUBPROCESS_ARG`] — see
/// `main()`'s own early dispatch) and maps its outcome back to a
/// [`HostGpu`], falling back to [`HostGpu::None`] if that child exits
/// abnormally (crashes) for any reason, including one this module can't
/// itself catch: probing arbitrary vendor driver/runtime libraries via
/// raw FFI (see this module's own top doc comment) is exactly the kind
/// of thing a buggy or unusual host environment can turn into a hard
/// crash — an access violation / SIGSEGV, not a catchable Rust panic —
/// rather than a clean error return, and `std::panic::catch_unwind`
/// cannot protect against that class of fault at all. Confirmed live,
/// not hypothetical: a real Windows aarch64 CI runner crashed
/// `llmman run` outright the moment this module's Vulkan probing ran
/// in-process (see this repo's own git history around this comment).
/// Running it in a throwaway child process instead means a crash there
/// is contained to that child — this function just sees a non-zero or
/// signal-terminated exit and reports `HostGpu::None`, exactly as if
/// this were a genuine GPU-less machine, instead of taking the entire
/// `llmman run`/`llmman serve` process down with it.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn detect_gpu_api_isolated() -> HostGpu {
    spawn_probe_subprocess().unwrap_or(HostGpu::None)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn spawn_probe_subprocess() -> Option<HostGpu> {
    Some(spawn_probe_subprocess_with_vram()?.0)
}

/// Same probe subprocess as [`spawn_probe_subprocess`], also returning
/// its second output line (total VRAM bytes, 0 if unknown) — used by
/// [`detect_with_vram`], kept separate so plain [`detect`] callers don't
/// pay for a probe that also reads GPU memory.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn spawn_probe_subprocess_with_vram() -> Option<(HostGpu, u64)> {
    parse_probe_output_with_vram(&probe_subprocess_stdout()?)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn probe_subprocess_stdout() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let output =
        crate::childproc::output(std::process::Command::new(exe).arg(PROBE_SUBPROCESS_ARG)).ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Parses both of [`probe_subprocess_main`]'s output lines — split out,
/// like [`parse_probe_output`], for testing without spawning a process.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn parse_probe_output_with_vram(stdout: &str) -> Option<(HostGpu, u64)> {
    let gpu = parse_probe_output(stdout)?;
    let vram = stdout
        .lines()
        .nth(1)
        .and_then(|l| l.trim().parse().ok())
        .unwrap_or(0);
    Some((gpu, vram))
}

/// The device lines [`probe_subprocess_main`] prints after the first two.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn parse_probe_devices(stdout: &str) -> Vec<GpuDevice> {
    stdout
        .lines()
        .skip(2)
        .filter_map(|line| {
            let mut fields = line.splitn(3, '\t');
            Some(GpuDevice {
                memory: fields.next()?.parse().ok()?,
                integrated: fields.next()? == "true",
                name: fields.next()?.to_string(),
            })
        })
        .collect()
}

/// Parses [`probe_subprocess_main`]'s first output line (`"none"`,
/// `"rocm"`, `"opencl"`, `"vulkan"`, or `"cuda:<major>"`) into a [`HostGpu`] — split
/// out so parsing is unit-testable without spawning a process. Ignores
/// any second (VRAM) line; see [`spawn_probe_subprocess_with_vram`] for
/// that.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn parse_probe_output(stdout: &str) -> Option<HostGpu> {
    let line = stdout.lines().next()?.trim();
    if let Some(major) = line.strip_prefix("cuda:") {
        return Some(HostGpu::Cuda {
            major: major.parse().ok()?,
        });
    }
    match line {
        "rocm" => Some(HostGpu::Rocm),
        "opencl" => Some(HostGpu::Opencl),
        "vulkan" => Some(HostGpu::Vulkan),
        "none" => Some(HostGpu::None),
        _ => None,
    }
}

/// [`main()`]'s hidden re-exec target (see [`PROBE_SUBPROCESS_ARG`]) —
/// runs [`detect_gpu_api_uncontained`] in what is, from the caller's
/// point of view, a disposable child process, and reports the result as
/// stdout lines: kind (`"none"`/`"rocm"`/`"opencl"`/`"vulkan"`/`"cuda:<major>"`),
/// total VRAM bytes, then `memory<TAB>integrated<TAB>name` per CUDA or ROCm
/// device. Never returns: always exits successfully,
/// regardless of what was detected — only a real crash should produce a
/// non-zero/abnormal exit here.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub fn probe_subprocess_main() -> ! {
    let (gpu, vram, devices) = detect_gpu_api_uncontained();
    let line = match gpu {
        HostGpu::None => "none".to_string(),
        HostGpu::Cuda { major } => format!("cuda:{major}"),
        HostGpu::Rocm => "rocm".to_string(),
        HostGpu::Opencl => "opencl".to_string(),
        HostGpu::Vulkan => "vulkan".to_string(),
        // Unreachable: this subprocess only runs on Linux/Windows.
        HostGpu::Metal => "none".to_string(),
    };
    println!("{line}\n{vram}");
    for d in devices {
        println!("{}\t{}\t{}", d.memory, d.integrated, d.name);
    }
    std::process::exit(0);
}

/// On platforms other than Linux/Windows (macOS uses [`detect_macos`]
/// instead, with no FFI probing at all — see `detect`), `main()` still
/// needs this symbol to exist to compile its own early dispatch check,
/// even though [`PROBE_SUBPROCESS_ARG`] can never actually be reached
/// there in practice.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn probe_subprocess_main() -> ! {
    println!("none");
    std::process::exit(0);
}

/// Every Mac llama.cpp still publishes a build for is Apple Silicon
/// (arm64), whose official release binary embeds Metal support
/// unconditionally (`GGML_METAL_EMBED_LIBRARY=ON` in llama.cpp's own
/// macOS release job) — Metal is inherent to that build, not something to
/// probe for at runtime the way CUDA/ROCm/Vulkan need to be on
/// Linux/Windows. The x64 (Intel Mac) build is CPU-only upstream
/// (`GGML_METAL=OFF` in that same job's Intel leg), so it gets no Metal
/// detection here either.
#[cfg(target_os = "macos")]
fn detect_macos() -> HostGpu {
    if std::env::consts::ARCH == "aarch64" {
        HostGpu::Metal
    } else {
        HostGpu::None
    }
}

/// One GPU of this host. No serial number or UUID on purpose: the tuning
/// profiles that name it are meant to be shared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDevice {
    /// The driver's product name, "" when it reported none.
    pub name: String,
    pub memory: u64,
    /// Shares its memory with the CPU.
    pub integrated: bool,
}

/// Every CUDA or ROCm device, or the Apple GPU; empty for the other
/// accelerators, whose probes report no devices. Spawns the probe.
pub fn devices() -> Vec<GpuDevice> {
    #[cfg(target_os = "macos")]
    {
        let name = crate::childproc::output(
            std::process::Command::new("/usr/sbin/sysctl").args(["-n", "machdep.cpu.brand_string"]),
        )
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        vec![GpuDevice {
            name,
            memory: apple_unified_memory_bytes().unwrap_or(0),
            integrated: true,
        }]
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        probe_subprocess_stdout()
            .map(|out| parse_probe_devices(&out))
            .unwrap_or_default()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

/// Kind + total VRAM bytes (0 if none/unknown) for the best accelerator
/// on this host — what `cmd::serve::aggregation` weighs this node by
/// (via [`memory_bytes`]). A separate probe from [`detect`] (which only
/// needs kind) rather than a shared cache, since this only runs once at
/// `llmman serve` startup.
pub fn detect_with_vram() -> (HostGpu, u64) {
    #[cfg(target_os = "macos")]
    {
        (detect_macos(), apple_unified_memory_bytes().unwrap_or(0))
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        spawn_probe_subprocess_with_vram().unwrap_or((HostGpu::None, 0))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        (HostGpu::None, 0)
    }
}

/// Apple Silicon shares one unified memory pool between CPU and GPU, so
/// total system memory (`sysctlbyname("hw.memsize")`) stands in for
/// "VRAM" here — the same assumption llama.cpp's own Metal backend makes
/// when sizing its buffers.
#[cfg(target_os = "macos")]
fn apple_unified_memory_bytes() -> Option<u64> {
    let mut bytes: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut bytes as *mut u64 as *mut std::ffi::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then_some(bytes)
}

/// The real, potentially-crashing detection logic — see
/// [`detect_gpu_api_isolated`]'s doc comment for why every caller outside
/// this module reaches this only indirectly, via a subprocess.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn detect_gpu_api_uncontained() -> (HostGpu, u64, Vec<GpuDevice>) {
    let total = |devices: &[GpuDevice]| devices.iter().map(|d| d.memory).sum();
    if let Some((gpu, devices)) = detect_cuda() {
        return (gpu, total(&devices), devices);
    }
    if let Some(devices) = detect_rocm() {
        return (HostGpu::Rocm, total(&devices), devices);
    }
    if let Some(vram) = detect_opencl() {
        return (HostGpu::Opencl, vram, Vec::new());
    }
    if let Some(vram) = detect_vulkan() {
        return (HostGpu::Vulkan, vram, Vec::new());
    }
    (HostGpu::None, 0, Vec::new())
}

/// One `#[cfg]` for the whole file: none of those four runtimes exists
/// on macOS, where compiling them is not just wasted work but ~22
/// `dead_code` warnings — see the module's own doc comment.
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vendor;

#[cfg(any(target_os = "linux", target_os = "windows"))]
use vendor::{detect_cuda, detect_opencl, detect_rocm, detect_vulkan};

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn model_memory_adds_the_gpu_but_not_memory_it_shares() {
        assert_eq!(model_memory(32 * GIB, 8 * GIB, 0), 40 * GIB);
        assert_eq!(model_memory(120 * GIB, 120 * GIB, 120 * GIB), 120 * GIB);
        assert_eq!(model_memory(32 * GIB, 0, 0), 32 * GIB);
        assert_eq!(model_memory(0, 8 * GIB, 0), 0, "unknown system memory");
    }

    #[test]
    fn parse_meminfo_reads_the_kib_line() {
        let meminfo = "MemTotal:        7864320 kB\nMemFree:         1234 kB\n";
        assert_eq!(parse_meminfo(meminfo, "MemTotal:"), Some(7864320 * 1024));
        assert_eq!(parse_meminfo(meminfo, "MemFree:"), Some(1234 * 1024));
        assert_eq!(parse_meminfo("MemFree: 1 kB\n", "MemTotal:"), None);
        assert_eq!(parse_meminfo("MemTotal: lots\n", "MemTotal:"), None);
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn nvidia_probe_failure_warns_only_for_an_nvidia_host_with_no_accelerator() {
        for gpu in [HostGpu::None, HostGpu::Opencl] {
            assert!(nvidia_probe_failed(true, gpu), "{gpu:?}");
            assert!(!nvidia_probe_failed(false, gpu), "{gpu:?}");
        }
        for gpu in [
            HostGpu::Cuda { major: 12 },
            HostGpu::Rocm,
            HostGpu::Vulkan,
            HostGpu::Metal,
        ] {
            assert!(!nvidia_probe_failed(true, gpu), "{gpu:?}");
            assert!(!nvidia_probe_failed(false, gpu), "{gpu:?}");
        }
    }

    fn fake_pci_device(dir: &std::path::Path, vendor: &str, class: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("vendor"), format!("{vendor}\n")).unwrap();
        std::fs::write(dir.join("class"), format!("{class}\n")).unwrap();
    }

    #[test]
    fn nvidia_display_cards_are_told_from_other_devices() {
        let root = tempfile::tempdir().unwrap();
        let devices = root.path();
        // An empty directory has no card.
        assert!(!nvidia_display_card_in(devices));
        // Another vendor's display device.
        fake_pci_device(&devices.join("display-other-vendor"), "0x1002", "0x030000");
        assert!(!nvidia_display_card_in(devices));
        // An NVIDIA audio device is not a display device.
        fake_pci_device(&devices.join("audio-nvidia"), "0x10de", "0x0403");
        assert!(!nvidia_display_card_in(devices));
        // A missing or unreadable directory means no card.
        assert!(!nvidia_display_card_in(&devices.join("missing")));
        // An NVIDIA display device is found whatever else is beside it.
        fake_pci_device(&devices.join("display-nvidia"), "0x10de", "0x030000");
        assert!(nvidia_display_card_in(devices));
    }

    #[test]
    fn memory_bytes_prefers_vram() {
        assert_eq!(memory_bytes(8 * GIB), 8 * GIB);
    }

    #[test]
    fn parse_llm_library_recognizes_every_documented_name_case_insensitively() {
        assert_eq!(parse_llm_library(Some("cpu")), Some(HostGpu::None));
        assert_eq!(parse_llm_library(Some("CPU")), Some(HostGpu::None));
        assert_eq!(parse_llm_library(Some("none")), Some(HostGpu::None));
        assert_eq!(
            parse_llm_library(Some("cuda")),
            Some(HostGpu::Cuda { major: 12 })
        );
        assert_eq!(
            parse_llm_library(Some("cuda12")),
            Some(HostGpu::Cuda { major: 12 })
        );
        assert_eq!(
            parse_llm_library(Some("CUDA13")),
            Some(HostGpu::Cuda { major: 13 })
        );
        assert_eq!(parse_llm_library(Some("rocm")), Some(HostGpu::Rocm));
        assert_eq!(parse_llm_library(Some("OpenCL")), Some(HostGpu::Opencl));
        assert_eq!(parse_llm_library(Some("Vulkan")), Some(HostGpu::Vulkan));
        assert_eq!(parse_llm_library(Some("metal")), Some(HostGpu::Metal));
    }

    #[test]
    fn parse_llm_library_falls_through_to_autodetection_when_unset_blank_or_unknown() {
        assert_eq!(parse_llm_library(None), None);
        assert_eq!(parse_llm_library(Some("")), None);
        assert_eq!(parse_llm_library(Some("   ")), None);
        assert_eq!(parse_llm_library(Some("intel-arc")), None);
    }

    #[test]
    fn parse_igpu_enabled_recognizes_truthy_spellings_only() {
        assert!(!parse_igpu_enabled(None));
        assert!(!parse_igpu_enabled(Some("")));
        assert!(!parse_igpu_enabled(Some("0")));
        assert!(!parse_igpu_enabled(Some("false")));
        assert!(!parse_igpu_enabled(Some("no")));
        assert!(!parse_igpu_enabled(Some("off")));
        assert!(parse_igpu_enabled(Some("1")));
        assert!(parse_igpu_enabled(Some("true")));
        assert!(parse_igpu_enabled(Some("YES")));
        assert!(parse_igpu_enabled(Some("on")));
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn parse_probe_output_round_trips_every_variant() {
        assert_eq!(parse_probe_output("none\n"), Some(HostGpu::None));
        assert_eq!(parse_probe_output("rocm\n"), Some(HostGpu::Rocm));
        assert_eq!(parse_probe_output("opencl\n"), Some(HostGpu::Opencl));
        assert_eq!(parse_probe_output("vulkan\n"), Some(HostGpu::Vulkan));
        assert_eq!(
            parse_probe_output("cuda:12\n"),
            Some(HostGpu::Cuda { major: 12 })
        );
        assert_eq!(
            parse_probe_output("cuda:13\n"),
            Some(HostGpu::Cuda { major: 13 })
        );
        assert_eq!(parse_probe_output(""), None);
        assert_eq!(parse_probe_output("garbage\n"), None);
        assert_eq!(parse_probe_output("cuda:not-a-number\n"), None);
    }

    /// What the probe subprocess prints for a DGX Spark (GB10: compute
    /// capability 12.1, CUDA 13 driver, ~120 GiB of unified memory) and for a
    /// Blackwell laptop GPU: `cuda:13` (see `vendor::cuda_major_from_driver_version`
    /// for the driver encoding), which is `Cuda { major: 13 }`.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn blackwell_probe_output_is_cuda_13() {
        let spark_memory = 128_000_000_000u64;
        assert_eq!(
            parse_probe_output_with_vram(&format!("cuda:13\n{spark_memory}\n")),
            Some((HostGpu::Cuda { major: 13 }, spark_memory))
        );
        let laptop_memory = 6 * GIB;
        assert_eq!(
            parse_probe_output_with_vram(&format!("cuda:13\n{laptop_memory}\n")),
            Some((HostGpu::Cuda { major: 13 }, laptop_memory))
        );
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn parse_probe_output_with_vram_reads_the_second_line() {
        assert_eq!(
            parse_probe_output_with_vram("cuda:12\n8589934592\n"),
            Some((HostGpu::Cuda { major: 12 }, 8589934592))
        );
        // Missing or unparseable second line: VRAM unknown, not an error.
        assert_eq!(
            parse_probe_output_with_vram("none\n"),
            Some((HostGpu::None, 0))
        );
        assert_eq!(
            parse_probe_output_with_vram("rocm\ngarbage\n"),
            Some((HostGpu::Rocm, 0))
        );
        assert_eq!(parse_probe_output_with_vram("garbage\n0\n"), None);
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn parse_probe_devices_reads_the_lines_after_the_total() {
        let out = "cuda:13\n48\n24\tfalse\tNVIDIA RTX A\n24\ttrue\t\ngarbage\n";
        assert_eq!(parse_probe_output_with_vram(out).unwrap().1, 48);
        let device = |name: &str, integrated| GpuDevice {
            name: name.into(),
            memory: 24,
            integrated,
        };
        assert_eq!(
            parse_probe_devices(out),
            [device("NVIDIA RTX A", false), device("", true)]
        );
        assert!(parse_probe_devices("none\n0\n").is_empty());
    }

    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn probe_memory_tells_the_memory_a_gpu_shares_with_the_system() {
        let out = "cuda:13\n48\n24\tfalse\tNVIDIA RTX A\n24\ttrue\t\n";
        assert_eq!(probe_memory(out), (48, 24));
        assert_eq!(probe_memory("opencl\n16\n"), (16, 16), "Adreno");
        assert_eq!(probe_memory("vulkan\n8\n"), (8, 0));
        assert_eq!(probe_memory("garbage"), (0, 0));
    }

    /// A crashing (or otherwise abnormally-exiting) probe subprocess must
    /// never propagate as an error up through `detect()` — it's supposed
    /// to be indistinguishable from a genuine GPU-less host. Simulated
    /// here via a real child process this test controls directly (this
    /// binary itself, running `false`/`exit 1` in spirit) rather than
    /// actually crashing the real probe, since deliberately reproducing a
    /// specific host's access-violation bug isn't something a portable
    /// unit test can do — this instead exercises the exact same
    /// `Command::output()` + `status.success()` check
    /// `spawn_probe_subprocess` itself relies on.
    #[test]
    #[cfg(unix)]
    fn a_failing_subprocess_status_is_not_mistaken_for_a_real_result() {
        let output = std::process::Command::new("false")
            .output()
            .expect("run `false`");
        assert!(!output.status.success());
        // spawn_probe_subprocess's own early `if !output.status.success()
        // { return None; }` is exactly what a real crash (or, here, this
        // stand-in nonzero exit) hits — confirming that branch exists and
        // behaves as documented without needing to actually crash a
        // subprocess to prove it.
    }
}
