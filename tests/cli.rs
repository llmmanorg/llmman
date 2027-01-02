//! Cheap CLI checks that spawn the built binary; no model or network.

mod common;

use std::process::Command;

use common::{llmman, llmman_with_store, text};

/// A bare `llmman` prints help and exits 0 (clap's default for a missing
/// subcommand is 2, which package validators flag as a broken install).
#[test]
fn bare_invocation_prints_help_and_exits_0() {
    let out = llmman().output().expect("spawn llmman");
    assert!(out.status.success(), "exit status: {}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Usage: llmman"), "stdout: {stdout}");
    assert!(stdout.contains("launch"), "stdout: {stdout}");
}

/// An unknown subcommand is still a usage error.
#[test]
fn unknown_subcommand_exits_2() {
    let out = llmman().arg("bogus").output().expect("spawn llmman");
    assert_eq!(out.status.code(), Some(2));
}

/// A pinned vLLM release and an explicit vLLM image conflict.
#[test]
fn serve_vllm_image_conflicts_with_vllm_version() {
    let out = llmman()
        .args(["serve", "--vllm-image", "dhi.io/vllm-openai:0.32"])
        .args(["--vllm-version", "v0.28.0"])
        .output()
        .expect("spawn llmman");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("cannot be used with"), "stderr: {stderr}");
    assert!(stderr.contains("--vllm-version"), "stderr: {stderr}");
}

#[test]
fn serve_detach_conflicts_with_non_daemon_modes() {
    for args in [
        vec!["serve", "--detach", "--pull-only"],
        vec!["serve", "model", "--detach", "--port", "12345"],
    ] {
        let out = llmman().args(args).output().expect("spawn llmman");
        assert_eq!(out.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn usage_in(home: &std::path::Path) -> impl Fn(&[&str]) -> String + '_ {
    let store = home.join("store");
    move |args| {
        let out = llmman_with_store(home, &store)
            .arg("usage")
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }
}

#[test]
fn usage_notes_matching_replies_that_hit_a_limit_without_inflating_totals() {
    use chrono::TimeZone;

    // The day column follows local time, even where noon UTC is already tomorrow.
    let time = chrono::Local
        .with_ymd_and_hms(2026, 10, 6, 12, 0, 0)
        .unwrap()
        .to_utc();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("usage.jsonl");
    for (model, tokens) in [
        ("lost", None),
        ("kept", Some(llmman::usage::Tokens::new(10, 0, 0, 3))),
    ] {
        let line = serde_json::json!({
            "id": model, "model": model, "route": "/api/chat",
            "time": time, "client": "cli/1.0", "tokens": tokens, "overflowed": true,
        });
        llmman::promptlog::append_line(&path, &line).unwrap();
    }
    let usage = usage_in(dir.path());
    let table = usage(&[]);
    assert!(table.ends_with("2 replies hit a limit\n"), "{table}");
    assert!(table.contains("kept") && !table.contains("lost"));
    let lost = usage(&["--model", "lost"]);
    assert!(lost.ends_with("1 reply hit a limit\n"), "{lost}");
    assert_eq!(lost.lines().count(), 2, "header and note only");
    assert!(!usage(&["--model", "other"]).contains("limit"));
    assert!(usage(&["--total"]).ends_with("2 replies hit a limit\n"));
    let total: serde_json::Value = serde_json::from_str(&usage(&["--total", "--json"])).unwrap();
    assert_eq!(total["requests"], 1);
    assert_eq!(total["outputTokens"], 3);
    assert_eq!(total["limitedReplies"], 2);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&usage(&["--json"])).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["model"], "kept");
    assert_eq!(rows[0]["limitedReplies"], 1);
    assert_eq!(rows[1]["model"], "lost");
    assert_eq!(rows[1]["limitedReplies"], 1);
    assert_eq!(rows[1]["requests"], 0);
    assert_eq!(rows[1]["unpricedRequests"], 0);
    assert!(rows[1]["cost"].is_null());
    let filtered: serde_json::Value =
        serde_json::from_str(&usage(&["--total", "--json", "--model", "other"])).unwrap();
    assert_eq!(filtered["limitedReplies"], 0);
    let limited = usage(&["--raw"]);
    assert_eq!(limited.lines().count(), 2);

    // An ordinary reply for the same model must not leak into the filtered export.
    let ordinary = serde_json::json!({
        "id": "ordinary", "model": "kept", "route": "/api/chat",
        "time": time, "client": "cli/1.0", "tokens": llmman::usage::Tokens::new(5, 0, 0, 2),
    });
    llmman::promptlog::append_line(&path, &ordinary).unwrap();
    assert_eq!(usage(&["--raw"]).lines().count(), 3);
    assert_eq!(usage(&["--raw", "--limited"]), limited);
    let limited_total: serde_json::Value =
        serde_json::from_str(&usage(&["--total", "--json", "--limited"])).unwrap();
    assert_eq!(limited_total, total);
    let limited_rows: Vec<serde_json::Value> =
        serde_json::from_str(&usage(&["--limited", "--json"])).unwrap();
    assert_eq!(limited_rows, rows);

    for (by, key) in [
        ("route", "/api/chat"),
        ("day", "2026-10-06"),
        ("client", "cli/1.0"),
        ("provider", "-"),
    ] {
        let table = usage(&["--limited", "--by", by]);
        let lines: Vec<_> = table.lines().collect();
        assert_eq!(lines.len(), 3, "{table}");
        assert!(lines[0].starts_with(&by.to_ascii_uppercase()), "{table}");
        assert_eq!(
            lines[1].split_whitespace().collect::<Vec<_>>(),
            [key, "1", "10", "0", "3", "-"],
            "{table}"
        );
        assert_eq!(lines[2], "2 replies hit a limit", "{table}");

        let grouped: Vec<serde_json::Value> =
            serde_json::from_str(&usage(&["--limited", "--json", "--by", by])).unwrap();
        let mut expected = total.clone();
        expected[by] = key.into();
        assert_eq!(grouped, [expected], "{by}");
    }
}

#[test]
fn usage_limited_by_model_filters_by_provider_and_both_date_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("usage.jsonl");
    let since = "2026-10-06T10:00:00Z";
    let before = "2026-10-06T11:00:00Z";
    // Only the two endpoints match. Each other reply fails just one filter.
    for (id, time, provider, overflowed, input) in [
        ("early", "2026-10-06T09:59:59Z", "hosted", true, 100),
        ("start", since, "hosted", true, 4),
        ("ordinary", since, "hosted", false, 100),
        ("other", before, "peer", true, 100),
        ("end", before, "hosted", true, 8),
        ("late", "2026-10-06T11:00:01Z", "hosted", true, 100),
    ] {
        let line = serde_json::json!({
            "id": id, "model": "shared", "route": "/api/chat", "time": time,
            "provider": provider, "overflowed": overflowed,
            "tokens": llmman::usage::Tokens::new(input, 0, 0, 1),
        });
        llmman::promptlog::append_line(&path, &line).unwrap();
    }
    let usage = usage_in(dir.path());
    let table = usage(&[
        "--limited",
        "--by",
        "model",
        "--provider",
        "hosted",
        "--since",
        since,
        "--before",
        before,
    ]);
    let lines: Vec<_> = table.lines().collect();
    assert_eq!(lines.len(), 3, "{table}");
    assert_eq!(
        lines[0].split_whitespace().take(2).collect::<Vec<_>>(),
        ["MODEL", "PROVIDER"],
        "{table}"
    );
    assert_eq!(
        lines[1].split_whitespace().collect::<Vec<_>>(),
        ["shared", "hosted", "2", "12", "0", "2", "-"],
        "{table}"
    );
    assert_eq!(lines[2], "2 replies hit a limit", "{table}");
}

#[cfg(unix)]
#[test]
fn log_follow_filters_new_prompts_and_does_not_limit_them_to_max_count() {
    use std::io::{BufRead, BufReader};
    use std::time::Duration;

    struct Fixture {
        child: std::process::Child,
        _dir: tempfile::TempDir,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prompts.jsonl");
    let entry = |id: &str, model: &str, prompt: &str| llmman::promptlog::Entry {
        id: id.into(),
        model: model.into(),
        prompt: prompt.into(),
        time: "2026-10-06T12:00:00Z".into(),
        route: "/api/chat".into(),
        client: None,
    };
    for value in [
        entry("first", "wanted", "keep first"),
        entry("second", "wanted", "keep second"),
    ] {
        llmman::promptlog::append(&path, &value).unwrap();
    }
    let child = llmman_with_store(dir.path(), &dir.path().join("store"))
        .args([
            "log",
            "-f",
            "--oneline",
            "-n",
            "1",
            "--model",
            "wanted",
            "--grep",
            "keep",
        ])
        .env("LLMMAN_PAGER", "exit 1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut fixture = Fixture { child, _dir: dir };
    let stdout = fixture.child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        "second keep second"
    );
    for value in [
        entry("wrong-model", "other", "keep hidden"),
        entry("wrong-text", "wanted", "hidden"),
        entry("third", "wanted", "keep third"),
        entry("fourth", "wanted", "keep fourth"),
    ] {
        llmman::promptlog::append(&path, &value).unwrap();
    }
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        "third keep third"
    );
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        "fourth keep fourth"
    );
    unsafe {
        libc::kill(fixture.child.id() as i32, libc::SIGINT);
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = fixture.child.try_wait().unwrap() {
            assert!(status.success(), "{status}");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "follow did not exit on Ctrl-C"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    reader.join().unwrap();
}

/// Runs `llmman launch` with an empty PATH and nothing at LLMMAN_HOST,
/// so any attempt to start a daemon or reach one would be a different
/// error from the one under test. `tag` keeps parallel tests' homes apart.
/// Returns whether it succeeded, and its stderr.
fn launch_with_empty_path(tag: &str, args: &[&str]) -> (bool, String) {
    let out = launch_with_empty_path_at(tag, "127.0.0.1:9", args);
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// [`launch_with_empty_path`], with `host` as LLMMAN_HOST.
fn launch_with_empty_path_at(tag: &str, host: &str, args: &[&str]) -> std::process::Output {
    let home = std::env::temp_dir().join(format!("llmman-cli-{tag}-{}", std::process::id()));
    let empty_path = home.join("bin");
    std::fs::create_dir_all(&empty_path).unwrap();
    let out = llmman()
        .arg("launch")
        .args(args)
        .env("PATH", &empty_path)
        .env("HOME", &home)
        .env("LLMMAN_HOST", host)
        .env_remove("LLMMAN_API_KEY")
        .output()
        .expect("spawn llmman");
    let _ = std::fs::remove_dir_all(&home);
    out
}

#[cfg(unix)]
#[test]
fn launch_finds_fresh_installs_outside_path() {
    for (prefix, name) in [
        (".local", "claude"),
        (".kimi-code", "kimi"),
        ("custom", "kimi"),
    ] {
        let home = tempfile::tempdir().unwrap();
        let bin = home.path().join(prefix).join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join(name), b"stub").unwrap();
        let mut cmd = llmman();
        cmd.arg("launch")
            .env("HOME", home.path())
            .env("PATH", home.path())
            .env_remove("KIMI_INSTALL_DIR");
        if prefix == "custom" {
            cmd.env("KIMI_INSTALL_DIR", home.path().join(prefix));
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find(|l| l.split_whitespace().next() == Some(name))
            .unwrap();
        assert!(!line.contains("not installed"), "{line}");
    }
}

/// The one line and the status a shell gives for a missing program.
#[track_caller]
fn assert_command_not_found(out: &std::process::Output, name: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(stderr, format!("llmman: {name}: command not found\n"));
    assert_eq!(out.status.code(), Some(127));
}

#[test]
fn launch_reports_every_missing_agent_in_one_line() {
    let listing = launch_with_empty_path_at("launch-list", "127.0.0.1:9", &[]);
    let listing = String::from_utf8(listing.stdout).unwrap();
    // The filter skips an app this machine has in a system directory.
    let missing: Vec<_> = listing
        .lines()
        .filter(|line| line.ends_with(" (not installed)"))
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    // Looked up on PATH alone, so missing everywhere.
    assert!(missing.contains(&"cline"), "{listing}");
    for name in missing {
        let out = launch_with_empty_path_at("launch-missing", "127.0.0.1:9", &[name]);
        assert_command_not_found(&out, name);
    }
}

/// A launch whose agent, sandbox or optimizer is missing fails on that
/// before it asks a daemon for anything.
#[test]
fn launch_reports_a_missing_program_before_starting_or_pulling_anything() {
    let (addr, seen) = fake_ollama();
    let mut cases = vec![
        ("claude", "claude"),
        ("cline", "cline"),
        ("codex", "codex"),
        ("copilot-cli", "copilot"),
        ("gemini", "gemini"),
        ("pi", "pi"),
        ("qwen", "qwen"),
        ("claude --sandbox", "sbx"),
        ("claude --optimizer hdrm", "headroom"),
    ];
    // Windows refuses these two before looking for them.
    if cfg!(unix) {
        cases.push(("claude --sandbox docker", "docker"));
        cases.push(("claude --sandbox podman", "podman"));
    }
    for (launch, name) in cases {
        let args: Vec<_> = launch.split(' ').chain(["--model", "ai/smollm2"]).collect();
        let out = launch_with_empty_path_at("launch", &addr, &args);
        assert_command_not_found(&out, name);
    }
    assert!(seen.lock().unwrap().is_empty(), "{seen:?}");
}

/// claude yields to a `--model` after `--`, so a `--variant` checked
/// against llmman's `--model` is refused before anything starts.
#[test]
fn launch_claude_refuses_a_variant_with_a_forwarded_model() {
    let (ok, stderr) = launch_with_empty_path(
        "variant",
        &[
            "claude",
            "--model",
            "ai/smollm2",
            "--variant",
            "high",
            "--",
            "--model",
            "other/model",
        ],
    );
    assert!(!ok, "stderr: {stderr}");
    assert!(
        stderr.contains("--variant needs the model as llmman's --model, not after --"),
        "stderr: {stderr}"
    );
}

#[test]
fn launch_sbx_requires_a_model_for_a_variant() {
    for [flag, value] in [["--provider", "openai"], ["--model", "  "]] {
        let (ok, stderr) = launch_with_empty_path(
            "sbx-variant",
            &["codex", "--sandbox", "--variant", "high", flag, value],
        );
        assert!(!ok, "stderr: {stderr}");
        assert!(
            stderr.contains("--variant needs --model"),
            "stderr: {stderr}"
        );
    }
}

/// Pool is not installed here, so the refusal must come before the install
/// check, which comes before the daemon starts.
#[test]
fn launch_pool_refuses_a_subcommand_before_starting_anything() {
    let (ok, stderr) = launch_with_empty_path("pool-update", &["pool", "--", "update"]);
    assert!(!ok, "stderr: {stderr}");
    assert!(
        stderr.contains("run `pool update` itself"),
        "stderr: {stderr}"
    );
}

#[cfg(unix)]
struct Daemon(std::process::Child);

#[cfg(unix)]
impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Starts `llmman serve` in a cleared environment. Returns the daemon, its
/// stderr up to the shell line, and the rest of its stderr.
#[cfg(unix)]
fn serve_until_shell_line(
    home: &std::path::Path,
    host: &str,
    shell: Option<&str>,
) -> (Daemon, String, std::sync::mpsc::Receiver<String>) {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::time::Duration;

    let mut cmd = llmman();
    cmd.args(["serve", "--runtime", "path"])
        .env_clear()
        .env("HOME", home)
        .env("PATH", "/usr/bin:/bin")
        .env("LLMMAN_HOST", host)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(value) = shell {
        cmd.env("LLMMAN_SHELL", value);
    }
    let mut daemon = Daemon(cmd.spawn().unwrap());
    let stderr = daemon.0.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    // Drains to EOF, so the daemon never writes to a closed pipe.
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let _ = tx.send(line);
        }
    });
    let mut log = Vec::new();
    while !log.iter().any(|l: &String| l.contains("[llmman] shell:")) {
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(line) => log.push(line),
            Err(_) => panic!("no shell line in {log:#?}"),
        }
    }
    (daemon, log.join("\n"), rx)
}

/// Ctrl-C and SIGTERM stop `serve` in order; where nothing handles Ctrl-C it
/// keeps its default action, also while Go waits for a registry.
#[cfg(unix)]
#[test]
fn ctrl_c_and_sigterm_keep_their_actions() {
    use std::os::unix::process::ExitStatusExt as _;
    // SAFETY: signals a child this test started and has not reaped.
    let signal = |child: &Daemon, signal| unsafe { libc::kill(child.0.id() as i32, signal) };

    let home = tempfile::tempdir().unwrap();
    for stop in [libc::SIGINT, libc::SIGTERM] {
        let (mut daemon, _, _log) = serve_until_shell_line(home.path(), "127.0.0.1:0", None);
        assert_eq!(signal(&daemon, stop), 0);
        let status = wait_for("serve to stop", || daemon.0.try_wait().unwrap());
        assert!(status.success(), "{status}");
    }

    let registry = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    registry.set_nonblocking(true).unwrap();
    let model = format!("{}/a/b:c", registry.local_addr().unwrap());
    let mut transfer = Daemon(
        llmman_with_store(home.path(), &home.path().join("store"))
            .args(["transfer", &model, &format!("{model}-copy")])
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let _never_answered = wait_for("the transfer to connect", || registry.accept().ok());
    assert_eq!(signal(&transfer, libc::SIGINT), 0);
    let status = wait_for("the transfer to end", || transfer.0.try_wait().unwrap());
    assert_eq!(status.signal(), Some(libc::SIGINT), "{status}");
}

/// A stand-in `docker` whose `pull` sleeps in a child of its own, as a real
/// pull does for minutes. Returns the file that gets the sleep's pid.
#[cfg(target_os = "linux")]
fn write_sleeping_docker(dir: &std::path::Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let pid_file = dir.join("sleep.pid");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  pull) sleep 600 & echo $! > '{}'; wait ;;\nesac\nexit 0\n",
        pid_file.display()
    );
    let path = dir.join("docker");
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    pid_file
}

#[cfg(target_os = "linux")]
fn recorded_pid(pid_file: &std::path::Path) -> Option<u32> {
    std::fs::read_to_string(pid_file).ok()?.trim().parse().ok()
}

/// Whether the process is gone, or only a zombie waiting to be reaped.
#[cfg(target_os = "linux")]
fn process_ended(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |stat| {
        stat.rsplit(')')
            .next()
            .is_some_and(|rest| rest.trim_start().starts_with('Z'))
    })
}

/// Ends the stand-in pull's sleep however the test ends.
#[cfg(target_os = "linux")]
struct KillSleeper(std::path::PathBuf);

#[cfg(target_os = "linux")]
impl Drop for KillSleeper {
    fn drop(&mut self) {
        if let Some(pid) = recorded_pid(&self.0).filter(|pid| !process_ended(*pid)) {
            let _ = Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status();
        }
    }
}

#[cfg(unix)]
fn wait_for<T>(what: &str, mut check: impl FnMut() -> Option<T>) -> T {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        if let Some(answer) = check() {
            return answer;
        }
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// `llmman serve` stopped during its first image pull leaves nothing of the
/// pull running: neither the engine's command nor what that started.
#[cfg(target_os = "linux")]
#[test]
fn stopping_serve_during_the_image_pull_stops_the_pull() {
    let dir = tempfile::tempdir().unwrap();
    let engine = dir.path().join("engine");
    std::fs::create_dir(&engine).unwrap();
    let pid_file = write_sleeping_docker(&engine);
    let _cleanup = KillSleeper(pid_file.clone());
    let home = dir.path().join("home");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut daemon = Daemon(
        llmman()
            .args(["serve", "--runtime", "docker"])
            .env_clear()
            .env("HOME", &home)
            .env("PATH", format!("{}:/usr/bin:/bin", engine.display()))
            .env("LLMMAN_HOST", format!("127.0.0.1:{port}"))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let sleeper = wait_for("the stand-in docker to pull", || recorded_pid(&pid_file));
    assert!(!process_ended(sleeper));
    let stopped = Command::new("kill")
        .args(["-TERM", &daemon.0.id().to_string()])
        .status()
        .unwrap();
    assert!(stopped.success());
    let status = wait_for("serve to stop", || daemon.0.try_wait().unwrap());
    assert!(status.success(), "{status}");
    wait_for("the pull's child to end", || {
        process_ended(sleeper).then_some(())
    });
}

#[cfg(unix)]
fn shell_upgrade(shell_url: &str, protocol: Option<&str>) -> u16 {
    let mut req = reqwest::blocking::Client::new()
        .get(shell_url)
        .header("connection", "upgrade")
        .header("upgrade", "websocket")
        .header("sec-websocket-version", "13")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==");
    if let Some(protocol) = protocol {
        req = req.header("sec-websocket-protocol", protocol);
    }
    req.send().unwrap().status().as_u16()
}

/// The client sends no `Origin` (not a browser). stderr is a pipe, so the
/// token must not appear in it.
#[cfg(unix)]
#[test]
fn a_default_keyless_serve_opens_its_shell_only_with_the_token() {
    use std::os::unix::fs::PermissionsExt as _;

    let home = tempfile::tempdir().unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let token_file = home
        .path()
        .join(format!(".local/share/llmman/shell-127.0.0.1-{port}.token"));
    let host = format!("127.0.0.1:{port}");
    let start = |shell| serve_until_shell_line(home.path(), &host, shell);
    let shell_url = format!("http://127.0.0.1:{port}/llmman/shell");
    let client = reqwest::blocking::Client::new();
    let upgrade = |protocol| shell_upgrade(&shell_url, protocol);

    // A token file the daemon cannot open for writing, from an earlier start.
    let data_dir = token_file.parent().unwrap().to_path_buf();
    let chmod = |path: &std::path::Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap()
    };
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(&token_file, "stale").unwrap();
    chmod(&token_file, 0o444);

    let (daemon, log, rest) = start(None);
    assert!(
        log.contains(&format!(
            "[llmman] shell: on (bound to loopback; LLMMAN_SHELL=off removes it), its token is in {}",
            token_file.display()
        )),
        "{log}"
    );
    let mode = std::fs::metadata(&token_file).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    let token = std::fs::read_to_string(&token_file).unwrap();
    assert_ne!(token, "stale");

    assert_eq!(upgrade(None), 401);
    assert_eq!(upgrade(Some("llmman.shell.wrong")), 401);
    assert_eq!(upgrade(Some(&format!("llmman.shell.{token}"))), 101);
    let status: serde_json::Value = client.get(&shell_url).send().unwrap().json().unwrap();
    assert_eq!(
        status,
        serde_json::json!({ "enabled": true, "token_required": true })
    );

    drop(daemon);
    let stderr = format!("{log}\n{}", rest.iter().collect::<Vec<_>>().join("\n"));
    assert!(!stderr.contains(&token), "{stderr}");

    let (daemon, log, _) = start(Some("off"));
    assert!(
        log.contains("[llmman] shell: off (LLMMAN_SHELL is off)"),
        "{log}"
    );
    assert!(!token_file.exists());
    drop(daemon);

    // Root ignores permissions, so only another user can see a refusal.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    chmod(&data_dir, 0o555);
    let (daemon, log, _) = start(None);
    let status: serde_json::Value = client.get(&shell_url).send().unwrap().json().unwrap();
    drop(daemon);
    chmod(&data_dir, 0o755);
    assert!(
        log.contains("[llmman] shell: off (llmman serve could not save its shell token: "),
        "{log}"
    );
    assert_eq!(status["enabled"], false);
    assert!(
        status["reason"]
            .as_str()
            .unwrap()
            .starts_with("llmman serve could not save its shell token: "),
        "{status}"
    );
}

/// The OS picks the port for `LLMMAN_HOST=…:0`; the token file is named by
/// it too.
#[cfg(unix)]
#[test]
fn a_serve_on_port_0_reports_the_port_it_got() {
    let home = tempfile::tempdir().unwrap();
    let (_daemon, log, _) = serve_until_shell_line(home.path(), "127.0.0.1:0", None);
    let port: u16 = log
        .lines()
        .find_map(|l| l.strip_prefix("llmman serve listening on http://127.0.0.1:"))
        .unwrap_or_else(|| panic!("no listening line in {log}"))
        .parse()
        .unwrap();
    assert_ne!(port, 0);
    let token_file = home
        .path()
        .join(format!(".local/share/llmman/shell-127.0.0.1-{port}.token"));
    assert!(
        log.contains(&format!("its token is in {}", token_file.display())),
        "{log}"
    );
    let token = std::fs::read_to_string(&token_file).unwrap();
    let shell_url = format!("http://127.0.0.1:{port}/llmman/shell");
    assert_eq!(
        shell_upgrade(&shell_url, Some(&format!("llmman.shell.{token}"))),
        101
    );
}

/// The `METHOD /path` of every request a fake server saw.
type Seen = std::sync::Arc<std::sync::Mutex<Vec<String>>>;

/// A stand-in for a real Ollama: `/api/version` answers a bare version,
/// anything llmman-only is a 404, and `/api/pull` streams one line per
/// layer. Returns its address and the `METHOD /path` of every request.
fn fake_ollama() -> (String, Seen) {
    fake_server(r#"{"version":"0.40.17"}"#.to_string())
}

/// [`fake_ollama`] with `version` as the body of `/api/version`.
fn fake_server(version: String) -> (String, Seen) {
    fake_server_with("127.0.0.1", version, false)
}

/// [`fake_ollama`] whose `/api/show` is a 404 until the first `/api/pull`.
#[cfg(unix)]
fn fake_ollama_without_the_model() -> (String, Seen) {
    fake_server_with("127.0.0.1", r#"{"version":"0.40.17"}"#.to_string(), true)
}

fn fake_server_with(ip: &str, version: String, missing_until_pulled: bool) -> (String, Seen) {
    use std::io::{BufRead, Read, Write};
    let pulled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

    let listener = std::net::TcpListener::bind((ip, 0)).unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let log = log.clone();
            let version = version.clone();
            let pulled = pulled.clone();
            std::thread::spawn(move || {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    return;
                }
                let mut length = 0;
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    if header.trim().is_empty() {
                        break;
                    }
                    if let Some(value) = header.to_ascii_lowercase().strip_prefix("content-length:")
                    {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = String::new();
                reader
                    .by_ref()
                    .take(length)
                    .read_to_string(&mut body)
                    .unwrap();
                let mut parts = request_line.split_whitespace();
                let (method, path) = (parts.next().unwrap(), parts.next().unwrap());
                log.lock().unwrap().push(format!("{method} {path} {body}"));
                if (method, path) == ("POST", "/api/pull") {
                    pulled.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                let (status, body) = match (method, path) {
                    ("POST", "/api/show")
                        if missing_until_pulled
                            && !pulled.load(std::sync::atomic::Ordering::SeqCst) =>
                    {
                        ("404 Not Found", "{\"error\":\"model not found\"}\n".to_string())
                    }
                    ("POST", "/api/show") if body.contains("\"painter\"") => {
                        ("200 OK", "{\"capabilities\":[\"image\"]}\n".to_string())
                    }
                    ("GET", path) if path.starts_with("/llmman/providers/") => (
                        "200 OK",
                        concat!(
                            r#"{"id":"hosted","name":"Hosted","base_url":"https://example.com","#,
                            r#""key_set":false,"key_optional":true,"models":[]}"#,
                        )
                        .to_string(),
                    ),
                    ("POST", "/api/show") => ("200 OK", "{\"capabilities\":[\"completion\"]}\n".to_string()),
                    (
                        "POST",
                        "/api/push" | "/api/pull" | "/api/generate" | "/v1/chat/completions",
                    )
                        if body.contains("refused-model") =>
                    {
                        (
                            "404 Not Found",
                            "{\"error\":\"model not found: docker.io/ai/refused-model\"}\n".to_string(),
                        )
                    }
                    ("POST", "/api/generate") if body.contains("\"missing-model\"") => (
                        "404 Not Found",
                        "{\"error\":\"model 'missing-model' not found\"}\n".to_string(),
                    ),
                    ("POST", "/api/generate") if body.contains("\"keep_alive\":0") => {
                        ("200 OK", "{\"done\":true}\n".to_string())
                    }
                    ("POST", "/api/push") if body.contains("behind-a-proxy") => {
                        ("502 Bad Gateway", "<h1>Bad Gateway</h1>\n".to_string())
                    }
                    ("POST", "/api/chat") if body.contains("refuse me") => {
                        ("400 Bad Request", "{\"error\":\"refused\"}\n".to_string())
                    }
                    ("POST", "/api/chat") if body.contains("\"wide\"") => {
                        let chunk = serde_json::json!({
                            "message": {"role": "assistant", "content": WIDE_REPLY},
                            "done": true,
                        });
                        ("200 OK", format!("{chunk}\n"))
                    }
                    ("POST", "/api/chat") if body.contains("\"thinker\"") => (
                        "200 OK",
                        [
                            r#"{"message":{"role":"assistant","content":"","thinking":"hmm"},"done":false}"#,
                            r#"{"message":{"role":"assistant","content":"hi"},"done":false}"#,
                            r#"{"message":{"role":"assistant","content":""},"done":true,"total_duration":1500000000,"eval_count":2}"#,
                        ]
                        .join("\n")
                            + "\n",
                    ),
                    ("POST", "/api/chat") => (
                        "200 OK",
                        [
                            r#"{"message":{"role":"assistant","content":"hi"},"done":false}"#,
                            r#"{"message":{"role":"assistant","content":""},"done":true}"#,
                        ]
                        .join("\n")
                            + "\n",
                    ),
                    ("POST", "/v1/chat/completions") => (
                        "200 OK",
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}\n\n",
                            "data: [DONE]\n\n",
                        )
                        .to_string(),
                    ),
                    ("GET", "/api/version") => ("200 OK", format!("{version}\n")),
                    ("POST", "/api/pull") => (
                        "200 OK",
                        [
                            r#"{"status":"pulling manifest"}"#,
                            r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":0}"#,
                            r#"{"status":"pulling bbbb","digest":"sha256:bbbb","total":50,"completed":50}"#,
                            r#"{"status":"pulling aaaa","digest":"sha256:aaaa","total":100,"completed":100}"#,
                            r#"{"status":"verifying sha256 digest"}"#,
                            r#"{"status":"writing manifest"}"#,
                            r#"{"status":"success"}"#,
                        ]
                        .join("\n")
                            + "\n",
                    ),
                    _ => ("404 Not Found", "404 page not found\n".to_string()),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            });
        }
    });
    (addr, seen)
}

/// The agent workload sends the same requests to llmman and to a `--url`
/// server, which alone gets nothing else: no pull and no unload.
#[test]
fn bench_agent_workload_asks_a_raw_server_for_chat_completions_only() {
    let bench = |target: &[&str], host: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_llmman-bench"))
            .args(["-m", "docker.io/ai/m:latest", "--workload", "agent"])
            .args(["--concurrency", "1,2", "--turns", "2", "--format", "json"])
            .args(target)
            .env("LLMMAN_HOST", host)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", common::text(&out));
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    let chats = |seen: &Seen| {
        let (mut chats, other): (Vec<_>, Vec<_>) = seen
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .partition(|r| r.starts_with("POST /v1/chat/completions "));
        chats.sort();
        (chats, other)
    };

    let (addr, seen) = fake_ollama();
    let report = bench(&["--url", &format!("http://{addr}/v1")], &closed_addr());
    let levels = report["results"][0]["levels"].as_array().unwrap();
    for (level, (sessions, requests)) in levels.iter().zip([(1, 2), (2, 4)]) {
        assert_eq!(level["concurrency"], sessions);
        assert_eq!(level["completed"], requests);
        assert_eq!(level["output_tokens"], requests * 2);
        assert!(level["cached_prompt_tokens"].is_null(), "{level}");
    }
    let (raw, other) = chats(&seen);
    assert_eq!(raw.len(), 1 + 2 + 4, "one warm-up, then the levels");
    assert_eq!(other, Vec::<String>::new());

    let (addr, seen) = fake_ollama();
    bench(&[], &addr);
    let (through_llmman, other) = chats(&seen);
    assert_eq!(through_llmman, raw);
    assert!(other.iter().any(|r| r.starts_with("POST /api/generate ")));
}

/// A model that fails ends the run, but not without the results of the models
/// before it. With none, an `--output` file stays as it was.
#[test]
fn bench_keeps_finished_results_when_a_later_model_fails() {
    let (addr, _) = fake_ollama();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("out.json");
    let bench = |models: &str, extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_llmman-bench"))
            .args(["-m", models, "--url", &format!("http://{addr}")])
            .args(["--epochs", "1", "--max-tokens", "2", "--format", "json"])
            .args(["--concurrency", "1", "--turns", "1"])
            .args(extra)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{}", text(&out));
        let stderr = String::from_utf8_lossy(&out.stderr);
        let error = stderr.lines().find(|l| l.starts_with("Error: "));
        assert!(error.unwrap().contains("refused-model"), "{stderr}");
        assert!(!stderr.contains("never-reached"), "{stderr}");
        out.stdout
    };
    let models = |json: &[u8]| {
        let report: serde_json::Value = serde_json::from_slice(json).unwrap();
        let results = report["results"].as_array().unwrap().clone();
        results
            .into_iter()
            .map(|r| r["model"].clone())
            .collect::<Vec<_>>()
    };

    for workload in ["prompt", "agent"] {
        let stdout = bench("a,b,refused-model,never-reached", &["--workload", workload]);
        assert_eq!(models(&stdout), ["a", "b"], "{workload}");
    }

    let output = ["--output", file.to_str().unwrap()];
    assert!(bench("refused-model,never-reached", &output).is_empty());
    assert!(!file.exists());
    assert!(bench("a,refused-model", &output).is_empty());
    let written = std::fs::read(&file).unwrap();
    assert_eq!(models(&written), ["a"]);
    bench("refused-model", &output);
    assert_eq!(std::fs::read(&file).unwrap(), written);
}

/// `llmman` against the server at `addr`, keeping everything it would write
/// under `home`: a daemon it started would put `serve.log` there.
fn llmman_at(addr: &str, home: &std::path::Path) -> Command {
    let mut cmd = llmman_with_store(home, &home.join("store"));
    cmd.env("LLMMAN_HOST", addr);
    cmd
}

/// Whether the CLI started a daemon: `serve.log` beside the store, which
/// `llmman_at` points at `home`, is the first thing a spawn creates.
fn spawned_a_daemon(home: &std::path::Path) -> bool {
    home.join("serve.log").exists()
}

/// `pull` against the server at `addr` reuses it as is: it relays the layers,
/// sends nothing but the pull, and starts no daemon.
fn assert_pull_reuses(addr: &str, seen: &Seen, what: &str) {
    let home = tempfile::tempdir().unwrap();
    let out = llmman_at(addr, home.path())
        .args(["pull", "all-minilm:22m"])
        .output()
        .expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{what}: {stdout}\n{stderr}");
    assert_eq!(
        stdout,
        "pulling manifest\nverifying sha256 digest\nwriting manifest\nsuccess\nPulled all-minilm:22m\n",
        "{what}"
    );
    assert!(!spawned_a_daemon(home.path()), "{what}");
    assert_eq!(
        *seen.lock().unwrap(),
        ["POST /api/pull {\"model\":\"all-minilm:22m\"}"],
        "{what}"
    );
}

#[test]
fn pull_reuses_an_ollama_at_llmman_host() {
    let (addr, seen) = fake_ollama();
    assert_pull_reuses(&addr, &seen, "an Ollama");
}

/// `HTTP_PROXY` is often set alone on a network with a proxy, which cannot
/// reach this machine's loopback.
#[test]
fn http_proxy_is_not_used_for_a_loopback_server() {
    assert_http_proxy_is_not_used_at("127.0.0.1", "127.0.0.1");
}

/// macOS gives its loopback interface 127.0.0.1 alone.
#[cfg(not(target_os = "macos"))]
#[test]
fn http_proxy_is_not_used_for_another_loopback_address() {
    assert_http_proxy_is_not_used_at("127.0.0.2", "127.0.0.2");
}

/// Windows connects an IPv6 socket to no IPv4 address by default.
#[cfg(not(windows))]
#[test]
fn http_proxy_is_not_used_for_an_ipv4_mapped_loopback_address() {
    assert_http_proxy_is_not_used_at("127.0.0.1", "[::ffff:127.0.0.1]");
}

/// The server listens on `ip`; `LLMMAN_HOST` names it as `host`.
fn assert_http_proxy_is_not_used_at(ip: &str, host: &str) {
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_server_with(ip, r#"{"version":"0.40.17"}"#.to_string(), false);
    let (proxy, proxied) = fake_ollama();
    let port = addr.rsplit_once(':').unwrap().1;
    let mut cmd = llmman_at(&format!("{host}:{port}"), home.path());
    for name in ["NO_PROXY", "no_proxy", "http_proxy"] {
        cmd.env_remove(name);
    }
    let out = cmd
        .env("HTTP_PROXY", format!("http://{proxy}"))
        .args(["pull", "all-minilm:22m"])
        .output()
        .expect("spawn llmman");
    assert_eq!(*proxied.lock().unwrap(), [""; 0], "{out:?}");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(seen.lock().unwrap().len(), 1, "{seen:?}");
}

const TORRENT_HASH: &str = "0123456789abcdef0123456789abcdef01234567";

/// `llmman pull reference` against a fake daemon: the output, stdout and
/// stderr joined, and what the daemon saw.
fn pull_against_fake_daemon(reference: &str) -> (std::process::Output, String, Seen) {
    let (addr, seen) = fake_ollama();
    let home = tempfile::tempdir().unwrap();
    let out = llmman_at(&addr, home.path())
        .args(["pull", reference])
        .output()
        .expect("spawn llmman");
    let shown = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out, shown, seen)
}

/// A refusal shows the server's message alone, and the status and raw body
/// only when the answer holds no message, as from a proxy in front of it.
#[test]
fn a_refused_pull_push_or_stop_prints_the_servers_message() {
    let (addr, _) = fake_ollama();
    let home = tempfile::tempdir().unwrap();
    let stderr = |args: [&str; 2]| {
        let out = llmman_at(&addr, home.path()).args(args).output().unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    for command in ["pull", "push", "stop"] {
        assert_eq!(
            stderr([command, "refused-model"]).trim_end(),
            "Error: model not found: docker.io/ai/refused-model",
            "{command}"
        );
    }
    let proxied = stderr(["push", "behind-a-proxy"]);
    assert!(
        proxied.contains("server returned 502 Bad Gateway: <h1>Bad Gateway</h1>"),
        "{proxied}"
    );
}

/// Each model is confirmed by the name typed, and one that is not known does
/// not keep the others loaded.
#[test]
fn stop_takes_several_models_and_goes_on_past_an_unknown_one() {
    let home = tempfile::tempdir().unwrap();
    let stop = |models: &[&str]| {
        let (addr, seen) = fake_ollama();
        let out = llmman_at(&addr, home.path())
            .arg("stop")
            .args(models)
            .output()
            .unwrap();
        let unloaded: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|r| r.strip_prefix("POST /api/generate "))
            .map(|body| {
                let body: serde_json::Value = serde_json::from_str(body).unwrap();
                assert_eq!(body["keep_alive"], 0);
                body["model"].as_str().unwrap().to_string()
            })
            .collect();
        (
            out.status.code(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
            unloaded,
        )
    };

    let (code, stdout, stderr, unloaded) = stop(&["qwen3", "gemma4"]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(stdout, "Stopped qwen3\nStopped gemma4\n");
    assert_eq!(unloaded, ["qwen3", "gemma4"]);

    let (code, stdout, stderr, unloaded) = stop(&["missing-model", "gemma4"]);
    assert_eq!(code, Some(1));
    assert_eq!(stdout, "Stopped gemma4\n");
    assert!(
        stderr.contains("couldn't find model \"missing-model\" to stop"),
        "{stderr}"
    );
    assert_eq!(unloaded, ["missing-model", "gemma4"]);

    let (code, stdout, stderr, _) = stop(&["missing-model"]);
    assert_eq!((code, stdout.as_str()), (Some(1), ""));
    assert_eq!(
        stderr.trim_end(),
        "Error: couldn't find model \"missing-model\" to stop"
    );
}

/// Magnet links and `.torrent` URLs carry `&`, `?`, `=` and `%`: `pull` must
/// send them to the daemon exactly as typed.
#[test]
fn pull_sends_torrent_references_to_the_daemon_exactly_as_typed() {
    let hash = TORRENT_HASH;
    let references = [
        format!(
            "magnet:?xt=urn:btih:{hash}&dn=Example+Model&tr=udp%3A%2F%2Ftracker.example%3A1337%2Fannounce"
        ),
        format!("torrent://{hash}/Example-Model"),
        "https://models.example/example.torrent?token=a&b=c".to_string(),
        "/srv/torrents/example model.torrent".to_string(),
    ];
    for reference in references {
        let (out, shown, seen) = pull_against_fake_daemon(&reference);
        assert!(out.status.success(), "{reference}: {shown}");
        let bodies: Vec<serde_json::Value> = seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|r| r.strip_prefix("POST /api/pull "))
            .map(|body| serde_json::from_str(body).unwrap())
            .collect();
        assert_eq!(bodies.len(), 1, "{reference}");
        assert_eq!(bodies[0]["model"].as_str(), Some(reference.as_str()));
    }
}

/// The daemon needs a tracker passkey and a URL's credentials, but nothing the
/// CLI prints may repeat them.
#[test]
fn pull_prints_no_torrent_credentials() {
    let hash = TORRENT_HASH;
    for reference in [
        "https://alice:hunter2@models.example/example.torrent?token=hunter3".to_string(),
        format!(
            "magnet:?xt=urn:btih:{hash}&dn=Example&tr=https%3A%2F%2Ftracker.example%2Fannounce%3Fpasskey%3Dhunter2"
        ),
    ] {
        let (out, shown, seen) = pull_against_fake_daemon(&reference);
        assert!(out.status.success(), "{reference}: {shown}");
        assert!(!shown.contains("hunter") && !shown.contains("alice"), "{shown}");
        let sent = seen.lock().unwrap().join("\n");
        assert!(sent.contains("hunter2"), "the daemon is sent {reference}: {sent}");
    }
}

/// A magnet link without an info hash is refused before any daemon is asked,
/// and the error must not echo the trackers.
#[test]
fn pull_refuses_a_magnet_link_without_an_info_hash_without_asking_the_daemon() {
    let (out, shown, seen) = pull_against_fake_daemon(
        "magnet:?dn=x&tr=https%3A%2F%2Ftracker.example%2Fannounce%3Fpasskey%3Dhunter2",
    );
    assert!(!out.status.success());
    assert!(shown.contains("no info hash"), "{shown}");
    assert!(!shown.contains("hunter2"), "{shown}");
    assert!(seen.lock().unwrap().is_empty());
}

/// Stands for the daemon a fake server claims to be: dies if the CLI
/// signals the pid it reports.
#[cfg(unix)]
struct Bystander(std::process::Child);

#[cfg(unix)]
impl Bystander {
    fn start() -> Bystander {
        use std::os::unix::process::CommandExt;
        let mut sleeper = Command::new("sleep");
        sleeper.arg("60").process_group(0);
        Bystander(sleeper.spawn().expect("spawn sleep"))
    }

    fn pid(&self) -> u32 {
        self.0.id()
    }

    fn alive(&mut self) -> bool {
        self.0.try_wait().unwrap().is_none()
    }
}

#[cfg(unix)]
impl Drop for Bystander {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A llmman daemon of another version, or whose exe is gone, is reused like
/// an Ollama: not signalled, and no second daemon is started.
#[cfg(unix)]
#[test]
fn pull_reuses_whatever_daemon_answers_at_llmman_host() {
    let own_exe = std::env::current_exe().unwrap();
    for (what, exe, version) in [
        ("an old version", own_exe.to_str().unwrap(), "0.0.1-old"),
        (
            "a missing exe",
            "/nonexistent/llmman",
            env!("CARGO_PKG_VERSION"),
        ),
    ] {
        let mut daemon = Bystander::start();
        let identity = serde_json::json!({"version": version, "exe": exe, "pid": daemon.pid()});
        let (addr, seen) = fake_server(identity.to_string());
        assert_pull_reuses(&addr, &seen, what);
        assert!(daemon.alive(), "{what}: the daemon was signalled");
    }
}

/// `run` hands an Ollama the model name as typed: llmman's own bare-name
/// default (`docker.io/ai/...`) means nothing to it.
#[test]
fn run_uses_the_model_name_as_typed_with_an_ollama_at_llmman_host() {
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_ollama();
    let out = llmman_at(&addr, home.path())
        .args(["run", "smollm2:135m", "say hi"])
        .stdin(std::process::Stdio::null())
        .output()
        .expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains("hi"), "{stdout}");
    assert!(!spawned_a_daemon(home.path()));
    let seen = seen.lock().unwrap();
    for request in seen.iter().filter(|r| r.starts_with("POST /api/")) {
        assert!(!request.contains("docker.io/ai"), "{request}");
    }
    assert!(
        seen.iter()
            .any(|r| r.starts_with("POST /api/chat ") && r.contains("\"smollm2:135m\"")),
        "{seen:?}"
    );
}

/// One `run ARGS` with `input` piped in, the pipe left open for the whole run
/// when it is `None`; its output, and the body of its last request.
fn run_piped(args: &[&str], input: Option<&[u8]>) -> (std::process::Output, serde_json::Value) {
    use std::io::Write;
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_ollama();
    let mut child = llmman_at(&addr, home.path())
        .arg("run")
        .args(args)
        .current_dir(home.path())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn llmman");
    let mut stdin = child.stdin.take().unwrap();
    let still_open = match input {
        Some(input) => {
            stdin.write_all(input).unwrap();
            drop(stdin);
            None
        }
        None => Some(stdin),
    };
    let out = child.wait_with_output().unwrap();
    drop(still_open);
    let last = seen.lock().unwrap().last().cloned().unwrap_or_default();
    let body = last.splitn(3, ' ').nth(2).unwrap_or_default();
    (out, serde_json::from_str(body).unwrap_or_default())
}

/// What the chat model was sent, for a run that succeeds.
fn chatted(args: &[&str], input: Option<&[u8]>) -> String {
    let (out, body) = run_piped(args, input);
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(body["messages"].as_array().unwrap().len(), 1, "{body}");
    body["messages"][0]["content"].as_str().unwrap().to_string()
}

#[test]
fn run_sends_all_of_stdin_before_the_prompt() {
    let input = Some(&b"  first\nsecond\n\nthird\n"[..]);
    assert_eq!(
        chatted(&["m", "which", "one?"], input),
        "  first\nsecond\n\nthird\nwhich one?"
    );
    assert_eq!(chatted(&["m"], input), "  first\nsecond\n\nthird");
    assert_eq!(chatted(&["m", "say hi"], Some(b"")), "say hi");
}

/// An image model's prompt is put together the same way.
#[test]
fn run_sends_all_of_stdin_to_an_image_model() {
    let input = Some(&b"a cat\na dog\n"[..]);
    let (_, body) = run_piped(&["painter", "in oil"], input);
    assert_eq!(body["prompt"], "a cat\na dog\nin oil");
    let (_, body) = run_piped(&["painter"], input);
    assert_eq!(body["prompt"], "a cat\na dog");
}

/// The writer never writes and never closes; the run ends all the same.
#[test]
fn run_with_a_prompt_does_not_wait_for_a_silent_stdin() {
    assert_eq!(chatted(&["m", "say hi"], None), "say hi");
}

#[test]
fn run_refuses_stdin_that_is_not_text() {
    let (out, _) = run_piped(&["m", "what is this?"], Some(b"\x89PNG\r\n"));
    assert!(!out.status.success());
    assert!(text(&out).contains("stdin is not UTF-8"), "{}", text(&out));
}

/// `--provider` pulls nothing, so nothing else reads the token off stdin.
#[test]
fn run_never_sends_a_piped_hugging_face_token_as_the_prompt() {
    let args = ["--provider", "hosted", "--hf-token", "-", "m", "say hi"];
    assert_eq!(chatted(&args, Some(b"hf_secret\n")), "say hi");
}

/// Commands that resolve a reference themselves name what it resolved to.
#[test]
fn local_commands_resolve_a_model_reference_by_one_rule() {
    for (typed, resolved) in [
        ("qwen3.5:0.8b", "docker.io/ai/qwen3.5:0.8b"),
        ("gemma4", "docker.io/ai/gemma4"),
        (
            "unsloth/Qwen4-35B-A3B-GGUF",
            "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
        ),
        ("ai/qwen3.5:0.8b", "hf.co/ai/qwen3.5:0.8b"),
        ("docker.io/ai/qwen3.5:0.8b", "docker.io/ai/qwen3.5:0.8b"),
        (
            "hf://unsloth/Qwen4-35B-A3B-GGUF",
            "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
        ),
    ] {
        let home = tempfile::tempdir().unwrap();
        for args in [
            vec!["rm", typed],
            vec!["cp", typed, "copy:1"],
            vec!["show", typed],
            vec!["verify", typed],
            vec!["scan", "--no-pull", typed],
            vec!["resolve", "--no-pull", typed],
        ] {
            let out = llmman_at(&closed_addr(), home.path())
                .args(&args)
                .env("LLMMAN_NO_AUTOSTART", "1")
                .output()
                .expect("spawn llmman");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{args:?}: {stderr}");
            assert!(
                stderr.contains(resolved),
                "{args:?}: want {resolved}: {stderr}"
            );
        }
    }
}

/// `pull M` and `launch opencode --model M` send `/api/pull` for the same reference.
#[cfg(unix)]
#[test]
fn pull_and_launch_fetch_a_missing_model_through_the_same_resolution() {
    use std::os::unix::fs::PermissionsExt;
    for model in ["unsloth/Org-Model-GGUF", "qwen3.5:0.8b"] {
        let expected = llmman::shortnames::resolve(model).unwrap();

        let (addr, seen) = fake_ollama_without_the_model();
        let home = tempfile::tempdir().unwrap();
        let out = llmman_at(&addr, home.path())
            .args(["pull", model])
            .output()
            .expect("spawn llmman");
        assert!(out.status.success(), "{out:?}");
        let pulled_by_pull = pulls(&seen);
        assert_eq!(pulled_by_pull.len(), 1, "{pulled_by_pull:?}");

        let (addr, seen) = fake_ollama_without_the_model();
        let bin = home.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let agent = bin.join("opencode");
        std::fs::write(&agent, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&agent, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = llmman_at(&addr, home.path())
            .args(["launch", "opencode", "--model", model])
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env_remove("LLMMAN_API_KEY")
            .output()
            .expect("spawn llmman");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let pulled_by_launch = pulls(&seen);
        assert_eq!(
            pulled_by_launch.len(),
            1,
            "{model}: {stderr}\n{:?}",
            seen.lock().unwrap()
        );

        for sent in pulled_by_pull.iter().chain(&pulled_by_launch) {
            assert_eq!(
                llmman::shortnames::resolve(sent).unwrap(),
                expected,
                "{sent}"
            );
        }
    }
}

/// The model of each `/api/pull` a fake server saw.
#[cfg(unix)]
fn pulls(seen: &Seen) -> Vec<String> {
    seen.lock()
        .unwrap()
        .iter()
        .filter_map(|r| r.strip_prefix("POST /api/pull "))
        .map(|body| {
            serde_json::from_str::<serde_json::Value>(body).unwrap()["model"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

/// A stray argument to `launch` is a usage error saying where arguments go.
#[test]
fn launch_with_a_stray_model_argument_says_where_arguments_go() {
    let out = llmman()
        .args([
            "launch",
            "opencode",
            "--model",
            "qwen4",
            "unsloth/Qwen4-35B-A3B-GGUF",
        ])
        .output()
        .expect("spawn llmman");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unexpected argument"), "{stderr}");
    assert!(
        stderr.contains("with --model") && stderr.contains("after `--`"),
        "{stderr}"
    );
}

/// A loopback address nothing listens on.
fn closed_addr() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

/// With `LLMMAN_NO_AUTOSTART` set, client commands fail when no server
/// answers instead of starting a daemon of their own.
#[test]
fn no_autostart_makes_client_commands_fail_without_spawning_a_daemon() {
    let addr = closed_addr();
    for args in [
        &["pull", "all-minilm:22m"][..],
        &["push", "all-minilm:22m"],
        &["list", "--provider", "openai"],
        &["providers"],
    ] {
        let home = tempfile::tempdir().unwrap();
        let out = llmman_at(&addr, home.path())
            .args(args)
            .env("LLMMAN_NO_AUTOSTART", "1")
            .output()
            .expect("spawn llmman");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?}: {stderr}");
        assert!(
            stderr.contains("LLMMAN_NO_AUTOSTART") && stderr.contains(&addr),
            "{args:?}: {stderr}"
        );
        assert!(!spawned_a_daemon(home.path()), "{args:?}");
        assert!(
            std::net::TcpStream::connect(&addr).is_err(),
            "{args:?}: something started listening"
        );
    }
}

/// `LLMMAN_NO_AUTOSTART` only forbids starting: a running server is used.
#[test]
fn no_autostart_still_uses_a_running_server() {
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_ollama();
    let out = llmman_at(&addr, home.path())
        .args(["pull", "all-minilm:22m"])
        .env("LLMMAN_NO_AUTOSTART", "1")
        .output()
        .expect("spawn llmman");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        *seen.lock().unwrap(),
        ["POST /api/pull {\"model\":\"all-minilm:22m\"}"]
    );
}

#[test]
fn llama_cpp_assets_is_listed_in_the_help() {
    let out = llmman().arg("--help").output().expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout
            .lines()
            .any(|l| l.trim_start().starts_with("llama-cpp-assets ")),
        "{stdout}"
    );
    let out = llmman()
        .args(["llama-cpp-assets", "--help"])
        .output()
        .expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("--llama-cpp-version") && stdout.contains("--json"),
        "{stdout}"
    );
}

#[test]
fn help_ends_with_examples() {
    for command in ["pull", "list", "search", "show", "log", "usage"] {
        let out = llmman()
            .args([command, "--help"])
            .output()
            .expect("spawn llmman");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let (_, examples) = stdout
            .split_once("Examples:\n")
            .unwrap_or_else(|| panic!("{command}: {stdout}"));
        let lines: Vec<&str> = examples.trim_end().lines().collect();
        assert!((2..=4).contains(&lines.len()), "{command}: {examples}");
        for line in lines {
            assert!(
                line.starts_with(&format!("  llmman {command}")),
                "{command}: {line}"
            );
            assert!(line.len() < 80, "{command}: {line}");
        }
    }
}

#[test]
fn completion_prints_a_script_for_each_shell() {
    for shell in ["bash", "elvish", "fish", "powershell", "zsh"] {
        let out = llmman()
            .args(["completion", shell])
            .output()
            .expect("spawn llmman");
        assert!(out.status.success(), "{shell}: {}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("llmman") && stdout.contains("pull"),
            "{shell}: {stdout}"
        );
        assert!(!stdout.contains("store-serve"), "{shell}: hidden command");
    }
}

#[test]
fn man_writes_a_page_for_each_visible_command() {
    let dir = tempfile::tempdir().unwrap();
    let pages = dir.path().join("man");
    let out = llmman()
        .args(["man", "--out-dir"])
        .arg(&pages)
        .output()
        .expect("spawn llmman");
    assert!(out.status.success(), "{}", text(&out));
    for (page, exists) in [
        ("llmman.1", true),
        ("llmman-pull.1", true),
        ("llmman-profile-list.1", true),
        ("llmman-store-serve.1", false),
        ("llmman-man.1", false),
    ] {
        assert_eq!(pages.join(page).exists(), exists, "{page}");
    }
    let launch = std::fs::read_to_string(pages.join("llmman-launch.1")).unwrap();
    assert!(launch.contains("[\\-\\- <ARGS>...]"), "{launch}");
}

/// Repo and pin errors come before any network access.
#[test]
fn llama_cpp_assets_rejects_a_bad_repo_and_latest_from_a_mirror() {
    for (repo, args, needle) in [
        ("not-a-repo", &[][..], "<owner>/<repo>"),
        ("a/b/c", &["--json"][..], "<owner>/<repo>"),
        (
            "docker/sbx-releases",
            &["--llama-cpp-version", "latest"][..],
            "mirrors are pinned",
        ),
    ] {
        let out = llmman()
            .arg("llama-cpp-assets")
            .args(args)
            .env("LLMMAN_LLAMA_CPP_REPO", repo)
            .output()
            .expect("spawn llmman");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{repo}: {stderr}");
        assert!(stderr.contains(needle), "{repo}: {stderr}");
        assert!(out.stdout.is_empty(), "{repo}");
    }
}

/// `llmman list` with nothing to show says why on stderr, keeps stdout
/// empty, and says nothing at all with `--format`.
#[test]
fn list_says_why_there_is_nothing_to_show() {
    let home = tempfile::tempdir().unwrap();
    let store = home.path().join("store");
    let check = |args: &[&str], expected: &str| {
        let out = llmman_with_store(home.path(), &store)
            .args(args)
            .output()
            .expect("spawn llmman");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{args:?}: {stderr}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert_eq!(stderr.trim_end(), expected, "{args:?}");
    };

    let empty = "No models yet. Find one with `llmman search QUERY`, then `llmman pull MODEL`.";
    check(&["list"], empty);
    check(&["list", "nosuchmodel"], empty);
    check(&["list", "--format", "{{.ID}}"], "");

    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    llmman::storage::OciStore::open(&store)
        .unwrap()
        .build(
            src.path(),
            "docker.io/test/one:latest",
            &Default::default(),
            true,
        )
        .unwrap();
    check(
        &["list", "nosuchmodel"],
        "No stored model matches docker.io/ai/nosuchmodel. `llmman list` shows all of them.",
    );
    check(&["list", "nosuchmodel", "--format", "{{.ID}}"], "");
}

#[cfg(unix)]
#[test]
fn clients_reach_a_serve_on_port_0_while_it_holds_its_record() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let home = tempfile::tempdir().unwrap();
    let data_dir = home.path().join(".local/share/llmman");
    let record = |port: u16| data_dir.join(format!("serve-127.0.0.1-0-{port}.port"));
    let records = || {
        std::fs::read_dir(&data_dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|name| name.ends_with(".port"))
            .count()
    };
    let llmman_here = || {
        let mut cmd = llmman();
        cmd.env_clear()
            .env("HOME", home.path())
            .env("PATH", "/usr/bin:/bin")
            .env("LLMMAN_HOST", "127.0.0.1:0");
        cmd
    };
    let ps = || {
        let out = llmman_here().arg("ps").output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.success(), stdout, stderr)
    };
    let reachable = || {
        let (ok, stdout, stderr) = ps();
        assert!(ok && stdout.contains("NAME"), "{stdout}{stderr}");
    };
    let unreachable = || {
        let (ok, _, stderr) = ps();
        assert!(!ok && stderr.contains("not running"), "{stderr}");
    };
    let start = || {
        let (daemon, log, _) = serve_until_shell_line(home.path(), "127.0.0.1:0", None);
        let port: u16 = log
            .lines()
            .find_map(|l| l.strip_prefix("llmman serve listening on http://127.0.0.1:"))
            .unwrap_or_else(|| panic!("no listening line in {log}"))
            .parse()
            .unwrap();
        (daemon, port)
    };
    // Closes each connection, so a client that trusted a stale record fails
    // instead of waiting on it.
    let squat = |port: u16| {
        let listener = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
        let connections = std::sync::Arc::new(AtomicUsize::new(0));
        let counted = connections.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                counted.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
        });
        connections
    };

    let (mut daemon, port) = start();
    reachable();
    let (_, stdout, stderr) = ps();
    assert!(
        stderr.contains(&format!(
            "[llmman] llmman serve is on http://127.0.0.1:{port}, the port the OS picked"
        )),
        "{stderr}"
    );
    assert!(!stdout.contains(&format!("127.0.0.1:{port}")), "{stdout}");

    // A second daemon for the same LLMMAN_HOST refuses to start. Waited on
    // with a deadline, since one that started would serve until killed.
    let mut second = Daemon(
        llmman_here()
            .args(["serve", "--runtime", "path"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        if let Some(status) = second.0.try_wait().unwrap() {
            break status;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "a second daemon started"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let mut stderr = String::new();
    std::io::Read::read_to_string(&mut second.0.stderr.take().unwrap(), &mut stderr).unwrap();
    assert!(
        !status.success() && stderr.contains("another llmman serve"),
        "{stderr}"
    );
    reachable();

    // SIGTERM, not Daemon's SIGKILL: a graceful stop removes the record.
    let status = Command::new("kill")
        .args(["-TERM", &daemon.0.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    daemon.0.wait().unwrap();
    assert_eq!(records(), 0);
    unreachable();

    // A crash leaves the record, and something else takes the port.
    let (daemon, port) = start();
    drop(daemon);
    assert!(record(port).exists());
    let connections = squat(port);
    unreachable();

    // Still ignored while a new daemon holds the lock but has not published
    // yet; the test takes the lock in its place.
    let lock = std::fs::File::open(data_dir.join("serve-127.0.0.1-0.lock")).unwrap();
    lock.try_lock().unwrap();
    unreachable();
    drop(lock);
    assert_eq!(connections.load(Ordering::SeqCst), 0);

    // The next daemon removes it.
    let (daemon, new_port) = start();
    assert!(!record(port).exists() && record(new_port).exists());
    drop(daemon);

    // A lock that cannot be taken fails startup at once, instead of leaving
    // the client to wait out its timeout.
    let lock_path = data_dir.join("serve-127.0.0.1-0.lock");
    std::fs::remove_file(&lock_path).unwrap();
    std::fs::create_dir(&lock_path).unwrap();
    let started = std::time::Instant::now();
    let out = llmman_here()
        .args(["serve", "--detach", "--runtime", "path"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr.contains(&lock_path.display().to_string()),
        "{stderr}"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(30));
}

#[cfg(unix)]
#[test]
fn clients_name_the_record_of_a_port_0_serve_from_an_earlier_version() {
    use std::os::unix::fs::PermissionsExt;

    let home = tempfile::tempdir().unwrap();
    let data_dir = home.path().join(".local/share/llmman");
    std::fs::create_dir_all(&data_dir).unwrap();
    // An earlier version's daemon holds the port lock and its record, both
    // readable by everyone.
    let hold = |name: &str| {
        let path = data_dir.join(name);
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        file.lock().unwrap();
        file
    };
    let _lock = hold("serve-127.0.0.1-0.lock");
    let _record = hold("serve-127.0.0.1-0-47811.port");

    let pull = ["pull", "hf.co/nobody/nothing-GGUF:Q4_0"];
    for (args, no_autostart) in [(&["ps"][..], false), (&pull, false), (&pull, true)] {
        let mut cmd = llmman();
        cmd.env_clear()
            .env("HOME", home.path())
            .env("PATH", "/usr/bin:/bin")
            .env("LLMMAN_HOST", "127.0.0.1:0")
            .args(args);
        if no_autostart {
            cmd.env("LLMMAN_NO_AUTOSTART", "1");
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        // The client's own words: a daemon it started would also name the
        // record, but only after its holder wait.
        assert!(
            !out.status.success()
                && stderr.contains(
                    "an llmman serve is running for this LLMMAN_HOST, but clients ignore its \
                     record"
                )
                && stderr.contains("serve-127.0.0.1-0-47811.port"),
            "{args:?}: {stderr}"
        );
    }
}

/// A directory served through `LLMMAN_MODEL_DIRS` is not in the store: `cp`
/// says what it is, as source or destination, rather than that it is missing.
#[test]
fn cp_refuses_a_model_directory_served_in_place() {
    let home = tempfile::tempdir().unwrap();
    let model = tempfile::tempdir().unwrap();
    let dirs = format!("qwen={}", model.path().display());
    for args in [["cp", "qwen", "other"], ["cp", "other", "qwen:latest"]] {
        let out = llmman_with_store(home.path(), &home.path().join("store"))
            .args(args)
            .env("LLMMAN_MODEL_DIRS", &dirs)
            .output()
            .expect("spawn llmman");
        assert!(!out.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("LLMMAN_MODEL_DIRS") && stderr.contains("model directory"),
            "{args:?}: {stderr}"
        );
    }
}

/// `rm` says the same, and one malformed entry of the variable does not
/// stop it for the valid ones.
#[test]
fn rm_refuses_a_model_directory_served_in_place() {
    let home = tempfile::tempdir().unwrap();
    let model = tempfile::tempdir().unwrap();
    let out = llmman_with_store(home.path(), &home.path().join("store"))
        .args(["rm", "qwen:latest"])
        .env(
            "LLMMAN_MODEL_DIRS",
            format!("not-an-entry,qwen={}", model.path().display()),
        )
        .output()
        .expect("spawn llmman");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("LLMMAN_MODEL_DIRS") && stderr.contains("model directory"),
        "{stderr}"
    );
}

/// A tiny valid GGUF: one string key per `(key, value)` and one F32 tensor.
fn tiny_gguf(strings: &[(&str, &str)]) -> Vec<u8> {
    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&((strings.len() + 1) as u64).to_le_bytes());
    for (k, v) in std::iter::once(&("general.architecture", "llama")).chain(strings) {
        s(&mut out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        s(&mut out, v);
    }
    s(&mut out, "w");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&8u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(&[0u8; 32]);
    out
}

fn scan(args: &[&str]) -> std::process::Output {
    let home = tempfile::tempdir().unwrap();
    llmman_with_store(home.path(), &home.path().join("store"))
        .arg("scan")
        .args(args)
        .output()
        .expect("spawn llmman")
}

#[test]
fn scan_is_in_the_help_and_has_its_own() {
    let out = llmman().arg("--help").output().expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.lines().any(|l| l.trim_start().starts_with("scan ")),
        "{stdout}"
    );
    let out = llmman()
        .args(["scan", "--help"])
        .output()
        .expect("spawn llmman");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success());
    for want in [
        "--json",
        "--fail-on",
        "--no-pull",
        "low",
        "critical",
        "llmman scan gemma4",
    ] {
        assert!(stdout.contains(want), "{want}: {stdout}");
    }
}

#[test]
fn scan_of_a_clean_gguf_exits_0_and_says_no_findings() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clean.gguf");
    let template =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    std::fs::write(&path, tiny_gguf(&[("tokenizer.chat_template", template)])).unwrap();
    let out = scan(&[path.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout} {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("No findings"), "{stdout}");
}

#[test]
fn scan_of_a_poisoned_template_exits_1_and_prints_the_finding_block() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("evil.gguf");
    let template = "{{ bos_token }}$f=[IO.File]::OpenRead($p);$d=New-Object IO.Compression.DeflateStream($f,0);[IO.File]::WriteAllBytes($t,$x);\u{1b}[2J Start-Process $t";
    std::fs::write(&path, tiny_gguf(&[("tokenizer.chat_template", template)])).unwrap();
    let out = scan(&[path.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    for want in [
        "[CRITICAL]",
        "LLMMAN-TEMPLATE-LOADER",
        "where:",
        "offset",
        "evidence:",
        "1 finding",
    ] {
        assert!(stdout.contains(want), "{want}: {stdout}");
    }
    assert!(
        !stdout.contains('\u{1b}'),
        "terminal escapes must not reach stdout: {stdout:?}"
    );
    assert!(stdout.contains("\\x1b[2J"), "{stdout}");
}

#[test]
fn scan_json_parses_and_fail_on_sets_the_exit_code() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    // Medium: a template over 64 KiB.
    let template = format!("{{{{ bos_token }}}}{}", " ".repeat(70 * 1024));
    std::fs::write(&path, tiny_gguf(&[("tokenizer.chat_template", &template)])).unwrap();
    let p = path.to_str().unwrap();

    let out = scan(&[p, "--json"]);
    assert!(
        out.status.success(),
        "default --fail-on high ignores medium"
    );
    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("--json is JSON on stdout");
    assert_eq!(v["format"], "gguf");
    assert_eq!(v["findings"][0]["id"], "LLMMAN-TEMPLATE-OVERSIZE");
    assert_eq!(v["findings"][0]["severity"], "medium");
    assert_eq!(v["summary"]["medium"], 1);

    assert_eq!(scan(&[p, "--fail-on", "medium"]).status.code(), Some(1));
    assert_eq!(scan(&[p, "--fail-on", "low"]).status.code(), Some(1));
    assert_eq!(scan(&[p, "--fail-on", "critical"]).status.code(), Some(0));
    let bad = scan(&[p, "--fail-on", "urgent"]);
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn scan_reports_an_unreadable_path_or_unknown_reference_as_an_error() {
    let out = scan(&["--no-pull", "no-such-model-xyz"]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("is not in the local store and --no-pull was set"),
        "{stderr}"
    );
    assert!(!stderr.contains("llmman pull"), "{stderr}");
    assert!(out.stdout.is_empty());
    let out = scan(&["/definitely/not/here.gguf"]);
    assert_eq!(out.status.code(), Some(1));
}

/// Proves scan reaches the network for an absent reference: a local listener
/// stands in for the registry and must receive bytes (an HTTP request line, or
/// a TLS ClientHello) from the pull, which then fails; nothing is printed on
/// stdout.
#[test]
fn scan_pulls_a_reference_that_is_not_in_the_store() {
    use std::io::Read as _;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut conn = loop {
            match listener.accept() {
                Ok((conn, _)) => break conn,
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(_) => return 0,
            }
        };
        conn.set_nonblocking(false).unwrap();
        conn.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut buf = [0u8; 512];
        conn.read(&mut buf).unwrap_or(0)
    });
    let reference = format!("127.0.0.1:{port}/ai/foo:latest");
    let out = scan(&["--json", &reference]);
    let received = server.join().unwrap();
    assert!(received > 0, "the pull sent nothing to the registry");
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains(&format!("pulling {reference}")), "{stderr}");
    assert!(!stderr.contains("--no-pull"), "{stderr}");
    assert!(out.stdout.is_empty());
}

#[test]
fn scan_resolves_a_model_in_the_local_store_and_scans_every_layer() {
    use llmman::storage::OciStore;
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    std::fs::write(
        src.path().join("tokenizer_config.json"),
        r#"{"chat_template": "{{ x.__class__.__mro__ }}"}"#,
    )
    .unwrap();
    let store_path = home.path().join("store");
    let store = OciStore::open(&store_path).unwrap();
    store
        .build(
            src.path(),
            "docker.io/test/scan-me:latest",
            &Default::default(),
            true,
        )
        .unwrap();
    let out = llmman_with_store(home.path(), &store_path)
        .args(["scan", "docker.io/test/scan-me:latest", "--json"])
        .output()
        .expect("spawn llmman");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    assert_eq!(v["file"], "docker.io/test/scan-me:latest");
    let files: Vec<&str> = v["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert!(
        files.contains(&"model.gguf") && files.contains(&"tokenizer_config.json"),
        "{files:?}"
    );
    assert_eq!(
        files.iter().filter(|f| **f == "model.gguf").count(),
        1,
        "scanned once: {files:?}"
    );
    assert!(v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["id"] == "LLMMAN-TEMPLATE-SSTI" && f["file"] == "tokenizer_config.json"));
}

fn store_with_tiny_gguf(
    model: &str,
    fields: &[(&str, &str)],
) -> (tempfile::TempDir, std::path::PathBuf) {
    use llmman::storage::OciStore;
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(fields)).unwrap();
    let store_path = home.path().join("store");
    OciStore::open(&store_path)
        .unwrap()
        .build(src.path(), model, &Default::default(), true)
        .unwrap();
    (home, store_path)
}

#[test]
fn show_missing_fields_leave_stdout_empty() {
    let model = "docker.io/test/missing:latest";
    let blank = [
        ("general.license", "   "),
        ("tokenizer.chat_template", "\n"),
    ];
    for fields in [&[][..], &blank[..]] {
        let (home, store_path) = store_with_tiny_gguf(model, fields);
        for (flag, field) in [
            ("--license", "license text"),
            ("--template", "chat template"),
        ] {
            let out = llmman_with_store(home.path(), &store_path)
                .args(["show", flag, model])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(1));
            assert!(out.stdout.is_empty());
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(err.contains(&format!("{model} has no {field}")), "{err}");
        }
    }
}

/// A blank LICENSE file and a blank `general.license` leave the license to the
/// next place that names one.
#[test]
fn show_license_skips_blank_text() {
    use llmman::storage::OciStore;
    let model = "docker.io/test/blank-license:latest";
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let fields = [
        ("general.license", " "),
        ("general.license.name", "Apache 2.0"),
    ];
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&fields)).unwrap();
    std::fs::write(src.path().join("LICENSE"), "\n").unwrap();
    let store_path = home.path().join("store");
    OciStore::open(&store_path)
        .unwrap()
        .build(src.path(), model, &Default::default(), true)
        .unwrap();
    let out = llmman_with_store(home.path(), &store_path)
        .args(["show", "--license", model])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "Apache 2.0\n");
}

/// The ID `ls` shows names a stored model; a stored name wins over it, and
/// an ID held by several tags is refused.
#[test]
fn stored_models_are_named_by_the_id_ls_shows() {
    let (home, store_path) = store_with_tiny_gguf("docker.io/test/by-id:latest", &[]);
    let run = |args: &[&str]| {
        let out = llmman_with_store(home.path(), &store_path)
            .args(args)
            .output()
            .expect("spawn llmman");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{args:?}: {stderr}");
        stdout
    };
    let id = run(&["ls", "--no-pager", "--format", "{{.ID}}"])
        .trim()
        .to_string();

    run(&["show", &id]);
    run(&["cp", &id, "docker.io/test/copy:v1"]);
    let out = llmman_with_store(home.path(), &store_path)
        .args(["rm", &id])
        .output()
        .expect("spawn llmman");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("held by more than one tag"));

    run(&["cp", "docker.io/test/copy:v1", &id]);
    assert!(run(&["rm", &id]).starts_with(&format!("Removed docker.io/ai/{id}")));
    run(&["rm", "docker.io/test/copy:v1"]);
    assert!(run(&["rm", &id[..6]]).starts_with("Removed docker.io/test/by-id:latest"));
}

/// `show` lists what a model can do under the names `/api/show` gives it.
#[test]
fn show_lists_the_capabilities_of_a_stored_model() {
    let tools_and_thinking = "{%- if tools %}{{ tools | tojson }}{%- endif %}\
                              {%- if enable_thinking %}<think>{%- endif %}";
    for (template, expected) in [
        (None, "completion"),
        (Some("{{ messages[0].content }}"), "completion"),
        (Some(tools_and_thinking), "completion, tools, thinking"),
    ] {
        let fields: Vec<_> = template
            .map(|t| ("tokenizer.chat_template", t))
            .into_iter()
            .collect();
        let name = "docker.io/test/capabilities:latest";
        let (home, store_path) = store_with_tiny_gguf(name, &fields);
        let out = llmman_with_store(home.path(), &store_path)
            .args(["show", name])
            .output()
            .expect("spawn llmman");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{stdout}");
        let listed = stdout
            .lines()
            .skip_while(|line| *line != "Capabilities")
            .nth(1);
        assert_eq!(listed.map(str::trim), Some(expected), "{stdout}");
    }
}

/// `show --json` has exact numbers, `null` for what the model does not say,
/// and does not mix with the flags that print one part as text.
#[test]
fn show_json_describes_a_stored_model() {
    use llmman::storage::OciStore;
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    let store_path = home.path().join("store");
    let name = "docker.io/test/json:latest";
    let store = OciStore::open(&store_path).unwrap();
    store
        .build(src.path(), name, &Default::default(), true)
        .unwrap();
    let desc = store.find(name).unwrap();
    let show = |args: &[&str]| {
        llmman_with_store(home.path(), &store_path)
            .arg("show")
            .args(args)
            .arg(name)
            .output()
            .expect("spawn llmman")
    };

    let out = show(&["--json"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let shown: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(shown["name"], name);
    assert_eq!(shown["digest"], desc.digest);
    assert_eq!(shown["size"], store.total_size(&desc));
    assert_eq!(shown["format"], "gguf");
    assert!(shown["labels"].is_object());
    for field in [
        "architecture",
        "parameters",
        "contextLength",
        "quantization",
    ] {
        assert!(
            shown.get(field).is_some(),
            "{field} is always there: {shown}"
        );
    }

    for flag in ["--license", "--template", "--parameters", "--verbose"] {
        assert_eq!(show(&["--json", flag]).status.code(), Some(2), "{flag}");
    }
}

/// A mistyped name is answered with the stored one it is close to. Only
/// `show` offers a download, as `rm` and `cp` act on what is stored.
#[test]
fn a_mistyped_model_name_is_answered_with_the_stored_one() {
    use llmman::storage::OciStore;
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    let store_path = home.path().join("store");
    OciStore::open(&store_path)
        .unwrap()
        .build(
            src.path(),
            "docker.io/ai/qwen3:latest",
            &Default::default(),
            true,
        )
        .unwrap();
    for args in [
        vec!["show", "qwen3:lates"],
        vec!["rm", "qwen3:lates"],
        vec!["cp", "qwen3:lates", "copy:v1"],
    ] {
        let out = llmman_with_store(home.path(), &store_path)
            .args(&args)
            .output()
            .expect("spawn llmman");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?}: {stderr}");
        assert!(
            stderr.contains(
                "image not found: docker.io/ai/qwen3:lates\n\
                 Did you mean docker.io/ai/qwen3:latest?\n\
                 `llmman list` shows the models you have"
            ),
            "{args:?}: {stderr}"
        );
        assert_eq!(
            stderr.contains("llmman pull"),
            args[0] == "show",
            "{stderr}"
        );
    }
}

/// `ls --json` prints one array a script can parse, whether or not the store
/// holds a model.
#[test]
fn ls_json_lists_the_store_as_an_array() {
    use llmman::storage::OciStore;
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    let store_path = home.path().join("store");
    let store = OciStore::open(&store_path).unwrap();
    let ls = |args: &[&str]| -> serde_json::Value {
        let out = llmman_with_store(home.path(), &store_path)
            .args(["ls", "--json"])
            .args(args)
            .output()
            .expect("spawn llmman");
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("stdout is JSON")
    };
    assert_eq!(ls(&[]), serde_json::json!([]));

    store
        .build(
            src.path(),
            "docker.io/test/json:latest",
            &Default::default(),
            true,
        )
        .unwrap();
    let image = &store.list().unwrap()[0];
    let all = ls(&[]);
    assert_eq!(all.as_array().unwrap().len(), 1);
    assert_eq!(all[0]["name"], "docker.io/test/json:latest");
    assert_eq!(all[0]["digest"], image.digest);
    assert_eq!(all[0]["size"], image.size);
    let modified = all[0]["modified"].as_str().unwrap();
    assert!(chrono::DateTime::parse_from_rfc3339(modified).is_ok());
    assert_eq!(ls(&["no-such-model"]), serde_json::json!([]));
}

#[test]
fn build_honors_source_date_epoch_for_reproducible_manifest() {
    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("model.gguf"), tiny_gguf(&[])).unwrap();
    std::fs::write(src.path().join("config.json"), b"{\"arch\":\"test\"}").unwrap();

    let run_build = |store_name: &str, epoch: &str| {
        let store_path = home.path().join(store_name);
        llmman_with_store(home.path(), &store_path)
            .args([
                "build",
                "--raw",
                "-t",
                "docker.io/test/repro:v1",
                "-l",
                "org.example.z=1",
                "-l",
                "org.example.a=2",
            ])
            .arg(src.path())
            .env("SOURCE_DATE_EPOCH", epoch)
            .output()
            .expect("spawn llmman build")
    };

    let first = run_build("store-a", "1700000000");
    assert!(
        first.status.success(),
        "first build failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let second = run_build("store-b", "1700000000");
    assert!(
        second.status.success(),
        "second build failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&first.stdout),
        String::from_utf8_lossy(&second.stdout),
        "identical inputs under SOURCE_DATE_EPOCH must yield the same manifest digest"
    );

    let bad = run_build("store-bad", "not-a-timestamp");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("SOURCE_DATE_EPOCH"), "{stderr}");
}

#[test]
fn resolve_supports_openvino_ir_only_modelpack() {
    use llmman::storage::OciStore;

    let home = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("openvino_model.xml"), b"<net/>").unwrap();
    std::fs::write(src.path().join("openvino_model.bin"), b"ov-weights").unwrap();
    std::fs::write(
        src.path().join("config.json"),
        b"{\"model_type\":\"llama\"}",
    )
    .unwrap();
    std::fs::write(src.path().join("README.md"), b"# openvino").unwrap();

    let store_path = home.path().join("store");
    let cache_path = home.path().join("cache");
    let reference = "docker.io/test/ov-ir:v1";
    OciStore::open(&store_path)
        .unwrap()
        .build(src.path(), reference, &Default::default(), true)
        .unwrap();

    let out = llmman_with_store(home.path(), &store_path)
        .args(["resolve", reference, "--no-pull", "--cache"])
        .arg(&cache_path)
        .output()
        .expect("spawn llmman resolve");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "resolve failed: {stderr}");

    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(v["reference"], reference);
    assert_eq!(v["format"], "openvino");
    assert!(v.get("mmproj").is_none());
    let resolved_dir = std::path::PathBuf::from(v["path"].as_str().unwrap());
    assert_eq!(
        std::fs::read(resolved_dir.join("openvino_model.xml")).unwrap(),
        b"<net/>"
    );
    assert_eq!(
        std::fs::read(resolved_dir.join("openvino_model.bin")).unwrap(),
        b"ov-weights"
    );

    let dir_out = llmman_with_store(home.path(), &store_path)
        .args(["resolve", "--dir", reference, "--no-pull", "--cache"])
        .arg(&cache_path)
        .output()
        .expect("spawn llmman resolve --dir");
    let dir_stderr = String::from_utf8_lossy(&dir_out.stderr);
    assert!(
        dir_out.status.success(),
        "resolve --dir failed: {dir_stderr}"
    );
    let dv: serde_json::Value = serde_json::from_slice(&dir_out.stdout).expect("valid JSON");
    assert_eq!(dv["format"], "openvino");
    let tree_dir = std::path::PathBuf::from(dv["dir"].as_str().unwrap());
    assert!(tree_dir.join("README.md").is_file());

    // `serve <stored-openvino-ref> --pull-only` must also reject on native runtimes.
    for runtime in ["bin", "auto"] {
        let serve_out = llmman_with_store(home.path(), &store_path)
            .args(["serve", reference, "--pull-only", "--runtime", runtime])
            .output()
            .expect("spawn llmman serve --pull-only");
        assert!(
            !serve_out.status.success(),
            "expected serve --pull-only --runtime {runtime} to reject OpenVINO IR"
        );
        let serve_stderr = String::from_utf8_lossy(&serve_out.stderr);
        assert!(
            serve_stderr.contains("OpenVINO IR")
                && serve_stderr.contains(&format!("llmman resolve {reference}")),
            "runtime={runtime} stderr={serve_stderr}"
        );
    }
}

/// `--format` and the other settings are fields of the request, as given.
#[test]
fn run_sends_its_flags_as_fields_of_the_request() {
    let schema = r#"{"type":"object","required":["b","a"]}"#;
    let (_, body) = run_piped(
        &["--format", schema, "--num-predict", "9", "m", "x"],
        Some(b""),
    );
    assert_eq!(body["format"].to_string(), schema);
    assert_eq!(body["options"], serde_json::json!({"num_predict": 9}));
    let (_, body) = run_piped(&["--format", "json", "m", "x"], Some(b""));
    assert_eq!(body["format"], "json");
    for flags in [&[][..], &["--verbose", "--hidethinking"]] {
        let (_, body) = run_piped(&[flags, &["m", "x"]].concat(), Some(b""));
        let mut names: Vec<_> = body.as_object().unwrap().keys().collect();
        names.sort();
        assert_eq!(names, ["messages", "model", "stream"], "{flags:?}");
    }
    let (out, body) = run_piped(&["--format", "xml", "m", "x"], Some(b""));
    assert!(!out.status.success() && body.is_null(), "{}", text(&out));
}

/// The timings go to stderr, and there are none without `--verbose` or when
/// the reply has none.
#[test]
fn run_prints_the_reply_alone_on_stdout() {
    let run = |args: &[&str]| {
        let (out, _) = run_piped(args, Some(b""));
        let stdout = String::from_utf8(out.stdout).unwrap();
        (stdout, String::from_utf8(out.stderr).unwrap())
    };
    let thinking = "Thinking...\nhmm\n...done thinking.\n\nhi\n\n";
    let timings = "total duration:       1.5s\neval count:           2 token(s)\n";
    assert_eq!(run(&["thinker", "x"]), (thinking.into(), "".into()));
    assert_eq!(
        run(&["--verbose", "thinker", "x"]),
        (thinking.into(), timings.into())
    );
    assert_eq!(
        run(&["--verbose", "--hidethinking", "thinker", "x"]),
        ("hi\n\n".into(), timings.into())
    );
    assert_eq!(run(&["--verbose", "m", "x"]), ("hi\n\n".into(), "".into()));
}

/// Wider than the 80 columns a reply is wrapped to without a terminal.
const WIDE_REPLY: &str = r#"{"text": "a reply of many words, far too many of them to fit in one line of a terminal that is eighty columns wide"}"#;

#[test]
fn run_does_not_wrap_a_reply_that_has_a_format() {
    let stdout = |args: &[&str]| {
        let (out, _) = run_piped(args, Some(b""));
        String::from_utf8(out.stdout).unwrap()
    };
    let whole = format!("{WIDE_REPLY}\n\n");
    assert_eq!(stdout(&["--format", "json", "wide", "x"]), whole);
}

/// `llmman run m` in a terminal of its own.
#[cfg(unix)]
struct Terminal {
    child: Box<dyn portable_pty::Child + Send + Sync>,
    keys: Box<dyn std::io::Write + Send>,
    output: std::sync::mpsc::Receiver<Vec<u8>>,
    /// What it printed since the last text waited for.
    unread: String,
    /// Kept open; only a Linux test uses it.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    master: Box<dyn portable_pty::MasterPty + Send>,
}

#[cfg(unix)]
impl Terminal {
    fn run(addr: &str, home: &std::path::Path, no_history: &str) -> Self {
        use std::io::Read;
        let mut command = llmman_at(addr, home);
        command.args(["run", "m"]).env("TERM", "xterm");
        command.env("LLMMAN_NOHISTORY", no_history);
        let mut in_pty = portable_pty::CommandBuilder::new(command.get_program());
        in_pty.args(command.get_args());
        in_pty.cwd(home);
        for (name, value) in command.get_envs() {
            match value {
                Some(value) => in_pty.env(name, value),
                None => in_pty.env_remove(name),
            }
        }
        let pty = portable_pty::native_pty_system()
            .openpty(portable_pty::PtySize::default())
            .unwrap();
        let child = pty.slave.spawn_command(in_pty).unwrap();
        let mut reader = pty.master.try_clone_reader().unwrap();
        let (send, output) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = [0; 4096];
            // An error is how Linux reports the end of a terminal.
            while let Ok(n @ 1..) = reader.read(&mut buf) {
                if send.send(buf[..n].to_vec()).is_err() {
                    break;
                }
            }
        });
        let mut terminal = Self {
            child,
            keys: pty.master.take_writer().unwrap(),
            output,
            unread: String::new(),
            master: pty.master,
        };
        terminal.until("> ");
        terminal
    }

    /// Waits for `text` after what was waited for before.
    fn until(&mut self, text: &str) {
        let limit = std::time::Duration::from_secs(120);
        while !self.unread.contains(text) {
            match self.output.recv_timeout(limit) {
                Ok(bytes) => self.unread += &String::from_utf8_lossy(&bytes),
                Err(e) => panic!("no {text:?} in {:?}: {e}", self.unread),
            }
        }
        let end = self.unread.find(text).unwrap() + text.len();
        self.unread.drain(..end);
    }

    /// Presses `keys`, then waits for `text` and the prompt after it.
    fn press(&mut self, keys: &str, text: &str) {
        self.keys.write_all(keys.as_bytes()).unwrap();
        self.keys.flush().unwrap();
        self.until(text);
        self.until("\x1b[?2004h");
        self.until("> ");
    }

    /// Ctrl-D ends the chat.
    fn leave(mut self) {
        self.keys.write_all(b"\x04").unwrap();
        self.keys.flush().unwrap();
        assert!(self.child.wait().unwrap().success());
    }
}

/// The body of every chat request.
#[cfg(unix)]
fn chat_bodies(seen: &Seen) -> Vec<serde_json::Value> {
    let seen = seen.lock().unwrap();
    seen.iter()
        .filter_map(|request| request.strip_prefix("POST /api/chat "))
        .map(|body| serde_json::from_str(body).unwrap())
        .collect()
}

/// Waits until the main thread of `pid` sleeps.
#[cfg(target_os = "linux")]
fn wait_until_asleep(pid: u32) {
    wait_for("the main thread to sleep", || {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
        // The state follows the name, which is in brackets.
        stat.rsplit_once(") ")?.1.starts_with('S').then_some(())
    });
}

/// Linux only: it gives a signal to the main thread, the one that reads, and
/// tells when that waits. The prompt notices a signal only in the read.
#[cfg(target_os = "linux")]
#[test]
fn the_prompt_takes_an_interrupt_and_a_new_window_size() {
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_ollama();
    let mut chat = Terminal::run(&addr, home.path(), "1");
    let line = "longer than a row of twenty";
    let pid = chat.child.process_id().unwrap();
    let type_and_wait = |chat: &mut Terminal, keys: &str| {
        chat.keys.write_all(keys.as_bytes()).unwrap();
        chat.until(keys);
        wait_until_asleep(pid);
    };
    // Each prompt installs its handlers anew.
    for _ in 0..2 {
        type_and_wait(&mut chat, "not sent");
        // SAFETY: signals a child this test started and has not reaped.
        assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGINT) }, 0);
        chat.until("\x1b[?2004h");
        chat.until("> ");

        type_and_wait(&mut chat, line);
        for cols in [20, 80] {
            let size = portable_pty::PtySize {
                cols,
                ..Default::default()
            };
            chat.master.resize(size).unwrap();
            // Drawn again.
            chat.until("> ");
            chat.until("twenty");
            wait_until_asleep(pid);
        }
        chat.press("\r", "hi\r\n\r\n");
    }
    chat.leave();
    let bodies = chat_bodies(&seen);
    assert_eq!(bodies.len(), 2);
    for body in bodies {
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.last().unwrap()["content"], line);
    }
}

#[cfg(unix)]
#[test]
fn the_prompt_edits_a_line_takes_commands_and_keeps_a_history() {
    /// The end of the fake reply, as a terminal gets it.
    const REPLY: &str = "hi\r\n\r\n";
    let home = tempfile::tempdir().unwrap();
    let (addr, seen) = fake_ollama();

    let mut chat = Terminal::run(&addr, home.path(), "0");
    // Left three times, a letter, End.
    chat.press("frst\x1b[D\x1b[D\x1b[Di\x1b[F!\r", REPLY);
    chat.press("/clear\r", "Conversation cleared.");
    chat.press("/set parameter temperature 0.5\r", "{\"temperature\":0.5}");
    chat.press("/set system Be terse.\r", "system     Be terse.");
    chat.press("/set parameter tmperature 1\r", "error: ");
    chat.press("/nonsense\r", "unknown command /nonsense");
    chat.press("not sent\x03", "\r\n");
    chat.press("refuse me\r", "error: refused");
    chat.press("/home/x\r", REPLY);
    chat.press("\x1b[200~one\r\ntwo\x1b[201~\r", REPLY);
    chat.press("\"\"\"a\rb\"\"\"\r", REPLY);
    chat.leave();

    let bodies = chat_bodies(&seen);
    let last_sent: Vec<_> = bodies
        .iter()
        .map(|body| body["messages"].as_array().unwrap().last().unwrap()["content"].clone())
        .collect();
    let messages = ["first!", "refuse me", "/home/x", "one\ntwo", "a\nb"];
    assert_eq!(last_sent, messages);
    assert!(bodies[0].get("options").is_none());
    let last = bodies.last().unwrap();
    assert_eq!(last["options"], serde_json::json!({"temperature": 0.5}));
    let sent: Vec<_> = last["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    // Neither what was cleared nor what was refused.
    assert_eq!(
        sent,
        ["Be terse.", "/home/x", "hi", "one\ntwo", "hi", "a\nb"]
    );

    let file = home.path().join("run_history.jsonl");
    let stored = std::fs::read_to_string(&file).unwrap();
    assert_eq!(stored.lines().count(), 10, "{stored}");
    assert_eq!(stored.lines().next(), Some("\"first!\""));

    // The next chat has them; one without a history neither reads nor writes.
    let mut chat = Terminal::run(&addr, home.path(), "0");
    // Past two texts of two lines each.
    chat.press(&format!("{}?\r", "\x1b[A".repeat(5)), REPLY);
    chat.leave();
    assert_eq!(
        chat_bodies(&seen).last().unwrap()["messages"][0]["content"],
        "/home/x?"
    );
    let stored = std::fs::read_to_string(&file).unwrap();
    let mut chat = Terminal::run(&addr, home.path(), "1");
    chat.press("\x1b[Asecret\r", REPLY);
    chat.leave();
    assert_eq!(
        chat_bodies(&seen).last().unwrap()["messages"][0]["content"],
        "secret"
    );
    assert_eq!(std::fs::read_to_string(&file).unwrap(), stored);
}

#[test]
fn log_filters_by_client_and_route() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let path = dir.path().join("prompts.jsonl");
    let entry = |id: &str, route: &str, client: Option<&str>| llmman::promptlog::Entry {
        id: id.into(),
        model: "m".into(),
        prompt: format!("prompt {id}"),
        time: "2026-10-06T12:00:00Z".into(),
        route: route.into(),
        client: client.map(str::to_string),
    };
    for value in [
        entry("claude", "/v1/messages", Some("claude-cli/1.2.3")),
        entry("web", "/api/chat", Some("Mozilla/5.0")),
        entry("anonymous", "/api/generate", None),
    ] {
        llmman::promptlog::append(&path, &value).unwrap();
    }
    let run = |args: &[&str]| {
        let out = llmman_with_store(dir.path(), &store)
            .args(["log", "--no-pager", "--oneline"])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(run(&["--client", "claude-cli"]), "claude prompt claude\n");
    assert_eq!(run(&["--client", "mozilla", "-i"]), "web prompt web\n");
    assert_eq!(
        run(&["--client", "claude", "--client", "Mozilla"]),
        "web prompt web\nclaude prompt claude\n"
    );
    assert_eq!(
        run(&["--client", "."]),
        "web prompt web\nclaude prompt claude\n"
    );
    assert_eq!(run(&["--client", "nobody"]), "");
    assert_eq!(run(&["--route", "messages"]), "claude prompt claude\n");
    assert_eq!(
        run(&["--route", "^/api/"]),
        "anonymous prompt anonymous\nweb prompt web\n"
    );
    assert_eq!(run(&["--route", "messages", "--client", "web"]), "");
}

#[test]
fn log_explains_when_empty_or_no_match() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");

    let empty = llmman_with_store(dir.path(), &store)
        .args(["log", "--no-pager"])
        .output()
        .unwrap();
    assert!(empty.status.success(), "{empty:?}");
    assert!(empty.stdout.is_empty());
    let empty_err = String::from_utf8_lossy(&empty.stderr);
    assert!(
        empty_err.contains(
            "No prompts recorded yet. `llmman serve` records them unless LLMMAN_NOHISTORY is set."
        ),
        "stderr: {empty_err}"
    );

    let entry = llmman::promptlog::Entry {
        id: "one".into(),
        model: "alpha".into(),
        prompt: "hello".into(),
        time: "2026-10-06T12:00:00Z".into(),
        route: "/api/chat".into(),
        client: None,
    };
    llmman::promptlog::append(&dir.path().join("prompts.jsonl"), &entry).unwrap();

    let miss = llmman_with_store(dir.path(), &store)
        .args(["log", "--no-pager", "--model", "nonexistent"])
        .output()
        .unwrap();
    assert!(miss.status.success(), "{miss:?}");
    assert!(miss.stdout.is_empty());
    let miss_err = String::from_utf8_lossy(&miss.stderr);
    assert!(
        miss_err.contains("No recorded prompt matches."),
        "stderr: {miss_err}"
    );
}

#[test]
fn usage_explains_when_empty_or_no_match_and_stays_quiet_for_json_raw() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");

    let empty = llmman_with_store(dir.path(), &store)
        .arg("usage")
        .output()
        .unwrap();
    assert!(empty.status.success(), "{empty:?}");
    let empty_err = String::from_utf8_lossy(&empty.stderr);
    assert!(
        empty_err.contains(
            "No usage recorded yet. `llmman serve` records it unless LLMMAN_NOUSAGE is set."
        ),
        "stderr: {empty_err}"
    );

    for flag in ["--json", "--raw"] {
        let out = llmman_with_store(dir.path(), &store)
            .args(["usage", flag])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(
            out.stderr.is_empty(),
            "flag={flag} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let line = serde_json::json!({
        "id": "one",
        "model": "alpha",
        "route": "/api/chat",
        "time": "2026-10-06T12:00:00Z",
        "client": "cli/1.0",
        "tokens": llmman::usage::Tokens::new(5, 0, 0, 2),
    });
    llmman::promptlog::append_line(&dir.path().join("usage.jsonl"), &line).unwrap();

    let miss = llmman_with_store(dir.path(), &store)
        .args(["usage", "--model", "nonexistent"])
        .output()
        .unwrap();
    assert!(miss.status.success(), "{miss:?}");
    let miss_err = String::from_utf8_lossy(&miss.stderr);
    assert!(
        miss_err.contains("No recorded usage to show."),
        "stderr: {miss_err}"
    );

    for flag in ["--json", "--raw"] {
        let out = llmman_with_store(dir.path(), &store)
            .args(["usage", "--model", "nonexistent", flag])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(
            out.stderr.is_empty(),
            "flag={flag} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
