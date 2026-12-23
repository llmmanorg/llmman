//! `llmman push|pull|list user@host:...` through the real binary and a fake
//! `ssh`: a script that runs the remote command locally against another store,
//! so the real client and the real `store-serve` talk through real pipes
//! without a network or an sshd.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

mod common;

use common::{safetensors, text};
use llmman::hub::sign;
use llmman::storage::OciStore;

struct Env {
    dir: tempfile::TempDir,
}

/// A stand-in for any ssh-like program (OpenSSH, plink, a bare host-and-command
/// wrapper): it records its arguments, one per line, and runs the last one, the
/// remote command, locally against another store.
const FAKE_SSH: &str = r#"#!/bin/sh
echo "$@" >> "$FAKE_SSH_LOG"
{ printf 'ARGV %s\n' "$(basename "$0")"; printf '%s\n' "$@"; } >> "$FAKE_SSH_LOG.argv"
for last; do :; done
[ -n "$FAKE_SSH_ERRBANNER" ] && printf '%b' "$FAKE_SSH_ERRBANNER" >&2
[ -n "$FAKE_SSH_BANNER" ] && printf '%b' "$FAKE_SSH_BANNER"
export LLMMAN_MODELS="$FAKE_SSH_STORE"
export HOME="$FAKE_SSH_HOME"
export PATH="$FAKE_SSH_BIN:/usr/bin:/bin"
exec sh -c "$last"
"#;

impl Env {
    fn new() -> Env {
        let env = Env {
            dir: tempfile::tempdir().unwrap(),
        };
        let bin = env.path("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_llmman"), bin.join("llmman")).unwrap();
        use std::os::unix::fs::PermissionsExt;
        for name in ["ssh", "plink", "tortoiseplink", "mywrapper"] {
            std::fs::write(bin.join(name), FAKE_SSH).unwrap();
            std::fs::set_permissions(bin.join(name), std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        for d in ["local", "remote", "home-local", "home-remote"] {
            std::fs::create_dir_all(env.path(d)).unwrap();
        }
        env
    }

    fn path(&self, p: &str) -> PathBuf {
        self.dir.path().join(p)
    }

    fn store(&self, which: &str) -> OciStore {
        OciStore::open(self.path(which)).unwrap()
    }

    /// `llmman` run as the local user, with the fake ssh.
    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_llmman"));
        c.args(args)
            .env("LLMMAN_MODELS", self.path("local"))
            .env("HOME", self.path("home-local"))
            .env("LLMMAN_SSH", self.path("bin/ssh"))
            .env("FAKE_SSH_LOG", self.path("ssh.log"))
            .env("FAKE_SSH_STORE", self.path("remote"))
            .env("FAKE_SSH_HOME", self.path("home-remote"))
            .env("FAKE_SSH_BIN", self.path("bin"))
            .env("LLMMAN_NO_AUTOSTART", "1")
            .env_remove("LLMMAN_VERIFY")
            .env_remove("LLMMAN_VERIFY_SOURCES")
            .env_remove("LLMMAN_SSH_ARGS")
            .env_remove("LLMMAN_SSH_COMMAND")
            .env_remove("LLMMAN_SSH_VARIANT")
            .env_remove("LLMMAN_SSH_ALLOW")
            .env_remove("LLMMAN_SSH_COMPRESSION")
            .env_remove("LLMMAN_TERMINAL_PROMPT")
            .env_remove("FAKE_SSH_ERRBANNER")
            .env_remove("FAKE_SSH_BANNER")
            .env_remove("LLMMAN_REMOTE_LLMMAN");
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }

    /// The arguments of every fake ssh run, one list per run, led by the program's name.
    fn argvs(&self) -> Vec<Vec<String>> {
        let log = std::fs::read_to_string(self.path("ssh.log.argv")).unwrap_or_default();
        let mut runs: Vec<Vec<String>> = Vec::new();
        for line in log.lines() {
            match line.strip_prefix("ARGV ") {
                Some(name) => runs.push(vec![name.to_string()]),
                None => {
                    if let Some(r) = runs.last_mut() {
                        r.push(line.to_string());
                    }
                }
            }
        }
        runs
    }

    fn ssh_invocations(&self) -> usize {
        std::fs::read_to_string(self.path("ssh.log")).map_or(0, |s| s.lines().count())
    }
}

fn build(
    store: &OciStore,
    reference: &str,
    files: &[(&str, Vec<u8>)],
) -> llmman::storage::oci::Descriptor {
    let src = tempfile::tempdir().unwrap();
    for (n, d) in files {
        std::fs::write(src.path().join(n), d).unwrap();
    }
    store
        .build(src.path(), reference, &Default::default(), true)
        .unwrap()
}

fn blob(store: &OciStore, digest: &str) -> Vec<u8> {
    std::fs::read(
        store
            .root()
            .join("blobs/sha256")
            .join(digest.trim_start_matches("sha256:")),
    )
    .unwrap()
}

#[test]
fn push_then_pull_through_a_fake_ssh_with_a_login_banner() {
    let e = Env::new();
    let desc = build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[
            ("model.safetensors", safetensors(1, 3 << 20)),
            ("config.json", b"{}".to_vec()),
        ],
    );

    // The remote's shell prints a banner on stdout before llmman starts.
    let out = e
        .cmd(&["push", "alice@gpubox:demo:v1"])
        .env(
            "FAKE_SSH_BANNER",
            "Welcome to gpubox\\nLast login: never\\n",
        )
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("Pushed docker.io/ai/demo:v1 to alice@gpubox"),
        "{}",
        text(&out)
    );
    assert_eq!(
        e.store("remote")
            .find("docker.io/ai/demo:v1")
            .unwrap()
            .digest,
        desc.digest
    );
    let m: llmman::storage::oci::Manifest =
        serde_json::from_slice(&blob(&e.store("remote"), &desc.digest)).unwrap();
    for l in &m.layers {
        assert_eq!(
            blob(&e.store("remote"), &l.digest),
            blob(&e.store("local"), &l.digest)
        );
    }

    // The same again sends nothing and says so.
    let out = e.run(&["push", "alice@gpubox:demo:v1"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("Everything up-to-date (docker.io/ai/demo:v1 on alice@gpubox)"),
        "{}",
        text(&out)
    );

    // The ssh:// form with a port reaches the same remote; pull into an empty local store under a new name.
    let out = e.run(&["list", "ssh://alice@gpubox:2222/"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("docker.io/ai/demo:v1"),
        "{}",
        text(&out)
    );
    let log = std::fs::read_to_string(e.path("ssh.log")).unwrap();
    assert!(log.contains("-p 2222"), "{log}");
    assert!(log.contains("-- alice@gpubox"), "{log}");

    std::fs::remove_dir_all(e.path("local")).unwrap();
    std::fs::create_dir_all(e.path("local")).unwrap();
    let out = e.run(&["pull", "ssh://alice@gpubox/demo:v1", "--as", "mine/copy:v9"]);
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(
        e.store("local").find("hf.co/mine/copy:v9").unwrap().digest,
        desc.digest
    );
    let list = e.run(&["list"]);
    assert!(
        text(&list).contains("hf.co/mine/copy:v9"),
        "{}",
        text(&list)
    );
}

#[test]
fn unsafe_remotes_never_start_ssh() {
    let e = Env::new();
    for bad in [
        "alice@-oProxyCommand=touch:m",
        "alice@host;id:m",
        "ssh://-oProxyCommand=x/m",
        "al ice@host:m",
    ] {
        let out = e.run(&["push", "--", bad]);
        assert!(!out.status.success(), "{bad}");
        assert!(text(&out).contains("Error:"), "{bad}: {}", text(&out));
    }
    assert_eq!(e.ssh_invocations(), 0, "ssh must not have been started");
}

#[test]
fn a_missing_or_old_remote_llmman_is_explained_in_one_line() {
    let e = Env::new();
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("config.json", b"{}".to_vec())],
    );
    let out = e.run(&[
        "push",
        "alice@box:demo:v1",
        "--remote-llmman",
        "/nonexistent/llmman",
    ]);
    assert!(!out.status.success());
    let t = text(&out);
    assert!(
        t.contains("llmman was not found on alice@box") && t.contains("--remote-llmman"),
        "{t}"
    );

    // An older llmman: a clap-style complaint and exit 2.
    let old = e.path("bin/old-llmman");
    std::fs::write(
        &old,
        "#!/bin/sh\necho \"error: unrecognized subcommand 'store-serve'\" >&2\nexit 2\n",
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = e
        .cmd(&["push", "alice@box:demo:v1"])
        .env("LLMMAN_REMOTE_LLMMAN", &old)
        .output()
        .unwrap();
    let t = text(&out);
    assert!(
        t.contains("too old for ssh transfer") && t.contains("alice@box"),
        "{t}"
    );
}

#[test]
fn a_tag_that_exists_is_refused_and_force_replaces_it() {
    let e = Env::new();
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(2, 1 << 20))],
    );
    assert!(e.run(&["push", "u@h:demo:v1"]).status.success());
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(3, 1 << 20))],
    );
    let out = e.run(&["push", "u@h:demo:v1"]);
    assert!(!out.status.success());
    assert!(
        text(&out).contains("already exists") && text(&out).contains("--force"),
        "{}",
        text(&out)
    );
    let out = e.run(&["push", "u@h:demo:v1", "--force"]);
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(
        e.store("remote")
            .find("docker.io/ai/demo:v1")
            .unwrap()
            .digest,
        e.store("local")
            .find("docker.io/ai/demo:v1")
            .unwrap()
            .digest
    );
}

fn config(home: &Path, body: &str) {
    let d = home.join(".config/llmman");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("llmman.conf"), body).unwrap();
}

/// Signs `desc` the way the hub and the shim do and tags the signature beside the model.
fn sign_model(
    store: &OciStore,
    reference: &str,
    desc: &llmman::storage::oci::Descriptor,
    key: &Path,
) {
    use base64::Engine as _;
    let signer = sign::Signer::load_or_generate(key).unwrap();
    let repo = llmman::storage::repo_name(reference);
    let payload = sign::payload(repo, &desc.digest);
    let sig = signer.sign(&payload).unwrap();
    let pl = store
        .write_blob(sign::SIGNATURE_MEDIA_TYPE, &payload)
        .unwrap();
    let cfg = store
        .write_blob(sign::EMPTY_CONFIG_MEDIA_TYPE, sign::EMPTY_CONFIG)
        .unwrap();
    let manifest = serde_json::json!({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": cfg.media_type, "digest": cfg.digest, "size": cfg.size},
        "layers": [{"mediaType": sign::SIGNATURE_MEDIA_TYPE, "digest": pl.digest, "size": pl.size,
            "annotations": {sign::SIGNATURE_ANNOTATION: base64::engine::general_purpose::STANDARD.encode(&sig)}}],
    });
    let md = store
        .write_blob(
            "application/vnd.oci.image.manifest.v1+json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    store
        .tag(md, &format!("{repo}:{}", sign::signature_tag(&desc.digest)))
        .unwrap();
    std::fs::write(key.with_extension("pub"), signer.public_pem()).unwrap();
}

fn store_has_nothing_of(store: &OciStore, reference: &str) -> bool {
    store.find_exact(reference).unwrap().is_none()
        && std::fs::read_dir(store.root().join("blobs/sha256")).map_or(0, |d| d.count()) == 0
}

#[test]
fn the_verify_policy_applies_to_what_arrives_and_a_refused_model_stores_nothing() {
    let e = Env::new();
    let desc = build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(4, 2 << 20))],
    );

    // Enforcing with no keys configured: refused on the receiving (remote) side, before any blob moves.
    let out = e
        .cmd(&["push", "u@h:demo:v1"])
        .env("LLMMAN_VERIFY", "enforce")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        text(&out).contains("no trusted public keys are configured"),
        "{}",
        text(&out)
    );
    assert!(store_has_nothing_of(
        &e.store("remote"),
        "docker.io/ai/demo:v1"
    ));

    // The same policy locally, for a pull.
    assert!(e.run(&["push", "u@h:demo:v1"]).status.success());
    std::fs::remove_dir_all(e.path("local")).unwrap();
    std::fs::create_dir_all(e.path("local")).unwrap();
    let out = e
        .cmd(&["pull", "u@h:demo:v1"])
        .env("LLMMAN_VERIFY", "enforce")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        text(&out).contains("no trusted public keys are configured"),
        "{}",
        text(&out)
    );
    assert!(store_has_nothing_of(
        &e.store("local"),
        "docker.io/ai/demo:v1"
    ));

    // With a trusted key: unsigned is refused with the registry pull's words, signed is accepted.
    let key = e.path("sign.pem");
    std::fs::write(e.path("placeholder"), b"").unwrap();
    let _ = desc;
    let probe = build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(4, 2 << 20))],
    );
    sign_model(&e.store("local"), "docker.io/ai/demo:v1", &probe, &key);
    let policy = format!(
        "[verify]\ndefault = \"off\"\n\n[[verify.trust]]\npattern = \"docker.io/ai/**\"\nkeys = [\"{}\"]\nmode = \"enforce\"\n",
        key.with_extension("pub").display()
    );
    config(&e.path("home-remote"), &policy);
    std::fs::remove_dir_all(e.path("remote")).unwrap();
    std::fs::create_dir_all(e.path("remote")).unwrap();
    let out = e.run(&["push", "u@h:demo:v1"]);
    assert!(
        out.status.success(),
        "a signed model passes the policy: {}",
        text(&out)
    );
    assert!(text(&out).contains("Pushed"), "{}", text(&out));
    // The signature came along with it, so the remote can verify it again.
    let sig_ref = format!("docker.io/ai/demo:{}", sign::signature_tag(&probe.digest));
    assert!(e.store("remote").find_exact(&sig_ref).unwrap().is_some());

    // An unsigned model under the same policy is refused and leaves nothing.
    build(
        &e.store("local"),
        "docker.io/ai/other:v1",
        &[("model.safetensors", safetensors(5, 2 << 20))],
    );
    let out = e.run(&["push", "u@h:other:v1"]);
    assert!(!out.status.success());
    assert!(
        text(&out).contains("is not signed by a trusted key"),
        "{}",
        text(&out)
    );
    assert!(e
        .store("remote")
        .find_exact("docker.io/ai/other:v1")
        .unwrap()
        .is_none());
}

#[test]
fn a_cut_connection_leaves_no_tag_and_the_next_run_finishes() {
    let e = Env::new();
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(6, 8 << 20))],
    );
    // A fake ssh that dies after relaying 3 MiB of what the client sends (dd with a one byte block, which neither buffers nor waits for a full block).
    let flaky = e.path("bin/flaky-ssh");
    std::fs::write(
        &flaky,
        "#!/bin/sh\nwhile [ \"$1\" != \"--\" ]; do shift; done\nshift\nshift\nexport LLMMAN_MODELS=\"$FAKE_SSH_STORE\" HOME=\"$FAKE_SSH_HOME\" PATH=\"$FAKE_SSH_BIN:/usr/bin:/bin\"\ndd bs=1 count=3145728 2>/dev/null | sh -c \"$*\"\n"
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&flaky, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = e
        .cmd(&["push", "u@h:demo:v1"])
        .env("LLMMAN_SSH", &flaky)
        .output()
        .unwrap();
    assert!(!out.status.success(), "{}", text(&out));
    assert!(e
        .store("remote")
        .find_exact("docker.io/ai/demo:v1")
        .unwrap()
        .is_none());
    let out = e.run(&["push", "u@h:demo:v1"]);
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(
        e.store("remote")
            .find("docker.io/ai/demo:v1")
            .unwrap()
            .digest,
        e.store("local")
            .find("docker.io/ai/demo:v1")
            .unwrap()
            .digest
    );
}

/// A GET of `path` from a daemon on loopback, as raw HTTP; `None` while it is not up.
fn http_get(port: u16, path: &str) -> Option<String> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .ok()?;
    write!(s, "GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").ok()?;
    let mut out = String::new();
    s.read_to_string(&mut out).ok()?;
    out.split("\r\n\r\n").nth(1).map(str::to_string)
}

/// A daemon already running on the receiving store sees a model that arrived over ssh
/// without being restarted: the store is read on demand.
#[test]
fn a_running_daemon_lists_a_model_that_just_arrived_over_ssh() {
    let e = Env::new();
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(8, 1 << 20))],
    );
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let daemon = Command::new(env!("CARGO_BIN_EXE_llmman"))
        .args(["serve", "--runtime", "path"])
        .env("LLMMAN_MODELS", e.path("remote"))
        .env("HOME", e.path("home-remote"))
        .env("LLMMAN_HOST", format!("127.0.0.1:{port}"))
        .env("LLMMAN_NO_AUTOSTART", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    struct Kill(std::process::Child);
    impl Drop for Kill {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let guard = Kill(daemon);
    let up = (0..100).any(|_| {
        let ok = http_get(port, "/api/tags").is_some();
        if !ok {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        ok
    });
    assert!(up, "the daemon did not start");
    assert!(!http_get(port, "/api/tags")
        .unwrap()
        .contains("docker.io/ai/demo"));
    let out = e.run(&["push", "u@h:demo:v1"]);
    assert!(out.status.success(), "{}", text(&out));
    let tags = http_get(port, "/api/tags").unwrap();
    assert!(
        tags.contains("docker.io/ai/demo:v1"),
        "the daemon did not list the new model: {tags}"
    );
    drop(guard);
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn demo(e: &Env) -> llmman::storage::oci::Descriptor {
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[
            ("model.safetensors", safetensors(11, 1 << 20)),
            ("config.json", b"{}".to_vec()),
        ],
    )
}

/// The default argv: options, then `--`, the destination and one command string.
fn assert_openssh_shape(argv: &[String], dest: &str) {
    let dd = argv
        .iter()
        .position(|a| a == "--")
        .expect("-- before the host");
    assert_eq!(argv[dd + 1], dest, "{argv:?}");
    assert_eq!(
        argv.len(),
        dd + 3,
        "only the command follows the host: {argv:?}"
    );
    assert!(argv[dd + 2].contains("store-serve --stdio"), "{argv:?}");
    assert!(!argv.iter().any(|a| a == "-C"), "no compression: {argv:?}");
    assert!(
        argv.windows(2).any(|w| w == ["-o", "Compression=no"]),
        "{argv:?}"
    );
}

#[test]
fn the_environment_and_the_config_choose_the_ssh_program_in_a_fixed_order() {
    let e = Env::new();
    demo(&e);
    let bin = e.path("bin");
    let name = |e: &Env| e.argvs().last().unwrap()[0].clone();

    // LLMMAN_SSH alone names the program.
    let out = e
        .cmd(&["list", "u@h:"])
        .env("LLMMAN_SSH", bin.join("mywrapper"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(name(&e), "mywrapper");

    // The config's ssh.command beats LLMMAN_SSH.
    config(
        &e.path("home-local"),
        &format!("[ssh]\ncommand = \"{}/plink\"\n", bin.display()),
    );
    let out = e
        .cmd(&["list", "u@h:"])
        .env("LLMMAN_SSH", bin.join("mywrapper"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(name(&e), "plink");

    // LLMMAN_SSH_COMMAND beats the config; it runs through the shell, so quoting works.
    let out = e
        .cmd(&["list", "u@h:"])
        .env(
            "LLMMAN_SSH_COMMAND",
            format!("'{}/tortoiseplink' -v", bin.display()),
        )
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    let last = e.argvs().pop().unwrap();
    assert_eq!(last[0], "tortoiseplink");
    assert_eq!(
        last[1], "-v",
        "the command's own words come first: {last:?}"
    );

    // A flag beats the environment.
    let out = e
        .cmd(&[
            "list",
            "u@h:",
            "--ssh",
            &bin.join("ssh").display().to_string(),
        ])
        .env(
            "LLMMAN_SSH_COMMAND",
            format!("{}/tortoiseplink", bin.display()),
        )
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(name(&e), "ssh");
}

#[test]
fn each_variant_passes_the_port_and_address_family_its_own_way() {
    let e = Env::new();
    demo(&e);
    let bin = e.path("bin");
    let run = |args: &[&str], envs: &[(&str, String)]| -> Vec<String> {
        let mut c = e.cmd(args);
        for (k, v) in envs {
            c.env(k, v);
        }
        let out = c.output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", text(&out));
        e.argvs().pop().unwrap()
    };

    // OpenSSH: -p, -6 before it, `--` before the host.
    let argv = run(
        &["list", "ssh://alice@gpubox:2222/", "-6"],
        &[("LLMMAN_SSH", bin.join("ssh").display().to_string())],
    );
    assert_eq!(argv[0], "ssh");
    assert_openssh_shape(&argv, "alice@gpubox");
    let at = |a: &str| argv.iter().position(|x| x == a).unwrap();
    assert_eq!(argv[at("-p") + 1], "2222");
    assert!(at("-6") < at("-p") && at("-p") < at("--"), "{argv:?}");
    assert!(!argv.iter().any(|a| a == "-P" || a == "-4"), "{argv:?}");

    // The same remote through plink, found by the program's name: -P, no `--`, no -o.
    let argv = run(
        &["list", "ssh://alice@gpubox:2222/", "-4"],
        &[("LLMMAN_SSH", bin.join("plink").display().to_string())],
    );
    assert_eq!(
        &argv[..5],
        ["plink", "-4", "-P", "2222", "alice@gpubox"],
        "{argv:?}"
    );
    assert_eq!(argv.len(), 6, "{argv:?}");
    assert!(!argv.iter().any(|a| a == "--" || a == "-o" || a == "-p"));

    // tortoiseplink never prompts.
    let argv = run(
        &["list", "alice@gpubox:"],
        &[(
            "LLMMAN_SSH",
            bin.join("tortoiseplink").display().to_string(),
        )],
    );
    assert_eq!(
        &argv[..3],
        ["tortoiseplink", "-batch", "alice@gpubox"],
        "{argv:?}"
    );

    // A wrapper with an unknown name is told apart by `-G`: this fake answers it with success,
    // so it is treated as OpenSSH-like; an explicit variant overrides the guess.
    let argv = run(
        &["list", "alice@gpubox:", "--ssh-variant", "simple"],
        &[("LLMMAN_SSH", bin.join("mywrapper").display().to_string())],
    );
    assert_eq!(argv.len(), 3, "simple: host and command only: {argv:?}");
    assert_eq!(&argv[..2], ["mywrapper", "alice@gpubox"]);
    let argv = run(
        &["list", "alice@gpubox:"],
        &[
            ("LLMMAN_SSH", bin.join("plink").display().to_string()),
            ("LLMMAN_SSH_VARIANT", "ssh".to_string()),
        ],
    );
    assert_openssh_shape(&argv, "alice@gpubox");

    // The simple variant refuses what it cannot pass instead of dropping it.
    let out = e
        .cmd(&[
            "list",
            "ssh://alice@gpubox:2222/",
            "--ssh-variant",
            "simple",
        ])
        .env("LLMMAN_SSH", bin.join("mywrapper"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        text(&out).contains("'simple'") && text(&out).contains("port"),
        "{}",
        text(&out)
    );

    // IPv6 in brackets reaches ssh without them.
    let argv = run(
        &["list", "alice@[::1]:"],
        &[("LLMMAN_SSH", bin.join("ssh").display().to_string())],
    );
    assert_openssh_shape(&argv, "alice@::1");
}

#[test]
fn the_ssh_flags_extra_arguments_and_compression_reach_ssh() {
    let e = Env::new();
    demo(&e);
    let out = e
        .cmd(&[
            "list",
            "u@h:",
            "--ssh-arg=-J",
            "--ssh-arg=bastion",
            "--ssh-compression",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    let argv = e.argvs().pop().unwrap();
    assert_eq!(
        &argv[1..3],
        ["-J", "bastion"],
        "user arguments come first: {argv:?}"
    );
    assert!(
        argv.windows(2).any(|w| w == ["-o", "Compression=yes"]),
        "{argv:?}"
    );
    assert!(
        argv.windows(2)
            .any(|w| w == ["-o", "ServerAliveInterval=15"]),
        "{argv:?}"
    );
}

#[test]
fn the_remote_command_is_quoted_for_the_remote_shell() {
    let e = Env::new();
    demo(&e);
    // A path with a space and a quote survives the remote shell and is the program that runs.
    let dir = e.path("bin/it's a dir");
    std::fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_llmman"), dir.join("llmman")).unwrap();
    let path = dir.join("llmman");
    let out = e
        .cmd(&[
            "list",
            "u@h:",
            "--remote-llmman",
            &path.display().to_string(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    let argv = e.argvs().pop().unwrap();
    let cmd = argv.last().unwrap();
    assert!(
        cmd.ends_with("store-serve --stdio") && cmd.starts_with('\''),
        "{cmd}"
    );
    // The environment variable and the config key name it too.
    let out = e
        .cmd(&["list", "u@h:"])
        .env("LLMMAN_REMOTE_LLMMAN", &path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    config(
        &e.path("home-local"),
        &format!("[ssh]\nremote_llmman = \"{}\"\n", path.display()),
    );
    let out = e.run(&["list", "u@h:"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(e.argvs().pop().unwrap().last().unwrap().starts_with('\''));
}

#[test]
fn what_the_remote_prints_on_stderr_is_shown_behind_remote() {
    let e = Env::new();
    demo(&e);
    // A remote command that says something on stderr once llmman is up and serving.
    let wrapper = e.path("bin/chatty-llmman");
    std::fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\n{} \"$@\"\nrc=$?\necho 'this machine is going down at noon' >&2\nexit $rc\n",
            env!("CARGO_BIN_EXE_llmman")
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = e
        .cmd(&[
            "push",
            "u@h:demo:v1",
            "--remote-llmman",
            &wrapper.display().to_string(),
        ])
        .env("FAKE_SSH_ERRBANNER", "ssh says hello\\n")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        err.lines()
            .any(|l| l == "remote: this machine is going down at noon"),
        "{err}"
    );
    // What came before the remote llmman said hello is ssh's or the shell's, not prefixed.
    assert!(err.lines().any(|l| l == "ssh says hello"), "{err}");
    assert!(!err.contains("remote: ssh says hello"), "{err}");
}

#[test]
fn a_dry_run_moves_nothing_and_says_what_it_would() {
    let e = Env::new();
    demo(&e);
    let out = e.run(&["push", "u@h:demo:v1", "--dry-run"]);
    assert!(out.status.success(), "{}", text(&out));
    let t = text(&out);
    assert!(
        t.contains("Would push docker.io/ai/demo:v1 to u@h")
            && t.contains("nothing was transferred"),
        "{t}"
    );
    assert!(store_has_nothing_of(
        &e.store("remote"),
        "docker.io/ai/demo:v1"
    ));
    assert!(e.run(&["push", "u@h:demo:v1"]).status.success());
    let out = e.run(&["push", "u@h:demo:v1", "-n"]);
    assert!(
        text(&out).contains("Everything up-to-date"),
        "{}",
        text(&out)
    );

    // A pull dry run into an empty local store.
    std::fs::remove_dir_all(e.path("local")).unwrap();
    std::fs::create_dir_all(e.path("local")).unwrap();
    let out = e.run(&["pull", "u@h:demo:v1", "--dry-run"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("Would pull docker.io/ai/demo:v1 from u@h"),
        "{}",
        text(&out)
    );
    assert!(store_has_nothing_of(
        &e.store("local"),
        "docker.io/ai/demo:v1"
    ));
}

#[test]
fn the_summary_progress_and_quiet_flags() {
    let e = Env::new();
    let desc = demo(&e);
    let out = e.run(&["push", "u@h:demo:v1", "--no-progress"]);
    assert!(out.status.success(), "{}", text(&out));
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        stdout.contains("Pushed docker.io/ai/demo:v1 to u@h")
            && stdout.contains(&format!("sha256:{}", &desc.digest[7..19]))
            && stdout.contains("new tag")
            && stdout.contains("through ssh"),
        "{stdout}"
    );
    assert!(
        !String::from_utf8_lossy(&out.stderr).contains("[llmman] push"),
        "{}",
        text(&out)
    );

    // Progress is off when stderr is not a terminal, on when asked for.
    build(
        &e.store("local"),
        "docker.io/ai/big:v1",
        &[("model.safetensors", safetensors(12, 6 << 20))],
    );
    let out = e.run(&["push", "u@h:big:v1"]);
    assert!(
        !String::from_utf8_lossy(&out.stderr).contains("[llmman] push"),
        "{}",
        text(&out)
    );
    build(
        &e.store("local"),
        "docker.io/ai/big2:v1",
        &[("model.safetensors", safetensors(13, 6 << 20))],
    );
    let out = e.run(&["push", "u@h:big2:v1", "--progress"]);
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("[llmman] push big2:v1"),
        "{}",
        text(&out)
    );

    // -q prints nothing on success, and not both --quiet and --progress.
    build(
        &e.store("local"),
        "docker.io/ai/q:v1",
        &[("config.json", b"{}".to_vec())],
    );
    let out = e.run(&["push", "u@h:q:v1", "-q"]);
    assert!(
        out.status.success() && out.stdout.is_empty(),
        "{}",
        text(&out)
    );
    let out = e.run(&["push", "u@h:q:v1", "-q", "--progress"]);
    assert!(!out.status.success());
}

#[test]
fn failures_have_stable_exit_codes_and_say_what_ssh_said() {
    let e = Env::new();

    // Registry references, including digests, reject ssh-only flags with status 1.
    let digest = format!("name@sha256:{}", "ab".repeat(32));
    for args in [
        &["push", &digest, "--force"][..],
        &["pull", "docker.io/ai/m:v1", "--as", "x"],
        &["list", "docker.io/ai/m:v1", "-6"],
    ] {
        let out = e.run(args);
        assert_eq!(code(&out), 1, "{args:?}: {}", text(&out));
        assert!(text(&out).contains("registry reference"), "{}", text(&out));
    }
    assert_eq!(e.ssh_invocations(), 0);

    demo(&e);
    // ssh itself fails (exit 255), as for a refused login: reason, hint, exit 4.
    let failing = e.path("bin/failing-ssh");
    std::fs::write(
        &failing,
        "#!/bin/sh\necho 'alice@gpubox: Permission denied (publickey).' >&2\nexit 255\n",
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&failing, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = e
        .cmd(&["push", "alice@gpubox:demo:v1"])
        .env("LLMMAN_SSH", &failing)
        .output()
        .unwrap();
    assert_eq!(code(&out), 4, "{}", text(&out));
    let t = text(&out);
    assert!(
        t.contains("could not read from alice@gpubox")
            && t.contains("Permission denied (publickey)")
            && t.contains("correct access rights"),
        "{t}"
    );

    // No llmman there: 5.
    let out = e.run(&[
        "push",
        "alice@box:demo:v1",
        "--remote-llmman",
        "/nonexistent/llmman",
    ]);
    assert_eq!(code(&out), 5, "{}", text(&out));

    // A tag that holds other content, refused by the remote: 3.
    assert!(e.run(&["push", "u@h:demo:v1"]).status.success());
    build(
        &e.store("local"),
        "docker.io/ai/demo:v1",
        &[("model.safetensors", safetensors(14, 1 << 20))],
    );
    let out = e.run(&["push", "u@h:demo:v1"]);
    assert_eq!(code(&out), 3, "{}", text(&out));
    assert_eq!(code(&e.run(&["push", "u@h:demo:v1", "--force"])), 0);

    // A model that does not exist locally is an ordinary error: 1.
    let out = e.run(&["push", "u@h:nosuchmodel:v1"]);
    assert_eq!(code(&out), 1, "{}", text(&out));

    // The connection dying in the middle: 6, with what ssh left.
    build(
        &e.store("local"),
        "docker.io/ai/cut:v1",
        &[("model.safetensors", safetensors(15, 8 << 20))],
    );
    let flaky = e.path("bin/flaky-ssh");
    std::fs::write(
        &flaky,
        "#!/bin/sh\nfor last; do :; done\nexport LLMMAN_MODELS=\"$FAKE_SSH_STORE\" HOME=\"$FAKE_SSH_HOME\" PATH=\"$FAKE_SSH_BIN:/usr/bin:/bin\"\nf=$(mktemp -u); mkfifo \"$f\"\nsh -c \"$last\" < \"$f\" &\nsrv=$!\nexec 4> \"$f\"\ndd bs=1 count=2097152 2>/dev/null >&4\nkill -9 $srv\nwait $srv 2>/dev/null\nrm -f \"$f\"\necho 'client_loop: send disconnect: Broken pipe' >&2\nexit 255\n",
    )
    .unwrap();
    std::fs::set_permissions(&flaky, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = e
        .cmd(&["push", "u@h:cut:v1"])
        .env("LLMMAN_SSH", &flaky)
        .output()
        .unwrap();
    assert_eq!(code(&out), 6, "{}", text(&out));
    assert!(
        text(&out).contains("ssh exited with status 255"),
        "{}",
        text(&out)
    );
}

#[test]
fn ssh_can_be_switched_off_and_never_starts() {
    let e = Env::new();
    demo(&e);
    let out = e
        .cmd(&["push", "u@h:demo:v1"])
        .env("LLMMAN_SSH_ALLOW", "never")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(text(&out).contains("switched off"), "{}", text(&out));
    config(&e.path("home-local"), "[ssh]\nallow = \"never\"\n");
    assert!(!e.run(&["list", "u@h:"]).status.success());
    let out = e
        .cmd(&["push", "u@h:demo:v1"])
        .env("LLMMAN_SSH_ALLOW", "always")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
}

/// A hung ssh is stopped with llmman: killed by a signal, llmman takes the ssh child down.
#[test]
fn a_hung_ssh_is_killed_when_llmman_is_stopped() {
    let e = Env::new();
    demo(&e);
    let hang = e.path("bin/hang-ssh");
    let pidfile = e.path("hang.pid");
    std::fs::write(
        &hang,
        format!(
            "#!/bin/sh\necho $$ > {}\nexec sleep 300\n",
            pidfile.display()
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&hang, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut child = e
        .cmd(&["push", "u@h:demo:v1"])
        .env("LLMMAN_SSH", &hang)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut pid = None;
    for _ in 0..100 {
        if let Ok(s) = std::fs::read_to_string(&pidfile) {
            if let Ok(p) = s.trim().parse::<i32>() {
                pid = Some(p);
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let pid = pid.expect("the fake ssh did not start");
    std::thread::sleep(std::time::Duration::from_millis(200));
    // SAFETY: signalling the child this test started.
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let status = child.wait().unwrap();
    assert!(!status.success());
    let gone = (0..100).any(|_| {
        // SAFETY: signal 0 only tests for existence.
        let alive = unsafe { libc::kill(pid, 0) } == 0 && !is_zombie(pid);
        if alive {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        !alive
    });
    if !gone {
        // SAFETY: cleaning up the process this test started.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
    assert!(gone, "the hung ssh outlived llmman");
}

fn is_zombie(pid: i32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| {
        s.rsplit(") ")
            .next()
            .is_some_and(|rest| rest.starts_with('Z'))
    })
}

#[test]
fn a_container_image_travels_over_ssh_like_a_model() {
    let e = Env::new();
    let img = common::synth_image(
        false,
        common::Compression::Gzip,
        "amd64",
        &[
            vec![("bin/app", common::prng(3, 200_000))],
            vec![("etc/conf", b"x=1\n".to_vec())],
        ],
    );
    let d = img.store_in(&e.store("local"), "docker.io/ai/app:v1");
    let out = e.run(&["push", "alice@gpubox:app:v1"]);
    assert!(out.status.success(), "{}", text(&out));
    assert_eq!(
        e.store("remote")
            .find("docker.io/ai/app:v1")
            .unwrap()
            .digest,
        d.digest
    );
    for b in std::iter::once(&img.config).chain(&img.layers) {
        assert_eq!(blob(&e.store("remote"), &b.digest()), b.bytes);
    }
}
