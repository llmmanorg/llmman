//! Short-name alias resolution — from the `[aliases]` table of
//! `llmman.conf`, at runtime. Beyond [`OLLAMA_NAMES`], nothing is compiled
//! into the binary.
//!
//! Mirrors podman's approach: files are merged in priority order, later
//! entries winning. See [`crate::config`] for the locations.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Merge the `[aliases]` table of every `llmman.conf`, later files
/// winning.
///
/// A file that will not parse is reported once by [`crate::config`] and
/// leaves no aliases, degrading to "unknown reference" rather than
/// resolving a short name somewhere unintended — an alias pointing at
/// the wrong registry is how `gemma4` becomes someone else's model.
fn load_aliases() -> HashMap<String, String> {
    let mut merged: HashMap<String, String> = HashMap::new();
    for file in crate::config::files().unwrap_or_default() {
        merged.extend(
            file.conf
                .aliases
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
    }
    merged
}

fn aliases() -> &'static HashMap<String, String> {
    static CACHE: OnceLock<HashMap<String, String>> = OnceLock::new();
    CACHE.get_or_init(load_aliases)
}

/// Ollama library names with no model of that name in Docker's `ai/`
/// namespace, resolved to the model that gives the same vectors: OpenClaw's
/// default `nomic-embed-text` (v1.5, 768 dimensions) and `bge-m3` (ggml-org's
/// Q8_0 build, 1024). Used only when `[aliases]` has nothing for the name,
/// and only for the bare name or `:latest`.
const OLLAMA_NAMES: &[(&str, &str)] = &[
    ("nomic-embed-text", "docker.io/ai/nomic-embed-text-v1.5"),
    ("bge-m3", "hf.co/ggml-org/bge-m3-Q8_0-GGUF"),
];

/// Where `aliases` send `reference`: its own entry or, for `name:latest`
/// (Ollama's spelling of `name`), the entry for `name`.
fn alias_for<'a>(aliases: &'a HashMap<String, String>, reference: &str) -> Option<&'a str> {
    let bare = reference.strip_suffix(":latest");
    [Some(reference), bare]
        .into_iter()
        .flatten()
        .find_map(|key| aliases.get(key).map(String::as_str))
}

/// Where [`OLLAMA_NAMES`] sends `reference`.
fn ollama_name(reference: &str) -> Option<&'static str> {
    let name = reference.strip_suffix(":latest").unwrap_or(reference);
    OLLAMA_NAMES
        .iter()
        .find_map(|(ollama, target)| (*ollama == name).then_some(*target))
}

/// Registry/HF URI schemes [`parse_registry_ref`] strips before parsing the
/// remainder. Any other `scheme://` prefix is rejected up front (the
/// object-store schemes in [`PASSTHROUGH_SCHEMES`] are handled separately by
/// [`validate_reference`] before the parser runs).
const REGISTRY_SCHEMES: &[&str] = &["hf", "huggingface", "ms", "modelscope"];

/// Object-store URI scheme prefixes that [`resolve_inner`] forwards verbatim
/// to the Go shim, so [`validate_reference`] does not apply the registry
/// per-part grammar of [`parse_registry_ref`] to their remainder. This is a
/// validation choice, not a claim that the remainder is
/// unstructured: the Go handlers do parse it (`pullNGC` expects 2-3
/// components, `pullGCS`/`pullS3` split bucket and key), and a shape they
/// reject still fails downstream. Shared by both functions so validation and
/// resolution cannot drift.
pub(crate) const PASSTHROUGH_SCHEMES: &[&str] = &["ngc://", "s3://", "gs://"];

/// A model reference that [`validate_reference`] rejected. Carries the full
/// human-readable message (already includes the offending reference and the
/// reason) so callers can surface it directly.
#[derive(Debug)]
pub struct InvalidReference(String);

impl std::fmt::Display for InvalidReference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidReference {}

/// A registry/HF reference decomposed into its parts by
/// [`parse_registry_ref`]. Every field has already passed its per-part byte
/// allowlist and length bound, so a `ParsedRef` cannot hold a malformed part.
struct ParsedRef<'a> {
    /// Known URI scheme ("hf", "huggingface", "ms", "modelscope"), if any.
    scheme: Option<&'a str>,
    /// Registry host, optionally with a ":port" suffix.
    host: Option<&'a str>,
    /// Path components between the host (if any) and the model.
    namespace: Vec<&'a str>,
    model: &'a str,
    tag: Option<&'a str>,
    digest: Option<&'a str>,
    /// A Hugging Face branch, tag or commit after "@". Exclusive with `digest`.
    revision: Option<&'a str>,
}

impl ParsedRef<'_> {
    /// What follows the "@": the digest or the revision.
    fn suffix(&self) -> Option<&str> {
        self.digest.or(self.revision)
    }
}

/// Maximum byte length for a registry host (including an optional ":port").
const MAX_HOST_LEN: usize = 350;
/// Maximum byte length for every part other than the host (namespace
/// component, model, tag, digest).
/// 128 rather than 80 because real model names exceed 80 bytes: HuggingFace
/// caps repo names at 96 characters, and several of the top-500 GGUF repos
/// by downloads run close to that cap.
const MAX_PART_LEN: usize = 128;

/// True for the bytes allowed as the first byte of a name part.
fn is_part_first_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// True for the bytes allowed after the first byte of a name part.
fn is_part_byte(b: u8) -> bool {
    is_part_first_byte(b) || b == b'.' || b == b'-'
}

/// Validate one name part against the byte allowlist: first byte
/// `[A-Za-z0-9_]`, remaining bytes `[A-Za-z0-9_.-]` (minus '.' when
/// `allow_dot` is false), at most `max_len` bytes. Returns the failure
/// detail; the caller prefixes the full reference.
fn check_part(part: &str, kind: &str, allow_dot: bool, max_len: usize) -> Result<(), String> {
    if part.is_empty() {
        return Err(format!("{kind} is empty"));
    }
    if part.len() > max_len {
        return Err(format!("{kind} exceeds {max_len} bytes"));
    }
    let bytes = part.as_bytes();
    if !is_part_first_byte(bytes[0]) {
        return Err(format!(
            "{kind} {part:?} starts with invalid character {:?}",
            bytes[0] as char
        ));
    }
    for &b in &bytes[1..] {
        if !is_part_byte(b) || (b == b'.' && !allow_dot) {
            return Err(format!(
                "{kind} {part:?} contains invalid character {:?}",
                b as char
            ));
        }
    }
    Ok(())
}

/// Validate a registry host: a DNS-name allowlist ('.' permitted) plus at
/// most one ":port" suffix of 1-5 digits, MAX_HOST_LEN bytes total.
fn check_host(host: &str) -> Result<(), String> {
    if host.len() > MAX_HOST_LEN {
        return Err(format!("host exceeds {MAX_HOST_LEN} bytes"));
    }
    let (name, port) = match host.split_once(':') {
        Some((name, port)) => (name, Some(port)),
        None => (host, None),
    };
    check_part(name, "host", true, MAX_HOST_LEN)?;
    if let Some(port) = port {
        if port.is_empty() || port.len() > 5 || !port.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("host port {port:?} is not 1-5 digits"));
        }
    }
    Ok(())
}

/// Validate an "@digest" suffix: `<algo>:<hex>` where algo is `[a-z0-9]+`
/// and hex is non-empty `[0-9a-fA-F]+`, MAX_PART_LEN bytes total.
fn check_digest(digest: &str) -> Result<(), String> {
    if digest.len() > MAX_PART_LEN {
        return Err(format!("digest exceeds {MAX_PART_LEN} bytes"));
    }
    let Some((algo, hex)) = digest.split_once(':') else {
        return Err(format!(
            "digest {digest:?} is missing the algorithm separator ':'"
        ));
    };
    if algo.is_empty()
        || !algo
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return Err(format!("digest algorithm {algo:?} is not [a-z0-9]+"));
    }
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("digest value {hex:?} is not hexadecimal"));
    }
    Ok(())
}

/// Validate an "@revision" suffix of a Hugging Face reference: one path
/// segment, `[A-Za-z0-9_][A-Za-z0-9_.-]*` without "..". A ':' cannot occur,
/// which tells it from a digest; a '/' is refused (use the commit sha).
fn check_revision(revision: &str) -> Result<(), String> {
    check_part(revision, "revision", true, MAX_PART_LEN)?;
    if revision.contains("..") || revision.ends_with('.') {
        return Err(format!(
            "revision {revision:?} is not a valid branch, tag or commit name"
        ));
    }
    Ok(())
}

/// Whether an `@` suffix that is not a digest can be a revision: only on a
/// reference that resolves to Hugging Face (`hf://`, a Hub host, or a bare
/// `owner/repo`).
fn takes_revision(scheme: Option<&str>, host: Option<&str>, has_namespace: bool) -> bool {
    match (scheme, host) {
        (Some("hf" | "huggingface"), _) => true,
        (Some(_), _) => false,
        (None, Some(host)) => crate::hf::is_known_hf_host(host),
        (None, None) => has_namespace,
    }
}

/// True if a leading path component names a registry host rather than a
/// namespace: it contains a dot or colon (a "host:port" form, e.g.
/// "localhost:5000"; a real repository name never contains a colon itself,
/// matching docker/distribution's own reference grammar) or equals
/// "localhost" outright.
fn is_host_component(first: &str) -> bool {
    first.contains('.') || first.contains(':') || first.eq_ignore_ascii_case("localhost")
}

/// Split a registry/HF reference into scheme / host / namespace / model /
/// tag / digest and validate each part against its byte allowlist and
/// length bound. Malformed input fails by construction: any byte outside a
/// part's allowlist (whitespace, control chars, '%', '?', '#', a stray
/// ':' or '/'), an empty component, a ".." component, or an over-length
/// part has no valid decomposition, so no per-shape reject rules exist.
///
/// Grammar (matching the shapes [`resolve_inner`] resolves):
///   - Optional known scheme prefix ([`REGISTRY_SCHEMES`] only; any other
///     "scheme://" is malformed). The remainder parses with the same rules,
///     so "hf://owner/repo" has no host and "hf://hf.co/owner/repo" does.
///   - "@digest" (split at the first '@'): `<algo>:<hex>`. On a reference
///     that resolves to Hugging Face (see [`takes_revision`]) anything else
///     after the '@' is a revision, see [`check_revision`].
///   - ":tag" (a ':' after the last '/'): a name part. A ':' before the
///     last '/' belongs to the host:port instead.
///   - The rest splits on '/': the first of two or more components is the
///     host when it contains '.' or ':' or equals "localhost" (the same
///     rule [`has_host`] exposes); everything between host and model is
///     namespace components.
///   - Host: `[A-Za-z0-9_.-]` plus one optional ":port" of 1-5 digits,
///     at most [`MAX_HOST_LEN`] bytes.
///   - Namespace components, model, tag: first byte `[A-Za-z0-9_]`, rest
///     `[A-Za-z0-9_.-]`, at most [`MAX_PART_LEN`] bytes each. '.' is
///     rejected in namespace components (it only belongs in a host, a
///     model name, or a tag).
fn parse_registry_ref(reference: &str) -> Result<ParsedRef<'_>, InvalidReference> {
    let fail = |detail: String| {
        InvalidReference(format!("invalid model reference {reference:?}: {detail}"))
    };

    if reference.trim().is_empty() {
        return Err(fail("empty".to_owned()));
    }

    let (scheme, rest) = match reference.split_once("://") {
        Some((scheme, rest)) if REGISTRY_SCHEMES.contains(&scheme) => (Some(scheme), rest),
        Some((scheme, _)) => {
            return Err(fail(format!("unsupported or malformed scheme {scheme:?}")));
        }
        None => (None, reference),
    };
    if rest.is_empty() {
        return Err(fail("empty reference after scheme".to_owned()));
    }

    let (rest, at_suffix) = match rest.split_once('@') {
        Some((rest, suffix)) => (rest, Some(suffix)),
        None => (rest, None),
    };

    // A ':' after the last '/' starts the tag; a ':' before it can only be
    // a host:port and is validated as part of the host below.
    let last_component_start = rest.rfind('/').map_or(0, |i| i + 1);
    let (name, tag) = match rest[last_component_start..].find(':') {
        Some(offset) => {
            let i = last_component_start + offset;
            (&rest[..i], Some(&rest[i + 1..]))
        }
        None => (rest, None),
    };
    if let Some(tag) = tag {
        check_part(tag, "tag", true, MAX_PART_LEN).map_err(fail)?;
    }

    let components: Vec<&str> = name.split('/').collect();
    let (host, path) = match components.split_first() {
        Some((first, path)) if !path.is_empty() && is_host_component(first) => (Some(*first), path),
        _ => (None, components.as_slice()),
    };
    if let Some(host) = host {
        check_host(host).map_err(fail)?;
    }
    // `path` is non-empty: `components` has at least one element (split of a
    // non-empty string), and the host branch only fires when more follow it.
    let (model, namespace) = path.split_last().expect("path has at least the model");
    for component in namespace {
        check_part(component, "namespace component", false, MAX_PART_LEN).map_err(fail)?;
    }
    check_part(model, "model", true, MAX_PART_LEN).map_err(fail)?;

    let (digest, revision) = match at_suffix {
        None => (None, None),
        Some(suffix) => match check_digest(suffix) {
            Ok(()) => (Some(suffix), None),
            Err(not_a_digest) if !takes_revision(scheme, host, !namespace.is_empty()) => {
                return Err(fail(not_a_digest));
            }
            Err(_) => {
                check_revision(suffix).map_err(fail)?;
                (None, Some(suffix))
            }
        },
    };
    let parsed = ParsedRef {
        scheme,
        host,
        namespace: namespace.to_vec(),
        model,
        tag,
        digest,
        revision,
    };
    // The decomposition must be lossless: rejoining the parts reproduces
    // the input byte for byte, so no byte of an accepted reference can
    // hide between parts (a stray delimiter fails a check above instead).
    // Enforced on every parse in debug builds; the rejoin test pins the
    // same property against a fixed corpus.
    debug_assert_eq!(rejoin(&parsed), reference);
    Ok(parsed)
}

/// Reserialize a [`ParsedRef`] back into reference syntax: the inverse of
/// [`parse_registry_ref`], used by its lossless-decomposition assertion.
fn rejoin(parsed: &ParsedRef<'_>) -> String {
    let mut out = String::new();
    if let Some(scheme) = parsed.scheme {
        out.push_str(scheme);
        out.push_str("://");
    }
    let mut components: Vec<&str> = Vec::new();
    components.extend(parsed.host);
    components.extend(parsed.namespace.iter().copied());
    components.push(parsed.model);
    out.push_str(&components.join("/"));
    if let Some(tag) = parsed.tag {
        out.push(':');
        out.push_str(tag);
    }
    if let Some(suffix) = parsed.suffix() {
        out.push('@');
        out.push_str(suffix);
    }
    out
}

/// Panics unless every field of a successful parse holds its own grammar:
/// name parts (model, tag, namespace components, host name) against the
/// per-part byte allowlist, the host port against the 1-5 digit rule, the
/// digest against the `<algo>:<hex>` shape, and the scheme against
/// [`REGISTRY_SCHEMES`]. Shared oracle for the fuzz target and the unit
/// tests below.
///
/// Deliberately independent of `check_part` / `check_host` /
/// `check_digest`: a regression in those functions is exactly what this
/// oracle must catch, so their rules are restated here byte by byte
/// (following the deliberate-copy philosophy the rejoin test documents).
/// Only the two one-line predicates [`is_part_first_byte`] and
/// [`is_part_byte`] are reused; everything else is inlined.
#[cfg(any(test, feature = "fuzzing"))]
fn assert_parsed_ref_grammar(parsed: &ParsedRef<'_>, reference: &str) {
    // First byte [A-Za-z0-9_], rest [A-Za-z0-9_.-] ('.' only when
    // allow_dot), non-empty, at most max_len bytes. ':' is outside the
    // allowlist, so no name part can carry one.
    let assert_name_part = |kind: &str, part: &str, allow_dot: bool, max_len: usize| {
        assert_ne!(part, "..", "{reference:?} parsed with a \"..\" {kind}");
        assert!(!part.is_empty(), "{reference:?} parsed an empty {kind}");
        assert!(
            part.len() <= max_len,
            "{reference:?} parsed an over-length {kind}: {part:?}"
        );
        let bytes = part.as_bytes();
        assert!(
            is_part_first_byte(bytes[0]),
            "{reference:?} parsed a {kind} with an invalid first byte: {part:?}"
        );
        for &b in &bytes[1..] {
            assert!(
                is_part_byte(b) && (allow_dot || b != b'.'),
                "{reference:?} parsed a {kind} with a byte outside its allowlist: {part:?}"
            );
        }
    };

    if let Some(scheme) = parsed.scheme {
        assert!(
            REGISTRY_SCHEMES.contains(&scheme),
            "{reference:?} parsed with an unknown scheme: {scheme:?}"
        );
    }
    if let Some(host) = parsed.host {
        assert!(
            host.len() <= MAX_HOST_LEN,
            "{reference:?} parsed an over-length host: {host:?}"
        );
        // At most one ':', splitting name and port.
        let (name, port) = match host.split_once(':') {
            Some((name, port)) => (name, Some(port)),
            None => (host, None),
        };
        assert_name_part("host name", name, true, MAX_HOST_LEN);
        if let Some(port) = port {
            assert!(
                !port.is_empty() && port.len() <= 5 && port.bytes().all(|b| b.is_ascii_digit()),
                "{reference:?} parsed a host port that is not 1-5 digits: {host:?}"
            );
        }
    }
    for ns in &parsed.namespace {
        assert_name_part("namespace component", ns, false, MAX_PART_LEN);
    }
    assert_name_part("model", parsed.model, true, MAX_PART_LEN);
    if let Some(tag) = parsed.tag {
        assert_name_part("tag", tag, true, MAX_PART_LEN);
    }
    if let Some(revision) = parsed.revision {
        assert!(
            parsed.digest.is_none(),
            "{reference:?} parsed both a digest and a revision"
        );
        assert_name_part("revision", revision, true, MAX_PART_LEN);
        assert!(
            !revision.contains("..") && !revision.ends_with('.'),
            "{reference:?} parsed a malformed revision: {revision:?}"
        );
    }
    if let Some(digest) = parsed.digest {
        assert_ne!(digest, "..", "{reference:?} parsed with a \"..\" digest");
        assert!(
            digest.len() <= MAX_PART_LEN,
            "{reference:?} parsed an over-length digest: {digest:?}"
        );
        let Some((algo, hex)) = digest.split_once(':') else {
            panic!("{reference:?} parsed a digest without an algo separator: {digest:?}");
        };
        assert!(
            !algo.is_empty()
                && algo
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
            "{reference:?} parsed a digest algorithm that is not [a-z0-9]+: {digest:?}"
        );
        // No per-algorithm hex-length rule: the parser accepts short
        // payloads ("docker.io/ai/gemma4@sha256:abc" is pinned valid), so
        // asserting sha256=64 / sha512=128 would false-positive on
        // accepted parses. The hexdigit check still catches e.g.
        // "sha256:.." ('.' is not a hexdigit).
        assert!(
            !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()),
            "{reference:?} parsed a digest with a non-hex value: {digest:?}"
        );
    }
}

/// Fuzz-target entry point (see `fuzz/fuzz_targets/parse_registry_ref.rs`).
/// Feature-gated so it is absent from every normal build; the `fuzzing`
/// feature only widens visibility, it does not change parsing behavior.
/// Panics whenever a successful parse violates a field's own grammar (see
/// [`assert_parsed_ref_grammar`]): a ".." or over-length part, a byte
/// outside a name part's allowlist, a malformed host port, a non-`algo:hex`
/// digest, or an unknown scheme. The unit tests pin the same oracle against
/// fixed inputs and the seed corpus. Kept here rather than exporting
/// [`ParsedRef`] so the fuzz crate only calls one function and gets a panic
/// (or not) back.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub fn fuzz_check_parse_registry_ref(reference: &str) {
    if let Ok(parsed) = parse_registry_ref(reference) {
        assert_parsed_ref_grammar(&parsed, reference);
    }
}

/// Fuzz-target entry point (see `fuzz/fuzz_targets/validate_reference.rs`).
/// Checks that [`validate_reference`]'s branch (c), everything that is
/// neither an absolute path nor a [`PASSTHROUGH_SCHEMES`] URI, can never
/// drift from [`parse_registry_ref`], since branch (c) is defined as calling
/// it: if `validate_reference(reference)` accepts, `parse_registry_ref`
/// must accept too, and the parse it produces must hold
/// [`assert_parsed_ref_grammar`]. Branches (a) and (b) are exempt from this
/// cross-check (they never call `parse_registry_ref`), so this only asserts
/// they do not panic.
///
/// Reuses `assert_parsed_ref_grammar` directly instead of re-deriving its
/// checks here, unlike this file's usual deliberate-copy philosophy (see
/// the rejoin test and `assert_parsed_ref_grammar`'s own doc comment). That
/// philosophy guards against a bug shared between an implementation and its
/// own oracle. This oracle instead checks agreement between two different
/// functions, so there is no shared-bug risk from reuse here: a regression
/// in the grammar `assert_parsed_ref_grammar` enforces is already caught by
/// its own test coverage, not by this cross-check.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub fn fuzz_check_validate_reference(reference: &str) {
    if reference.starts_with('/')
        || PASSTHROUGH_SCHEMES.iter().any(|s| reference.starts_with(s))
        || crate::sources::torrent::is_ref(reference)
        || crate::sources::torrent::is_metainfo_path(reference)
    {
        let _ = validate_reference(reference);
        return;
    }
    if validate_reference(reference).is_ok() {
        match parse_registry_ref(reference) {
            Ok(parsed) => assert_parsed_ref_grammar(&parsed, reference),
            Err(e) => panic!(
                "{reference:?}: validate_reference() accepted but parse_registry_ref() \
                 rejected it: {e}"
            ),
        }
    }
}

/// Fuzz-target entry point (see `fuzz/fuzz_targets/resolve.rs`): panics if
/// [`resolve`] and [`validate_reference`] disagree on validity.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub fn fuzz_check_resolve(reference: &str) {
    let resolved = resolve(reference);
    let validated = validate_reference(reference);
    assert_eq!(
        resolved.is_ok(),
        validated.is_ok(),
        "{reference:?}: resolve() and validate_reference() disagree: \
         resolve={resolved:?}, validate_reference={validated:?}"
    );
}

/// Rejects a raw user-supplied model reference that can never resolve to a
/// real source, before any resolution or network I/O runs.
///
/// Validation branches by the same categories [`resolve_inner`] resolves
/// by, so the two cannot drift:
///   (a) local absolute path ("/..."): checked only for blank and control
///       chars; it is forwarded verbatim to the local-directory importer,
///       so the registry grammar does not apply.
///   (b) passthrough object-store URI ([`PASSTHROUGH_SCHEMES`]): the
///       remainder is an opaque object key, so only a non-empty remainder
///       and no control chars are required.
///   (b2) BitTorrent (`magnet:`, `torrent://`, an https `.torrent` URL):
///       checked by [`crate::sources::torrent::reference`].
///   (c) everything else (bare names, owner/repo, host/owner/repo, and the
///       hf/huggingface/ms/modelscope schemes): parsed into host /
///       namespace / model / tag / digest by [`parse_registry_ref`], each
///       part checked against a byte allowlist with length bounds, so
///       malformed input fails by construction rather than by enumerating
///       bad shapes.
pub fn validate_reference(reference: &str) -> Result<(), InvalidReference> {
    validate_reference_parsed(reference).map(|_| ())
}

/// The body of [`validate_reference`], also returning the [`ParsedRef`] of
/// branch (c) so [`resolve`] need not parse again. `None` for the
/// absolute-path and passthrough-scheme branches.
fn validate_reference_parsed(reference: &str) -> Result<Option<ParsedRef<'_>>, InvalidReference> {
    let reject = |detail: &str| {
        Err(InvalidReference(format!(
            "invalid model reference {reference:?}: {detail}"
        )))
    };

    if reference.trim().is_empty() {
        return reject("empty");
    }

    // (a) Absolute paths go to the local-directory importer. A space is not a
    // control character, so a path like /models/My Model/x.gguf stays valid.
    // Also a Windows path to a `.torrent` file, which the BitTorrent source takes.
    if reference.starts_with('/') || crate::sources::torrent::is_metainfo_path(reference) {
        if reference.chars().any(|c| c.is_ascii_control()) {
            return reject("contains a control character");
        }
        return Ok(None);
    }

    // (b) Object-store passthrough URIs carry an opaque key after the bucket,
    // so a trailing slash or other registry-illegal character is legitimate.
    for scheme in PASSTHROUGH_SCHEMES {
        if let Some(rest) = reference.strip_prefix(scheme) {
            if rest.is_empty() {
                return reject(&format!("empty reference after {scheme:?} scheme"));
            }
            if reference.chars().any(|c| c.is_ascii_control()) {
                return reject("contains a control character");
            }
            return Ok(None);
        }
    }

    // (b2) BitTorrent. Never echoed whole: a magnet link may carry a tracker
    // URL with a passkey.
    if crate::sources::torrent::is_ref(reference) {
        return match crate::sources::torrent::reference::validate(reference) {
            Ok(()) => Ok(None),
            Err(e) => Err(InvalidReference(format!(
                "invalid model reference {:?}: {e}",
                crate::sources::torrent::reference::display(reference)
            ))),
        };
    }
    if crate::sources::torrent::reference::is_http_torrent(reference) {
        return Err(InvalidReference(format!(
            "invalid model reference {:?}: a .torrent file is fetched over https only, not http",
            crate::sources::torrent::reference::display(reference)
        )));
    }

    // (c) Registry/HF references: parse-by-construction.
    parse_registry_ref(reference).map(Some)
}

/// The one place a user-typed model reference becomes the reference that is
/// stored, pulled and served. Every command and API handler uses it.
///
/// Passed through as is: `ngc://`, `s3://`, `gs://`, absolute paths, and an
/// https `.torrent` URL. A `magnet:` link becomes `torrent://<hash>/<name>`.
/// `hf://` is Hugging Face, `ms://` ModelScope. Everything else, in order:
///   1. `[aliases]` entry (or an [`OLLAMA_NAMES`] entry for a bare name)
///   2. explicit registry host: as is
///   3. no slash (`gemma4`, `qwen3.5:0.8b`): `docker.io/ai/<ref>`
///   4. one slash (`owner/repo`, `ai/x`): `hf.co/<ref>`
///
/// So `ai/qwen3.5:0.8b` is the Hugging Face owner `ai`; write `qwen3.5:0.8b`.
pub fn resolve(reference: &str) -> Result<String, InvalidReference> {
    let parsed = validate_reference_parsed(reference)?;
    Ok(resolve_inner(reference, parsed, aliases()))
}

/// Whether `reference` is a registry or Hugging Face name, not a path or an
/// `s3://`, `gs://`, `ngc://` or ModelScope reference.
#[cfg(feature = "daemon")]
pub(crate) fn is_registry_or_hf_ref(reference: &str) -> bool {
    parse_registry_ref(reference)
        .is_ok_and(|r| matches!(r.scheme, None | Some("hf" | "huggingface")))
}

/// Docker's curated model namespace, where a bare name is looked up.
const DOCKER_AI_PREFIX: &str = "docker.io/ai/";
const HF_AI_PREFIX: &str = "hf.co/ai/";

/// The `<name>` of `<prefix><name>`, only if it is a single path component.
fn direct_child<'a>(resolved: &'a str, prefix: &str) -> Option<&'a str> {
    resolved
        .strip_prefix(prefix)
        .filter(|name| !name.is_empty() && !name.contains('/'))
}

/// `resolved` as a user would type it: without `docker.io/ai/`, if the
/// shorter name resolves back to `resolved`; otherwise unchanged.
pub fn display_name(resolved: &str) -> &str {
    match direct_child(resolved, DOCKER_AI_PREFIX) {
        Some(name) if resolve(name).is_ok_and(|back| back == resolved) => name,
        _ => resolved,
    }
}

/// Prefix of [`not_found_message`], so a caller can tell it from a raw error.
pub const NOT_FOUND_PREFIX: &str = "model not found: ";

/// The "no such model" message for a `resolved` reference that [`resolve`]
/// defaulted to `docker.io/ai/<name>` or `hf.co/ai/<name>`, with the spelling
/// the user likely meant. `None` for any other reference.
pub fn not_found_message(resolved: &str) -> Option<String> {
    if direct_child(resolved, DOCKER_AI_PREFIX).is_some() {
        return Some(format!(
            "{NOT_FOUND_PREFIX}{resolved} (a bare name is looked up in docker.io/ai; \
             use owner/repo for Hugging Face)"
        ));
    }
    let name = direct_child(resolved, HF_AI_PREFIX)?;
    Some(format!(
        "{NOT_FOUND_PREFIX}{resolved} ('ai/{name}' is a Hugging Face reference; \
         for Docker's curated model write '{name}')"
    ))
}

/// `err` as [`not_found_message`] where the source said `resolved` does not
/// exist, else untouched.
pub fn explain_missing(resolved: &str, err: anyhow::Error) -> anyhow::Error {
    match not_found_message(resolved) {
        Some(message) if crate::storage::oci::is_source_not_found(&err) => {
            crate::storage::oci::source_not_found(anyhow::anyhow!("{message}"))
        }
        _ => err,
    }
}

/// [`resolve`] without validation. `parsed` comes from
/// [`validate_reference_parsed`]; `aliases` is injected for tests.
fn resolve_inner(
    reference: &str,
    parsed: Option<ParsedRef<'_>>,
    aliases: &HashMap<String, String>,
) -> String {
    // The daemon looks a pulled model up under the string this returns, so
    // it is the canonical form stored (no credentials).
    if let Ok(Some(canonical)) = crate::sources::torrent::reference::normalize(reference) {
        return canonical;
    }
    if crate::sources::torrent::is_ref(reference) {
        return reference.to_owned();
    }
    // URI schemes that bypass alias lookup and the namespace defaults.
    for passthrough in PASSTHROUGH_SCHEMES {
        if reference.starts_with(passthrough) {
            return reference.to_owned();
        }
    }
    if reference.starts_with('/') || crate::sources::torrent::is_metainfo_path(reference) {
        return reference.to_owned();
    }

    // hf:// is Hugging Face even without a slash.
    let (reference, explicit_hf) = if let Some(r) = reference
        .strip_prefix("hf://")
        .or_else(|| reference.strip_prefix("huggingface://"))
    {
        (r, true)
    } else if let Some(r) = reference.strip_prefix("modelscope://") {
        return format!("ms://{r}");
    } else if reference.starts_with("ms://") {
        return reference.to_owned();
    } else {
        (reference, false)
    };

    if let Some(mapped) = alias_for(aliases, reference) {
        return mapped.to_string();
    }
    if parsed.is_some_and(|p| p.host.is_some()) {
        return reference.to_owned();
    }
    if !explicit_hf && is_bare(reference) {
        return match ollama_name(reference) {
            Some(target) => target.to_string(),
            None => format!("{DOCKER_AI_PREFIX}{reference}"),
        };
    }
    format!("hf.co/{reference}")
}

/// `reference`, when it is nothing but a model's name (`gemma4`) and
/// `[aliases]` does not say where it goes. A tag, `latest` too, asks for a
/// stored model.
#[cfg(feature = "daemon")]
pub(crate) fn plain_name(reference: &str) -> Option<&str> {
    plain_name_with(reference, aliases())
}

/// [`plain_name`] with `aliases` injected for tests.
#[cfg(feature = "daemon")]
fn plain_name_with<'a>(reference: &'a str, aliases: &HashMap<String, String>) -> Option<&'a str> {
    (!reference.contains(['/', ':', '@'])
        && alias_for(aliases, reference).is_none()
        && validate_reference(reference).is_ok())
    .then_some(reference)
}

/// Whether `reference` has no "/". Dots are not checked: "3.5" in
/// "qwen3.5:0.8B" is part of the name, not a host.
fn is_bare(reference: &str) -> bool {
    !reference.contains('/')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "daemon")]
    #[test]
    fn a_plain_name_has_no_registry_tag_or_alias() {
        let aliases = HashMap::from([("mine".to_string(), "hf.co/me/mine".to_string())]);
        for (reference, name) in [
            ("glm-5.3", Some("glm-5.3")),
            ("glm-5.3:latest", None),
            ("glm-5.3:q4", None),
            ("zai-org/glm-5.3", None),
            ("docker.io/ai/glm-5.3", None),
            ("mine", None),
            ("", None),
        ] {
            assert_eq!(plain_name_with(reference, &aliases), name, "{reference}");
        }
    }

    #[test]
    fn validate_reference_accepts_valid_shapes() {
        for r in [
            "gemma4",
            "qwen3.5:0.8B",
            "unsloth/Qwen3.5-0.8B-GGUF",
            "hf.co/foo/bar",
            "localhost:5000/foo/bar:tag",
            "docker.io/ai/gemma4@sha256:abc",
            "hf://owner/repo",
            "ms://x",
            "ngc://x",
            "s3://b/k",
            "gs://b/k",
            // Passthrough object-store keys are opaque: a trailing slash and
            // deeper key paths are legitimate, unlike registry/HF forms.
            "s3://bucket/models/qwen/",
            "gs://bucket/a/b/",
            "ngc://org/team/model",
            "/abs/path/model.gguf",
            "/models/My Model/x.gguf",
            "hf.co/owner/repo@main",
            "owner/repo@7ae557604adf67be50417f59c2c2f167def9a775",
            "hf.co/owner/repo:Q4_K_M@v1.0",
            "huggingface://owner/repo:Q4_K_M@main",
            "hf.co/owner/repo@sha256:abc",
        ] {
            assert!(validate_reference(r).is_ok(), "{r:?} should be accepted");
        }
    }

    #[test]
    fn validate_reference_rejects_a_revision_where_none_can_apply() {
        for r in [
            // Only a digest follows an "@" off Hugging Face.
            "gemma4@main",
            "registry.example.com/org/model:tag@main",
            "ms://owner/repo@main",
            "hf.co/owner/repo@refs/pr/1",
            "hf.co/owner/repo@a..b",
            "hf.co/owner/repo@.hidden",
            "hf.co/owner/repo@",
            "hf.co/owner/repo@main:Q4_K_M",
            "hf.co/owner/repo@a@b",
            "hf.co/owner/repo@sha256:xyz",
        ] {
            assert!(validate_reference(r).is_err(), "{r:?} should be rejected");
        }
        assert!(validate_reference(&format!("hf.co/owner/repo@{}", "a".repeat(129))).is_err());
        assert!(validate_reference(&format!("hf.co/owner/repo@{}", "a".repeat(128))).is_ok());
    }

    #[test]
    fn validate_reference_rejects_bad_shapes() {
        for r in [
            "",
            "   ",
            "oci://",
            "http://x",
            "hf://",
            "a\tb",
            "/abs/pa\tth",
            "s3://",
            "s3://bucket/k\tey",
            "../../../etc/passwd",
            "a/../b",
            "docker.io/ai/%2e%2e",
            "hf:///foo",
            "ms:///x",
            "hf.co//foo",
            "owner//repo",
            "trailing/slash/",
            "hf.co/owner/repo?expand[]=siblings",
            "hf.co/owner/repo#frag",
            // Newly rejected by the per-part parser; pinned so a grammar
            // relaxation cannot silently re-accept them.
            "a b",
            "model:",
            "m:t:x",
            "a@b/c",
            "m@sha256:abc:tag",
        ] {
            assert!(validate_reference(r).is_err(), "{r:?} should be rejected");
        }
    }

    #[test]
    fn validate_reference_rejects_over_length_parts() {
        // Host over 350 bytes.
        assert!(validate_reference(&format!("{}.com/ns/model", "a".repeat(350))).is_err());
        // Host at the bound stays valid ("a"*346 + ".com" = 350 bytes).
        assert!(validate_reference(&format!("{}.com/ns/model", "a".repeat(346))).is_ok());
        // Model over 128 bytes; at the bound stays valid.
        assert!(validate_reference(&"a".repeat(129)).is_err());
        assert!(validate_reference(&"a".repeat(128)).is_ok());
        // Tag and namespace component over 128 bytes.
        assert!(validate_reference(&format!("model:{}", "t".repeat(129))).is_err());
        assert!(validate_reference(&format!("hf.co/{}/model", "n".repeat(129))).is_err());
    }

    /// Real repos exceed 80 bytes in the model part: 4 of the top 500 GGUF
    /// repos on HuggingFace by downloads do, including these two. They are
    /// why [`MAX_PART_LEN`] is 128 rather than 80.
    #[test]
    fn validate_reference_accepts_long_real_model_names() {
        for r in [
            "hf.co/DavidAU/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking-NEO-CODE-Di-IMatrix-MAX-GGUF",
            "hf.co/mradermacher/Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning-i1-GGUF",
        ] {
            assert!(validate_reference(r).is_ok(), "{r:?} should be accepted");
        }
    }

    #[test]
    fn validate_reference_rejects_dotted_namespace_components() {
        // '.' belongs in hosts, models, and tags, not namespace components.
        assert!(validate_reference("hf.co/own.er/repo").is_err());
        assert!(validate_reference("docker.io/a.i/gemma4").is_err());
        // A dotted model and a dotted tag stay valid.
        assert!(validate_reference("hf.co/owner/re.po").is_ok());
        assert!(validate_reference("qwen3.5:0.8B").is_ok());
    }

    #[test]
    fn validate_reference_rejects_malformed_digests() {
        for r in [
            "docker.io/ai/gemma4@sha256",
            "docker.io/ai/gemma4@sha256:",
            "docker.io/ai/gemma4@:abc",
            "docker.io/ai/gemma4@sha256:xyz-nonhex",
            "docker.io/ai/gemma4@SHA256:abc",
            "docker.io/ai/gemma4@",
        ] {
            assert!(validate_reference(r).is_err(), "{r:?} should be rejected");
        }
        // Uppercase hex and a tag before the digest stay valid.
        assert!(validate_reference("docker.io/ai/gemma4@sha256:ABCDEF").is_ok());
        assert!(validate_reference("docker.io/ai/gemma4:tag@sha256:abc").is_ok());
    }

    #[test]
    fn validate_reference_applies_the_port_rule() {
        assert!(validate_reference("localhost:5000/x").is_ok());
        assert!(validate_reference("host.example:99999/x").is_ok());
        // Six digits, empty, and non-numeric ports are rejected.
        assert!(validate_reference("host.example:999999/x").is_err());
        assert!(validate_reference("localhost:/x").is_err());
        assert!(validate_reference("host.example:8o80/x").is_err());
    }

    /// For every valid reference, splitting into parts and rejoining them
    /// must reproduce the input byte for byte: the parser loses nothing.
    #[test]
    fn parse_registry_ref_parts_rejoin_to_the_input() {
        for r in [
            "gemma4",
            "qwen3.5:0.8B",
            "unsloth/Qwen3.5-0.8B-GGUF",
            "hf.co/foo/bar",
            "localhost:5000/foo/bar:tag",
            "docker.io/ai/gemma4@sha256:abc",
            "docker.io/ai/gemma4:tag@sha256:ABCDEF",
            "hf://owner/repo",
            "huggingface://owner/repo",
            "hf://hf.co/owner/repo",
            "ms://owner/repo",
            "modelscope://owner/repo",
            "example.com:5000/ns/model:tag",
            "localhost/ns/model",
            "hf.co/owner/repo:Q4_K_M@main",
            "hf://owner/repo@v1.0",
        ] {
            let parsed = parse_registry_ref(r).unwrap_or_else(|e| panic!("{e}"));
            // Deliberate copy of rejoin(): an independent oracle, so a bug
            // in rejoin() itself cannot self-confirm through the
            // debug_assert. Update both when the grammar grows a field.
            let mut rejoined = String::new();
            if let Some(scheme) = parsed.scheme {
                rejoined.push_str(scheme);
                rejoined.push_str("://");
            }
            let mut components: Vec<&str> = Vec::new();
            components.extend(parsed.host);
            components.extend(&parsed.namespace);
            components.push(parsed.model);
            rejoined.push_str(&components.join("/"));
            if let Some(tag) = parsed.tag {
                rejoined.push(':');
                rejoined.push_str(tag);
            }
            if let Some(suffix) = parsed.suffix() {
                rejoined.push('@');
                rejoined.push_str(suffix);
            }
            assert_eq!(rejoined, r);
        }
    }

    /// Fuzz-shaped invariant: every input that parses successfully must
    /// decompose into fields that hold their own grammar (the shared
    /// [`assert_parsed_ref_grammar`] oracle). Nasty inputs must either fail
    /// to parse or pass the per-field checks.
    #[test]
    fn parse_registry_ref_holds_the_part_invariants() {
        let long = "a".repeat(400);
        let nasty = [
            "../../../etc/passwd".to_owned(),
            "a/../b".to_owned(),
            "hf.co/../x".to_owned(),
            "hf://../x".to_owned(),
            "%2e%2e/x".to_owned(),
            "a?b".to_owned(),
            "a#b".to_owned(),
            "a b".to_owned(),
            "a\tb".to_owned(),
            "a\0b".to_owned(),
            ":/x".to_owned(),
            "://x".to_owned(),
            "x@sha256:..".to_owned(),
            "x:..".to_owned(),
            long.clone(),
            format!("{long}/m"),
            format!("{long}.com/m"),
            format!("m:{long}"),
            format!("m@sha256:{long}"),
            format!("hf.co/{long}/m"),
            "hf.co/owner/repo".to_owned(),
            "qwen3.5:0.8B".to_owned(),
        ];
        for r in &nasty {
            let Ok(parsed) = parse_registry_ref(r) else {
                continue;
            };
            assert_parsed_ref_grammar(&parsed, r);
        }
    }

    /// Sanity-runs the fuzz-harness logic against the checked-in seed
    /// corpus on every `cargo test`, so a seeded regression (e.g. the
    /// digest-dotdot seed) fails here even when no fuzzer runs.
    #[test]
    fn parse_registry_ref_oracle_holds_on_the_seed_corpus() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus/parse_registry_ref");
        let mut seeds = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read the seed corpus directory") {
            let path = entry.expect("read a corpus directory entry").path();
            let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
            seeds += 1;
            // Mirror the fuzz target byte for byte: skip non-UTF-8 input
            // (the nul-byte seed is valid UTF-8 and goes through), ignore
            // parse errors, run the oracle on every successful parse.
            let Ok(s) = std::str::from_utf8(&data) else {
                continue;
            };
            if let Ok(parsed) = parse_registry_ref(s) {
                assert_parsed_ref_grammar(&parsed, s);
            }
        }
        // A wrong path must fail loudly, not pass over zero files.
        assert!(seeds > 0, "seed corpus at {dir:?} is empty");
    }

    /// Sanity-runs the `fuzz_check_validate_reference` oracle against the
    /// checked-in seed corpus on every `cargo test`. Mirrors the fuzz
    /// target's logic inline (rather than calling the feature-gated
    /// `fuzz_check_validate_reference` itself) so this runs in a plain
    /// `cargo test --lib`, with no `fuzzing` feature required.
    #[test]
    fn validate_reference_oracle_holds_on_the_seed_corpus() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus/validate_reference");
        let mut seeds = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read the seed corpus directory") {
            let path = entry.expect("read a corpus directory entry").path();
            let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
            seeds += 1;
            let Ok(s) = std::str::from_utf8(&data) else {
                continue;
            };
            if s.starts_with('/')
                || PASSTHROUGH_SCHEMES.iter().any(|p| s.starts_with(p))
                || crate::sources::torrent::is_ref(s)
                || crate::sources::torrent::is_metainfo_path(s)
            {
                // Same no-panic check the fuzz wrapper applies to these
                // early-return seeds; the grammar oracle below does not apply.
                let _ = validate_reference(s);
                continue;
            }
            if validate_reference(s).is_ok() {
                let parsed = parse_registry_ref(s).unwrap_or_else(|e| {
                    panic!("{s:?}: validate_reference() accepted but parse_registry_ref() rejected it: {e}")
                });
                assert_parsed_ref_grammar(&parsed, s);
            }
        }
        assert!(seeds > 0, "seed corpus at {dir:?} is empty");
    }

    /// Replays the `fuzz_check_resolve` oracle on the seed corpus.
    #[test]
    fn resolve_oracle_holds_on_the_seed_corpus() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/corpus/resolve");
        let mut seeds = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read the seed corpus directory") {
            let path = entry.expect("read a corpus directory entry").path();
            let data = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
            seeds += 1;
            let Ok(s) = std::str::from_utf8(&data) else {
                continue;
            };
            assert_eq!(
                resolve(s).is_ok(),
                validate_reference(s).is_ok(),
                "{s:?}: resolve() and validate_reference() disagree"
            );
        }
        assert!(seeds > 0, "seed corpus at {dir:?} is empty");
    }

    #[test]
    fn resolve_maps_the_ollama_embedding_names() {
        for (name, target) in [
            ("nomic-embed-text", "docker.io/ai/nomic-embed-text-v1.5"),
            (
                "nomic-embed-text:latest",
                "docker.io/ai/nomic-embed-text-v1.5",
            ),
            ("bge-m3", "hf.co/ggml-org/bge-m3-Q8_0-GGUF"),
            ("bge-m3:latest", "hf.co/ggml-org/bge-m3-Q8_0-GGUF"),
            // Anything else keeps the `ai/` default.
            (
                "nomic-embed-text:v1.5",
                "docker.io/ai/nomic-embed-text:v1.5",
            ),
            ("bge-m3-large", "docker.io/ai/bge-m3-large"),
        ] {
            assert_eq!(resolve(name).unwrap(), target, "{name}");
        }
    }

    #[test]
    fn a_configured_alias_answers_name_latest_too_and_exact_entries_win() {
        let aliases = HashMap::from([
            ("bge-m3".to_string(), "hf.co/acme/custom".to_string()),
            ("gemma4:latest".to_string(), "hf.co/acme/pinned".to_string()),
            ("gemma4".to_string(), "hf.co/acme/floating".to_string()),
        ]);
        for (reference, target) in [
            ("bge-m3", Some("hf.co/acme/custom")),
            ("bge-m3:latest", Some("hf.co/acme/custom")),
            ("gemma4", Some("hf.co/acme/floating")),
            ("gemma4:latest", Some("hf.co/acme/pinned")),
            ("bge-m3:v2", None),
            ("other", None),
        ] {
            assert_eq!(alias_for(&aliases, reference), target, "{reference}");
        }
    }

    fn resolve_with(reference: &str, aliases: &HashMap<String, String>) -> String {
        let parsed = validate_reference_parsed(reference).unwrap();
        resolve_inner(reference, parsed, aliases)
    }

    #[test]
    fn resolve_follows_one_rule_for_every_shape_of_reference() {
        let aliases = HashMap::from([
            ("mymodel".to_string(), "hf.co/acme/custom".to_string()),
            (
                "team/pinned".to_string(),
                "registry.example.com/team/pinned:1".to_string(),
            ),
            ("pinned".to_string(), "hf.co/acme/custom@abc123".to_string()),
        ]);
        for (reference, want) in [
            // No slash: docker.io/ai/<ref>.
            ("gemma4", "docker.io/ai/gemma4"),
            ("gemma4:latest", "docker.io/ai/gemma4:latest"),
            ("gemma4:e4b", "docker.io/ai/gemma4:e4b"),
            ("qwen3.5", "docker.io/ai/qwen3.5"),
            ("qwen3.5:0.8b", "docker.io/ai/qwen3.5:0.8b"),
            ("qwen3.5:0.8B", "docker.io/ai/qwen3.5:0.8B"),
            ("nomic-embed-text", "docker.io/ai/nomic-embed-text-v1.5"),
            (
                "nomic-embed-text:latest",
                "docker.io/ai/nomic-embed-text-v1.5",
            ),
            ("bge-m3", "hf.co/ggml-org/bge-m3-Q8_0-GGUF"),
            // One slash, no host: Hugging Face, `ai/` included.
            (
                "unsloth/Qwen4-35B-A3B-GGUF",
                "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
            ),
            (
                "unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M",
                "hf.co/unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M",
            ),
            ("ai/qwen3.5:0.8b", "hf.co/ai/qwen3.5:0.8b"),
            ("a/b/c", "hf.co/a/b/c"),
            // Explicit host: as is.
            ("hf.co/foo/bar", "hf.co/foo/bar"),
            ("docker.io/ai/gemma4", "docker.io/ai/gemma4"),
            ("docker.io/ai/gemma4:latest", "docker.io/ai/gemma4:latest"),
            ("localhost:5000/foo/bar:tag", "localhost:5000/foo/bar:tag"),
            ("example.com/ns/model", "example.com/ns/model"),
            // URI schemes.
            (
                "hf://unsloth/Qwen4-35B-A3B-GGUF",
                "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
            ),
            ("huggingface://owner/repo", "hf.co/owner/repo"),
            ("hf://gemma4", "hf.co/gemma4"),
            // A Hugging Face revision survives resolution, and an alias may carry one.
            ("owner/repo@main", "hf.co/owner/repo@main"),
            ("owner/repo:Q4_K_M@abc123", "hf.co/owner/repo:Q4_K_M@abc123"),
            ("hf://owner/repo@abc123", "hf.co/owner/repo@abc123"),
            ("pinned", "hf.co/acme/custom@abc123"),
            ("ms://owner/repo", "ms://owner/repo"),
            ("modelscope://owner/repo", "ms://owner/repo"),
            ("ngc://org/team/model", "ngc://org/team/model"),
            ("s3://bucket/key/", "s3://bucket/key/"),
            ("gs://bucket/key", "gs://bucket/key"),
            // Absolute paths.
            ("/abs/path/model.gguf", "/abs/path/model.gguf"),
            ("/models/My Model/x.gguf", "/models/My Model/x.gguf"),
            // Aliases win over the defaults, exact and by slash.
            ("mymodel", "hf.co/acme/custom"),
            ("mymodel:latest", "hf.co/acme/custom"),
            ("team/pinned", "registry.example.com/team/pinned:1"),
        ] {
            assert_eq!(resolve_with(reference, &aliases), want, "{reference}");
        }
    }

    #[test]
    fn resolve_is_idempotent() {
        for reference in [
            "gemma4",
            "qwen3.5:0.8b",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "ai/qwen3.5:0.8b",
            "hf.co/foo/bar:tag",
            "hf.co/foo/bar:tag@abc123",
            "hf://owner/repo",
            "ms://owner/repo",
            "s3://bucket/key",
            "/abs/path",
            "nomic-embed-text",
            "bge-m3",
        ] {
            let once = resolve(reference).unwrap();
            assert_eq!(resolve(&once).unwrap(), once, "{reference}");
        }
    }

    #[test]
    fn display_name_inverts_the_bare_name_default_only() {
        for (resolved, shown) in [
            ("docker.io/ai/qwen3.5:0.8b", "qwen3.5:0.8b"),
            ("docker.io/ai/gemma4", "gemma4"),
            (
                "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
                "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
            ),
            // Shortened, these would resolve to something else.
            ("docker.io/ai/a/b", "docker.io/ai/a/b"),
            ("docker.io/other/gemma4", "docker.io/other/gemma4"),
            ("docker.io/ai/bge-m3", "docker.io/ai/bge-m3"),
            (
                "docker.io/ai/nomic-embed-text",
                "docker.io/ai/nomic-embed-text",
            ),
            (
                "docker.io/ai/nomic-embed-text-v1.5",
                "nomic-embed-text-v1.5",
            ),
        ] {
            assert_eq!(display_name(resolved), shown);
        }
        for name in ["gemma4", "qwen3.5:0.8b", "gemma4:e4b"] {
            let resolved = resolve(name).unwrap();
            assert_eq!(display_name(&resolved), name);
        }
    }

    #[test]
    fn a_miss_in_the_ai_namespace_or_the_ai_owner_says_what_was_looked_up() {
        assert_eq!(
            not_found_message("docker.io/ai/qwen4").as_deref(),
            Some(
                "model not found: docker.io/ai/qwen4 (a bare name is looked up in docker.io/ai; \
                 use owner/repo for Hugging Face)"
            )
        );
        assert_eq!(
            not_found_message("hf.co/ai/qwen3.5:0.8b").as_deref(),
            Some(
                "model not found: hf.co/ai/qwen3.5:0.8b ('ai/qwen3.5:0.8b' is a Hugging Face \
                 reference; for Docker's curated model write 'qwen3.5:0.8b')"
            )
        );
        for other in [
            "docker.io/ai/team/model",
            "hf.co/ai/team/model",
            "docker.io/ai/",
            "hf.co/unsloth/Qwen4-35B-A3B-GGUF",
            "registry.example.com/ai/x",
            "ghcr.io/ai/x",
        ] {
            assert_eq!(not_found_message(other), None, "{other}");
        }
    }

    #[test]
    fn explain_missing_rewrites_only_a_source_not_found() {
        use crate::storage::oci::{is_source_not_found, source_not_found};
        let denied = "resolve: pull access denied, repository does not exist or may require \
                      authorization: server message: insufficient_scope: authorization failed";
        // Docker Hub's anonymous answer for a nonexistent docker.io/ai repo,
        // as the shim marks it.
        let err = explain_missing(
            "docker.io/ai/qwen4",
            source_not_found(anyhow::anyhow!(denied)),
        );
        assert!(is_source_not_found(&err));
        assert_eq!(
            format!("{err:#}"),
            "model not found: docker.io/ai/qwen4 (a bare name is looked up in docker.io/ai; \
             use owner/repo for Hugging Face)"
        );
        // An authenticated denial is not marked: the original text stays.
        let err = explain_missing("docker.io/ai/qwen4", anyhow::anyhow!(denied));
        assert_eq!(format!("{err:#}"), denied);
        // Another registry keeps its own words, marked or not.
        let err = explain_missing(
            "registry.example.com/ai/qwen4",
            source_not_found(anyhow::anyhow!(denied)),
        );
        assert_eq!(format!("{err:#}"), denied);
    }

    /// Only [`resolve`] builds a default namespace; `search` prints hits that
    /// already carry their host.
    #[test]
    fn no_other_code_defaults_a_namespace_by_hand() {
        fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        rust_files(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        let mut offenders = Vec::new();
        for path in files {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if name.ends_with("tests.rs") || matches!(name.as_str(), "shortnames.rs" | "search.rs")
            {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let code = text.split("#[cfg(test)]").next().unwrap();
            for needle in [
                "\"docker.io/ai/\"",
                "format!(\"docker.io/ai/",
                "format!(\"hf.co/",
                "resolve_ollama_api",
            ] {
                if code.contains(needle) {
                    offenders.push(format!("{}: {needle}", path.display()));
                }
            }
        }
        assert!(offenders.is_empty(), "{offenders:#?}");
    }

    #[test]
    fn is_bare_rejects_only_slashes() {
        assert!(is_bare("gemma4"));
        assert!(is_bare("gemma4:e4b"));
        assert!(!is_bare("unsloth/gemma4"));
        // Dots alone (no "/") no longer disqualify bareness — see
        // resolve_requires_a_slash_to_treat_a_component_as_a_host below for
        // the corresponding fix.
        assert!(is_bare("qwen3.5"));
        assert!(is_bare("qwen3.5:0.8B"));
        assert!(!is_bare("hf.co/gemma4"));
    }

    /// Ported from ollama's types/model/name_test.go (TestParseNameParts /
    /// TestNameparseNameDefault).
    #[test]
    fn resolve_fills_in_default_registry_like_ollama_parse_name() {
        // Bare model name (ollama: "model" -> registry.ollama.ai/library/model:latest).
        assert_eq!(resolve("mistral").unwrap(), "docker.io/ai/mistral");
        assert_eq!(resolve("mistral:7b").unwrap(), "docker.io/ai/mistral:7b");
        // namespace/model (ollama: -> registry.ollama.ai/namespace/model).
        assert_eq!(resolve("namespace/model").unwrap(), "hf.co/namespace/model");
        // Fully-qualified references pass through untouched...
        assert_eq!(
            resolve("example.com/ns/model:tag").unwrap(),
            "example.com/ns/model:tag"
        );
        // ...including a host:port first component (ollama's
        // "host:port/namespace/model:tag" case) and localhost.
        assert_eq!(
            resolve("example.com:5000/ns/model:tag").unwrap(),
            "example.com:5000/ns/model:tag"
        );
        assert_eq!(resolve("localhost/ns/model").unwrap(), "localhost/ns/model");
        // A dot-free, colon-free first component is NOT a host, even in a
        // 3-component reference: the hf.co default applies. This pins the
        // on-disk store key for such references; changing the host-detection
        // rule (e.g. "3+ components always have a host") is a breaking change.
        assert_eq!(resolve("a/b/c").unwrap(), "hf.co/a/b/c");
        assert_eq!(resolve("hf://a/b/c").unwrap(), "hf.co/a/b/c");
    }

    /// Ported from ollama's types/model/name_test.go scheme cases
    /// ("scheme://host/namespace/model:tag" parses with the scheme split
    /// off): llmman likewise never treats a URI scheme as part of the
    /// reference — hf:// and huggingface:// are stripped before the normal
    /// defaulting rules run, modelscope:// is normalised to ms://, and
    /// object-store schemes pass through verbatim.
    #[test]
    fn resolve_splits_uri_schemes_like_ollama_parse_name() {
        assert_eq!(resolve("hf://owner/repo").unwrap(), "hf.co/owner/repo");
        assert_eq!(
            resolve("huggingface://owner/repo").unwrap(),
            "hf.co/owner/repo"
        );
        assert_eq!(
            resolve("hf://hf.co/owner/repo").unwrap(),
            "hf.co/owner/repo"
        );
        assert_eq!(
            resolve("modelscope://owner/repo").unwrap(),
            "ms://owner/repo"
        );
        assert_eq!(resolve("ms://owner/repo").unwrap(), "ms://owner/repo");
        assert_eq!(resolve("s3://bucket/key").unwrap(), "s3://bucket/key");
        assert_eq!(resolve("gs://bucket/key").unwrap(), "gs://bucket/key");
        assert_eq!(resolve("ngc://org/model").unwrap(), "ngc://org/model");
    }

    #[test]
    fn resolve_requires_a_slash_to_treat_a_component_as_a_host() {
        // No "/" at all: a dotted version number must not be mistaken for
        // an explicit host, so the bare-name default applies instead.
        assert_eq!(
            resolve("qwen3.5:0.8B").unwrap(),
            "docker.io/ai/qwen3.5:0.8B"
        );
        assert_eq!(resolve("qwen3.5").unwrap(), "docker.io/ai/qwen3.5");
        // With a "/", the first component is genuinely checked for a host.
        // A host-shaped first component passes through untouched.
        assert_eq!(resolve("hf.co/foo/bar").unwrap(), "hf.co/foo/bar");
        assert_eq!(resolve("localhost/foo").unwrap(), "localhost/foo");
        assert_eq!(
            resolve("unsloth/Qwen3.5-0.8B-GGUF").unwrap(),
            "hf.co/unsloth/Qwen3.5-0.8B-GGUF"
        );
    }

    #[test]
    // Regression: "localhost:PORT/..." (a local test registry) was mistaken
    // for a host-less reference, since neither the dot check nor the exact
    // "localhost" match recognized it. "resolve" then wrongly prepended
    // "hf.co/", producing "hf.co/localhost:PORT/...".
    fn resolve_recognizes_an_explicit_port_as_a_host() {
        assert_eq!(
            resolve("localhost:5000/foo/bar").unwrap(),
            "localhost:5000/foo/bar"
        );
        assert_eq!(
            resolve("registry.example.com:5000/foo").unwrap(),
            "registry.example.com:5000/foo"
        );
        assert_eq!(
            resolve("localhost:5000/foo/bar:tag").unwrap(),
            "localhost:5000/foo/bar:tag"
        );
    }

    #[test]
    fn resolve_rejects_invalid_references() {
        assert!(resolve("hf:///foo").is_err());
        assert!(resolve("hf.co//foo").is_err());
        assert!(resolve("hf.co//foo").is_err());
        assert!(resolve("ms:///x").is_err());
        // Valid references still resolve to the expected value.
        assert_eq!(resolve("hf://owner/repo").unwrap(), "hf.co/owner/repo");
        assert_eq!(resolve("gemma4").unwrap(), "docker.io/ai/gemma4");
    }

    #[test]
    fn validate_reference_rejects_malformed_scheme_prefixes() {
        // Single-slash "scheme:/" must not slip past the scheme gate and be
        // read by has_host as a host:port (regression: "http:" was probed).
        assert!(validate_reference("http:/evil.test/x").is_err());
        assert!(validate_reference("oci:/registry/ns/model").is_err());
        assert!(validate_reference("hf:/owner/repo").is_err());
        // Unknown double-slash schemes stay rejected.
        assert!(validate_reference("http://evil.test/x").is_err());
        assert!(validate_reference("oci://registry/ns/model").is_err());
        // Prefixes outside the URI scheme grammar are rejected too. There
        // is no ":/" gate: "scheme://" forms hit the unknown-scheme arm of
        // the "://" split, and single-slash "x:/..." forms parse "x:" as a
        // host whose empty port check_host rejects, so nothing
        // colon-slash-shaped reaches has_host.
        assert!(validate_reference("1a://evil.test/x").is_err());
        assert!(validate_reference("my_scheme://x").is_err());
        assert!(validate_reference("://x").is_err());
        assert!(validate_reference("1a:/evil.test/x").is_err());
        assert!(validate_reference(":/x").is_err());
        assert!(validate_reference("localhost:/foo").is_err());
        // Known scheme://, host:port, tag and digest colons stay valid.
        assert!(validate_reference("hf://owner/repo").is_ok());
        assert!(validate_reference("s3://bucket/models/qwen/").is_ok());
        assert!(validate_reference("localhost:5000/foo/bar:tag").is_ok());
        assert!(validate_reference("docker.io/ai/gemma4@sha256:abc").is_ok());
        assert!(validate_reference("qwen3.5:0.8B").is_ok());
    }
}
