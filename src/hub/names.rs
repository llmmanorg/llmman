//! Names that arrive from clients: repositories, tags, digests, upload ids.
//! Every path the hub builds from client input goes through these first.

/// Longest repository name the distribution spec allows.
pub const MAX_REPO_LEN: usize = 255;

fn valid_component(c: &str) -> bool {
    if c.is_empty() || !c.as_bytes()[0].is_ascii_alphanumeric() {
        return false;
    }
    let bytes = c.as_bytes();
    if !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    let is_lower = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let mut i = 0;
    while i < bytes.len() {
        if is_lower(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !is_lower(bytes[i]) {
            i += 1;
        }
        let run = &bytes[start..i];
        let ok = run == b"." || run == b"_" || run == b"__" || run.iter().all(|b| *b == b'-');
        if !ok {
            return false;
        }
    }
    true
}

/// A repository name per the distribution spec grammar.
pub fn valid_repo(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_REPO_LEN
        && encoded_len(name) <= MAX_ENCODED_LEN
        && name.split('/').all(valid_component)
}

/// The longest directory name a filesystem takes is 255 bytes.
const MAX_ENCODED_LEN: usize = 255;

/// Bytes of the directory name a repository becomes (`/` is encoded as `%2F`).
fn encoded_len(name: &str) -> usize {
    name.len() + 2 * name.matches('/').count()
}

/// A tag: `[A-Za-z0-9_][A-Za-z0-9._-]{0,127}`.
pub fn valid_tag(tag: &str) -> bool {
    let b = tag.as_bytes();
    !b.is_empty()
        && b.len() <= 128
        && (b[0].is_ascii_alphanumeric() || b[0] == b'_')
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
}

/// A reference in a manifest URL: a tag or a digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reference<'a> {
    Tag(&'a str),
    Digest(&'a str),
}

pub fn parse_reference(s: &str) -> Option<Reference<'_>> {
    if s.contains(':') {
        super::store::digest_hex(s).map(|_| Reference::Digest(s))
    } else {
        valid_tag(s).then_some(Reference::Tag(s))
    }
}

/// A 32 hex digit upload id.
pub fn valid_upload_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn new_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("os randomness");
    hex::encode(bytes)
}

/// A repo name made of one path segment per `/`, safe to use as a directory
/// path below a root (the grammar already rules out `..`, empty segments and
/// separators other than `/`; this is the check callers rely on).
pub fn repo_dir(base: &std::path::Path, repo: &str) -> Option<std::path::PathBuf> {
    valid_repo(repo).then(|| {
        let mut p = base.to_path_buf();
        // `/` is not a legal byte of a segment, but a repo "a" and "a/b" must
        // not nest: encode segments flat.
        p.push(repo.replace('/', "%2F"));
        p
    })
}

/// A relative file path of a repository (Hugging Face file names).
pub fn valid_file_path(path: &str) -> bool {
    path.len() <= 1024 && crate::sources::is_safe_relative_path(path) && !path.contains('\0')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_names_follow_the_spec_grammar() {
        for ok in [
            "a",
            "owner/model",
            "a/b/c",
            "my.org/m-1",
            "x__y",
            "a--b",
            "hf.co/o/r",
            "0/9",
        ] {
            assert!(valid_repo(ok), "{ok}");
        }
        for bad in [
            "", "/a", "a/", "a//b", "A/b", "a/../b", "..", "a/./b", "a b", "a_", "_a", "a-",
            "a._b", "a___b", "a%2Fb", "a\\b", "a:b", "a@b", "a/b/", "a\0b",
        ] {
            assert!(!valid_repo(bad), "{bad:?}");
        }
        assert!(!valid_repo(&"a".repeat(256)));
        assert!(valid_repo(&"a".repeat(255)));
        // 129 bytes, but 257 once its slashes are encoded into one directory name
        assert!(!valid_repo(&vec!["a"; 65].join("/")));
        assert!(valid_repo(&vec!["a"; 64].join("/")));
    }

    #[test]
    fn tags_and_references() {
        assert!(valid_tag("latest") && valid_tag("v1.2-rc_1") && valid_tag("_x"));
        assert!(
            !valid_tag("")
                && !valid_tag("-a")
                && !valid_tag(".a")
                && !valid_tag("a/b")
                && !valid_tag(&"a".repeat(129))
        );
        let d = format!("sha256:{}", "a".repeat(64));
        assert_eq!(parse_reference(&d), Some(Reference::Digest(&d)));
        assert_eq!(parse_reference("v1"), Some(Reference::Tag("v1")));
        assert_eq!(parse_reference("sha256:short"), None);
        assert_eq!(parse_reference("sha512:abc"), None);
    }

    #[test]
    fn upload_ids_and_file_paths_cannot_traverse() {
        assert!(valid_upload_id(&new_id()));
        for bad in [
            "../x",
            "",
            "g".repeat(32).as_str(),
            "A".repeat(32).as_str(),
            "0".repeat(31).as_str(),
        ] {
            assert!(!valid_upload_id(bad), "{bad}");
        }
        for bad in [
            "../a",
            "/etc/passwd",
            "a/../b",
            "a//b",
            "a\\b",
            "C:/x",
            "./a",
            "a/.",
        ] {
            assert!(!valid_file_path(bad), "{bad}");
        }
        assert!(valid_file_path("sub/dir/model-00001-of-00002.safetensors"));
        let base = std::path::Path::new("/data/hub/repos");
        let p = repo_dir(base, "owner/model").unwrap();
        assert_eq!(p, base.join("owner%2Fmodel"));
        assert!(repo_dir(base, "../etc").is_none());
    }
}
