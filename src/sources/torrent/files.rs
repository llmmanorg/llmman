//! The file list of a torrent, checked before anything is written.
//!
//! Metainfo comes from a stranger, so every path in it is hostile until
//! proven otherwise. The BitTorrent client creates *every* file the list
//! names when a torrent starts, not only the ones llmman wants, so one
//! bad entry refuses the whole torrent. Nothing is renamed or repaired:
//! a silently renamed file would be its own surprise.

use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};

/// Most files one torrent may list.
pub(crate) const MAX_FILES: usize = 10_000;
/// Most bytes of metainfo read: a `.torrent` file, or the `info` dictionary
/// a magnet link's peers send.
pub(crate) const MAX_METAINFO_BYTES: usize = 16 * 1024 * 1024;
const MAX_COMPONENT_BYTES: usize = 255;
const MAX_PATH_BYTES: usize = 1024;
const MAX_DEPTH: usize = 32;

/// One entry of a torrent's file list.
#[derive(Clone, Debug)]
pub(crate) struct Entry {
    /// The path, one element per directory level, as the client will
    /// create it.
    pub(crate) components: Vec<String>,
    pub(crate) len: u64,
    /// A BEP 47 padding entry: it only aligns pieces and is never a file.
    pub(crate) padding: bool,
    /// A symbolic link (BEP 47 attribute `l`, or a `symlink path`).
    pub(crate) symlink: bool,
}

impl Entry {
    fn path(&self) -> String {
        self.components.join("/")
    }
}

/// What to download: the files worth packing, by their index in the list.
#[derive(Debug)]
pub(crate) struct Plan {
    /// `(index in the torrent, relative path, length)`, in list order.
    pub(crate) files: Vec<(usize, String, u64)>,
    pub(crate) bytes: u64,
}

/// A name for an error message: bounded and free of control characters.
fn shown(text: &str) -> String {
    let clean: String = text.chars().filter(|c| !c.is_control()).take(80).collect();
    format!("{clean:?}")
}

const RESERVED: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

fn check_component(part: &str) -> Result<()> {
    if part.is_empty() || part == "." || part == ".." {
        bail!("the path element {} is not a file name", shown(part));
    }
    if part.len() > MAX_COMPONENT_BYTES {
        bail!(
            "a path element is longer than {MAX_COMPONENT_BYTES} bytes: {}",
            shown(part)
        );
    }
    // `/` and `\` are separators on one platform or the other, `:` names a
    // drive or a stream on Windows, and the rest cannot be in a Windows file
    // name. A control character or U+FFFD (bytes that were not text) has no
    // single meaning as a name.
    if let Some(bad) = part
        .chars()
        .find(|c| c.is_control() || *c == '\u{fffd}' || "/\\:<>\"|?*".contains(*c))
    {
        bail!(
            "the path element {} contains {bad:?}, which is not allowed in a file name",
            shown(part)
        );
    }
    if part.ends_with('.') || part.ends_with(' ') {
        bail!(
            "the path element {} ends with a dot or a space, which Windows drops",
            shown(part)
        );
    }
    let stem = part.split('.').next().unwrap_or(part).to_ascii_lowercase();
    if RESERVED.contains(&stem.trim_end()) {
        bail!(
            "the path element {} is a reserved name on Windows",
            shown(part)
        );
    }
    Ok(())
}

/// Refuses a list that is too long, names a path that could leave the
/// download directory or cannot be written on every platform, holds a
/// symbolic link, or lists one path twice (ignoring ASCII case) or as both
/// a file and a directory.
pub(crate) fn check(entries: &[Entry]) -> Result<()> {
    if entries.is_empty() {
        bail!("the torrent lists no files");
    }
    if entries.len() > MAX_FILES {
        bail!(
            "the torrent lists {} files; llmman accepts at most {MAX_FILES}",
            entries.len()
        );
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut directories: HashSet<String> = HashSet::new();
    for entry in entries.iter().filter(|e| !e.padding) {
        if entry.symlink {
            bail!(
                "{} is a symbolic link; llmman does not accept torrents with links",
                shown(&entry.path())
            );
        }
        if entry.components.is_empty() || entry.components.len() > MAX_DEPTH {
            bail!(
                "the path {} has no elements or more than {MAX_DEPTH}",
                shown(&entry.path())
            );
        }
        for part in &entry.components {
            check_component(part)?;
        }
        let path = entry.path();
        if path.len() > MAX_PATH_BYTES {
            bail!(
                "a path is longer than {MAX_PATH_BYTES} bytes: {}",
                shown(&path)
            );
        }
        let folded = path.to_ascii_lowercase();
        if !seen.insert(folded.clone()) {
            bail!("the path {} is listed twice", shown(&path));
        }
        for (i, _) in folded.match_indices('/') {
            directories.insert(folded[..i].to_string());
        }
    }
    if let Some(clash) = seen.intersection(&directories).next() {
        bail!(
            "the path {} is listed as both a file and a directory",
            shown(clash)
        );
    }
    Ok(())
}

/// [`check`]s `entries`, then picks what to download: the files
/// [`crate::sources::packable_paths`] keeps, exactly as the other sources
/// choose theirs.
pub(crate) fn plan(entries: &[Entry]) -> Result<Plan> {
    check(entries)?;
    let paths: Vec<(usize, String)> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.padding)
        .map(|(i, e)| (i, e.path()))
        .collect();
    let packable = crate::sources::packable_paths(paths.iter().map(|(_, p)| p.as_str()));
    let lengths: HashMap<usize, u64> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (i, e.len))
        .collect();
    let files: Vec<(usize, String, u64)> = paths
        .iter()
        .filter(|(_, p)| packable.contains(p.as_str()))
        .map(|(i, p)| (*i, p.clone(), lengths[i]))
        .collect();
    if files.is_empty() {
        bail!("no model files found in the torrent");
    }
    let bytes = files
        .iter()
        .fold(0u64, |sum, (_, _, len)| sum.saturating_add(*len));
    Ok(Plan { files, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(path: &str) -> Entry {
        Entry {
            components: path.split('/').map(str::to_string).collect(),
            len: 10,
            padding: false,
            symlink: false,
        }
    }

    fn refused(paths: &[&str]) -> String {
        let entries: Vec<Entry> = paths.iter().map(|p| entry(p)).collect();
        check(&entries).unwrap_err().to_string()
    }

    #[test]
    fn a_plain_file_list_passes() {
        let entries = [
            entry("model-00001-of-00002.safetensors"),
            entry("tokenizer/tokenizer.json"),
            entry("config.json"),
        ];
        check(&entries).unwrap();
    }

    #[test]
    fn path_traversal_absolute_paths_and_drive_letters_are_refused() {
        for bad in [
            "../evil.bin",
            "a/../../evil.bin",
            "a/./b.bin",
            "a//b.bin",
            "C:/x.bin",
            "C:x.bin",
            "a\\b.bin",
            "..\\evil.bin",
            "dir/..",
            "x/file:stream",
        ] {
            let err = refused(&[bad]);
            assert!(!err.is_empty(), "{bad} must be refused");
        }
        // an absolute path arrives as an empty first element
        let absolute = Entry {
            components: vec![String::new(), "etc".into(), "passwd".into()],
            len: 1,
            padding: false,
            symlink: false,
        };
        assert!(check(&[absolute]).is_err());
    }

    #[test]
    fn windows_reserved_and_unwritable_names_are_refused() {
        for bad in [
            "CON",
            "nul.txt",
            "dir/Aux.json",
            "com1.bin",
            "LPT9",
            "trailing.",
            "trailing ",
            "q?.bin",
            "star*.bin",
            "pipe|.bin",
            "quote\".bin",
            "ctl\u{7}.bin",
            "nul\0.bin",
            "bad\u{fffd}.bin",
        ] {
            assert!(!refused(&[bad]).is_empty(), "{bad:?} must be refused");
        }
        check(&[
            entry("console.json"),
            entry("com10.bin"),
            entry("auxiliary.txt"),
        ])
        .unwrap();
    }

    #[test]
    fn symbolic_links_are_refused() {
        let mut link = entry("model.safetensors");
        link.symlink = true;
        let err = check(&[entry("config.json"), link])
            .unwrap_err()
            .to_string();
        assert!(err.contains("symbolic link"), "{err}");
    }

    #[test]
    fn padding_entries_are_not_files_and_are_not_checked() {
        let mut pad = entry(".pad/1234");
        pad.padding = true;
        check(&[entry("a.bin"), pad]).unwrap();
    }

    #[test]
    fn duplicates_ignoring_case_and_file_directory_clashes_are_refused() {
        assert!(refused(&["a.bin", "A.BIN"]).contains("twice"));
        assert!(refused(&["a", "a/b.bin"]).contains("both a file and a directory"));
    }

    #[test]
    fn bounds_on_count_depth_and_length_hold() {
        let many: Vec<Entry> = (0..=MAX_FILES)
            .map(|i| entry(&format!("f{i}.json")))
            .collect();
        assert!(check(&many).unwrap_err().to_string().contains("at most"));
        assert!(check(&[]).is_err());
        let deep = vec!["d"; MAX_DEPTH + 1].join("/");
        assert!(refused(&[&deep]).contains("more than"));
        assert!(refused(&[&"x".repeat(MAX_COMPONENT_BYTES + 1)]).contains("longer"));
        let long = vec!["d".repeat(200); 6].join("/");
        assert!(refused(&[&long]).contains("longer"));
    }

    #[test]
    fn plan_selects_what_the_other_sources_would_pack() {
        let mut pad = entry(".pad/7");
        pad.padding = true;
        let entries = [
            entry("model.safetensors"),
            pad,
            entry("config.json"),
            entry("README.md"),
            entry(".gitattributes"),
            entry("cache.db"),
            entry("stray.xml"),
        ];
        let plan = plan(&entries).unwrap();
        let names: Vec<&str> = plan.files.iter().map(|(_, p, _)| p.as_str()).collect();
        assert_eq!(names, ["model.safetensors", "config.json", "README.md"]);
        let indexes: Vec<usize> = plan.files.iter().map(|(i, _, _)| *i).collect();
        assert_eq!(indexes, [0, 2, 3]);
        assert_eq!(plan.bytes, 30);
        let only_junk = [entry("cache.db"), entry(".DS_Store")];
        assert!(super::plan(&only_junk)
            .unwrap_err()
            .to_string()
            .contains("no model files"));
    }
}
