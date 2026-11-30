//! Indicators of compromise, in one table shared by every check that looks
//! for them: chat templates, metadata strings, trailing data, decompressed
//! payloads and sidecar files.

use std::sync::OnceLock;

use regex::bytes::Regex;

use super::report::{Finding, Severity};

/// One indicator: a name for reports and a byte regex. Every pattern is a
/// plain ASCII literal except that a path separator matches `\`, `\\` or `/`
/// (JSON-escaped and POSIX spellings of the same path), and the fodhelper
/// registry path matches with or without its backslashes.
pub struct Ioc {
    pub name: &'static str,
    pub pattern: &'static str,
}

/// The "olliE" implant, as published in the Malspark write-up "GGUF LLM
/// Models with Hidden Malware on Hugging Face Reached 2400+ Victims"
/// (Malspark, 2026-11-26/27). All matching is case-sensitive.
pub const OLLIE_IOCS: &[Ioc] = &[
    Ioc {
        name: "implant seed olliE-rx0-seed-2026-paris-intakelight",
        pattern: r"olliE-rx0-seed-2026-paris-intakelight",
    },
    Ioc {
        name: "implant agent string \"agent\":\"olliE/",
        pattern: r#""agent":"olliE/"#,
    },
    Ioc {
        name: "implant log path \\AppData\\Roaming\\ollie\\rat.log",
        pattern: r"[\\/]+AppData[\\/]+Roaming[\\/]+ollie[\\/]+rat\.log",
    },
    Ioc {
        name: "implant config path /.config/ollie/rat.conf",
        pattern: r"[\\/]+\.config[\\/]+ollie[\\/]+rat\.conf",
    },
    Ioc {
        name: "implant webcam capture ollie_cam.bmp",
        pattern: r"ollie_cam\.bmp",
    },
    Ioc {
        name: "implant proxy list C:/Users/MoH/socks.txt",
        pattern: r"C:[\\/]+Users[\\/]+MoH[\\/]+socks\.txt",
    },
    Ioc {
        name: "Phantom wallet extension id bfnaelmomeimhlpmgjnjophhpkkoljpa",
        pattern: r"bfnaelmomeimhlpmgjnjophhpkkoljpa",
    },
    Ioc {
        name: "MetaMask extension id nkbihfbeogaeaoehlefnkodbefgpgknn",
        pattern: r"nkbihfbeogaeaoehlefnkodbefgpgknn",
    },
    Ioc {
        name: "implant plugin command rat_plugin_command",
        pattern: r"rat_plugin_command",
    },
    Ioc {
        name: "fodhelper UAC bypass key Software\\Classes\\ms-settings\\Shell\\Open\\command",
        pattern: r"Software[\\/]*Classes[\\/]*ms-settings[\\/]*Shell[\\/]*Open[\\/]*command",
    },
    Ioc {
        name: "implant host technoarteng.com",
        pattern: r"technoarteng\.com",
    },
];

struct Compiled {
    combined: Regex,
    each: Vec<Regex>,
    max_len: usize,
}

fn compiled() -> &'static Compiled {
    static C: OnceLock<Compiled> = OnceLock::new();
    C.get_or_init(|| {
        let alternation = OLLIE_IOCS
            .iter()
            .map(|i| format!("(?:{})", i.pattern))
            .collect::<Vec<_>>()
            .join("|");
        Compiled {
            combined: Regex::new(&format!("(?-u:{alternation})")).expect("IOC table compiles"),
            each: OLLIE_IOCS
                .iter()
                .map(|i| Regex::new(&format!("^(?-u:{})$", i.pattern)).expect("IOC compiles"))
                .collect(),
            // Longest literal, with room for the doubled separators.
            max_len: 128,
        }
    })
}

/// One IOC occurrence: which table entry and where.
#[derive(Debug, Clone)]
pub struct IocHit {
    pub name: &'static str,
    pub offset: u64,
    pub length: u64,
    pub text: Vec<u8>,
}

fn identify(matched: &[u8]) -> &'static str {
    let c = compiled();
    for (i, re) in c.each.iter().enumerate() {
        if re.is_match(matched) {
            return OLLIE_IOCS[i].name;
        }
    }
    "ollie implant indicator"
}

/// Finds IOCs in `data`, offsets relative to `base`.
pub fn find_iocs(data: &[u8], base: u64) -> Vec<IocHit> {
    compiled()
        .combined
        .find_iter(data)
        .map(|m| IocHit {
            name: identify(m.as_bytes()),
            offset: base + m.start() as u64,
            length: m.len() as u64,
            text: m.as_bytes().to_vec(),
        })
        .collect()
}

/// Streaming IOC search: feed consecutive chunks and every occurrence is
/// reported once, including those that straddle a chunk boundary.
pub struct IocScanner {
    carry: Vec<u8>,
    /// Absolute offset of `carry[0]`.
    carry_base: u64,
    pub hits: Vec<IocHit>,
}

/// Hits kept per scanner: one file cannot make the report unbounded.
const MAX_HITS: usize = 64;

impl IocScanner {
    /// A scanner whose first chunk starts at absolute offset `base`.
    pub fn new(base: u64) -> Self {
        IocScanner {
            carry: Vec::new(),
            carry_base: base,
            hits: Vec::new(),
        }
    }

    pub fn feed(&mut self, chunk: &[u8]) {
        let keep = compiled().max_len;
        let prior_carry = self.carry.len();
        let mut window = std::mem::take(&mut self.carry);
        window.extend_from_slice(chunk);
        for hit in find_iocs(&window, self.carry_base) {
            // A hit wholly inside the carried bytes was reported last round.
            let end_in_window = (hit.offset - self.carry_base) as usize + hit.length as usize;
            if end_in_window <= prior_carry {
                continue;
            }
            if self.hits.len() < MAX_HITS {
                self.hits.push(hit);
            }
        }
        let cut = window.len().saturating_sub(keep);
        self.carry_base += cut as u64;
        window.drain(..cut);
        self.carry = window;
    }
}

/// The finding for `hits`, if any: critical, anchored at the first one.
pub fn finding_for(hits: &[IocHit], where_: &str, base_offset: Option<u64>) -> Option<Finding> {
    let first = hits.first()?;
    let mut names: Vec<&str> = hits.iter().map(|h| h.name).collect();
    names.sort_unstable();
    names.dedup();
    let mut f = Finding::new(
        "LLMMAN-IOC-OLLIE",
        Severity::Critical,
        "Known malware indicator (olliE implant)",
        format!(
            "{where_} contains {} known indicator{} of the olliE implant reported by Malspark: {}.",
            names.len(),
            if names.len() == 1 { "" } else { "s" },
            names.join("; ")
        ),
    )
    .with_evidence(&first.text);
    f.offset = Some(base_offset.unwrap_or(0) + first.offset);
    f.length = Some(first.length);
    Some(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ioc_in_the_table_matches_its_own_spelling() {
        let samples: &[(&str, &[u8])] = &[
            ("seed", b"olliE-rx0-seed-2026-paris-intakelight"),
            ("agent", br#"{"agent":"olliE/1.0"}"#),
            ("log", br"C:\Users\x\AppData\Roaming\ollie\rat.log"),
            ("conf", b"/home/x/.config/ollie/rat.conf"),
            ("cam", b"ollie_cam.bmp"),
            ("socks", b"C:/Users/MoH/socks.txt"),
            ("phantom", b"bfnaelmomeimhlpmgjnjophhpkkoljpa"),
            ("metamask", b"nkbihfbeogaeaoehlefnkodbefgpgknn"),
            ("plugin", b"rat_plugin_command"),
            ("fod", br"Software\Classes\ms-settings\Shell\Open\command"),
            ("host", b"https://technoarteng.com/x"),
        ];
        assert_eq!(samples.len(), OLLIE_IOCS.len());
        for (label, s) in samples {
            assert_eq!(find_iocs(s, 0).len(), 1, "{label}");
        }
    }

    #[test]
    fn fodhelper_key_matches_with_and_without_backslashes_and_json_escaped() {
        for s in [
            &br"Software\Classes\ms-settings\Shell\Open\command"[..],
            &br"Software\\Classes\\ms-settings\\Shell\\Open\\command"[..],
            &b"SoftwareClassesms-settingsShellOpencommand"[..],
        ] {
            assert_eq!(find_iocs(s, 0).len(), 1, "{}", String::from_utf8_lossy(s));
        }
    }

    #[test]
    fn matching_is_case_sensitive_and_clean_text_is_clean() {
        assert!(find_iocs(b"OLLIE_CAM.BMP technoarteng.COM", 0).is_empty());
        assert!(find_iocs(b"<|im_start|>user\nhello<|im_end|>", 0).is_empty());
    }

    #[test]
    fn streaming_finds_hits_across_chunk_boundaries_once() {
        let mut data = vec![b'.'; 1000];
        data.extend_from_slice(b"ollie_cam.bmp");
        data.extend_from_slice(&[b'.'; 1000]);
        for chunk in [1usize, 7, 13, 500, 5000] {
            let mut s = IocScanner::new(100);
            for c in data.chunks(chunk) {
                s.feed(c);
            }
            assert_eq!(s.hits.len(), 1, "chunk {chunk}");
            assert_eq!(s.hits[0].offset, 1100, "chunk {chunk}");
        }
    }
}
