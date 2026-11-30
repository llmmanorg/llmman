//! Indicators of compromise in one table, and a streaming matcher.

use std::sync::OnceLock;

use regex::bytes::Regex;

use super::report::{Finding, Severity};

/// A name and a byte regex. Path separators match 1 to 8 of `\` or `/`
/// (JSON-escaped and POSIX spellings), so every match has a bounded width.
pub struct Ioc {
    pub name: &'static str,
    pub pattern: &'static str,
}

const fn ioc(name: &'static str, pattern: &'static str) -> Ioc {
    Ioc { name, pattern }
}

/// The "olliE" implant, as published by Malspark (2026-11-26/27); case-sensitive.
#[rustfmt::skip]
pub const OLLIE_IOCS: &[Ioc] = &[
    ioc("implant seed olliE-rx0-seed-2026-paris-intakelight", r"olliE-rx0-seed-2026-paris-intakelight"),
    ioc("implant agent string \"agent\":\"olliE/", r#""agent":"olliE/"#),
    ioc("implant log path \\AppData\\Roaming\\ollie\\rat.log", r"[\\/]{1,8}AppData[\\/]{1,8}Roaming[\\/]{1,8}ollie[\\/]{1,8}rat\.log"),
    ioc("implant config path /.config/ollie/rat.conf", r"[\\/]{1,8}\.config[\\/]{1,8}ollie[\\/]{1,8}rat\.conf"),
    ioc("implant webcam capture ollie_cam.bmp", r"ollie_cam\.bmp"),
    ioc("implant proxy list C:/Users/MoH/socks.txt", r"C:[\\/]{1,8}Users[\\/]{1,8}MoH[\\/]{1,8}socks\.txt"),
    ioc("Phantom wallet extension id bfnaelmomeimhlpmgjnjophhpkkoljpa", r"bfnaelmomeimhlpmgjnjophhpkkoljpa"),
    ioc("MetaMask extension id nkbihfbeogaeaoehlefnkodbefgpgknn", r"nkbihfbeogaeaoehlefnkodbefgpgknn"),
    ioc("implant plugin command rat_plugin_command", r"rat_plugin_command"),
    ioc("fodhelper UAC bypass key Software\\Classes\\ms-settings\\Shell\\Open\\command", r"Software[\\/]{0,8}Classes[\\/]{0,8}ms-settings[\\/]{0,8}Shell[\\/]{0,8}Open[\\/]{0,8}command"),
    ioc("implant host technoarteng.com", r"technoarteng\.com"),
];

/// The widest match of `pattern` (`{a,b}` counts `b`); an unbounded repeat panics.
fn max_width(pattern: &str) -> usize {
    let (mut width, mut chars) = (0, pattern.chars().peekable());
    while let Some(c) = chars.next() {
        let mut unit = 1;
        match c {
            '\\' => {
                chars.next();
            }
            '[' => {
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            chars.next();
                        }
                        ']' => break,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        match chars.peek() {
            Some('*' | '+') => panic!("unbounded repeat in {pattern}"),
            Some('{') => {
                let rep: String = chars.by_ref().take_while(|&c| c != '}').collect();
                unit = rep
                    .rsplit([',', '{'])
                    .next()
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(1);
            }
            _ => {}
        }
        width += unit;
    }
    width
}

struct Compiled {
    combined: Regex,
    each: Vec<Regex>,
    /// Bytes kept between reads: the widest match of any pattern.
    carry: usize,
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
            carry: OLLIE_IOCS
                .iter()
                .map(|i| max_width(i.pattern))
                .max()
                .unwrap_or(0),
        }
    })
}

#[derive(Debug, Clone)]
pub struct IocHit {
    pub name: &'static str,
    pub offset: u64,
    pub length: u64,
    pub text: Vec<u8>,
}

pub fn find_iocs(data: &[u8], base: u64) -> Vec<IocHit> {
    let c = compiled();
    c.combined
        .find_iter(data)
        .map(|m| IocHit {
            name: c
                .each
                .iter()
                .position(|re| re.is_match(m.as_bytes()))
                .map_or("ollie implant indicator", |i| OLLIE_IOCS[i].name),
            offset: base + m.start() as u64,
            length: m.len() as u64,
            text: m.as_bytes().to_vec(),
        })
        .collect()
}

/// Streaming IOC search over consecutive chunks; straddling matches are found once.
pub struct IocScanner {
    carry: Vec<u8>,
    carry_base: u64,
    pub hits: Vec<IocHit>,
}

const MAX_HITS: usize = 64;

impl IocScanner {
    pub fn new(base: u64) -> Self {
        IocScanner {
            carry: Vec::new(),
            carry_base: base,
            hits: Vec::new(),
        }
    }

    pub fn feed(&mut self, chunk: &[u8]) {
        let prior_carry = self.carry.len();
        let mut window = std::mem::take(&mut self.carry);
        window.extend_from_slice(chunk);
        for hit in find_iocs(&window, self.carry_base) {
            // A hit wholly inside the carried bytes was reported last round.
            let end = (hit.offset - self.carry_base) as usize + hit.length as usize;
            if end > prior_carry && self.hits.len() < MAX_HITS {
                self.hits.push(hit);
            }
        }
        let cut = window.len().saturating_sub(compiled().carry);
        self.carry_base += cut as u64;
        window.drain(..cut);
        self.carry = window;
    }
}

pub fn finding_for(hits: &[IocHit], where_: &str) -> Option<Finding> {
    let first = hits.first()?;
    let mut names: Vec<&str> = hits.iter().map(|h| h.name).collect();
    names.sort_unstable();
    names.dedup();
    Some(
        Finding::new(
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
        .with_evidence(&first.text)
        .at(first.offset, first.length),
    )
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

    #[test]
    fn every_ioc_is_found_when_a_read_splits_it_at_any_byte() {
        let widest = |s: &str| {
            s.replace('\\', &"\\".repeat(8))
                .replace('/', &"/".repeat(8))
        };
        let samples = [
            "olliE-rx0-seed-2026-paris-intakelight".to_string(),
            r#""agent":"olliE/"#.to_string(),
            widest(r"\AppData\Roaming\ollie\rat.log"),
            widest("/.config/ollie/rat.conf"),
            "ollie_cam.bmp".to_string(),
            widest("C:/Users/MoH/socks.txt"),
            "bfnaelmomeimhlpmgjnjophhpkkoljpa".to_string(),
            "nkbihfbeogaeaoehlefnkodbefgpgknn".to_string(),
            "rat_plugin_command".to_string(),
            widest(r"Software\Classes\ms-settings\Shell\Open\command"),
            "technoarteng.com".to_string(),
        ];
        assert_eq!(samples.len(), OLLIE_IOCS.len());
        assert!(samples.iter().all(|s| s.len() <= compiled().carry));
        for sample in &samples {
            let mut data = vec![b'.'; 300];
            data.extend_from_slice(sample.as_bytes());
            data.extend_from_slice(&[b'.'; 300]);
            for split in 0..=data.len() {
                let mut s = IocScanner::new(0);
                s.feed(&data[..split]);
                s.feed(&data[split..]);
                assert_eq!(s.hits.len(), 1, "{sample:?} split at {split}");
                assert_eq!(s.hits[0].length as usize, sample.len(), "{sample:?}");
            }
        }
    }

    #[test]
    fn widths_are_derived_from_the_patterns() {
        assert_eq!(max_width(r"ab\.c"), 4);
        assert_eq!(max_width(r"[\\/]{1,8}x"), 9);
        assert_eq!(max_width(r"a{0,3}"), 3);
    }
}
