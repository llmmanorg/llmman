//! Findings, the report and its two output forms. Evidence is escaped when a
//! finding is built, so no output carries a terminal escape from a hostile file.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

/// How bad a finding is. Ordered: `Low < Medium < High < Critical`.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Low,
    Medium,
    High,
    Critical,
}

impl std::fmt::Display for Severity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Severity::Low => "low",
            Severity::Medium => "medium",
            Severity::High => "high",
            Severity::Critical => "critical",
        })
    }
}

impl Severity {
    pub fn critical_if(critical: bool) -> Self {
        if critical {
            Severity::Critical
        } else {
            Severity::High
        }
    }
}

const EVIDENCE_CAP: usize = 160;

/// One finding; `offset` and `length` are bytes within `file` when known.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub id: String,
    pub severity: Severity,
    pub title: String,
    pub detail: String,
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

impl Finding {
    pub fn new(
        id: impl Into<String>,
        severity: Severity,
        title: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Finding {
            id: id.into(),
            severity,
            title: title.into(),
            detail: detail.into(),
            file: String::new(),
            offset: None,
            length: None,
            evidence: None,
        }
    }

    pub fn partial(severity: Severity, title: &str, detail: String) -> Self {
        Finding::new("LLMMAN-SCAN-PARTIAL", severity, title, detail)
    }

    pub fn read_error(e: &dyn std::fmt::Display) -> Self {
        Finding::new(
            "LLMMAN-SCAN-READ-ERROR",
            Severity::Medium,
            "File could not be read",
            format!(
                "Reading the file failed: {e}. A model that cannot be read cannot be verified."
            ),
        )
    }

    pub fn at(mut self, offset: u64, length: u64) -> Self {
        self.offset = Some(offset);
        self.length = Some(length);
        self
    }

    pub fn at_offset(mut self, offset: u64) -> Self {
        self.offset = Some(offset);
        self
    }
    /// Drops the position, for findings inside a payload or archive member.
    pub fn unlocated(mut self) -> Self {
        self.offset = None;
        self.length = None;
        self
    }
    /// Attaches `bytes` as evidence: lossily decoded, escaped and capped.
    pub fn with_evidence(mut self, bytes: &[u8]) -> Self {
        self.evidence = Some(escape_evidence(bytes, EVIDENCE_CAP));
        self
    }
}

pub fn head(b: &[u8], n: usize) -> &[u8] {
    &b[..b.len().min(n)]
}

/// A count of things found and the first few of them, for one finding.
#[derive(Default)]
pub struct Tally {
    pub count: usize,
    examples: Vec<String>,
}

impl Tally {
    pub fn add(&mut self, item: impl FnOnce() -> String) {
        self.count += 1;
        if self.examples.len() < 5 {
            self.examples.push(item());
        }
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// A finding whose detail is built from the count and examples; `None` if empty.
    pub fn finding(
        &self,
        id: &str,
        severity: Severity,
        title: &str,
        detail: impl FnOnce(usize, String) -> String,
    ) -> Option<Finding> {
        (self.count > 0)
            .then(|| Finding::new(id, severity, title, detail(self.count, self.examples())))
    }
    /// The kept examples, comma separated, then `...` if there were more.
    pub fn examples(&self) -> String {
        let more = if self.count > self.examples.len() {
            ", ..."
        } else {
            ""
        };
        format!("{}{more}", self.examples.join(", "))
    }
}

/// A 64-bit hash of `bytes`, for spotting duplicates without keeping them.
pub fn hash_of(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

/// `bytes` as a terminal-safe string: control, bidi and zero-width characters
/// are escaped and anything past `cap` characters becomes `...`.
pub fn escape_evidence(bytes: &[u8], cap: usize) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::new();
    for (shown, c) in text.chars().enumerate() {
        if shown >= cap {
            out.push_str("...");
            break;
        }
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if is_invisible(c) || c.is_control() => {
                let _ = write!(out, "\\u{{{:04x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub fn is_invisible(c: char) -> bool {
    matches!(c as u32,
        0x00ad | 0x034f | 0x061c | 0x180e
        | 0x200b..=0x200f
        | 0x202a..=0x202e
        | 0x2060..=0x2064
        | 0x2066..=0x206f
        | 0xfeff
        | 0xe0000..=0xe007f)
}

#[derive(Debug, Clone, Serialize)]
pub struct ScannedFile {
    pub path: String,
    pub format: String,
    pub size: u64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
pub struct Summary {
    pub files: usize,
    pub findings: usize,
    pub critical: usize,
    pub high: usize,
    pub medium: usize,
    pub low: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    /// What was scanned, as the user named it.
    pub file: String,
    /// The format of a single file, or `directory`.
    pub format: String,
    pub files: Vec<ScannedFile>,
    pub findings: Vec<Finding>,
    pub summary: Summary,
}

impl Report {
    /// Orders the findings (worst first, then by file and offset) and counts them.
    pub fn new(
        file: String,
        format: String,
        files: Vec<ScannedFile>,
        mut findings: Vec<Finding>,
    ) -> Self {
        findings.sort_by(|a, b| {
            (b.severity, &a.file, a.offset, &a.id).cmp(&(a.severity, &b.file, b.offset, &b.id))
        });
        let mut s = Summary {
            files: files.len(),
            findings: findings.len(),
            ..Summary::default()
        };
        for f in &findings {
            *match f.severity {
                Severity::Critical => &mut s.critical,
                Severity::High => &mut s.high,
                Severity::Medium => &mut s.medium,
                Severity::Low => &mut s.low,
            } += 1;
        }
        Report {
            file,
            format,
            files,
            findings,
            summary: s,
        }
    }

    pub fn fails(&self, threshold: Severity) -> bool {
        self.findings.iter().any(|f| f.severity >= threshold)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn render_human(&self, threshold: Severity) -> String {
        let s = &self.summary;
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let esc = |s: &str, cap| escape_evidence(s.as_bytes(), cap);
        let (file, files) = (esc(&self.file, 300), s.files);
        let mut out = format!(
            "Scanned {file} ({}, {files} file{})\n",
            self.format,
            plural(files)
        );
        for f in &self.findings {
            let (sev, title) = (
                f.severity.to_string().to_ascii_uppercase(),
                esc(&f.title, 300),
            );
            let _ = write!(out, "\n[{sev}] {}  {title}\n", f.id);
            let _ = writeln!(out, "  what:     {}", esc(&f.detail, 1200));
            let _ = write!(out, "  where:    file {}", esc(&f.file, 300));
            if let Some(o) = f.offset {
                let _ = write!(out, ", offset {o} (0x{o:x})");
            }
            if let Some(l) = f.length {
                let _ = write!(out, ", length {l}");
            }
            out.push('\n');
            if let Some(e) = &f.evidence {
                let _ = writeln!(out, "  evidence: {e}");
            }
        }
        out.push('\n');
        if s.findings == 0 {
            let _ = writeln!(out, "No findings in {} file{}.", s.files, plural(s.files));
        } else {
            let at = if self.fails(threshold) {
                "at or above"
            } else {
                "none at or above"
            };
            let _ = writeln!(
                out,
                "{} finding{}: {} critical, {} high, {} medium, {} low ({at} --fail-on {threshold})",
                s.findings,
                plural(s.findings),
                s.critical,
                s.high,
                s.medium,
                s.low
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severity_orders() {
        assert!(Severity::Low < Severity::Medium);
        assert!(Severity::High < Severity::Critical);
    }

    #[test]
    fn evidence_escapes_terminal_control_and_caps_length() {
        let e = escape_evidence(b"a\x1b[2Jb\x07\r\n\xe2\x80\xaeevil", 100);
        assert!(!e.contains('\x1b') && !e.contains('\x07') && !e.contains('\n'));
        assert!(e.contains("\\x1b[2J"));
        assert!(e.contains("\\u{202e}"));
        let long = escape_evidence(&[b'a'; 1000], 10);
        assert_eq!(long, format!("{}...", "a".repeat(10)));
    }

    #[test]
    fn report_counts_sorts_and_applies_the_threshold() {
        let mut low = Finding::new("A", Severity::Low, "t", "d");
        low.file = "x".into();
        let mut crit = Finding::new("B", Severity::Critical, "t", "d");
        crit.file = "x".into();
        let r = Report::new("m".into(), "gguf".into(), vec![], vec![low, crit]);
        assert_eq!(r.findings[0].id, "B");
        assert_eq!(r.summary.critical, 1);
        assert_eq!(r.summary.low, 1);
        assert!(r.fails(Severity::Critical));
        let only_low = Report::new(
            "m".into(),
            "gguf".into(),
            vec![],
            vec![Finding::new("A", Severity::Low, "t", "d")],
        );
        assert!(!only_low.fails(Severity::Medium));
        assert!(only_low.fails(Severity::Low));
        assert!(only_low
            .render_human(Severity::High)
            .contains("none at or above --fail-on high"));
    }

    #[test]
    fn human_output_never_carries_raw_escapes_from_hostile_fields() {
        let mut f = Finding::new("X", Severity::High, "t\x1b[31m", "d\x1b]0;pwn\x07")
            .with_evidence(b"\x1b[2J");
        f.file = "a\x1bb".into();
        let r = Report::new("m\x1b".into(), "gguf".into(), vec![], vec![f]);
        let text = r.render_human(Severity::High);
        assert!(!text.contains('\x1b') && !text.contains('\x07'), "{text:?}");
    }
}
