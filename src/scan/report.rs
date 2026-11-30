//! What a scan produces: findings, the report that collects them, and the
//! two ways of printing it. Evidence is escaped when a finding is built, so
//! neither the human nor the JSON form can carry a terminal escape sequence
//! out of a hostile model file.

use std::fmt::Write as _;

use serde::Serialize;

/// How bad a finding is. Ordered: `Low < Medium < High < Critical`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Low,
    Medium,
    High,
    Critical,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Low => "low",
            Severity::Medium => "medium",
            Severity::High => "high",
            Severity::Critical => "critical",
        }
    }
}

impl std::fmt::Display for Severity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Severity {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "low" => Ok(Severity::Low),
            "medium" => Ok(Severity::Medium),
            "high" => Ok(Severity::High),
            "critical" => Ok(Severity::Critical),
            other => Err(format!(
                "unknown severity {other:?} (expected low, medium, high or critical)"
            )),
        }
    }
}

/// The most evidence characters a finding keeps.
pub const EVIDENCE_CAP: usize = 160;

/// One thing the scan found. `file` is the path inside the scanned target;
/// `offset`/`length` are bytes within that file when the position is known.
#[derive(Debug, Clone, Serialize)]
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

    pub fn at(mut self, offset: u64, length: u64) -> Self {
        self.offset = Some(offset);
        self.length = Some(length);
        self
    }

    pub fn at_offset(mut self, offset: u64) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Attaches `bytes` as evidence: lossily decoded, escaped and capped.
    pub fn with_evidence(mut self, bytes: &[u8]) -> Self {
        self.evidence = Some(escape_evidence(bytes, EVIDENCE_CAP));
        self
    }
}

/// `bytes` as a short, terminal-safe string: control characters, bidi and
/// zero-width characters become `\xNN` / `\u{NNNN}` / `\n`-style escapes, and
/// anything past `cap` characters is replaced by `...`.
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

/// Characters that render as nothing or reorder text: zero-width, bidi
/// controls, soft hyphen, BOM, Unicode tag characters.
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

/// The result of scanning one target (a file, a directory or a stored model).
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
    pub fn new(
        file: String,
        format: String,
        files: Vec<ScannedFile>,
        findings: Vec<Finding>,
    ) -> Self {
        let mut report = Report {
            file,
            format,
            files,
            findings,
            summary: Summary::default(),
        };
        report.finish();
        report
    }

    /// Orders the findings (worst first, then by file and offset) and counts them.
    pub fn finish(&mut self) {
        self.findings.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| a.file.cmp(&b.file))
                .then_with(|| a.offset.cmp(&b.offset))
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut s = Summary {
            files: self.files.len(),
            findings: self.findings.len(),
            ..Summary::default()
        };
        for f in &self.findings {
            match f.severity {
                Severity::Critical => s.critical += 1,
                Severity::High => s.high += 1,
                Severity::Medium => s.medium += 1,
                Severity::Low => s.low += 1,
            }
        }
        self.summary = s;
    }

    /// Whether a finding at or above `threshold` exists.
    pub fn fails(&self, threshold: Severity) -> bool {
        self.findings.iter().any(|f| f.severity >= threshold)
    }

    pub fn max_severity(&self) -> Option<Severity> {
        self.findings.iter().map(|f| f.severity).max()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// The human form: one block per finding, then a summary line.
    pub fn render_human(&self, threshold: Severity) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Scanned {} ({}, {} file{})",
            escape_evidence(self.file.as_bytes(), 300),
            self.format,
            self.summary.files,
            if self.summary.files == 1 { "" } else { "s" }
        );
        for f in &self.findings {
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "[{}] {}  {}",
                f.severity.as_str().to_ascii_uppercase(),
                f.id,
                escape_evidence(f.title.as_bytes(), 300)
            );
            let _ = writeln!(
                out,
                "  what:     {}",
                escape_evidence(f.detail.as_bytes(), 1200)
            );
            let mut place = format!("file {}", escape_evidence(f.file.as_bytes(), 300));
            if let Some(o) = f.offset {
                let _ = write!(place, ", offset {o} (0x{o:x})");
            }
            if let Some(l) = f.length {
                let _ = write!(place, ", length {l}");
            }
            let _ = writeln!(out, "  where:    {place}");
            if let Some(e) = &f.evidence {
                let _ = writeln!(out, "  evidence: {e}");
            }
        }
        let _ = writeln!(out);
        let s = &self.summary;
        if s.findings == 0 {
            let _ = writeln!(
                out,
                "No findings in {} file{}.",
                s.files,
                if s.files == 1 { "" } else { "s" }
            );
        } else {
            let below = !self.fails(threshold);
            let _ = writeln!(
                out,
                "{} finding{}: {} critical, {} high, {} medium, {} low{}",
                s.findings,
                if s.findings == 1 { "" } else { "s" },
                s.critical,
                s.high,
                s.medium,
                s.low,
                if below {
                    format!(" (none at or above --fail-on {threshold})")
                } else {
                    format!(" (at or above --fail-on {threshold})")
                }
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severity_orders_and_parses() {
        assert!(Severity::Low < Severity::Medium);
        assert!(Severity::High < Severity::Critical);
        assert_eq!("HIGH".parse::<Severity>().unwrap(), Severity::High);
        assert!("urgent".parse::<Severity>().is_err());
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
