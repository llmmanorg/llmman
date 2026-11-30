//! Safetensors scan: the 8-byte length, the JSON header and the exact tiling
//! of the data section the reference loader requires.

use std::collections::HashSet;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io;
use std::path::Path;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;

use super::ioc;
use super::payload;
use super::report::{Finding, Severity};
use super::template::{self, Origin};
use super::{read_at, Options};

/// The reference loader's cap on the JSON header.
pub const MAX_HEADER: u64 = 100_000_000;
const EXAMPLES: usize = 5;
const MAX_CLASSIFIED: usize = 4;

/// A JSON object read as its pairs, duplicates kept, values unparsed.
struct Pairs(Vec<(String, Box<RawValue>)>);

impl<'de> Deserialize<'de> for Pairs {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Pairs;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Pairs, A::Error> {
                let mut pairs = Vec::new();
                while let Some(entry) = map.next_entry::<String, Box<RawValue>>()? {
                    pairs.push(entry);
                }
                Ok(Pairs(pairs))
            }
        }
        d.deserialize_map(V)
    }
}

/// Bits per element of a safetensors dtype.
pub fn dtype_bits(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 8,
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "C64" | "F64" | "I64" | "U64" => 64,
        _ => return None,
    })
}

struct Entry {
    name: String,
    begin: u64,
    end: u64,
}

fn hash_of(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

fn examples(items: &[String]) -> String {
    let shown: Vec<&str> = items.iter().take(EXAMPLES).map(String::as_str).collect();
    format!(
        "{}{}",
        shown.join(", "),
        if items.len() > shown.len() {
            ", ..."
        } else {
            ""
        }
    )
}

fn bad_header(detail: String) -> Finding {
    Finding::new(
        "LLMMAN-SAFETENSORS-BAD-HEADER",
        Severity::High,
        "Safetensors header is invalid",
        detail,
    )
    .at_offset(0)
}

/// Scans the safetensors file at `path`.
pub fn scan(path: &Path, file_len: u64, opts: &Options) -> io::Result<Vec<Finding>> {
    let mut file = File::open(path)?;
    let mut out = Vec::new();
    let zip = payload::zip_at_end(&mut file, file_len)?;
    if let Some(info) = &zip {
        out.push(payload::zip_finding(info, file_len));
    }
    if file_len < 8 {
        out.push(bad_header(format!(
            "The file is {file_len} bytes, too short for the 8-byte header length."
        )));
        return Ok(out);
    }
    let n = u64::from_le_bytes(read_at(&mut file, 0, 8)?.try_into().expect("8 bytes"));
    if n > MAX_HEADER {
        out.push(bad_header(format!(
            "The header length field is {n}, above the {MAX_HEADER} byte cap the reference loader enforces. The first bytes may be text rather than a length."
        )).with_evidence(&n.to_le_bytes()));
        return Ok(out);
    }
    if n == 0 || n > file_len - 8 {
        out.push(bad_header(format!(
            "The header length field is {n} but the file has {} bytes after it.",
            file_len - 8
        )));
        return Ok(out);
    }
    let header = read_at(&mut file, 8, n as usize)?;
    if let Some(f) = ioc::finding_for(&ioc::find_iocs(&header, 8), "The safetensors header", None) {
        out.push(f);
    }
    if header.first() != Some(&b'{') {
        out.push(
            bad_header("The header does not start with '{'.".to_string())
                .with_evidence(&header[..header.len().min(32)]),
        );
        return Ok(out);
    }
    let mut stream =
        serde_json::Deserializer::from_slice(&header).into_iter::<serde::de::IgnoredAny>();
    let end = match stream.next() {
        Some(Ok(_)) => stream.byte_offset(),
        Some(Err(e)) => {
            out.push(bad_header(format!("The header is not valid JSON: {e}.")));
            return Ok(out);
        }
        None => {
            out.push(bad_header("The header is empty.".to_string()));
            return Ok(out);
        }
    };

    // Whatever follows the JSON must be whitespace padding.
    let padding = &header[end..];
    if let Some(first) = padding
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        let start = 8 + end as u64;
        let mut found = payload::extra_data_findings(
            &mut file,
            "LLMMAN-SAFETENSORS-HEADER-PADDING-DATA",
            "in the header padding",
            start,
            padding.len() as u64,
            opts,
            zip.is_some(),
        )?;
        if let Some(main) = found.first_mut() {
            main.title = "Header padding holds data".into();
            main.detail = format!(
                "Loaders pad the JSON header with spaces; byte {} of the {} byte padding is not whitespace. {}",
                first,
                padding.len(),
                main.detail
            );
        }
        out.extend(found);
    }

    let pairs: Pairs = match serde_json::from_slice(&header[..end]) {
        Ok(p) => p,
        Err(e) => {
            out.push(bad_header(format!(
                "The header is not a JSON object of tensors: {e}."
            )));
            return Ok(out);
        }
    };

    let mut seen: HashSet<u64> = HashSet::new();
    let mut duplicates: Vec<String> = Vec::new();
    let mut bad_entries: Vec<String> = Vec::new();
    let mut unknown_dtype: Vec<String> = Vec::new();
    let mut mismatched: Vec<String> = Vec::new();
    let mut bad_offsets: Vec<String> = Vec::new();
    let mut extra_fields: Vec<String> = Vec::new();
    let mut entries: Vec<Entry> = Vec::new();
    for (key, raw) in &pairs.0 {
        if !seen.insert(hash_of(key)) {
            duplicates.push(key.clone());
        }
        if key == "__metadata__" {
            metadata_findings(raw, &mut out);
            continue;
        }
        out.extend(template::name_finding(key, "a safetensors tensor name"));
        let label: String = key.chars().take(120).collect();
        let Ok(fields) = serde_json::from_str::<Pairs>(raw.get()) else {
            bad_entries.push(label);
            continue;
        };
        let (mut dtype, mut shape, mut offsets): (
            Option<String>,
            Option<Vec<u64>>,
            Option<Vec<u64>>,
        ) = (None, None, None);
        for (field, value) in &fields.0 {
            match field.as_str() {
                "dtype" => dtype = serde_json::from_str(value.get()).ok(),
                "shape" => shape = serde_json::from_str(value.get()).ok(),
                "data_offsets" => offsets = serde_json::from_str(value.get()).ok(),
                other => {
                    extra_fields.push(format!(
                        "{label}.{}",
                        other.chars().take(60).collect::<String>()
                    ));
                    if let Ok(text) = serde_json::from_str::<String>(value.get()) {
                        out.extend(template::analyze(
                            &text,
                            Origin::Text,
                            None,
                            &format!("field {other} of tensor {label}"),
                        ));
                    }
                }
            }
        }
        let (Some(dtype), Some(shape), Some(offsets)) = (dtype, shape, offsets) else {
            bad_entries.push(label);
            continue;
        };
        if offsets.len() != 2 {
            bad_entries.push(label);
            continue;
        }
        let (begin, end_off) = (offsets[0], offsets[1]);
        if begin > end_off {
            bad_offsets.push(format!("{label} [{begin}, {end_off}]"));
            continue;
        }
        match dtype_bits(&dtype) {
            None => unknown_dtype.push(format!(
                "{label} ({})",
                dtype.chars().take(40).collect::<String>()
            )),
            Some(bits) => {
                let expected = shape
                    .iter()
                    .try_fold(1u64, |a, d| a.checked_mul(*d))
                    .and_then(|numel| numel.checked_mul(bits))
                    .filter(|bits| bits % 8 == 0)
                    .map(|bits| bits / 8);
                if expected != Some(end_off - begin) {
                    mismatched.push(format!(
                        "{label} ({dtype} {shape:?} is {} bytes, header says {})",
                        expected.map_or("an unrepresentable number of".into(), |e| e.to_string()),
                        end_off - begin
                    ));
                }
            }
        }
        entries.push(Entry {
            name: label,
            begin,
            end: end_off,
        });
    }
    let at0 = |id: &str, sev: Severity, title: &str, detail: String| {
        Finding::new(id, sev, title, detail).at_offset(8)
    };
    if !duplicates.is_empty() {
        out.push(at0(
            "LLMMAN-SAFETENSORS-DUPLICATE-KEY",
            Severity::Medium,
            "Duplicate keys in the header",
            format!("{} key(s) appear more than once ({}); parsers keep different copies, so a scanner and a loader can disagree.", duplicates.len(), examples(&duplicates)),
        ));
    }
    if !bad_entries.is_empty() {
        out.push(bad_header(format!(
            "{} tensor entr(ies) lack a valid dtype, shape or data_offsets ({}).",
            bad_entries.len(),
            examples(&bad_entries)
        )));
    }
    if !unknown_dtype.is_empty() {
        out.push(at0(
            "LLMMAN-SAFETENSORS-UNKNOWN-DTYPE",
            Severity::Medium,
            "Unknown tensor dtype",
            format!("{} tensor(s) use a dtype the safetensors spec does not define ({}), so their size cannot be checked.", unknown_dtype.len(), examples(&unknown_dtype)),
        ));
    }
    if !mismatched.is_empty() {
        out.push(at0(
            "LLMMAN-SAFETENSORS-SIZE-MISMATCH",
            Severity::High,
            "Tensor byte range does not match its shape",
            format!("{} tensor(s) have a byte range different from product(shape) x dtype size ({}); the extra bytes are not weights.", mismatched.len(), examples(&mismatched)),
        ));
    }
    if !bad_offsets.is_empty() {
        out.push(at0(
            "LLMMAN-SAFETENSORS-BAD-OFFSETS",
            Severity::High,
            "Tensor data_offsets run backwards",
            format!(
                "{} tensor(s) have begin > end ({}).",
                bad_offsets.len(),
                examples(&bad_offsets)
            ),
        ));
    }
    if !extra_fields.is_empty() {
        out.push(at0(
            "LLMMAN-SAFETENSORS-UNKNOWN-FIELD",
            Severity::Medium,
            "Unexpected fields in a tensor entry",
            format!("{} field(s) outside dtype, shape and data_offsets ({}); loaders ignore them, so they can carry anything.", extra_fields.len(), examples(&extra_fields)),
        ));
    }

    // The data section must be tiled exactly by the sorted tensors.
    let data_base = 8 + n;
    let data_len = file_len - data_base;
    entries.sort_by_key(|e| (e.begin, e.end));
    let mut cursor = 0u64;
    let mut gaps: Vec<(u64, u64)> = Vec::new();
    let mut overlaps: Vec<String> = Vec::new();
    for e in &entries {
        if e.begin > cursor {
            gaps.push((cursor, e.begin.min(data_len)));
        } else if e.begin < cursor {
            overlaps.push(format!(
                "{} starts at {} before {}",
                e.name, e.begin, cursor
            ));
        }
        cursor = cursor.max(e.end);
    }
    gaps.retain(|(s, e)| e > s);
    if !overlaps.is_empty() {
        out.push(
            Finding::new(
                "LLMMAN-SAFETENSORS-OVERLAP",
                Severity::High,
                "Tensor data ranges overlap",
                format!(
                    "{} tensor(s) overlap an earlier one ({}); the loader rejects this.",
                    overlaps.len(),
                    examples(&overlaps)
                ),
            )
            .at_offset(data_base),
        );
    }
    for (i, (s, e)) in gaps.iter().enumerate() {
        if i >= MAX_CLASSIFIED {
            out.push(Finding::new(
                "LLMMAN-SAFETENSORS-GAP",
                Severity::High,
                "More gaps between tensors",
                format!(
                    "{} further gap(s) between tensor ranges.",
                    gaps.len() - MAX_CLASSIFIED
                ),
            ));
            break;
        }
        let mut found = payload::extra_data_findings(
            &mut file,
            "LLMMAN-SAFETENSORS-GAP",
            "in a gap between tensors",
            data_base + s,
            e - s,
            opts,
            zip.is_some(),
        )?;
        if let Some(main) = found.first_mut() {
            main.title = "Gap between tensors".into();
        }
        out.extend(found);
    }
    if cursor > data_len {
        out.push(Finding::new(
            "LLMMAN-SAFETENSORS-BAD-OFFSETS",
            Severity::High,
            "Tensor data runs past the end of the file",
            format!("The tensors end at data byte {cursor} but the data section has {data_len} bytes; the file is truncated or the header lies."),
        ).at_offset(file_len));
    } else if cursor < data_len {
        out.extend(payload::extra_data_findings(
            &mut file,
            "LLMMAN-SAFETENSORS-TRAILING-DATA",
            "after the last tensor",
            data_base + cursor,
            data_len - cursor,
            opts,
            zip.is_some(),
        )?);
    }
    Ok(out)
}

fn metadata_findings(raw: &RawValue, out: &mut Vec<Finding>) {
    let Ok(pairs) = serde_json::from_str::<Pairs>(raw.get()) else {
        out.push(
            Finding::new(
                "LLMMAN-SAFETENSORS-BAD-METADATA",
                Severity::Medium,
                "__metadata__ is not an object",
                "The __metadata__ entry must be an object of strings.".to_string(),
            )
            .with_evidence(&raw.get().as_bytes()[..raw.get().len().min(64)]),
        );
        return;
    };
    let mut bad: Vec<String> = Vec::new();
    let mut keys: HashSet<u64> = HashSet::new();
    let mut dup: Vec<String> = Vec::new();
    for (k, v) in &pairs.0 {
        if !keys.insert(hash_of(k)) {
            dup.push(k.clone());
        }
        out.extend(template::name_finding(k, "a safetensors metadata key"));
        match serde_json::from_str::<String>(v.get()) {
            Ok(text) => {
                let origin = if k.contains("chat_template") {
                    Origin::Template
                } else {
                    Origin::Text
                };
                let what = format!("safetensors metadata key {k}");
                out.extend(template::oversize_finding(
                    origin,
                    text.len() as u64,
                    &what,
                    None,
                ));
                out.extend(template::analyze(&text, origin, None, &what));
            }
            Err(_) => bad.push(k.chars().take(80).collect()),
        }
    }
    if !bad.is_empty() {
        out.push(Finding::new(
            "LLMMAN-SAFETENSORS-BAD-METADATA",
            Severity::Medium,
            "__metadata__ values are not all strings",
            format!("{} value(s) are not strings ({}); the format allows only strings, and other JSON can carry structured data past a string-only reader.", bad.len(), examples(&bad)),
        ));
    }
    if !dup.is_empty() {
        out.push(Finding::new(
            "LLMMAN-SAFETENSORS-DUPLICATE-KEY",
            Severity::Medium,
            "Duplicate keys in __metadata__",
            format!(
                "{} metadata key(s) appear more than once ({}).",
                dup.len(),
                examples(&dup)
            ),
        ));
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    use std::io::Write;
    use std::path::{Path, PathBuf};

    pub struct St {
        pub tensors: Vec<(String, String, Vec<u64>, Vec<u8>)>,
        pub meta: Vec<(String, String)>,
        pub header_pad: Vec<u8>,
        pub trailing: Vec<u8>,
        /// Bytes inserted after the first tensor (and shifting the rest).
        pub gap: Vec<u8>,
    }

    impl St {
        pub fn new() -> St {
            St {
                tensors: Vec::new(),
                meta: vec![("format".into(), "pt".into())],
                header_pad: Vec::new(),
                trailing: Vec::new(),
                gap: Vec::new(),
            }
        }

        pub fn tensor(mut self, name: &str, dtype: &str, shape: &[u64], data: Vec<u8>) -> St {
            self.tensors
                .push((name.into(), dtype.into(), shape.to_vec(), data));
            self
        }

        pub fn clean() -> St {
            St::new()
                .tensor("a.weight", "F32", &[2, 3], vec![1; 24])
                .tensor("b.weight", "F16", &[4], vec![2; 8])
        }

        pub fn bytes(&self) -> Vec<u8> {
            let mut header = String::from("{");
            let mut first = true;
            if !self.meta.is_empty() {
                let m: Vec<String> = self
                    .meta
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{}:{}",
                            serde_json::to_string(k).unwrap(),
                            serde_json::to_string(v).unwrap()
                        )
                    })
                    .collect();
                header.push_str(&format!("\"__metadata__\":{{{}}}", m.join(",")));
                first = false;
            }
            let mut offset = 0u64;
            let mut data = Vec::new();
            for (i, (name, dtype, shape, bytes)) in self.tensors.iter().enumerate() {
                if !first {
                    header.push(',');
                }
                first = false;
                header.push_str(&format!(
                    "{}:{{\"dtype\":\"{dtype}\",\"shape\":{:?},\"data_offsets\":[{offset},{}]}}",
                    serde_json::to_string(name).unwrap(),
                    shape,
                    offset + bytes.len() as u64
                ));
                offset += bytes.len() as u64;
                data.extend_from_slice(bytes);
                if i == 0 && !self.gap.is_empty() {
                    offset += self.gap.len() as u64;
                    data.extend_from_slice(&self.gap);
                }
            }
            header.push('}');
            let mut hb = header.into_bytes();
            while hb.len() % 8 != 0 {
                hb.push(b' ');
            }
            hb.extend_from_slice(&self.header_pad);
            let mut out = (hb.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(&hb);
            out.extend_from_slice(&data);
            out.extend_from_slice(&self.trailing);
            out
        }

        pub fn write(&self, dir: &Path, name: &str) -> PathBuf {
            let p = dir.join(name);
            std::fs::File::create(&p)
                .unwrap()
                .write_all(&self.bytes())
                .unwrap();
            p
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn scan_bytes(bytes: &[u8]) -> Vec<Finding> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.safetensors");
        std::fs::write(&p, bytes).unwrap();
        scan(&p, bytes.len() as u64, &Options::default()).unwrap()
    }

    fn ids(f: &[Finding]) -> Vec<&str> {
        f.iter().map(|f| f.id.as_str()).collect()
    }

    #[test]
    fn clean_file_has_no_findings() {
        let f = scan_bytes(&St::clean().bytes());
        assert!(f.is_empty(), "{f:#?}");
    }

    #[test]
    fn trailing_bytes_are_classified() {
        let mut s = St::clean();
        s.trailing = payload::testutil::pe_stub(3000);
        let f = scan_bytes(&s.bytes());
        let t = f
            .iter()
            .find(|f| f.id == "LLMMAN-SAFETENSORS-TRAILING-DATA")
            .expect("trailing");
        assert_eq!(t.severity, Severity::Critical);
        s.trailing = vec![0; 100];
        let f = scan_bytes(&s.bytes());
        assert_eq!(
            f.iter()
                .find(|f| f.id == "LLMMAN-SAFETENSORS-TRAILING-DATA")
                .unwrap()
                .severity,
            Severity::High
        );
    }

    #[test]
    fn gap_between_tensors_is_flagged() {
        let mut s = St::clean();
        s.gap = payload::testutil::random_bytes(5000, 5);
        let f = scan_bytes(&s.bytes());
        // The writer shifts the second tensor, so the gap is bytes no tensor claims.
        assert!(ids(&f).contains(&"LLMMAN-SAFETENSORS-GAP"), "{:?}", ids(&f));
        assert!(ids(&f).contains(&"LLMMAN-PAYLOAD-HIGH-ENTROPY"));
    }

    #[test]
    fn size_mismatch_is_flagged() {
        let s = St::new().tensor("a", "F32", &[2, 3], vec![1; 20]);
        assert!(ids(&scan_bytes(&s.bytes())).contains(&"LLMMAN-SAFETENSORS-SIZE-MISMATCH"));
        let s = St::new().tensor("a", "F16", &[u64::MAX / 2, 8], vec![1; 4]);
        assert!(ids(&scan_bytes(&s.bytes())).contains(&"LLMMAN-SAFETENSORS-SIZE-MISMATCH"));
    }

    #[test]
    fn unknown_dtype_and_bad_entries() {
        let s = St::new().tensor("a", "Q9", &[2], vec![1; 4]);
        assert!(ids(&scan_bytes(&s.bytes())).contains(&"LLMMAN-SAFETENSORS-UNKNOWN-DTYPE"));
        let header = br#"{"a":{"dtype":"F32","shape":[1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        assert!(ids(&scan_bytes(&bytes)).contains(&"LLMMAN-SAFETENSORS-BAD-HEADER"));
    }

    #[test]
    fn huge_header_length_is_reported_without_allocating() {
        let mut bytes = u64::MAX.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert_eq!(ids(&scan_bytes(&bytes)), ["LLMMAN-SAFETENSORS-BAD-HEADER"]);
        let mut bytes = (MAX_HEADER + 1).to_le_bytes().to_vec();
        bytes.extend_from_slice(&[b' '; 64]);
        let f = scan_bytes(&bytes);
        assert!(f[0].detail.contains("cap"), "{f:?}");
        let mut bytes = 1000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert_eq!(ids(&scan_bytes(&bytes)), ["LLMMAN-SAFETENSORS-BAD-HEADER"]);
    }

    #[test]
    fn non_space_header_padding_is_flagged_and_space_padding_is_not() {
        let mut s = St::clean();
        s.header_pad = vec![b' '; 4096];
        assert!(scan_bytes(&s.bytes()).is_empty());
        s.header_pad = b"MZ hidden payload in the padding of the header".to_vec();
        let f = scan_bytes(&s.bytes());
        let p = f
            .iter()
            .find(|f| f.id == "LLMMAN-SAFETENSORS-HEADER-PADDING-DATA")
            .expect("padding");
        assert_eq!(p.severity, Severity::High);
        assert_eq!(p.title, "Header padding holds data");
    }

    #[test]
    fn hostile_metadata_is_flagged() {
        let mut s = St::clean();
        s.meta
            .push(("chat_template".into(), "{{ ''.__class__.__mro__ }}".into()));
        s.meta
            .push(("note".into(), "run Start-Process x.exe".into()));
        s.meta.push(("ioc".into(), "ollie_cam.bmp".into()));
        let f = scan_bytes(&s.bytes());
        for want in [
            "LLMMAN-TEMPLATE-SSTI",
            "LLMMAN-STRING-PROCESS-START",
            "LLMMAN-IOC-OLLIE",
        ] {
            assert!(ids(&f).contains(&want), "{want}: {:?}", ids(&f));
        }
        let header = br#"{"__metadata__":{"a":1,"b":"x"},"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"note":"x"}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(0);
        let f = scan_bytes(&bytes);
        assert!(
            ids(&f).contains(&"LLMMAN-SAFETENSORS-BAD-METADATA"),
            "{:?}",
            ids(&f)
        );
        assert!(ids(&f).contains(&"LLMMAN-SAFETENSORS-UNKNOWN-FIELD"));
    }

    #[test]
    fn duplicate_keys_and_reversed_offsets_are_flagged() {
        let header = br#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"r":{"dtype":"U8","shape":[1],"data_offsets":[5,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(0);
        let f = scan_bytes(&bytes);
        assert!(ids(&f).contains(&"LLMMAN-SAFETENSORS-DUPLICATE-KEY"));
        assert!(ids(&f).contains(&"LLMMAN-SAFETENSORS-BAD-OFFSETS"));
    }

    #[test]
    fn overlap_and_truncation_are_flagged() {
        let header = br#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 6]);
        assert!(ids(&scan_bytes(&bytes)).contains(&"LLMMAN-SAFETENSORS-OVERLAP"));
        let clean = St::clean().bytes();
        let f = scan_bytes(&clean[..clean.len() - 5]);
        assert!(
            ids(&f).contains(&"LLMMAN-SAFETENSORS-BAD-OFFSETS"),
            "{:?}",
            ids(&f)
        );
    }

    #[test]
    fn appended_zip_is_a_polyglot() {
        let mut s = St::clean();
        s.trailing = payload::testutil::zip_with("__main__.py", b"print(1)");
        let f = scan_bytes(&s.bytes());
        assert!(f
            .iter()
            .any(|f| f.id == "LLMMAN-ZIP-POLYGLOT" && f.severity == Severity::Critical));
        assert_eq!(
            f.iter().filter(|f| f.id == "LLMMAN-ZIP-POLYGLOT").count(),
            1
        );
    }

    #[test]
    fn truncations_and_garbage_never_panic() {
        let ok = St::clean().bytes();
        for cut in 0..ok.len() {
            let _ = scan_bytes(&ok[..cut]);
        }
        let mut seed = 99u64;
        for _ in 0..200 {
            let mut b = ok.clone();
            for _ in 0..4 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let i = seed as usize % b.len();
                b[i] = (seed >> 8) as u8;
            }
            let _ = scan_bytes(&b);
        }
    }
}
