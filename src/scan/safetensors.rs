//! Safetensors scan: the length, the JSON header and the exact tiling of the data.

use std::collections::HashSet;
use std::io;
use std::path::Path;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;

use super::bounded::{open_regular, read_exact_at};
use super::ioc;
use super::payload;
use super::report::{hash_of, head, Finding, Severity, Tally};
use super::template::{self, Origin};
use super::Options;

/// The reference loader's cap on the JSON header.
pub const MAX_HEADER: u64 = 100_000_000;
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

fn bad_header(detail: impl Into<String>) -> Finding {
    Finding::new(
        "LLMMAN-SAFETENSORS-BAD-HEADER",
        Severity::High,
        "Safetensors header is invalid",
        detail,
    )
    .at_offset(0)
}

/// Scans the safetensors file at `path`; `has_zip`: a ZIP at its end is reported elsewhere.
pub fn scan(path: &Path, file_len: u64, opts: &Options, has_zip: bool) -> io::Result<Vec<Finding>> {
    let mut file = open_regular(path)?;
    if file_len < 8 {
        let detail =
            format!("The file is {file_len} bytes, too short for the 8-byte header length.");
        return Ok(vec![bad_header(detail)]);
    }
    let n = u64::from_le_bytes(read_exact_at(&mut file, 0, 8)?.try_into().expect("8 bytes"));
    if n > MAX_HEADER {
        return Ok(vec![bad_header(format!(
            "The header length field is {n}, above the {MAX_HEADER} byte cap the reference loader enforces. The first bytes may be text rather than a length."
        ))
        .with_evidence(&n.to_le_bytes())]);
    }
    if n == 0 || n > file_len - 8 {
        let after = file_len - 8;
        let detail =
            format!("The header length field is {n} but the file has {after} bytes after it.");
        return Ok(vec![bad_header(detail)]);
    }
    let header = read_exact_at(&mut file, 8, n as usize)?;
    let mut out: Vec<Finding> =
        ioc::finding_for(&ioc::find_iocs(&header, 8), "The safetensors header")
            .into_iter()
            .collect();
    if header.first() != Some(&b'{') {
        out.push(
            bad_header("The header does not start with '{'.").with_evidence(head(&header, 32)),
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
            out.push(bad_header("The header is empty."));
            return Ok(out);
        }
    };
    // Whatever follows the JSON must be whitespace padding.
    let padding = &header[end..];
    if let Some(first) = padding
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        let mut found = payload::extra_data_findings(
            &mut file,
            "LLMMAN-SAFETENSORS-HEADER-PADDING-DATA",
            "in the header padding",
            8 + end as u64,
            padding.len() as u64,
            opts,
            has_zip,
        )?;
        let lead = format!("Loaders pad the JSON header with spaces; byte {first} of the {} byte padding is not whitespace. ", padding.len());
        payload::relabel(&mut found, "Header padding holds data", &lead);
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
    let [mut duplicates, mut bad_entries, mut unknown_dtype, mut mismatched, mut bad_offsets, mut extra_fields, mut dup_fields] =
        std::array::from_fn(|_| Tally::default());
    let mut entries: Vec<Entry> = Vec::new();
    for (key, raw) in &pairs.0 {
        if !seen.insert(hash_of(key.as_bytes())) {
            duplicates.add(|| key.clone());
        }
        if key == "__metadata__" {
            metadata_findings(raw, &mut out);
            continue;
        }
        out.extend(template::name_finding(key, "a safetensors tensor name"));
        let label: String = key.chars().take(120).collect();
        let Ok(fields) = serde_json::from_str::<Pairs>(raw.get()) else {
            bad_entries.add(|| label.clone());
            continue;
        };
        let (mut dtype, mut shape, mut offsets): (
            Option<String>,
            Option<Vec<u64>>,
            Option<Vec<u64>>,
        ) = (None, None, None);
        let mut known = [false; 3];
        for (field, value) in &fields.0 {
            let slot = ["dtype", "shape", "data_offsets"]
                .iter()
                .position(|f| *f == field.as_str());
            if let Some(i) = slot {
                if std::mem::replace(&mut known[i], true) {
                    dup_fields.add(|| format!("{label}.{field}"));
                }
            }
            match slot {
                Some(0) => dtype = serde_json::from_str(value.get()).ok(),
                Some(1) => shape = serde_json::from_str(value.get()).ok(),
                Some(_) => offsets = serde_json::from_str(value.get()).ok(),
                None => {
                    extra_fields
                        .add(|| format!("{label}.{}", field.chars().take(60).collect::<String>()));
                    if let Ok(text) = serde_json::from_str::<String>(value.get()) {
                        let what = format!("field {field} of tensor {label}");
                        out.extend(template::analyze(&text, Origin::Text, None, &what));
                    }
                }
            }
        }
        let (Some(dtype), Some(shape), Some([begin, end_off])) = (
            dtype,
            shape,
            offsets
                .as_deref()
                .and_then(|o| <[u64; 2]>::try_from(o).ok()),
        ) else {
            bad_entries.add(|| label.clone());
            continue;
        };
        if begin > end_off {
            bad_offsets.add(|| format!("{label} [{begin}, {end_off}]"));
            continue;
        }
        match dtype_bits(&dtype) {
            None => unknown_dtype
                .add(|| format!("{label} ({})", dtype.chars().take(40).collect::<String>())),
            Some(bits) => {
                let expected = shape
                    .iter()
                    .try_fold(1u64, |a, d| a.checked_mul(*d))
                    .and_then(|numel| numel.checked_mul(bits))
                    .filter(|bits| bits % 8 == 0)
                    .map(|bits| bits / 8);
                if expected != Some(end_off - begin) {
                    mismatched.add(|| {
                        format!(
                            "{label} ({dtype} {shape:?} is {} bytes, header says {})",
                            expected
                                .map_or("an unrepresentable number of".into(), |e| e.to_string()),
                            end_off - begin
                        )
                    });
                }
            }
        }
        entries.push(Entry {
            name: label,
            begin,
            end: end_off,
        });
    }
    use Severity::{High, Medium};
    #[rustfmt::skip]
    let rows = [
        (&duplicates, "DUPLICATE-KEY", Medium, "Duplicate keys in the header",
            "key(s) appear more than once", "; parsers keep different copies, so a scanner and a loader can disagree."),
        (&dup_fields, "DUPLICATE-KEY", Medium, "Duplicate fields in a tensor entry",
            "tensor field(s) appear more than once", "; the reference loader rejects a repeated field and other parsers keep one copy."),
        (&unknown_dtype, "UNKNOWN-DTYPE", Medium, "Unknown tensor dtype",
            "tensor(s) use a dtype the safetensors spec does not define", ", so their size cannot be checked."),
        (&mismatched, "SIZE-MISMATCH", High, "Tensor byte range does not match its shape",
            "tensor(s) have a byte range different from product(shape) x dtype size", "; the extra bytes are not weights."),
        (&bad_offsets, "BAD-OFFSETS", High, "Tensor data_offsets run backwards", "tensor(s) have begin > end", "."),
        (&extra_fields, "UNKNOWN-FIELD", Medium, "Unexpected fields in a tensor entry",
            "field(s) outside dtype, shape and data_offsets", "; loaders ignore them, so they can carry anything."),
    ];
    for (tally, id, sev, title, what, after) in rows {
        let id = format!("LLMMAN-SAFETENSORS-{id}");
        let detail = |n, ex| format!("{n} {what} ({ex}){after}");
        out.extend(
            tally
                .finding(&id, sev, title, detail)
                .map(|f| f.at_offset(8)),
        );
    }
    out.extend(
        bad_entries
            .finding(
                "LLMMAN-SAFETENSORS-BAD-HEADER",
                Severity::High,
                "Safetensors header is invalid",
                |n, ex| {
                    format!(
                        "{n} tensor entr(ies) lack a valid dtype, shape or data_offsets ({ex})."
                    )
                },
            )
            .map(|f| f.at_offset(0)),
    );
    // The data section must be tiled exactly by the sorted tensors.
    let data_base = 8 + n;
    let data_len = file_len - data_base;
    entries.sort_by_key(|e| (e.begin, e.end));
    let mut cursor = 0u64;
    let mut gaps: Vec<(u64, u64)> = Vec::new();
    let mut overlaps = Tally::default();
    for e in &entries {
        if e.begin > cursor {
            gaps.push((cursor, e.begin.min(data_len)));
        } else if e.begin < cursor {
            overlaps.add(|| format!("{} starts at {} before {}", e.name, e.begin, cursor));
        }
        cursor = cursor.max(e.end);
    }
    gaps.retain(|(s, e)| e > s);
    out.extend(
        overlaps
            .finding(
                "LLMMAN-SAFETENSORS-OVERLAP",
                Severity::High,
                "Tensor data ranges overlap",
                |n, ex| {
                    format!("{n} tensor(s) overlap an earlier one ({ex}); the loader rejects this.")
                },
            )
            .map(|f| f.at_offset(data_base)),
    );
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
            has_zip,
        )?;
        payload::relabel(&mut found, "Gap between tensors", "");
        out.extend(found);
    }
    if cursor > data_len {
        out.push(
            Finding::new(
                "LLMMAN-SAFETENSORS-BAD-OFFSETS",
                Severity::High,
                "Tensor data runs past the end of the file",
                format!("The tensors end at data byte {cursor} but the data section has {data_len} bytes; the file is truncated or the header lies."),
            )
            .at_offset(file_len),
        );
    } else if cursor < data_len {
        out.extend(payload::extra_data_findings(
            &mut file,
            "LLMMAN-SAFETENSORS-TRAILING-DATA",
            "after the last tensor",
            data_base + cursor,
            data_len - cursor,
            opts,
            has_zip,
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
                "The __metadata__ entry must be an object of strings.",
            )
            .with_evidence(head(raw.get().as_bytes(), 64)),
        );
        return;
    };
    let mut keys: HashSet<u64> = HashSet::new();
    let (mut bad, mut dup) = (Tally::default(), Tally::default());
    for (k, v) in &pairs.0 {
        if !keys.insert(hash_of(k.as_bytes())) {
            dup.add(|| k.clone());
        }
        out.extend(template::name_finding(k, "a safetensors metadata key"));
        match serde_json::from_str::<String>(v.get()) {
            Ok(text) => {
                let what = format!("safetensors metadata key {k}");
                let len = text.len() as u64;
                out.extend(template::string_findings(
                    Origin::for_key(k),
                    len,
                    &text,
                    None,
                    &what,
                ));
            }
            Err(_) => bad.add(|| k.chars().take(80).collect()),
        }
    }
    use Severity::Medium;
    out.extend(bad.finding("LLMMAN-SAFETENSORS-BAD-METADATA", Medium, "__metadata__ values are not all strings", |n, ex| {
        format!("{n} value(s) are not strings ({ex}); the format allows only strings, and other JSON can carry structured data past a string-only reader.")
    }));
    out.extend(dup.finding(
        "LLMMAN-SAFETENSORS-DUPLICATE-KEY",
        Medium,
        "Duplicate keys in __metadata__",
        |n, ex| format!("{n} metadata key(s) appear more than once ({ex})."),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::testutil::{self as tu, *};

    fn scan_bytes(bytes: &[u8]) -> Vec<Finding> {
        tu::scan_bytes("m.safetensors", bytes).findings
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
        s.trailing = pe_stub(3000);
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
        s.gap = random_bytes(5000, 5);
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
        s.trailing = zip_with("__main__.py", b"print(1)");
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

    /// A file with `header` (padded) and `data` bytes after it.
    fn raw(header: &str, data: &[u8]) -> Vec<u8> {
        let mut h = header.as_bytes().to_vec();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        [&(h.len() as u64).to_le_bytes()[..], &h, data].concat()
    }

    #[test]
    fn a_file_that_ends_inside_its_header_is_an_io_error_never_a_panic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.safetensors");
        let full = raw(
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[7],
        );
        // The length recorded before the file shrank is larger than what is left.
        for kept in [3usize, 7, 12, full.len() - 2] {
            std::fs::write(&path, &full[..kept]).unwrap();
            let r = scan(&path, full.len() as u64, &Options::default(), false);
            assert!(r.is_err(), "kept {kept}");
        }
        let short = tu::scan_bytes("m.safetensors", &full[..12]);
        assert_eq!(short.findings[0].id, "LLMMAN-SAFETENSORS-BAD-HEADER");
    }

    #[test]
    fn a_repeated_field_inside_a_tensor_descriptor_is_reported() {
        let one = |d: &str| {
            let f = scan_bytes(&raw(d, &[7]));
            f.into_iter()
                .filter(|f| f.id == "LLMMAN-SAFETENSORS-DUPLICATE-KEY")
                .collect::<Vec<_>>()
        };
        let clean = one(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#);
        assert!(clean.is_empty(), "{clean:#?}");
        let dup = one(r#"{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#);
        assert_eq!(dup.len(), 1, "{dup:#?}");
        assert_eq!(
            (dup[0].severity, dup[0].title.as_str()),
            (Severity::Medium, "Duplicate fields in a tensor entry")
        );
        assert!(dup[0].detail.contains("a.dtype"), "{}", dup[0].detail);
        let dup = one(
            r#"{"a":{"dtype":"U8","shape":[1],"shape":[2],"data_offsets":[0,1],"data_offsets":[0,1]}}"#,
        );
        assert!(
            dup[0].detail.starts_with("2 tensor field(s)"),
            "{}",
            dup[0].detail
        );
    }
}
