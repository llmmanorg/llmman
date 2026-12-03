//! The SentencePiece BPE model of the CTC head (`ctc.tokenizer.spm_model`,
//! a serialized `ModelProto`): reader, the `nmt_nfkc` normalizer (a
//! precompiled character map over a double-array trie) and BPE
//! encode/decode, written from the format description without the library.
//!
//! [`Bpe::encode`] gives the ids of one word, with the `▁` of a word start,
//! as NeMo's CTC alignment feeds the head's targets. User-defined pieces
//! (`<spk:0>`, `<ev:laughter>`) are not matched inside text; the alignment
//! strips them first.

use std::collections::HashMap;

use anyhow::{bail, Context as _, Result};

pub const SPACE: char = '\u{2581}';

/// `ModelProto.SentencePiece.Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl Kind {
    fn from_proto(v: u64) -> Kind {
        match v {
            2 => Kind::Unknown,
            3 => Kind::Control,
            4 => Kind::UserDefined,
            5 => Kind::Unused,
            6 => Kind::Byte,
            _ => Kind::Normal,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    pub kind: Kind,
}

enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
    Other,
}

fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
    let mut x = 0u64;
    let mut shift = 0;
    loop {
        let Some(&c) = b.get(*i) else {
            bail!("truncated varint");
        };
        *i += 1;
        if shift >= 64 {
            bail!("varint too long");
        }
        x |= u64::from(c & 0x7f) << shift;
        shift += 7;
        if c & 0x80 == 0 {
            return Ok(x);
        }
    }
}

fn fields(b: &[u8]) -> Result<Vec<(u64, Value<'_>)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let v = match key & 7 {
            0 => Value::Varint(varint(b, &mut i)?),
            1 => {
                i = i
                    .checked_add(8)
                    .filter(|&e| e <= b.len())
                    .context("truncated")?;
                Value::Other
            }
            2 => {
                let len = varint(b, &mut i)? as usize;
                let end = i
                    .checked_add(len)
                    .filter(|&e| e <= b.len())
                    .context("truncated")?;
                let v = Value::Bytes(&b[i..end]);
                i = end;
                v
            }
            5 => {
                let end = i + 4;
                let raw = b.get(i..end).context("truncated")?;
                i = end;
                Value::Fixed32(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
            }
            t => bail!("unsupported protobuf wire type {t}"),
        };
        out.push((key >> 3, v));
    }
    Ok(out)
}

/// SentencePiece's `nmt_nfkc` map: a darts-clone double array from a byte
/// string to an offset into a pool of NUL-terminated replacements.
#[derive(Debug, Clone, Default)]
struct CharsMap {
    trie: Vec<u32>,
    pool: Vec<u8>,
}

impl CharsMap {
    fn parse(blob: &[u8]) -> Result<CharsMap> {
        let size = blob
            .get(..4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
            .context("charsmap too short")?;
        let trie_bytes = blob.get(4..4 + size).context("charsmap trie truncated")?;
        if size % 4 != 0 {
            bail!("charsmap trie size {size} is not a whole number of units");
        }
        Ok(CharsMap {
            trie: trie_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
            pool: blob[4 + size..].to_vec(),
        })
    }

    /// The longest key that is a prefix of `input`, with its replacement.
    fn longest(&self, input: &[u8]) -> Option<(usize, &[u8])> {
        let unit = |pos: usize| self.trie.get(pos).copied();
        let offset = |u: u32| ((u >> 10) as usize) << ((u & (1 << 9)) >> 6);
        let mut pos = 0usize;
        let mut u = unit(pos)?;
        pos ^= offset(u);
        let mut best = None;
        for (i, &c) in input.iter().enumerate() {
            pos ^= usize::from(c);
            let Some(next) = unit(pos) else { break };
            u = next;
            if u & ((1 << 31) | 0xFF) != u32::from(c) {
                break;
            }
            pos ^= offset(u);
            if (u >> 8) & 1 == 1 {
                let Some(value) = unit(pos) else { break };
                best = Some((i + 1, (value & ((1 << 31) - 1)) as usize));
            }
        }
        let (len, at) = best?;
        let rest = self.pool.get(at..)?;
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        Some((len, &rest[..end]))
    }

    fn normalize(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < bytes.len() {
            match self.longest(&bytes[i..]) {
                Some((len, rep)) => {
                    out.push_str(&String::from_utf8_lossy(rep));
                    i += len;
                }
                None => {
                    // a key that ended inside a character leaves `i` off a boundary
                    let ch = text.get(i..).and_then(|t| t.chars().next());
                    out.push(ch.unwrap_or('\u{FFFD}'));
                    i += ch.map_or(1, char::len_utf8);
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct Bpe {
    pieces: Vec<Piece>,
    index: HashMap<String, u32>,
    charsmap: Option<CharsMap>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    unk: u32,
}

/// A scored adjacent pair of symbols; the heap's maximum is the best score,
/// then the leftmost.
struct Pair {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}

impl PartialEq for Pair {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Pair {}

impl PartialOrd for Pair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Pair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then(other.left.cmp(&self.left))
    }
}

impl Bpe {
    /// Reads a serialized `ModelProto`; only BPE models are accepted.
    pub fn from_proto(blob: &[u8]) -> Result<Bpe> {
        let mut pieces = Vec::new();
        let mut model_type = 1u64;
        let mut charsmap = None;
        let (mut dummy, mut extra, mut escape) = (true, true, true);
        for (n, v) in fields(blob)? {
            match (n, v) {
                (1, Value::Bytes(b)) => {
                    let mut p = Piece {
                        text: String::new(),
                        score: 0.0,
                        kind: Kind::Normal,
                    };
                    for (n, v) in fields(b)? {
                        match (n, v) {
                            (1, Value::Bytes(t)) => {
                                p.text = String::from_utf8_lossy(t).into_owned()
                            }
                            (2, Value::Fixed32(s)) => p.score = f32::from_bits(s),
                            (3, Value::Varint(k)) => p.kind = Kind::from_proto(k),
                            _ => {}
                        }
                    }
                    pieces.push(p);
                }
                (2, Value::Bytes(b)) => {
                    for (n, v) in fields(b)? {
                        if let (3, Value::Varint(t)) = (n, v) {
                            model_type = t;
                        }
                    }
                }
                (3, Value::Bytes(b)) => {
                    for (n, v) in fields(b)? {
                        match (n, v) {
                            (2, Value::Bytes(m)) if !m.is_empty() => {
                                charsmap = Some(CharsMap::parse(m)?)
                            }
                            (3, Value::Varint(x)) => dummy = x != 0,
                            (4, Value::Varint(x)) => extra = x != 0,
                            (5, Value::Varint(x)) => escape = x != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if model_type != 2 {
            bail!("the SentencePiece model has type {model_type}, only BPE (2) is read");
        }
        if pieces.is_empty() {
            bail!("the SentencePiece model has no pieces");
        }
        let unk = pieces
            .iter()
            .position(|p| p.kind == Kind::Unknown)
            .unwrap_or(0) as u32;
        let index = pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p.kind, Kind::Normal | Kind::UserDefined))
            .map(|(i, p)| (p.text.clone(), i as u32))
            .collect();
        Ok(Bpe {
            pieces,
            index,
            charsmap,
            add_dummy_prefix: dummy,
            remove_extra_whitespaces: extra,
            escape_whitespaces: escape,
            unk,
        })
    }

    pub fn from_base64(text: &str) -> Result<Bpe> {
        use base64::Engine as _;
        let blob = base64::engine::general_purpose::STANDARD
            .decode(text.trim())
            .context("ctc.tokenizer.spm_model is not base64")?;
        Bpe::from_proto(&blob)
    }

    /// The CTC blank is the id after the last piece.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The id of `text` when it is a user-defined piece (`<ev:...>`, `<spk:N>`).
    pub fn user_piece(&self, text: &str) -> Option<u32> {
        self.index
            .get(text)
            .copied()
            .filter(|&id| self.pieces[id as usize].kind == Kind::UserDefined)
    }

    /// Whether piece `id` is punctuation alone (`.`, `▁"`, `?`).
    pub fn is_punctuation(&self, id: u32) -> bool {
        self.pieces.get(id as usize).is_some_and(|p| {
            let t = p.text.trim_start_matches(SPACE);
            p.kind == Kind::Normal && !t.is_empty() && t.chars().all(|c| !c.is_alphanumeric())
        })
    }

    pub fn unk(&self) -> u32 {
        self.unk
    }

    /// Normalized, extra spaces dropped if the model asks, dummy prefix, spaces as `▁`.
    pub fn normalize(&self, text: &str) -> String {
        let mut s = match &self.charsmap {
            Some(m) => m.normalize(text),
            None => text.to_owned(),
        };
        if self.remove_extra_whitespaces {
            s = s.split_whitespace().collect::<Vec<_>>().join(" ");
        }
        if s.is_empty() {
            return s;
        }
        if self.add_dummy_prefix {
            s.insert(0, ' ');
        }
        if self.escape_whitespaces {
            s = s.replace(' ', &SPACE.to_string());
        }
        s
    }

    /// BPE: characters merged by best piece score, leftmost first; a
    /// character the vocabulary lacks is the unknown id. A heap of mergeable
    /// pairs keeps n characters at O(n log n).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm = self.normalize(text);
        // Symbols are byte ranges of `norm`, in a linked list; a heap holds
        // the scored adjacent pairs, best score then leftmost first.
        let mut start: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
        let n = start.len();
        start.push(norm.len());
        let mut end: Vec<usize> = start[1..].to_vec();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap = std::collections::BinaryHeap::new();
        let push = |heap: &mut std::collections::BinaryHeap<Pair>,
                    start: &[usize],
                    end: &[usize],
                    l: usize,
                    r: usize| {
            if let Some(&id) = self.index.get(&norm[start[l]..end[r]]) {
                heap.push(Pair {
                    score: self.pieces[id as usize].score,
                    left: l,
                    right: r,
                    len: end[r] - start[l],
                });
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &start, &end, i, i + 1);
        }
        while let Some(p) = heap.pop() {
            // stale: a side was merged away, or grew since the pair was scored
            if !alive[p.left]
                || !alive[p.right]
                || next[p.left] != p.right
                || end[p.right] - start[p.left] != p.len
            {
                continue;
            }
            end[p.left] = end[p.right];
            alive[p.right] = false;
            next[p.left] = next[p.right];
            if next[p.left] < n {
                prev[next[p.left]] = p.left;
            }
            if prev[p.left] < n {
                push(&mut heap, &start, &end, prev[p.left], p.left);
            }
            if next[p.left] < n {
                push(&mut heap, &start, &end, p.left, next[p.left]);
            }
        }
        let mut ids = Vec::new();
        let mut i = 0;
        while i < n {
            ids.push(
                self.index
                    .get(&norm[start[i]..end[i]])
                    .copied()
                    .unwrap_or(self.unk),
            );
            i = next[i];
        }
        ids
    }

    /// Pieces joined, `▁` back to a space, the dummy prefix's space dropped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let joined: String = ids
            .iter()
            .filter_map(|&id| self.pieces.get(id as usize))
            .filter(|p| p.kind != Kind::Control && p.kind != Kind::Unknown)
            .map(|p| p.text.as_str())
            .collect();
        let text = joined.replace(SPACE, " ");
        match (self.add_dummy_prefix, text.strip_prefix(' ')) {
            (true, Some(rest)) => rest.to_owned(),
            _ => text,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint_bytes(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }

    fn field_bytes(n: u64, body: &[u8]) -> Vec<u8> {
        let mut out = varint_bytes(n << 3 | 2);
        out.extend(varint_bytes(body.len() as u64));
        out.extend_from_slice(body);
        out
    }

    fn piece(text: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut p = field_bytes(1, text.as_bytes());
        p.extend(varint_bytes(2 << 3 | 5));
        p.extend(score.to_le_bytes());
        p.extend(varint_bytes(3 << 3));
        p.extend(varint_bytes(kind));
        field_bytes(1, &p)
    }

    fn model() -> Bpe {
        let mut m = Vec::new();
        m.extend(piece("<unk>", 0.0, 2));
        m.extend(piece("<spk:0>", 0.0, 4));
        let pieces = [
            ("\u{2581}", -1.0),
            ("t", -2.0),
            ("h", -3.0),
            ("e", -4.0),
            ("c", -5.0),
            ("a", -6.0),
            ("th", -7.0),
            ("\u{2581}th", -8.0),
            ("\u{2581}the", -9.0),
            ("\u{2581}c", -10.0),
            ("at", -11.0),
            ("\u{2581}cat", -12.0),
        ];
        for (t, s) in pieces {
            m.extend(piece(t, s, 1));
        }
        let mut trainer = varint_bytes(3 << 3);
        trainer.extend(varint_bytes(2));
        m.extend(field_bytes(2, &trainer));
        let mut norm = field_bytes(1, b"identity");
        norm.extend(varint_bytes(4 << 3));
        norm.extend(varint_bytes(0));
        m.extend(field_bytes(3, &norm));
        Bpe::from_proto(&m).unwrap()
    }

    #[test]
    fn a_word_is_merged_by_piece_score_with_its_word_start() {
        let bpe = model();
        let the = bpe.encode("the");
        assert_eq!(bpe.decode(&the), "the");
        assert_eq!(the.len(), 1, "{the:?}");
        let cat = bpe.encode("cat");
        assert_eq!(bpe.decode(&cat), "cat");
        assert_eq!(cat.len(), 1);
        let odd = bpe.encode("tz");
        assert_eq!(odd.last(), Some(&bpe.unk()));
        assert_eq!(bpe.decode(&bpe.encode("the cat")), "the cat");
    }

    /// Naive reference for `encode`: rescan every pair for each merge.
    fn encode_rescanning(bpe: &Bpe, text: &str) -> Vec<u32> {
        let norm = bpe.normalize(text);
        let mut syms: Vec<String> = norm.chars().map(String::from).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let joined = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = bpe.index.get(&joined) {
                    let score = bpe.pieces[id as usize].score;
                    if best.is_none_or(|(_, s)| score > s) {
                        best = Some((i, score));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let right = syms.remove(i + 1);
            syms[i].push_str(&right);
        }
        syms.iter()
            .map(|s| bpe.index.get(s).copied().unwrap_or(bpe.unk))
            .collect()
    }

    #[test]
    fn the_heap_merges_as_the_rescanning_loop_does() {
        let bpe = model();
        let alphabet: Vec<char> = "the cat\u{e9}".chars().collect();
        let mut x = 12345u64;
        for len in (0..40).chain([300]) {
            for _ in 0..20 {
                let text: String = (0..len)
                    .map(|_| {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        alphabet[(x >> 33) as usize % alphabet.len()]
                    })
                    .collect();
                assert_eq!(
                    bpe.encode(&text),
                    encode_rescanning(&bpe, &text),
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn a_long_run_without_spaces_is_not_quadratic() {
        let bpe = model();
        let text = "the".repeat(60_000);
        let t0 = std::time::Instant::now();
        let ids = bpe.encode(&text);
        assert!(!ids.is_empty());
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(5),
            "{:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn a_long_text_round_trips_and_short_runs_match_the_rescanning_loop() {
        let bpe = model();
        let text = vec!["the cat"; 20_000].join(" ");
        let ids = bpe.encode(&text);
        assert_eq!(bpe.decode(&ids), text);
        assert_eq!(ids.len(), 40_000);
        // an unbroken run of one letter pair merges left to right
        assert_eq!(bpe.encode("atatat").len(), 4);
        for word in ["thecat", "catthe", "tthhee", "cacacat", "thethethe"] {
            assert_eq!(bpe.encode(word), encode_rescanning(&bpe, word), "{word}");
        }
    }

    #[test]
    fn punctuation_pieces_carry_no_letters() {
        let bpe = model();
        // the test model has no punctuation piece
        assert!(!bpe.is_punctuation(5));
        assert!(!bpe.is_punctuation(9999));
    }

    #[test]
    fn normalization_adds_the_prefix_and_escapes_spaces() {
        let bpe = model();
        assert_eq!(bpe.normalize("a b"), "\u{2581}a\u{2581}b");
        assert_eq!(bpe.normalize(""), "");
    }

    #[test]
    fn only_bpe_models_are_read() {
        let mut m = piece("<unk>", 0.0, 2);
        let mut trainer = varint_bytes(3 << 3);
        trainer.extend(varint_bytes(1));
        m.extend(field_bytes(2, &trainer));
        assert!(Bpe::from_proto(&m)
            .unwrap_err()
            .to_string()
            .contains("only BPE"));
        assert!(Bpe::from_proto(&[0x0a, 0xff]).is_err());
    }

    #[test]
    fn a_key_that_ends_inside_a_character_does_not_panic() {
        let unit =
            |label: u32, offset: u32, leaf: bool| label | (u32::from(leaf) << 8) | (offset << 10);
        let mut trie = vec![0u32; 0x100];
        trie[0] = unit(0, 1, false);
        trie[0xE3] = unit(0xE2, 2, true);
        trie[0xE1] = 0;
        let map = CharsMap {
            trie,
            pool: b"A\0".to_vec(),
        };
        let out = map.normalize("\u{2581}x");
        assert!(out.starts_with('A') && out.ends_with('x'), "{out:?}");
    }

    #[test]
    fn the_double_array_walk_follows_darts_clone_units() {
        // unit: label | has_leaf << 8 | offset << 10
        let unit =
            |label: u32, offset: u32, leaf: bool| label | (u32::from(leaf) << 8) | (offset << 10);
        let mut trie = vec![0u32; 0x80];
        // the root's offset 1 puts the node of byte 'a' at 1 ^ 0x61
        trie[0] = unit(0, 1, false);
        // that node has a leaf, found at 0x60 ^ 2, whose value is the pool offset
        trie[0x60] = unit(0x61, 2, true);
        trie[0x62] = 0;
        let map = CharsMap {
            trie,
            pool: b"A\0".to_vec(),
        };
        assert_eq!(map.longest(b"a"), Some((1, &b"A"[..])));
        assert_eq!(map.longest(b"xyz"), None);
        assert_eq!(map.normalize("bab"), "bAb");
    }
}
