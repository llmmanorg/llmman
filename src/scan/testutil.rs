//! Writers for synthetic model files, shared by the scan tests.

use std::io::Write;
use std::path::{Path, PathBuf};

use super::files::{scan_file, FileResult};
use super::Options;

/// Scans `bytes` as a file called `name` through the real file-scan path.
pub fn scan_bytes(name: &str, bytes: &[u8]) -> FileResult {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    scan_file(&path, &Options::default())
}

pub fn ids(r: &FileResult) -> Vec<&str> {
    r.findings.iter().map(|f| f.id.as_str()).collect()
}

/// One metadata value for the test writer.
#[derive(Clone)]
pub enum V {
    Str(String),
    U32(u32),
    U64(u64),
    Bool(bool),
    StrArray(Vec<String>),
}

pub struct T {
    pub name: String,
    pub ty: u32,
    pub dims: Vec<u64>,
    pub offset: u64,
    pub data: Vec<u8>,
}

pub struct G {
    pub version: u32,
    pub kv: Vec<(String, V)>,
    pub tensors: Vec<T>,
    pub alignment: u64,
    /// Bytes written between padding and data when non-zero.
    pub pad_fill: Option<Vec<u8>>,
    pub trailing: Vec<u8>,
}

impl G {
    pub fn new() -> G {
        G {
            version: 3,
            kv: vec![("general.architecture".into(), V::Str("llama".into()))],
            tensors: Vec::new(),
            alignment: 32,
            pad_fill: None,
            trailing: Vec::new(),
        }
    }

    pub fn kv(mut self, k: &str, v: V) -> G {
        self.kv.push((k.into(), v));
        self
    }

    pub fn template(self, t: &str) -> G {
        self.kv("tokenizer.chat_template", V::Str(t.into()))
    }

    /// A tensor placed right after the previous one, aligned.
    pub fn tensor(mut self, name: &str, ty: u32, dims: &[u64], data: Vec<u8>) -> G {
        let offset = self
            .tensors
            .last()
            .map(|t| (t.offset + t.data.len() as u64).div_ceil(self.alignment) * self.alignment)
            .unwrap_or(0);
        self.tensors.push(T {
            name: name.into(),
            ty,
            dims: dims.to_vec(),
            offset,
            data,
        });
        self
    }

    pub fn bytes(&self) -> Vec<u8> {
        fn s(out: &mut Vec<u8>, v: &str) {
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }
        let mut kv = self.kv.clone();
        if self.alignment != 32 {
            kv.push(("general.alignment".into(), V::U32(self.alignment as u32)));
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in &kv {
            s(&mut out, k);
            match v {
                V::Str(x) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    s(&mut out, x);
                }
                V::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                V::U64(x) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                V::Bool(x) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(*x as u8);
                }
                V::StrArray(xs) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        s(&mut out, x);
                    }
                }
            }
        }
        for t in &self.tensors {
            s(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            out.extend_from_slice(&t.offset.to_le_bytes());
        }
        let pad_to = |out: &mut Vec<u8>, target: usize, fill: &Option<Vec<u8>>| {
            let need = target - out.len();
            match fill {
                Some(f) if !f.is_empty() => out.extend(f.iter().cycle().take(need)),
                _ => out.resize(target, 0),
            }
        };
        let a = self.alignment as usize;
        let data_start = out.len().div_ceil(a) * a;
        pad_to(&mut out, data_start, &self.pad_fill);
        for t in &self.tensors {
            let at = data_start + t.offset as usize;
            let end = at + t.data.len();
            if end > out.len() {
                out.resize(end, 0);
            }
            out[at..end].copy_from_slice(&t.data);
        }
        let end_padded = out.len().div_ceil(a) * a;
        out.resize(end_padded, 0);
        out.extend_from_slice(&self.trailing);
        out
    }

    pub fn write(&self, dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&self.bytes())
            .unwrap();
        path
    }
}

/// A Q8_0 block: fp16 scale bits and 32 quantized bytes.
pub fn q8_block(d: u16, qs: [u8; 32]) -> Vec<u8> {
    let mut b = d.to_le_bytes().to_vec();
    b.extend_from_slice(&qs);
    b
}

pub fn f32_data(n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect()
}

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

/// A harmless MZ + PE stub: valid headers and a marker string, not code.
pub fn pe_stub(len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len.max(0x200)];
    v[0] = b'M';
    v[1] = b'Z';
    v[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    v[0x80..0x84].copy_from_slice(b"PE\0\0");
    v[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
    let msg = b"This is a harmless synthetic test stub.";
    v[0x100..0x100 + msg.len()].copy_from_slice(msg);
    // Some structure so that it compresses like a real file does.
    for (i, b) in v.iter_mut().enumerate().skip(0x200) {
        *b = ((i * 7) % 251) as u8 & 0x3f;
    }
    v
}

/// Deterministic pseudo-random bytes (xorshift).
pub fn random_bytes(n: usize, mut seed: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.extend_from_slice(&seed.to_le_bytes());
    }
    v.truncate(n);
    v
}

pub fn deflate(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// A stored ZIP of `(name, body)` members.
pub fn zip_members(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, body) in members {
        w.start_file(*name, opts).unwrap();
        w.write_all(body).unwrap();
    }
    w.finish().unwrap().into_inner()
}

pub fn zip_with(name: &str, body: &[u8]) -> Vec<u8> {
    zip_members(&[(name, body)])
}

/// `GLOBAL module name`, `BINUNICODE arg`, `TUPLE1`, `REDUCE`, `STOP`.
pub fn reduce_pickle(module: &str, name: &str, arg: &str) -> Vec<u8> {
    let mut p = vec![0x80, 2];
    p.extend_from_slice(format!("c{module}\n{name}\n").as_bytes());
    p.push(b'X');
    p.extend_from_slice(&(arg.len() as u32).to_le_bytes());
    p.extend_from_slice(arg.as_bytes());
    p.extend_from_slice(&[0x85, b'R', b'.']);
    p
}

/// A protocol 4 pickle importing through STACK_GLOBAL with memoized strings.
pub fn stack_global_pickle(module: &str, name: &str, arg: &str) -> Vec<u8> {
    let mut p = vec![0x80, 4];
    for s in [module, name] {
        p.push(0x8c);
        p.push(s.len() as u8);
        p.extend_from_slice(s.as_bytes());
        p.push(0x94);
    }
    p.extend_from_slice(&[0x93, 0x94, 0x8c, arg.len() as u8]);
    p.extend_from_slice(arg.as_bytes());
    p.extend_from_slice(&[0x94, 0x85, 0x94, b'R', 0x94, b'.']);
    p
}

/// What `torch.save` writes for a state dict: only tensor internals.
pub fn torch_state_dict_pickle() -> Vec<u8> {
    let mut p = vec![0x80, 2];
    p.extend_from_slice(b"ccollections\nOrderedDict\nq\x00)Rq\x01(X\x01\x00\x00\x00wq\x02");
    p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\nq\x03(");
    p.extend_from_slice(b"(X\x07\x00\x00\x00storageq\x04ctorch\nFloatStorage\nq\x05X\x01\x00\x00\x000q\x06X\x03\x00\x00\x00cpuq\x07K\x04tq\x08Qq\t");
    p.extend_from_slice(b"K\x00K\x02K\x02\x86q\nK\x02K\x01\x86q\x0b\x89ccollections\nOrderedDict\nq\x0c)Rq\rtq\x0eRq\x0fusb.");
    p
}
