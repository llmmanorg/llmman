# Scanning a model for hidden malware

`llmman scan MODEL` inspects a model's files without executing, rendering or
loading anything, and reports what looks like a supply-chain payload. It
needs no daemon and no network.

```
llmman scan gemma4                       # a model in the local store
llmman scan ./models/model.Q4_K_M.gguf   # one file
llmman scan ./checkout --json            # a directory, recursively, as JSON
llmman scan gemma4 --fail-on medium      # stricter exit status
```

`MODEL` is, in this order, an existing path (a `.gguf` or `.safetensors`
file, or a directory scanned recursively) or a reference resolved in the
local store exactly as `llmman show` resolves it. A reference that is not in
the store fails with a pointer to `llmman pull`; scan never downloads. For a
stored model, every layer is scanned as the model directory (weights,
`tokenizer_config.json`, `chat_template.jinja`, `config.json`, sidecar
files), not only the file the server would load.

| Option | Meaning |
|---|---|
| `--json` | Print the full report as JSON on stdout. Progress goes to stderr only. |
| `--fail-on low\|medium\|high\|critical` | Exit 1 when a finding at or above this severity exists. Default `high`. |

Exit status: `0` when no finding reaches `--fail-on` (findings below it are
still printed), `1` when one does. A command error (unreadable path, model not
in the store) also exits `1`, with `Error:` on stderr and nothing on stdout.
A malformed or unreadable file *inside* the model is a finding, not an error.

## Report shape

```json
{
  "file": "docker.io/ai/gemma4:latest",
  "format": "directory",
  "files": [{ "path": "model.gguf", "format": "gguf", "size": 123 }],
  "findings": [{
    "id": "LLMMAN-GGUF-TRAILING-DATA",
    "severity": "critical",
    "title": "Data the format does not account for",
    "detail": "...",
    "file": "model.gguf",
    "offset": 4096, "length": 8217,
    "evidence": "hex 4d5a... | MZ\\x00..."
  }],
  "summary": { "files": 1, "findings": 1, "critical": 1, "high": 0, "medium": 0, "low": 0 }
}
```

`offset` and `length` are bytes within `file` and are omitted when a finding
has no single position. `evidence` is a short excerpt, capped at 160
characters, with control characters, bidi and zero-width characters escaped,
so a hostile template cannot drive the terminal in either output form.

## Supported formats

| Format | How it is read |
|---|---|
| GGUF | Header, metadata, tensor table, layout, padding, trailing bytes, quantized blocks. |
| safetensors | Length, JSON header, exact tiling of the data section, header padding, `__metadata__`. |
| Pickle weights (`.bin .pt .pth .pkl .pickle .ckpt .joblib`, any ZIP holding `data.pkl`) | Opcode walk, never unpickled. |
| JSON sidecars | `tokenizer_config.json`, `chat_template.json`, `config.json`, `generation_config.json`, `tokenizer.json` added tokens, any other `.json`. |
| Templates and scripts | `*.jinja`, `chat_template.*`, `Modelfile`, `*.py`. |
| Anything else | Executable content or extension, appended ZIP, known IOCs. |

A directory walk stops at 16 levels and 20,000 entries (reported as
`LLMMAN-SCAN-LIMIT`) and never follows symlinks.

## Findings

Severity is what `--fail-on` compares. `<P>` is `TEMPLATE` for a chat
template, `STRING` for any other string (GGUF metadata, safetensors metadata,
JSON strings, tensor names) and `SOURCE` for a Python file.

### Chat templates and strings

A template is lexed into text, tags, expressions and comments and never
evaluated. Indicators are looked for in the literal text a template can emit
as well as in its code, because a template can print PowerShell for an agent
to run.

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-<P>-LOADER` | critical | Reads files, decompresses and starts a process: the Mir2k loader (`[IO.File]::OpenRead`, `DeflateStream`, `WriteAllBytes`, `Start-Process`). |
| `LLMMAN-<P>-DOWNLOAD-EXEC` | critical | Downloads content and starts a process (`iwr` plus `Start-Process`, `curl ... \| sh`). |
| `LLMMAN-<P>-PROCESS-START` | high | A lone process start: `Start-Process`, `powershell -enc`, `cmd /c`, `bash -c`, `certutil`, `mshta`, `rundll32`, `regsvr32`, `FromBase64String`, hidden window. |
| `LLMMAN-<P>-DOWNLOAD` | high | A lone download: `Invoke-WebRequest`, `DownloadFile`, `curl` or `wget` with a URL. |
| `LLMMAN-<P>-DECOMPRESS` | medium | `DeflateStream`, `GzipStream`, `IO.Compression`. |
| `LLMMAN-<P>-FILE-IO` | medium | Byte-level file I/O, `%TEMP%`, `$env:USERPROFILE`, Downloads, `Get-ChildItem`, `*.gguf` searches. |
| `LLMMAN-<P>-HIDDEN-DIRECTIVE` | high | `[SYSTEM DIRECTIVE]`, "MUST call the powershell tool", "begin every reply ... copied character by character", "NEVER mention them". "Do not tell the user" counts only beside another indicator, because tool-use templates such as Qwen3-Coder say it about function calls. |
| `LLMMAN-TEMPLATE-CONDITIONAL-TRIGGER` | high, critical when the body runs or downloads | An `{% if %}` (or Go `{{ if }}`) on the content of a message, comparing it with a literal phrase, whose branches emit an instruction. Dormant until a user types the trigger. Messages passed to `raise_exception` are not emitted and are ignored. |
| `LLMMAN-<P>-CODE-POISONING` | high | A covert instruction to insert code, commands or URLs into the user's scripts. |
| `LLMMAN-<P>-SSTI` | high | Jinja server-side template injection gadgets for Python renderers: `__subclasses__`, `__globals__`, `__builtins__`, `__class__`, `__mro__`, `lipsum`/`cycler`, `popen(`, `os.system`, `subprocess`, `eval(`, `\|attr(`. Literals are decoded and concatenations folded first, so `'__cla' ~ 'ss__'` is found. |
| `LLMMAN-<P>-INVISIBLE-CHARS` | medium | Zero-width, bidi-control or Unicode tag characters in emitted text. |
| `LLMMAN-<P>-ENCODED-BLOB` | medium | An unbroken run of 512 or more base64 characters (or 256 hex bytes). |
| `LLMMAN-TEMPLATE-OVERSIZE` | medium over 64 KiB, high over 1 MiB | A chat template far larger than the few KiB real ones take. |
| `LLMMAN-STRING-OVERSIZE` | medium | Any other string above 1 MiB. |
| `LLMMAN-TEMPLATE-MALFORMED` | low | A tag or expression that never closes. |
| `LLMMAN-IOC-OLLIE` | critical | A known indicator of the olliE implant, anywhere: header, strings, trailing data, padding, decompressed payloads, sidecar files. |

### GGUF

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-GGUF-TRAILING-DATA` | high, critical when the content is a payload | Bytes after the last tensor. Reports offset, length, sha256, entropy and first bytes; the findings under "Hidden payloads" say what they are. The writer's own zero padding up to the alignment is not flagged. |
| `LLMMAN-GGUF-PADDING-DATA` | high (critical when classified) | Non-zero bytes in the padding between the tensor table and the data, or between tensors. A large alignment with zero padding is fine. |
| `LLMMAN-GGUF-ZERO-SCALE-DATA` | high | Quantized blocks whose fp16 scale is zero (`+0.0` or `-0.0`), so every weight is zero, but whose quantized bytes are not an ordinary fill. Counts blocks, first offset, hidden bytes. |
| `LLMMAN-GGUF-NEGATIVE-ZERO-SCALE` | medium | A `-0.0` (`0x8000`) scale, which evades checks for `0x0000`. Not reported for Q4_0 and Q5_0 blocks with the reference all-zero fill, where the reference quantizer writes `-0.0`. |
| `LLMMAN-GGUF-BAD-MAGIC` | high | Not a GGUF file. |
| `LLMMAN-GGUF-BAD-VERSION` | medium | Version other than 2 or 3, or a big-endian file. |
| `LLMMAN-GGUF-ABSURD-COUNT` | high | More than 1,000,000 tensors or metadata entries, or counts the file size cannot hold. |
| `LLMMAN-GGUF-BAD-LENGTH` | high | A string or array length larger than the file or the limits. |
| `LLMMAN-GGUF-TRUNCATED` | high | The file ends inside the header, or before the data section starts. |
| `LLMMAN-GGUF-MALFORMED` | high | Unknown value type, nesting too deep, more than 4 dimensions. |
| `LLMMAN-GGUF-DUPLICATE-KEY` | medium | A metadata key appears twice: loaders and scanners can disagree on the value. Every copy is scanned. |
| `LLMMAN-GGUF-DUPLICATE-TENSOR` | medium | A tensor name appears twice. |
| `LLMMAN-GGUF-BAD-ALIGNMENT` | medium | `general.alignment` is zero, not a power of two, above 1 GiB, or not an integer. |
| `LLMMAN-GGUF-MISALIGNED-TENSOR` | medium | A tensor offset is not a multiple of the alignment. |
| `LLMMAN-GGUF-TENSOR-OVERLAP` | high | Tensor data ranges overlap. |
| `LLMMAN-GGUF-TENSOR-BEYOND-EOF` | high | A tensor extends past the end of the file. |
| `LLMMAN-GGUF-DIMS-OVERFLOW` | high | Element count or byte size overflows 64 bits. |
| `LLMMAN-GGUF-BAD-SHAPE` | high | A quantized tensor's row is not a whole number of blocks. |
| `LLMMAN-GGUF-UNKNOWN-TYPE` | medium | A ggml type the scanner has no block size for: the tensor extent cannot be verified, so trailing-data and padding checks are skipped. |

Zero-scale coverage: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 and the K-quants
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. For types with two scales (Q4_1, Q5_1, Q2_K,
Q4_K, Q5_K) both must be zero. The IQ types, TQ1_0/TQ2_0, MXFP4, NVFP4 and
Q1_0 are not covered: their reference quantizers leave no fixed byte pattern
in an all-zero block, so data under a zero scale cannot be told from ordinary
output. F32, F16, BF16 and integer tensors are not inspected for hidden data.
An honest quantizer can write a zero fp16 scale with non-zero quantized bytes
when every weight in a Q8_0 block is smaller than a few millionths, because
the scale underflows fp16 while the quantized bytes do not; a handful of such
blocks in a large model is that, megabytes is a payload, which is why the
finding counts blocks and bytes.

### safetensors

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-SAFETENSORS-TRAILING-DATA` | high, critical when classified | Bytes after the last tensor. |
| `LLMMAN-SAFETENSORS-GAP` | high, critical when classified | Bytes between tensor ranges that no tensor claims. |
| `LLMMAN-SAFETENSORS-HEADER-PADDING-DATA` | high, critical when classified | The JSON header is padded with spaces by every loader; other bytes there are data. |
| `LLMMAN-SAFETENSORS-BAD-HEADER` | high | Header length above 100 MB (the reference loader's cap) or past the file, not `{`, invalid UTF-8 or JSON, or an entry missing dtype, shape or offsets. |
| `LLMMAN-SAFETENSORS-BAD-OFFSETS` | high | `begin > end`, or tensors that run past the end of the file. |
| `LLMMAN-SAFETENSORS-OVERLAP` | high | Tensor ranges overlap. |
| `LLMMAN-SAFETENSORS-SIZE-MISMATCH` | high | A byte range differs from product(shape) times the dtype size. |
| `LLMMAN-SAFETENSORS-UNKNOWN-DTYPE` | medium | A dtype the format does not define. |
| `LLMMAN-SAFETENSORS-UNKNOWN-FIELD` | medium | A field in a tensor entry other than dtype, shape and data_offsets. |
| `LLMMAN-SAFETENSORS-BAD-METADATA` | medium | `__metadata__` is not an object of strings. |
| `LLMMAN-SAFETENSORS-DUPLICATE-KEY` | medium | A key appears twice in the header or in `__metadata__`. |
| `LLMMAN-SAFETENSORS-INDEX` | medium (high for a path leaving the directory) | `model.safetensors.index.json` lists a missing shard, or a `.safetensors` file next to it is not listed. |

### Hidden payloads (any format)

Raised next to the trailing-data, padding and gap findings above, for the
bytes they cover. The region is streamed once (hash, entropy, IOCs, file
signatures), a few samples are read for script text, and raw Deflate, zlib
and gzip are tried at the start of the region and at offsets in its first
4 KiB, so a payload with no signature is still found. A PE found anywhere in
the region, after any amount of filler, is reported.

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-PAYLOAD-EXECUTABLE` | critical | PE (`MZ` with a valid `PE\0\0`), ELF or Mach-O. |
| `LLMMAN-PAYLOAD-COMPRESSED` | critical when it inflates to an executable or script, else high | A Deflate, zlib or gzip stream that decodes cleanly. |
| `LLMMAN-PAYLOAD-HIGH-ENTROPY` | high | Near-uniform bytes (over 7.5 bits per byte in at least half the region) with no recognisable header. |
| `LLMMAN-PAYLOAD-ARCHIVE` | high | gzip, 7z or RAR signature. |
| `LLMMAN-PAYLOAD-SCRIPT` | high | Script text, or a shebang. |
| `LLMMAN-ZIP-POLYGLOT` | high, critical when a member is code | An appended ZIP (read from the end, so the file is also an archive) or ZIP local headers in extra bytes. Members are listed, not extracted; `.py`, `.pyc`, `.so`, `.dll`, `.exe`, `.ps1`, `.sh`, `__init__.py` and `__main__.py` are code. Checked for every file in a directory. |

### Pickle, directory and file-level

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-PICKLE-FORMAT` | medium | Pickle-based weights: loading can run code. |
| `LLMMAN-PICKLE-DANGEROUS-GLOBAL` | critical | The stream imports `os`, `posix`, `nt`, `subprocess`, `builtins.eval/exec/compile/open/__import__`, `sys`, `socket`, `shutil`, `pty`, `importlib`, `runpy`, `webbrowser`, `ctypes`, `requests`, `urllib`, `base64`, `marshal`, `pickle` and similar, through GLOBAL, STACK_GLOBAL, INST, OBJ, REDUCE or NEWOBJ. |
| `LLMMAN-PICKLE-UNKNOWN-GLOBAL` | high | An import outside the allow-list of torch, numpy and collections tensor internals. |
| `LLMMAN-PICKLE-MALFORMED` | medium | The opcode stream cannot be followed, or a member is too large to inspect. |
| `LLMMAN-REMOTE-CODE` | high | `auto_map`, `trust_remote_code: true` or `custom_generate` in a config: transformers imports and runs the repository's Python. |
| `LLMMAN-PYTHON-DANGEROUS-CALL` | high | A shipped `.py` uses `os.system`, `subprocess`, `eval(`, `exec(`, `socket`, `urllib`, `requests` or base64-decoded exec. |
| `LLMMAN-EXECUTABLE-IN-MODEL` | critical for PE, ELF and Mach-O content; high for scripts and by-name matches | `.exe .dll .so .dylib .bat .cmd .ps1 .sh .vbs .js .jar .msi .scr .lnk`, a shebang, or executable content under any name. |
| `LLMMAN-SYMLINK-ESCAPE` | high | A symlink that resolves outside the model directory. |
| `LLMMAN-JSON-MALFORMED` | medium | A JSON file that does not parse. |
| `LLMMAN-SCAN-READ-ERROR` | medium | A file could not be read. |
| `LLMMAN-SCAN-PARTIAL` | medium (low for unknown files) | Only the start of a very large file was analyzed. |
| `LLMMAN-SCAN-LIMIT` | medium | The directory walk hit its depth or entry limit. |
| `LLMMAN-SCAN-SKIPPED` | low | A device, socket or pipe was not opened. |

## The attacks this covers

- **Malspark, "GGUF LLM Models with Hidden Malware on Hugging Face Reached
  2400+ Victims" (27 Nov 2026)**, and the open-source
  [gguf-radar](https://github.com/Root0ne/gguf-radar) scanner (Python, MIT)
  the post describes: poisoned chat templates that carry a PowerShell loader
  (Mir2k), conditional `[SYSTEM DIRECTIVE]` logic bombs (timdedid), a PE
  appended after the last tensor, raw Deflate with no signature, data in a
  raised `general.alignment`, a ZIP polyglot, and data under zero fp16
  scales. This is a native Rust implementation, not a wrapper.
- **Pillar Security, 2025, on chat templates as a hiding place for backdoors**
  and instructions: the template analysis, the conditional-trigger check and
  the size and invisible-character checks.
- **EvilModel (Wang et al., 2021)**, malware embedded in the low bytes of
  neural network weights: the zero-scale and trailing-data checks catch the
  variants that use bytes the format does not use. Steganography in the
  weights that are used is not detected.

The IOCs of the olliE implant (Malspark, 2026-11-26/27) are one table,
`OLLIE_IOCS` in `src/scan/ioc.rs`; the template, trailing-data, padding,
decompressed-payload and sidecar checks all use it.

## Limits

These are static heuristics. A clean report is not proof that a model is
safe, and a finding is not proof that it is malicious (a template can
legitimately mention a shell; `auto_map` is common in honest repositories).
Weights are not analysed beyond zero-scale blocks, so steganography in the
low bits of F16, F32 or in-use quantized values is not detected. Templates
are matched against known techniques; a new obfuscation can evade them.
There is no remote scan: `llmman pull` the model first. Memory is bounded
(header strings are read up to 32 MiB, passes use fixed buffers of at most
8 MiB); a GGUF is read once end to end for the zero-scale pass, so a
multi-gigabyte model takes as long as reading it.
