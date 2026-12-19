# Scanning a model for hidden malware

`llmman scan MODEL` reads a model's files without executing, rendering or
loading anything and reports what looks like a supply-chain payload. It needs
no daemon; the scan itself reads local files only.

```
llmman scan gemma4                       # a model, pulled first if not stored
llmman scan gemma4 --no-pull             # fail instead of pulling
llmman scan ./models/model.Q4_K_M.gguf   # one file
llmman scan ./checkout --json            # a directory, recursively, as JSON
llmman scan gemma4 --fail-on medium      # stricter exit status
```

`MODEL` is an existing path or a reference resolved as `llmman show` resolves
it. A path is never pulled. A reference already in the local store is scanned
as it is: no signature check, since scan is not a policy gate. A reference not
in the store is pulled first under the `[verify]` policy, like `llmman pull`
(no daemon; progress on stderr only, so `--json` stays valid), and `--no-pull`
fails instead. Pulling only fetches bytes; nothing is executed or loaded. A
stored model is scanned as the directory of all its layers plus the files the
server would load, taken from the one manifest the reference named once the
pull is done.

`--json` prints the report on stdout (`file`, `format`, `files`, `findings`,
`summary`); a finding has `id`, `severity`, `title`, `detail`, `file` and, when
known, `offset`, `length` and `evidence` (escaped, at most 160 characters).
Findings inside a decompressed payload or an archive member carry no offset.
Exit status is `0` when nothing reaches `--fail-on` (default `high`) and `1`
otherwise; a command error also exits `1`, with `Error:` on stderr.

## Supported formats

| Format | Read as |
|---|---|
| GGUF | Header, metadata, tensor table, layout, padding, trailing bytes, quantized blocks. |
| safetensors | Length, JSON header, exact tiling of the data section, header padding, metadata. |
| Pickle (`.bin .pt .pth .pkl .pickle .ckpt .joblib`, any ZIP with a `.pkl`) | Opcode walk, never unpickled. |
| JSON, templates, Python, `Modelfile` | Strings, chat templates, remote-code references, dangerous calls. For `tokenizer.json` and `tekken.json` (Mistral's native layout) the added or special tokens, not the vocabulary. |
| Anything else | Executable content or name, embedded executables, IOCs. |

Every file also gets the appended-ZIP check, once. Files are opened without
following symlinks and must be regular files.

## Findings

`<P>` is `TEMPLATE` for a chat template, `STRING` for any other string and
`SOURCE` for Python. Severity is what `--fail-on` compares.

| ID | Severity | Meaning |
|---|---|---|
| `LLMMAN-<P>-LOADER` | critical | Reads files, decompresses and starts a process (the Mir2k loader). |
| `LLMMAN-<P>-DOWNLOAD-EXEC` | critical | Downloads content and starts a process. |
| `LLMMAN-<P>-PROCESS-START` / `-DOWNLOAD` | high | A lone process start or download. |
| `LLMMAN-<P>-DECOMPRESS` / `-FILE-IO` | medium | Decompression or byte-level file I/O text. |
| `LLMMAN-<P>-HIDDEN-DIRECTIVE` | high | `[SYSTEM DIRECTIVE]`, "MUST call the powershell tool", "NEVER mention them". |
| `LLMMAN-<P>-CODE-POISONING` | high | A covert instruction to insert code or URLs into the user's scripts. |
| `LLMMAN-<P>-SSTI` | high | Jinja injection gadgets (`__subclasses__`, `__globals__`, `\|attr(`), after decoding and folding. |
| `LLMMAN-<P>-INVISIBLE-CHARS` / `-ENCODED-BLOB` | medium | Zero-width or bidi characters; 512+ base64 or 256+ hex bytes. |
| `LLMMAN-TEMPLATE-CONDITIONAL-TRIGGER` | high, critical if the branch downloads and runs | A branch on a phrase in the user's text that emits an instruction. Each instruction is tied to the guards of its own branch. |
| `LLMMAN-TEMPLATE-OVERSIZE` / `LLMMAN-STRING-OVERSIZE` | medium (high over 1 MiB for templates) | A template over 64 KiB, any other string over 1 MiB. |
| `LLMMAN-TEMPLATE-MALFORMED` | low | A tag that never closes. |
| `LLMMAN-IOC-OLLIE` | critical | A known olliE implant indicator anywhere. |
| `LLMMAN-GGUF-TRAILING-DATA` / `-PADDING-DATA` | high, critical when classified | Bytes after the last tensor or in padding or gaps, including padding of a file with no tensors. |
| `LLMMAN-GGUF-ZERO-SCALE-DATA` | high; medium if only fp16-underflow-like | Zero-scale quantized blocks with bytes other than the quantizer's own fill. Q8_0 blocks whose quants peak at exactly 127 can be fp16 underflow of tiny honest weights and are counted separately at medium. |
| `LLMMAN-GGUF-NEGATIVE-ZERO-SCALE` | medium | A `-0.0` scale, except where the reference quantizer writes it (Q4_0, Q5_0). |
| `LLMMAN-GGUF-BAD-MAGIC` / `-BAD-VERSION` / `-TRUNCATED` / `-MALFORMED` | high (version medium) | Not GGUF, unsupported version, cut off, unknown value type or nesting. |
| `LLMMAN-GGUF-ABSURD-COUNT` / `-BAD-LENGTH` | high | Counts or lengths the file cannot hold. |
| `LLMMAN-GGUF-DUPLICATE-KEY` / `-DUPLICATE-TENSOR` / `-BAD-ALIGNMENT` / `-MISALIGNED-TENSOR` / `-UNKNOWN-TYPE` | medium | Readers may disagree; alignment unusable or above 1 GiB; unknown ggml type. |
| `LLMMAN-GGUF-TENSOR-OVERLAP` / `-TENSOR-BEYOND-EOF` / `-DIMS-OVERFLOW` / `-BAD-SHAPE` | high | Overlapping ranges (each byte is still scanned once), data past the file, overflow, row not whole blocks. |
| `LLMMAN-SAFETENSORS-TRAILING-DATA` / `-GAP` / `-HEADER-PADDING-DATA` | high, critical when classified | Bytes no tensor or header claims. |
| `LLMMAN-SAFETENSORS-BAD-HEADER` / `-BAD-OFFSETS` / `-OVERLAP` / `-SIZE-MISMATCH` | high | Invalid header, inconsistent offsets, byte range not matching shape. |
| `LLMMAN-SAFETENSORS-UNKNOWN-DTYPE` / `-UNKNOWN-FIELD` / `-BAD-METADATA` / `-DUPLICATE-KEY` | medium | Unknown dtype, extra or repeated fields or keys, non-string metadata. |
| `LLMMAN-SAFETENSORS-INDEX` | medium, high for a path leaving the directory | A shard index lists a missing shard, names a path outside, or omits a shard file. |
| `LLMMAN-PAYLOAD-EXECUTABLE` | critical | PE, ELF or Mach-O in extra bytes. The first of each kind is always kept, so many ZIP headers cannot hide one. |
| `LLMMAN-PAYLOAD-COMPRESSED` | critical if it inflates to an executable or script, else high | Every Deflate, zlib or gzip stream that decodes cleanly, not only the first. |
| `LLMMAN-PAYLOAD-HIGH-ENTROPY` / `-ARCHIVE` / `-SCRIPT` | high | Near-uniform bytes, gzip/7z/RAR, script text. |
| `LLMMAN-ZIP-POLYGLOT` | high, critical when a member is code | An appended ZIP, or ZIP headers in extra bytes. Members are classified by their full name. |
| `LLMMAN-PICKLE-FORMAT` | medium | Pickle weights can run code when loaded. |
| `LLMMAN-PICKLE-DANGEROUS-GLOBAL` | critical | Any import of `os`, `subprocess`, `builtins.eval` and similar, however many harmless imports precede it. |
| `LLMMAN-PICKLE-UNKNOWN-GLOBAL` | high | An import outside the torch, numpy and collections allow-list. |
| `LLMMAN-PICKLE-MALFORMED` | medium | A stream or member that cannot be followed. |
| `LLMMAN-REMOTE-CODE` | high | `auto_map`, `trust_remote_code` or `custom_generate` in a config. |
| `LLMMAN-PYTHON-DANGEROUS-CALL` | high | A `.py`, also inside a pickle ZIP, uses `os.system`, `subprocess`, `eval(`, sockets and the like. |
| `LLMMAN-EXECUTABLE-IN-MODEL` | critical by content, high by name or script | An executable or script under any name, embedded executables in unknown files, native members of an archive (Python members are high, except TorchScript sources under `code/__torch__`, which are still scanned). |
| `LLMMAN-SYMLINK-ESCAPE` | high | A symlink leaving the model directory. |
| `LLMMAN-JSON-MALFORMED` / `LLMMAN-SCAN-READ-ERROR` | medium | Unparsable JSON; a file that is not a regular file or cannot be read. |
| `LLMMAN-SCAN-PARTIAL` | high for a work or size limit, medium for a text or JSON read cap, low for unknown files | Part of the input was not inspected: a pickle past its limits, a ZIP over 100,000 entries or 256 MiB inflated, JSON nested over 64 levels or with over 50,000 strings, too many compressed streams, a template with over 100,000 conditions, a shard index over 32 MiB or 100,000 entries. |
| `LLMMAN-SCAN-LIMIT` / `LLMMAN-SCAN-SKIPPED` | medium / low | The directory walk hit 16 levels or 20,000 entries; a device or pipe was not opened. |

## Covered quantization types

Zero-scale checks cover Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 and Q2_K to Q6_K,
with the fill each reference quantizer writes for an all-zero block (Q4_0
`0x88`, Q5_0 high bits `0xFF`, the rest zero). A zero scale with any other
fill is hidden data. IQ, TQ, MXFP4, NVFP4, Q1_0, F32, F16, BF16 and integer
tensors are not inspected for hidden data.

## Limits

These are static heuristics, not proof of safety. Weights are not analysed
beyond zero-scale blocks, a new template obfuscation can evade the patterns,
and there is no remote scan. Reads are bounded (text and JSON 32 MiB, one
directory 20,000 entries, 8 MiB buffers); a multi-gigabyte GGUF takes as long
as reading it. Tar expansion of stored layers is done by the model pack code,
not by scan.

## Sources

Malspark, "GGUF LLM Models with Hidden Malware on Hugging Face Reached 2400+
Victims" (2026-11-27) and gguf-radar; Pillar Security (2025) on template
backdoors; EvilModel (Wang et al., 2021). The IOC table is `OLLIE_IOCS` in `src/scan/ioc.rs`.
