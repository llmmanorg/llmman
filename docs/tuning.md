# Tuning a model for this machine

`llmman tune` measures a few engine settings for one model on this machine and
saves the fastest as a profile. `llmman serve` applies it from the next load on.

```sh
llmman tune gemma4                          # one agent and four at once
llmman tune gemma4 --objective latency      # one agent
llmman tune gemma4 --objective throughput --concurrency 8 --budget 180
```

It runs its own private server, and refuses to start while your `llmman serve`
has a model loaded. Ctrl-C stops it and changes nothing. Run it with the same
environment as `serve`: variables such as `LLMMAN_CONTEXT_LENGTH` and
`LLMMAN_LLAMA_ARGS` shape both. Flags you give `serve` go after `--`, or the
profile is for another engine than yours:
`llmman tune gemma4 -- --llama-cpp-version b1234`.

## What it tries

One change at a time from the best so far:

| Engine | Settings |
|--------|----------|
| llama-server | speculative decoding, parallel slots on a shared KV cache, batch sizes |
| vLLM | speculative decoding |
| vLLM, SGLang | the other of the two where it is installed, tensor parallel size over identical GPUs |

Speculative decoding uses the model's own MTP heads, or a
[draft model](#draft-models): the one stored with it, or one you name. The
engine checks every drafted token against the model, so it changes the speed and
not how likely any reply is. A smaller KV cache type can change that: it is tried
only with `--lossy-kv`.

Candidates take turns on the [agent workload](bench.md#the-agent-workload), or
on your own sessions with `--sessions FILE`. Both sides of a round get the same
texts, and every round has others. If `FILE` has too few sessions for that, they
repeat, and `tune` says so.

The winner then meets the engine's defaults in six rounds of new texts, at one
session, at `--concurrency` (4) and at twice that. It is saved only if

- its output for the objective is at least 3% faster, by more than the spread;
- its output is at none of the three more than 3% slower, spread included;
- its replies clearly take longer to finish at none of them.

**A tuned setting can make the first token slightly later while whole replies
get faster.** `tune` prints that when it measures it, and `profile show` has
both times.

If the rounds differ too much, because the machine is busy or the gain depends
on the text, or if memory keeps running short, `tune` says so and saves nothing.
It keeps part of `--budget` for the last check and prints how much; that check
runs to its end even if it exceeds the budget.

## Draft models

A draft model guesses the next tokens and the model checks them, so replies are
the same and often faster. Where a GGUF repository on Hugging Face keeps a DFlash
draft beside the model, `pull`, `transfer`, `build` and `create` store it with the
model. For a safetensors model, whose draft has a repository of its own, name it:

```sh
llmman transfer --draft hf.co/owner/model-draft hf.co/owner/model registry.example.com/owner/model:v1
```

`serve` uses a stored draft model with llama.cpp, and with vLLM only if you set
`LLMMAN_BUNDLED_DRAFT=on`, because it is not measured there. `off` turns it off
for both. If the engine does not start with it, or llama.cpp finds that the
model, its context and the draft do not all fit in free memory, the model is
loaded without it and the log says so. Older versions of llmman ignore it.

With llama.cpp, a stored draft model that predicts a block of tokens at once, such
as DFlash, is asked for 4 tokens. That is a compromise: the fastest length depends
on the machine and the text, and `tune` measures it. Blocks of 4 tokens or fewer,
and every other kind of draft model, are left at the engine's own length.

A tuning profile wins over the stored draft model, and so does your own choice of
a draft model or kind of speculation, such as `--model-draft`, `--spec-type` or
`--speculative-config`: the stored one is left out, and the log names the flag.
With llama.cpp, a flag that only says how a draft is used, such as
`--spec-draft-n-max 6` in `LLMMAN_LLAMA_ARGS`, keeps the stored one and sets that
for it. A length set there, in `LLAMA_ARG_SPEC_DRAFT_N_MAX` or by a profile wins
over the default of 4.

`tune` measures the stored draft model at several lengths, and the model without
it. To try another one, name it:

```sh
llmman tune muse-glimmer-1.5 --draft hf.co/unsloth/Muse-Glimmer-1.5-30B-GGUF:dflash
```

The tag `dflash`, or `dflash-Q8_0` for one quant, picks the DFlash draft in a
Hugging Face repository that keeps it beside the model. For vLLM, name the
repository of the draft model.

`serve` never downloads a draft: where the one measured is missing or has
changed, the profile is not applied and the log says how to get it.

## Profiles

```sh
llmman profile list
llmman profile show gemma4
llmman profile rm gemma4
LLMMAN_PROFILES=off llmman serve            # the engines' defaults for every model
```

A profile applies only to the same model digest, engine version and hardware
(GPU models, count and memory, number of CPUs, operating system). After an
engine update, tune again. GPU models are known for CUDA, ROCm and Apple; with
another accelerator only its kind and memory are compared. `serve` logs the
profile it applied, or why it did not; `profile list` shows which profiles are
for other hardware. If the engine does not start with a profile, that load uses
the defaults.

Your own flag, variable or `llmman.conf` value always wins over the same setting
in a profile. Any draft flag of yours, even only a length, replaces a profile's
MTP or draft model setting. A profile does not switch between vLLM and SGLang
while `LLMMAN_VLLM_ARGS` or `LLMMAN_SGLANG_ARGS` is set for the engine it would
replace.

## Sharing a profile

```sh
llmman profile push gemma4 registry.example.com/me/gemma4-profile:gpu --sign-key cosign.key
llmman profile pull registry.example.com/me/gemma4-profile:gpu
```

A profile is a small OCI artifact. `pull` follows the same
[`[verify]` policy](verification.md) as a model. It accepts only the settings in
the table above, each within a fixed range: never raw arguments, paths or
variables. It asks for `--lossy-kv` when the profile has a smaller KV cache
type, and for `--force` before it replaces what this machine measured. A profile
for other hardware is kept but not applied.

## Limits

- One profile per model and hardware, whatever the objective.
- MLX, speech and image models are not tuned.
- Other numbers of sessions and much longer prompts are not measured.
- If the winner fails the last check nothing is saved, though a slower candidate
  might have passed.
- Every turn is a new load: an engine that takes minutes to start needs a larger
  `--budget`.
- The built-in texts are synthetic, and how much a draft model helps depends on
  the text: use `--sessions` when you have real ones.
