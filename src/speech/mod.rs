//! Speech recognition on the ggml library of the pinned llama.cpp release.
//! `model` reads the Canary GGUF description, checks its tensor contract
//! and uploads the weights onto a `mediagen::backend::Backend`. `wav`
//! and `mel` turn PCM16 WAV input into the log-mel features the encoder
//! reads. `encoder` builds the FastConformer encoder as a ggml graph on
//! that backend, with the host-side arithmetic it consumes: subsampled
//! frame count, relative-position table and the folded BatchNorm.
//! `prompt` builds the canary2 decoder prompt from the hyperparameters
//! and the vocabulary; `decoder` runs the Transformer decoder over the
//! encoder output with a KV cache; `Vocab::detokenize` turns decoder
//! output back into text. `server` is the worker process's HTTP side:
//! it parses and bounds a transcription request, runs that sequence
//! one request at a time and answers in the OpenAI shapes.
//!
//! `whisper` uses the same CPU backend, attention and HTTP helpers with
//! Whisper's own frontend, Transformer blocks and byte-level vocabulary.
//! `tinyasr` adds Telegram's TinyASR on them: two Zipformer encoders and a
//! transducer with a beam search. `batch` is the HTTP side of both.
//!
//! NVIDIA's Nemotron 3.5 Transcribe is a speech-LM and shares the front
//! end and the HTTP side: `pee` is its audio encoder (two RoPE
//! Transformers over the mel, windowed for long audio), `salm` the prompt
//! rules and the libllama decoder it feeds, `salm_server` the worker's
//! route over both.

pub mod align;
pub mod asr;
pub mod asr_encoder;
pub mod asr_realtime;
pub mod asr_server;
pub mod asr_stream;
mod batch;
pub mod bpe;
pub mod ctc;
pub mod decoder;
pub mod encoder;
pub mod loop_guard;
pub mod mel;
pub mod model;
pub mod pee;
pub mod prompt;
pub mod realtime;
pub mod rnnt;
pub mod salm;
pub mod salm_realtime;
pub mod salm_server;
pub mod server;
pub mod spec;
pub mod tinyasr;
pub mod transcript;
pub mod wav;
pub mod whisper;

/// Graph nodes the encoder over `n_layers` blocks, or a decoder prefill
/// or step over `n_layers` layers, needs, with room to spare; the
/// scheduler of the `Backend` must be sized at least this large (see
/// `Backend::new`). Both graphs grow by the same per-layer count.
pub fn graph_nodes(n_layers: usize) -> usize {
    1024 + n_layers * 128
}
