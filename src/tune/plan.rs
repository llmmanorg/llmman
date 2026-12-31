//! What to try: a short list of changes per engine, from what the model and
//! the machine have.

use super::search::{Change, Ladder};
use super::{Engine, KvCacheType, Speculative};
use crate::cmd::serve::tuned::{attention_heads, model_config, tensor_parallel_sizes};
use crate::hostgpu::{GpuDevice, HostGpu};
use crate::modelpack::ModelPath;

/// llama-server's own slot count.
const DEFAULT_SLOTS: usize = 4;
const LARGEST_DRAFT: u32 = 12;
/// llama-server's own draft length.
const ENGINE_DRAFT: u32 = 3;
/// How many tokens a block draft model is asked for by default: a measured
/// compromise. `tune` finds the best number for a machine.
const BLOCK_DRAFT: u32 = 4;

/// A draft model to try, by reference and manifest digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Draft {
    pub reference: String,
    pub digest: String,
    /// The most tokens it can draft at once, where its files say.
    pub max_tokens: Option<u32>,
}

/// What the choice of candidates depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Facts {
    /// The engine that serves the model by default.
    pub engine: Engine,
    /// The model has multi-token-prediction heads.
    pub mtp: bool,
    pub draft: Option<Draft>,
    /// The model is served with a draft model unless a setting says not to.
    pub draft_by_default: bool,
    /// The ways to split the model over this machine's GPUs.
    pub tensor_parallel: Vec<u32>,
    pub concurrency: usize,
    /// The user accepts settings that can change the output.
    pub lossy_kv: bool,
}

impl Facts {
    /// Reads the model's files and probes the GPUs. Blocking.
    pub fn gather(
        engine: Engine,
        model: &ModelPath,
        draft: Option<Draft>,
        draft_by_default: bool,
        concurrency: usize,
        lossy_kv: bool,
    ) -> Self {
        let cuda = matches!(crate::hostgpu::detect(), HostGpu::Cuda { .. });
        let gpus = match cuda {
            true => crate::hostgpu::devices(),
            false => Vec::new(),
        };
        let heads = match model {
            ModelPath::SafeTensors(dir) => attention_heads(&model_config(dir)),
            _ => None,
        };
        Self {
            engine,
            mtp: has_mtp_heads(model),
            draft,
            draft_by_default,
            tensor_parallel: splits(&gpus, heads),
            concurrency,
            lossy_kv,
        }
    }

    /// The likeliest and largest gains first, as time may run out.
    pub fn ladders(&self) -> Vec<Ladder> {
        let mut ladders = Vec::new();
        match self.engine {
            Engine::LlamaServer => {
                ladders.extend(self.speculative());
                if self.concurrency > 1 && self.concurrency != DEFAULT_SLOTS {
                    ladders.push(vec![Change::Parallel(self.concurrency as u32)]);
                }
                ladders.push([1024, 2048, 4096].map(Change::Ubatch).into());
                if self.lossy_kv {
                    ladders.push(vec![
                        Change::KvCacheType(KvCacheType::Q8),
                        Change::KvCacheType(KvCacheType::Q4),
                    ]);
                }
            }
            Engine::Vllm | Engine::Sglang => {
                // An engine that is not installed fails before it loads.
                ladders.push(vec![Change::Engine(match self.engine {
                    Engine::Vllm => Engine::Sglang,
                    _ => Engine::Vllm,
                })]);
                ladders.push(
                    self.tensor_parallel
                        .iter()
                        .map(|n| Change::TensorParallel(*n))
                        .collect(),
                );
                ladders.extend(self.speculative());
            }
        }
        ladders.retain(|ladder| !ladder.is_empty());
        ladders
    }

    fn speculative(&self) -> Vec<Ladder> {
        let mut ladders = Vec::new();
        if self.draft_by_default {
            ladders.push(vec![Change::Speculative(Speculative::Off)]);
        }
        if let Some(draft) = &self.draft {
            let max = draft.max_tokens.unwrap_or(LARGEST_DRAFT);
            let change = |tokens| {
                Change::Speculative(Speculative::Draft {
                    reference: draft.reference.clone(),
                    digest: draft.digest.clone(),
                    tokens,
                })
            };
            // Each on its own, as one that does not help ends its ladder.
            let lengths = [6, LARGEST_DRAFT, BLOCK_DRAFT, ENGINE_DRAFT];
            ladders.extend(
                lengths
                    .into_iter()
                    .filter(|n| *n <= max)
                    .map(|n| vec![change(n)]),
            );
        }
        if self.mtp {
            ladders.push(
                [1, 2, 4]
                    .map(|tokens| Change::Speculative(Speculative::Mtp { tokens }))
                    .into(),
            );
        }
        ladders
    }
}

/// The splits over identical GPUs with memory of their own.
fn splits(gpus: &[GpuDevice], heads: Option<u64>) -> Vec<u32> {
    match (gpus.first(), heads) {
        (Some(first), Some(heads)) if !first.integrated && gpus.iter().all(|g| g == first) => {
            tensor_parallel_sizes(gpus.len(), heads)
        }
        _ => Vec::new(),
    }
}

fn has_mtp_heads(model: &ModelPath) -> bool {
    match model {
        ModelPath::Gguf(path, _) => crate::gguf::read_info(path).is_ok_and(|info| {
            info.architecture()
                .and_then(|arch| info.u64(&format!("{arch}.nextn_predict_layers")))
                .is_some_and(|layers| layers > 0)
        }),
        ModelPath::SafeTensors(dir) => {
            crate::modelpack::mistral::dir_mtp_depth(dir).is_some()
                || config_has_mtp(&model_config(dir))
        }
        _ => false,
    }
}

fn config_has_mtp(config: &serde_json::Value) -> bool {
    ["", "/text_config"]
        .iter()
        .filter_map(|section| config.pointer(section))
        .any(|section| {
            ["num_nextn_predict_layers", "mtp_num_hidden_layers"]
                .iter()
                .any(|key| section[key].as_u64().is_some_and(|layers| layers > 0))
        })
}

/// The most tokens a block draft model predicts at once: a block less the
/// token it starts from.
pub fn draft_max_tokens(draft: &ModelPath) -> Option<u32> {
    let block = match draft {
        ModelPath::Gguf(path, _) => {
            return gguf_draft_max_tokens(&crate::gguf::read_info(path).ok()?)
        }
        ModelPath::SafeTensors(dir) => {
            let config = model_config(dir);
            ["/block_size", "/dflash_config/block_size"]
                .iter()
                .find_map(|key| config.pointer(key)?.as_u64())
        }
        _ => None,
    }?;
    block_draft_tokens(block)
}

fn gguf_draft_max_tokens(info: &crate::gguf::Info) -> Option<u32> {
    block_draft_tokens(info.u64(&format!("{}.block_size", info.architecture()?))?)
}

fn block_draft_tokens(block: u64) -> Option<u32> {
    u32::try_from(block).ok()?.checked_sub(1).filter(|n| *n > 0)
}

/// The draft length to give llama-server for a draft model no setting speaks
/// of; `None` leaves it to the engine. A block model drafts all of its tokens in
/// one step; other kinds take a step per token, and are left as they are.
pub fn default_draft_tokens(draft: &crate::gguf::Info) -> Option<u32> {
    let tokens = gguf_draft_max_tokens(draft)?.min(BLOCK_DRAFT);
    (tokens > ENGINE_DRAFT).then_some(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(engine: Engine) -> Facts {
        Facts {
            engine,
            mtp: false,
            draft: None,
            draft_by_default: false,
            tensor_parallel: Vec::new(),
            concurrency: 4,
            lossy_kv: false,
        }
    }

    fn draft(max_tokens: Option<u32>) -> Option<Draft> {
        Some(Draft {
            reference: "docker.io/me/draft:latest".into(),
            digest: crate::tune::tests::digest('7'),
            max_tokens,
        })
    }

    #[test]
    fn a_lossy_cache_is_tried_only_on_request() {
        let lossy = |facts: &Facts| {
            facts
                .ladders()
                .iter()
                .flatten()
                .any(|c| matches!(c, Change::KvCacheType(_)))
        };
        let mut f = facts(Engine::LlamaServer);
        assert!(!lossy(&f));
        f.lossy_kv = true;
        assert!(lossy(&f));
    }

    #[test]
    fn a_plain_model_gets_a_short_list() {
        assert_eq!(
            facts(Engine::LlamaServer).ladders(),
            [[1024, 2048, 4096].map(Change::Ubatch).to_vec()]
        );
        let eight = Facts {
            concurrency: 8,
            ..facts(Engine::LlamaServer)
        };
        assert_eq!(eight.ladders()[0], [Change::Parallel(8)]);
        assert_eq!(
            facts(Engine::Sglang).ladders()[0],
            [Change::Engine(Engine::Vllm)]
        );
    }

    #[test]
    fn a_draft_is_never_asked_for_more_than_its_block() {
        let lengths = |max| -> Vec<Vec<u32>> {
            let f = Facts {
                draft: draft(max),
                ..facts(Engine::LlamaServer)
            };
            f.speculative()
                .iter()
                .map(|ladder| {
                    ladder
                        .iter()
                        .map(|c| match c {
                            Change::Speculative(s) => s.tokens(),
                            other => panic!("{other:?}"),
                        })
                        .collect()
                })
                .collect()
        };
        assert_eq!(lengths(None), [[6], [12], [4], [3]]);
        assert_eq!(lengths(Some(7)), [[6], [4], [3]]);
        assert_eq!(lengths(Some(4)), [[4], [3]]);
        assert_eq!(lengths(Some(3)), [[3]]);
        let f = Facts {
            draft: draft(Some(3)),
            ..facts(Engine::LlamaServer)
        };
        assert!(f.ladders().iter().all(|l| !l.is_empty()));
    }

    #[test]
    fn only_a_block_draft_is_longer_than_the_engines_own_by_default() {
        let tokens = |arch: &str, keys: &[(&str, u32)]| {
            let strings = [("general.architecture", arch)];
            let bytes = crate::gguf::test_gguf_bytes_raw(keys, &strings, &[], &[]);
            default_draft_tokens(&crate::gguf::read_info_bytes(&bytes).unwrap())
        };
        let block = |size| tokens("dflash", &[("dflash.block_size", size)]);
        assert_eq!([block(16), block(6), block(5)], [Some(4); 3]);
        // The engine's own length is no shorter.
        assert_eq!([block(4), block(2), block(1), block(0)], [None; 4]);
        assert_eq!(tokens("new-kind", &[("new-kind.block_size", 8)]), Some(4));
        assert_eq!(tokens("dflash", &[]), None);
        assert_eq!(tokens("eagle3", &[]), None);
        assert_eq!(default_draft_tokens(&Default::default()), None);
    }

    #[test]
    fn a_draft_used_by_default_is_also_tried_without() {
        let mut f = Facts {
            draft: draft(None),
            ..facts(Engine::LlamaServer)
        };
        let off = [Change::Speculative(Speculative::Off)];
        assert!(!f.ladders().iter().any(|l| *l == off));
        f.draft_by_default = true;
        assert!(f.ladders().iter().any(|l| *l == off));
    }

    #[test]
    fn only_identical_gpus_with_their_own_memory_share_a_model() {
        let gpu = |memory, integrated| GpuDevice {
            name: "GPU".into(),
            memory,
            integrated,
        };
        assert_eq!(splits(&[gpu(24, false), gpu(24, false)], Some(32)), [2]);
        assert!(splits(&[gpu(24, false), gpu(24, false)], Some(7)).is_empty());
        assert!(splits(&[gpu(24, false), gpu(48, false)], Some(32)).is_empty());
        assert!(splits(&[gpu(24, true), gpu(24, true)], Some(32)).is_empty());
        assert!(splits(&[gpu(24, false)], Some(32)).is_empty());
    }

    #[test]
    fn mtp_heads_are_read_from_the_config() {
        let has = |json| config_has_mtp(&serde_json::from_str(json).unwrap());
        assert!(has(r#"{"num_nextn_predict_layers": 1}"#));
        assert!(has(r#"{"text_config": {"mtp_num_hidden_layers": 1}}"#));
        assert!(!has(
            r#"{"num_nextn_predict_layers": 0, "text_config": {}}"#
        ));
        assert!(!has("null"));
    }
}
