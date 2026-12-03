//! Speculative decoding for the Nemotron Transcribe decoder with the optional
//! DFlash2 draft model (GGUF architecture `dflash`), as llama.cpp's
//! `common_speculative` runs it (`draft-dflash2`):
//!
//! - the draft context is paired with the target's (`ctx_other`) and reads the
//!   inputs of the target layers named by `dflash.target_layers`;
//! - after every target decode those features are injected into the draft's KV
//!   cache at the same positions;
//! - drafting decodes one block `[last token, <mask> x n]` with non-causal
//!   attention; the output is a lattice per position whose best path is the draft;
//! - the target keeps the longest prefix its greedy choice agrees with, plus its
//!   own next token. Only the greedy path is run, so output equals plain decode.

use std::ffi::{c_char, CString};
use std::path::Path;

use anyhow::{anyhow, bail, Result};

use crate::mediagen::ffi::{
    self, Api, LlamaBatchExt, LlamaContextParams, LlamaContextT, LlamaEmbd, LlamaModel,
    LlamaModelParams,
};

/// `LLAMA_DFLASH_VARIANT_DFLASH2`.
const VARIANT_DFLASH2: i32 = 1;
/// `LLAMA_PROCESS_TYPE_DECODE`.
const PROCESS_DECODE: i32 = 1;

/// Positions of an embedding row: llama.cpp reads `n_pos_per_embd` (four here).
fn pos4(p: i32) -> [i32; 4] {
    [p, p, p, 0]
}

unsafe fn meta(api: &Api, model: *const LlamaModel, key: &str) -> Option<String> {
    let f = api.llama_model_meta_val_str?;
    let key = CString::new(key).ok()?;
    let mut buf = [0 as c_char; 64];
    let n = f(model, key.as_ptr(), buf.as_mut_ptr(), buf.len());
    (n >= 0).then(|| {
        std::ffi::CStr::from_ptr(buf.as_ptr())
            .to_string_lossy()
            .into_owned()
    })
}

/// Largest `dflash.block_size` taken: the released draft's is 16.
const MAX_BLOCK: u64 = 64;

/// `None` when the header has no `dflash.block_size` or it is no block.
pub fn block_size(info: &crate::gguf::Info) -> Option<usize> {
    info.u64("dflash.block_size")
        .filter(|b| (2..=MAX_BLOCK).contains(b))
        .map(|v| v as usize)
}

/// Best path of a DFlash2 selector lattice over block positions `1..block`.
/// `row(i)` is `top_k` candidate ids, then per predecessor candidate `top_k` scores
/// of the candidates after it. Position 1 follows candidate 0; each next follows
/// the best candidate before it.
pub fn best_path<'a>(row: impl Fn(usize) -> &'a [f32], block: usize, top_k: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(block.saturating_sub(1));
    let mut predecessor = 0usize;
    for i in 1..block {
        let row = row(i);
        let scores = &row[top_k + predecessor * top_k..top_k + (predecessor + 1) * top_k];
        predecessor = scores
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |b, (k, &s)| if s > b.1 { (k, s) } else { b },
            )
            .0;
        out.push(row[predecessor] as i32);
    }
    out
}

pub struct Draft {
    api: &'static Api,
    model: *mut LlamaModel,
    ctx: *mut LlamaContextT,
    tgt: *mut LlamaContextT,
    layers: Vec<i32>,
    n_embd_tgt: usize,
    n_embd_enc: usize,
    n_embd_dft: usize,
    top_k: usize,
    mask: i32,
    n_ubatch: usize,
    /// The block size less one.
    pub n_max: usize,
    batch: *mut LlamaBatchExt,
}

// SAFETY: the pointers belong to this value alone; the worker mutex serializes use.
unsafe impl Send for Draft {}

impl Drop for Draft {
    fn drop(&mut self) {
        unsafe {
            if let Some(free) = self.api.llama_batch_ext_free {
                free(self.batch);
            }
            (self.api.llama_free)(self.ctx);
            (self.api.llama_model_free)(self.model);
        }
    }
}

impl Draft {
    pub fn supported(api: &Api) -> bool {
        api.llama_model_dflash_variant.is_some()
            && api.llama_batch_ext_init.is_some()
            && api.llama_process.is_some()
            && api.llama_get_embeddings_layer_inp.is_some()
            && api.llama_get_embeddings_nextn.is_some()
            && api.llama_memory_seq_rm.is_some()
    }

    /// Loads the draft at `path` against the target model and context (`n_ctx`
    /// cells each, `n_ubatch` rows per decode). The target's context needs
    /// `n_rs_seq >= n_max` so its recurrent layers can drop a rejected draft.
    /// # Safety
    ///
    /// `tgt_model` and `tgt` are live libllama handles that outlive the draft.
    /// `block` is the draft's [`block_size`], the one the target's context was sized by.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attach(
        api: &'static Api,
        path: &Path,
        tgt_model: *mut LlamaModel,
        tgt: *mut LlamaContextT,
        block: usize,
        n_ctx: u32,
        n_ubatch: u32,
        use_gpu: bool,
        n_threads: i32,
    ) -> Result<Draft> {
        if !Draft::supported(api) {
            bail!("this llama.cpp build has no DFlash support");
        }
        let cpath = CString::new(path.to_string_lossy().as_bytes())?;
        unsafe {
            let mut mp = (api.llama_model_default_params)();
            {
                let p = mp.view_mut::<LlamaModelParams>();
                ffi::check_model_params(p)?;
                p.n_gpu_layers = if use_gpu { 999 } else { 0 };
            }
            let model = (api.llama_model_load_from_file)(cpath.as_ptr(), mp);
            if model.is_null() {
                bail!(
                    "llama.cpp could not load the draft model {}",
                    path.display()
                );
            }
            let free_model = |e: anyhow::Error| {
                (api.llama_model_free)(model);
                e
            };
            let variant = api
                .llama_model_dflash_variant
                .map(|f| f(model))
                .unwrap_or(-1);
            if variant != VARIANT_DFLASH2 {
                return Err(free_model(anyhow!(
                    "{} is not a DFlash2 draft (variant {variant})",
                    path.display()
                )));
            }
            let ids_n = api
                .llama_model_target_layer_ids_n
                .map(|f| f(model))
                .unwrap_or(0) as usize;
            let ids = api.llama_model_target_layer_ids.map(|f| f(model));
            let (Some(ids), true) = (ids.filter(|p| !p.is_null()), ids_n > 0) else {
                return Err(free_model(anyhow!("the draft names no target layers")));
            };
            let layers: Vec<i32> = std::slice::from_raw_parts(ids, ids_n).to_vec();
            let n_embd_tgt = (api.llama_model_n_embd)(tgt_model) as usize;
            let n_embd_dft = (api.llama_model_n_embd)(model) as usize;
            let top_k = api
                .llama_model_dflash_selector_top_k
                .map(|f| f(model))
                .unwrap_or(0)
                .max(0) as usize;
            if top_k == 0 || n_embd_dft < top_k * (top_k + 1) || block < 2 {
                return Err(free_model(anyhow!("the draft has no usable selector")));
            }
            let causal = meta(api, model, "dflash.attention.causal").as_deref() == Some("true");
            let mut cp = (api.llama_context_default_params)();
            {
                let p = cp.view_mut::<LlamaContextParams>();
                ffi::check_context_params(p).map_err(free_model)?;
                p.n_ctx = n_ctx;
                p.n_batch = n_ubatch;
                p.n_ubatch = n_ubatch;
                p.n_seq_max = 1;
                p.n_rs_seq = 0;
                p.n_threads = n_threads;
                p.n_threads_batch = n_threads;
                p.no_perf = true;
                p.ctx_other = tgt;
            }
            let ctx = (api.llama_init_from_model)(model, cp);
            if ctx.is_null() {
                return Err(free_model(anyhow!(
                    "llama.cpp could not create a context for the draft model"
                )));
            }
            let vocab = (api.llama_model_get_vocab)(model);
            let mask = api.llama_vocab_mask.map_or(-1, |f| f(vocab));
            if let Some(set) = api.llama_set_embeddings_layer_inp {
                for &l in &layers {
                    set(tgt, l as u32, true);
                }
            }
            if let Some(set) = api.llama_set_embeddings_nextn {
                set(ctx, true, false);
            }
            if let Some(set) = api.llama_set_causal_attn {
                set(ctx, causal);
            }
            let batch = api
                .llama_batch_ext_init
                .map_or(std::ptr::null_mut(), |f| f(ctx));
            if batch.is_null() || mask < 0 {
                (api.llama_free)(ctx);
                return Err(free_model(anyhow!("the draft context has no batch")));
            }
            eprintln!(
                "[llmman] salm: DFlash2 draft {}: block {block}, {} target layers, top-k {top_k}",
                path.display(),
                layers.len()
            );
            Ok(Draft {
                api,
                model,
                ctx,
                tgt,
                n_embd_enc: layers.len() * n_embd_tgt,
                layers,
                n_embd_tgt,
                n_embd_dft,
                top_k,
                mask,
                n_ubatch: n_ubatch as usize,
                n_max: block - 1,
                batch,
            })
        }
    }

    fn memory(&self) -> ffi::LlamaMemory {
        unsafe { (self.api.llama_get_memory)(self.ctx) }
    }

    pub fn clear(&self) {
        unsafe { (self.api.llama_memory_clear)(self.memory(), true) };
    }

    pub fn truncate(&self, pos: i32) -> Result<()> {
        let rm = self
            .api
            .llama_memory_seq_rm
            .ok_or_else(|| anyhow!("no seq_rm"))?;
        if unsafe { rm(self.memory(), 0, pos, -1) } {
            Ok(())
        } else {
            bail!("the draft context could not drop its cells from {pos}")
        }
    }

    /// Feeds the target features of the last decode's `n_rows` rows into the draft's
    /// cache at positions `first_pos..`.
    pub fn inject(&mut self, first_pos: i32, n_rows: usize) -> Result<()> {
        let (get, process) = (
            self.api
                .llama_get_embeddings_layer_inp
                .ok_or_else(|| anyhow!("no layer inputs"))?,
            self.api
                .llama_process
                .ok_or_else(|| anyhow!("no llama_process"))?,
        );
        let (clear, add, set_pos) = (
            self.api
                .llama_batch_ext_clear
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_batch_ext_add_embd
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_batch_ext_set_pos
                .ok_or_else(|| anyhow!("no batch"))?,
        );
        let mut feats = vec![0f32; self.n_ubatch.min(n_rows) * self.n_embd_enc];
        let mut offset = 0;
        while offset < n_rows {
            let n = self.n_ubatch.min(n_rows - offset);
            for (k, &layer) in self.layers.iter().enumerate() {
                let src = unsafe { get(self.tgt, layer as u32) };
                if src.is_null() {
                    bail!("the target kept no input of layer {layer}");
                }
                for r in 0..n {
                    let from = unsafe {
                        std::slice::from_raw_parts(
                            src.add((offset + r) * self.n_embd_tgt),
                            self.n_embd_tgt,
                        )
                    };
                    let at = r * self.n_embd_enc + k * self.n_embd_tgt;
                    feats[at..at + self.n_embd_tgt].copy_from_slice(from);
                }
            }
            unsafe {
                clear(self.batch);
                for r in 0..n {
                    let idx = add(
                        self.batch,
                        0,
                        LlamaEmbd {
                            data: feats.as_ptr().add(r * self.n_embd_enc),
                            n_rows: 1,
                            n_embd: self.n_embd_enc,
                        },
                    );
                    if idx < 0 {
                        bail!("the draft batch refused a feature row ({idx})");
                    }
                    let pos = pos4(first_pos + (offset + r) as i32);
                    set_pos(self.batch, idx, pos.as_ptr());
                }
                let rc = process(self.ctx, PROCESS_DECODE, self.batch);
                if rc != 0 {
                    bail!("the draft context failed to take {n} feature rows: {rc}");
                }
            }
            offset += n;
        }
        Ok(())
    }

    /// Up to `n` tokens that may follow `last`, the not-yet-decoded token at `pos`.
    /// The draft's cells from `pos` on are dropped again, so only injected features stay.
    pub fn draft(&mut self, last: i32, pos: i32, n: usize) -> Result<Vec<i32>> {
        let n = n.min(self.n_max);
        if n == 0 {
            return Ok(Vec::new());
        }
        let (clear, add_token, set_pos, set_out, process, nextn) = (
            self.api
                .llama_batch_ext_clear
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_batch_ext_add_token
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_batch_ext_set_pos
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_batch_ext_set_output_logits
                .ok_or_else(|| anyhow!("no batch"))?,
            self.api
                .llama_process
                .ok_or_else(|| anyhow!("no llama_process"))?,
            self.api
                .llama_get_embeddings_nextn
                .ok_or_else(|| anyhow!("no nextn output"))?,
        );
        let block = self.n_max + 1;
        unsafe {
            clear(self.batch);
            for i in 0..block {
                let idx = add_token(self.batch, 0, if i == 0 { last } else { self.mask });
                if idx < 0 {
                    bail!("the draft batch refused a block token ({idx})");
                }
                let p = [pos + i as i32];
                set_pos(self.batch, idx, p.as_ptr());
                set_out(self.batch, idx, false);
            }
            let rc = process(self.ctx, PROCESS_DECODE, self.batch);
            if rc != 0 {
                bail!("the draft context failed to decode its block: {rc}");
            }
            let lattice = nextn(self.ctx);
            if lattice.is_null() {
                bail!("the draft produced no selector lattice");
            }
            let all = std::slice::from_raw_parts(lattice, block * self.n_embd_dft);
            let path = best_path(
                |i| &all[i * self.n_embd_dft..(i + 1) * self.n_embd_dft],
                block,
                self.top_k,
            );
            self.truncate(pos)?;
            Ok(path.into_iter().take(n).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(ids: &[f32], scores: &[&[f32]]) -> Vec<f32> {
        let mut r = ids.to_vec();
        for s in scores {
            r.extend_from_slice(s);
        }
        r
    }

    #[test]
    fn the_best_path_follows_the_best_candidate_of_the_step_before() {
        let top_k = 3;
        let rows = [
            row(&[0.0; 3], &[&[0.0; 3], &[0.0; 3], &[0.0; 3]]),
            row(
                &[20.0, 21.0, 22.0],
                &[&[0.1, 0.9, 0.2], &[0.0; 3], &[0.0; 3]],
            ),
            row(
                &[30.0, 31.0, 32.0],
                &[&[0.0; 3], &[0.7, 0.1, 0.3], &[0.0; 3]],
            ),
            row(
                &[40.0, 41.0, 42.0],
                &[&[0.0; 3], &[0.0; 3], &[0.2, 0.3, 0.9]],
            ),
        ];
        let path = best_path(|i| &rows[i], 4, top_k);
        // position 3 follows candidate 0 (id 30): its all-zero scores tie to candidate 0, id 40
        assert_eq!(path, vec![21, 30, 40]);
        assert!(best_path(|i| &rows[i], 1, top_k).is_empty());
    }

    #[test]
    fn pos4_repeats_the_position_for_the_text_axes() {
        assert_eq!(pos4(7), [7, 7, 7, 0]);
    }

    #[test]
    fn a_block_size_outside_a_sane_range_is_no_draft() {
        let info = |v: u32| {
            let mut info = crate::gguf::Info::default();
            info.metadata
                .insert("dflash.block_size".into(), crate::gguf::Value::U32(v));
            info
        };
        assert_eq!(block_size(&info(16)), Some(16));
        for bad in [0, 1, 65, u32::MAX] {
            assert_eq!(block_size(&info(bad)), None, "{bad}");
        }
        assert_eq!(block_size(&crate::gguf::Info::default()), None);
    }
}
