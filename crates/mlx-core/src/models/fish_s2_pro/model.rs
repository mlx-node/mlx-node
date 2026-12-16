//! DualARTransformer (Slow-AR + Fast-AR), GPU-resident Fish RAS sampling,
//! voice store with Slow-AR prefix cache, and double-buffered streaming
//! synthesis for `fishaudio/s2-pro`.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use napi::{Error, Result};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{
    array::{DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal},
    nn::{Activations, Embedding, Linear, RMSNorm, RoPE, embedding::EmbeddingRawView},
    transformer::{KVCache, kv_cache::KvBlock},
};

use super::{
    codec::{FishDacCodec, FishDacConfig},
    config::FishS2ProConfig,
    prompt::{Conversation, FishTokenizer, ReferenceVoiceSlice, split_generation_text},
    weights::{LmWeights, eval_chunks},
};

pub const RAS_WIN_SIZE: usize = 10;
pub const RAS_HIGH_TEMP: f64 = 1.0;
pub const RAS_HIGH_TOP_P: f64 = 0.9;

pub const DEFAULT_TEMPERATURE: f64 = 0.7;
pub const DEFAULT_TOP_P: f64 = 0.7;
pub const DEFAULT_TOP_K: i32 = 30;
pub const DEFAULT_MAX_FRAMES: usize = 1024;
pub const DEFAULT_CHUNK_FRAMES: usize = 4;
pub const DEFAULT_CHUNK_LENGTH: usize = 300;
const SLOW_KV_GROWTH_STEP: usize = 512;
const SLOW_KV_RESERVE_HORIZON: usize = 1024;
pub const MAX_MODEL_VOICE_PREFIX_ENTRIES: usize = 8;
pub const MAX_MODEL_VOICE_PREFIX_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Default, Clone, Debug, Deserialize)]
pub struct FishS2ProOptions {
    pub instruct: Option<String>,
    pub prepared_voice_id: Option<String>,
    pub temperature: Option<f64>,
    pub top_k: Option<i32>,
    pub top_p: Option<f64>,
    pub seed: Option<u32>,
    pub max_frames: Option<usize>,
    pub chunk_frames: Option<usize>,
    pub buffer_chunks: Option<usize>,
    pub chunk_length: Option<usize>,
    pub speed: Option<f64>,
}

pub struct FishGenerationStats {
    pub synthesis_ms: f64,
    pub first_pcm_ms: Option<f64>,
    pub reason: &'static str,
}

#[inline]
fn rms_residual_add(norm: &RMSNorm, x: &MxArray, res: &MxArray) -> Result<(MxArray, MxArray)> {
    if let Some(pair) = norm.forward_residual_add(x, res) {
        return Ok(pair);
    }
    let h = x.add(res)?;
    let normed = norm.forward(&h)?;
    Ok((h, normed))
}

fn collect_embedding_resident<'a>(emb: &'a Embedding, out: &mut Vec<&'a MxArray>) {
    if let Some(view) = emb.raw_view() {
        match view {
            EmbeddingRawView::Dense(w) => out.push(w),
            EmbeddingRawView::QuantizedPacked {
                weight,
                scales,
                biases,
                ..
            } => {
                out.push(weight);
                out.push(scales);
                if let Some(b) = biases {
                    out.push(b);
                }
            }
        }
    }
}

// ============================================================================
// Bounded Voice Store (FIFO ids + LRU content cache + Slow-AR Prefix Cache)
// ============================================================================

type VoiceKey = [u8; 32];

struct VoiceLimits {
    ids: usize,
    entries: usize,
    bytes: u64,
}

const VOICE_LIMITS: VoiceLimits = VoiceLimits {
    ids: 8,
    entries: 256,
    bytes: 64 * 1024 * 1024,
};

struct VoiceSlot<V> {
    value: V,
    bytes: u64,
    ids: usize,
    cached: bool,
}

pub struct FishVoiceStore<V> {
    limits: VoiceLimits,
    slots: HashMap<VoiceKey, VoiceSlot<V>>,
    ids: HashMap<String, VoiceKey>,
    id_order: VecDeque<String>,
    lru: VecDeque<VoiceKey>,
    cached_bytes: u64,
}

impl<V> FishVoiceStore<V> {
    fn new(limits: VoiceLimits) -> Self {
        Self {
            limits,
            slots: HashMap::new(),
            ids: HashMap::new(),
            id_order: VecDeque::new(),
            lru: VecDeque::new(),
            cached_bytes: 0,
        }
    }

    fn reuse(&mut self, key: VoiceKey) -> Option<(String, Vec<VoiceKey>)> {
        self.slots.contains_key(&key).then(|| self.bind(key))
    }

    fn insert(&mut self, key: VoiceKey, value: V, bytes: u64) -> (String, Vec<VoiceKey>) {
        self.slots.insert(
            key,
            VoiceSlot {
                value,
                bytes,
                ids: 0,
                cached: false,
            },
        );
        self.bind(key)
    }

    fn get_with_key(&self, id: &str) -> Option<(VoiceKey, &V)> {
        let key = *self.ids.get(id)?;
        let slot = self.slots.get(&key)?;
        Some((key, &slot.value))
    }

    fn ids(&self) -> impl Iterator<Item = String> + '_ {
        self.ids.keys().cloned()
    }

    fn release(&mut self, id: &str) -> Option<VoiceKey> {
        let key = self.ids.remove(id)?;
        if let Some(pos) = self.id_order.iter().position(|x| x == id) {
            self.id_order.remove(pos);
        }
        if let Some(slot) = self.slots.get_mut(&key) {
            slot.ids = slot.ids.saturating_sub(1);
            if slot.ids == 0 {
                if !slot.cached {
                    self.slots.remove(&key);
                }
                return Some(key);
            }
        }
        None
    }

    fn bind(&mut self, key: VoiceKey) -> (String, Vec<VoiceKey>) {
        let mut purged = Vec::new();
        let id = uuid::Uuid::new_v4().to_string();
        if let Some(slot) = self.slots.get_mut(&key) {
            slot.ids += 1;
        }
        self.ids.insert(id.clone(), key);
        self.id_order.push_back(id.clone());
        self.admit(key, &mut purged);
        while self.id_order.len() > self.limits.ids {
            match self.id_order.front().cloned() {
                Some(oldest) => {
                    if let Some(evicted_key) = self.release(&oldest) {
                        purged.push(evicted_key);
                    }
                }
                None => break,
            }
        }
        (id, purged)
    }

    fn admit(&mut self, key: VoiceKey, purged: &mut Vec<VoiceKey>) {
        let Some(slot) = self.slots.get_mut(&key) else {
            return;
        };
        if slot.cached {
            if let Some(pos) = self.lru.iter().position(|k| *k == key) {
                self.lru.remove(pos);
            }
            self.lru.push_back(key);
            return;
        }
        if self.limits.entries == 0 || slot.bytes > self.limits.bytes {
            return;
        }
        slot.cached = true;
        self.cached_bytes += slot.bytes;
        self.lru.push_back(key);
        while self.lru.len() > self.limits.entries || self.cached_bytes > self.limits.bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            if let Some(slot) = self.slots.get_mut(&oldest) {
                slot.cached = false;
                self.cached_bytes = self.cached_bytes.saturating_sub(slot.bytes);
                if slot.ids == 0 {
                    self.slots.remove(&oldest);
                    purged.push(oldest);
                }
            }
        }
    }
}

struct CachedSlowPrefix {
    voice_key: VoiceKey,
    instruct: Option<String>,
    seq_len: usize,
    caches: Vec<KVCache>,
    bytes: u64,
}

/// Model-wide bounded LRU cache of prefilled Slow-AR KV prefixes keyed by
/// `(VoiceKey, Option<String>)` (voice content hash + normalized `instruct`),
/// enforcing a strict total byte and entry budget across all voices.
struct VoicePrefixCache {
    max_entries: usize,
    max_bytes: u64,
    entries: VecDeque<CachedSlowPrefix>,
    total_bytes: u64,
}

impl VoicePrefixCache {
    fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            max_entries,
            max_bytes,
            entries: VecDeque::new(),
            total_bytes: 0,
        }
    }

    fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn has_prefix(&self, voice_key: VoiceKey, instruct: Option<&str>) -> bool {
        self.entries
            .iter()
            .any(|e| e.voice_key == voice_key && e.instruct.as_deref() == instruct)
    }

    fn lookup_and_fork(
        &mut self,
        voice_key: VoiceKey,
        instruct: Option<&str>,
        extra_rows_for: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Option<(Vec<KVCache>, usize)>> {
        let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.voice_key == voice_key && e.instruct.as_deref() == instruct)
        else {
            return Ok(None);
        };
        let (seq_len, forked) = {
            let entry = &self.entries[pos];
            let extra = extra_rows_for(entry.seq_len)?;
            let mut forked = Vec::with_capacity(entry.caches.len());
            for c in &entry.caches {
                forked.push(c.fork_with_extra_capacity(extra)?);
            }
            (entry.seq_len, forked)
        };
        if let Some(entry) = self.entries.remove(pos) {
            self.entries.push_back(entry);
        }
        Ok(Some((forked, seq_len)))
    }

    fn insert(
        &mut self,
        voice_key: VoiceKey,
        instruct: Option<String>,
        seq_len: usize,
        caches: Vec<KVCache>,
        bytes: u64,
    ) {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.voice_key == voice_key && e.instruct == instruct)
            && let Some(removed) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(CachedSlowPrefix {
            voice_key,
            instruct,
            seq_len,
            caches,
            bytes,
        });
    }

    fn purge_voice(&mut self, voice_key: VoiceKey) {
        let mut removed_bytes = 0u64;
        self.entries.retain(|e| {
            if e.voice_key == voice_key {
                removed_bytes = removed_bytes.saturating_add(e.bytes);
                false
            } else {
                true
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
    }
}

pub struct FishVoiceCondition {
    pub codes: Vec<i32>,
    pub num_codebooks: usize,
    pub num_frames: usize,
    pub transcript: String,
}

impl FishVoiceCondition {
    fn new(codes: Vec<i32>, num_codebooks: usize, num_frames: usize, transcript: String) -> Self {
        Self {
            codes,
            num_codebooks,
            num_frames,
            transcript,
        }
    }

    fn nbytes(&self) -> u64 {
        (std::mem::size_of_val(self.codes.as_slice()) + self.transcript.len()) as u64
    }
}

fn voice_key(audio: &[f32], sample_rate: u32, transcript: &str) -> VoiceKey {
    let mut hasher = Sha256::new();
    hasher.update(sample_rate.to_le_bytes());
    hasher.update((transcript.len() as u64).to_le_bytes());
    hasher.update(transcript.as_bytes());
    let mut bytes = Vec::with_capacity(4096 * 4);
    for chunk in audio.chunks(4096) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|x| x.to_le_bytes()));
        hasher.update(&bytes);
    }
    hasher.finalize().into()
}

// ============================================================================
// DualAR Transformer Blocks (Slow-AR + Fast-AR)
// ============================================================================

struct DualARAttention {
    wqkv: Linear,
    wo: Linear,
    q_norm: Option<RMSNorm>,
    k_norm: Option<RMSNorm>,
    rope: RoPE,
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
    scale: f64,
}

impl DualARAttention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &LmWeights,
        prefix: &str,
        dim: i64,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: i64,
        rope_base: f64,
        qkv_bias: bool,
        o_bias: bool,
        qk_norm: bool,
        norm_eps: f64,
    ) -> Result<Self> {
        let q_size = (n_heads as i64) * head_dim;
        let kv_size = (n_kv_heads as i64) * head_dim;
        let total_qkv = q_size + 2 * kv_size;
        let wqkv = w.linear(&format!("{prefix}.wqkv"), total_qkv, dim, qkv_bias)?;
        let wo = w.linear(&format!("{prefix}.wo"), dim, q_size, o_bias)?;
        let (q_norm, k_norm) = if qk_norm {
            (
                Some(w.rms_norm(&format!("{prefix}.q_norm"), head_dim, norm_eps)?),
                Some(w.rms_norm(&format!("{prefix}.k_norm"), head_dim, norm_eps)?),
            )
        } else {
            (None, None)
        };
        // CRITICAL: Fish S2-Pro uses interleaved/traditional RoPE (`traditional = true`).
        let rope = RoPE::new(head_dim as i32, Some(true), Some(rope_base), None);
        Ok(Self {
            wqkv,
            wo,
            q_norm,
            k_norm,
            rope,
            n_heads: n_heads as i64,
            n_kv_heads: n_kv_heads as i64,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn forward(
        &self,
        x: &MxArray,
        mut cache: Option<&mut KVCache>,
        hoisted_offsets: Option<(i32, &MxArray)>,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        let (bsz, seqlen) = (shape[0], shape[1]);
        let q_size = self.n_heads * self.head_dim;
        let kv_size = self.n_kv_heads * self.head_dim;

        let qkv = self.wqkv.forward(x)?;
        let q_bthd =
            qkv.slice_axis(2, 0, q_size)?
                .reshape(&[bsz, seqlen, self.n_heads, self.head_dim])?;
        let k_bthd = qkv.slice_axis(2, q_size, q_size + kv_size)?.reshape(&[
            bsz,
            seqlen,
            self.n_kv_heads,
            self.head_dim,
        ])?;
        let v_bthd = qkv
            .slice_axis(2, q_size + kv_size, q_size + 2 * kv_size)?
            .reshape(&[bsz, seqlen, self.n_kv_heads, self.head_dim])?;

        let fused = if crate::accelerator::cuda_ops_available()
            && !self.rope.has_custom_freqs()
            && let Some(kv_cache) = cache.as_deref_mut()
        {
            let rope_offset = kv_cache.get_offset();
            let eps = self.q_norm.as_ref().map_or(0.0, RMSNorm::eps_f32);
            kv_cache.qk_norm_rope_update_and_fetch_ext(
                &q_bthd,
                &k_bthd,
                &v_bthd,
                self.q_norm.as_ref().map(RMSNorm::weight_ref),
                self.k_norm.as_ref().map(RMSNorm::weight_ref),
                rope_offset,
                eps,
                self.rope.base(),
                self.rope.scale(),
                self.rope.dims(),
                self.rope.traditional(),
                false,
            )?
        } else {
            None
        };

        let (q, k, v) = if let Some(triple) = fused {
            triple
        } else {
            let v = v_bthd.transpose(Some(&[0, 2, 1, 3]))?;
            let offset = cache.as_ref().map_or(0, |c| c.get_offset());
            let owned_offsets;
            let offsets_ref = match hoisted_offsets {
                Some((off, arr)) if off == offset => Some(arr),
                _ if self.head_dim % 32 == 0 => {
                    owned_offsets = MxArray::from_int32(&vec![offset; bsz as usize], &[bsz])?;
                    Some(&owned_offsets)
                }
                _ => None,
            };

            let (q, k) = if let Some(offsets) = offsets_ref
                && let Some(pair) = self.rope.fused_qk_norm_rope(
                    &q_bthd,
                    &k_bthd,
                    self.q_norm.as_ref(),
                    self.k_norm.as_ref(),
                    offsets,
                )? {
                pair
            } else {
                let mut q = q_bthd.transpose(Some(&[0, 2, 1, 3]))?;
                let mut k = k_bthd.transpose(Some(&[0, 2, 1, 3]))?;
                if let Some(qn) = &self.q_norm {
                    q = qn.forward(&q)?;
                }
                if let Some(kn) = &self.k_norm {
                    k = kn.forward(&k)?;
                }
                q = self.rope.forward(&q, Some(offset))?;
                k = self.rope.forward(&k, Some(offset))?;
                (q, k)
            };

            let (k, v) = if let Some(kv_cache) = cache {
                kv_cache.store_block(&KvBlock::Bf16 { keys: k, values: v })?;
                let new_offset = i64::from(kv_cache.get_offset());
                let k_all = kv_cache
                    .keys_ref()
                    .ok_or_else(|| Error::from_reason("DualAR KV keys missing after store"))?
                    .slice_axis(2, 0, new_offset)?;
                let v_all = kv_cache
                    .values_ref()
                    .ok_or_else(|| Error::from_reason("DualAR KV values missing after store"))?
                    .slice_axis(2, 0, new_offset)?;
                (k_all, v_all)
            } else {
                (k, v)
            };
            (q, k, v)
        };

        let gqa = self.n_heads / self.n_kv_heads.max(1);
        if let Some(out_bthd) = crate::kernels::attention::sdpa_few_bthd(
            &q,
            &k,
            &v,
            self.head_dim,
            gqa,
            seqlen,
            self.scale as f32,
            seqlen > 1,
        )? {
            return self.wo.forward(&out_bthd);
        }

        let out = if seqlen == 1 {
            if let Some(fast) = crate::kernels::attention::sdpa_unmasked_few(
                &q,
                &k,
                &v,
                self.head_dim,
                gqa,
                seqlen,
                self.scale as f32,
            )? {
                fast
            } else {
                scaled_dot_product_attention(&q, &k, &v, self.scale, None)?
            }
        } else {
            scaled_dot_product_attention_causal(&q, &k, &v, self.scale)?
        };
        let out = out
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[bsz, seqlen, q_size])?;
        self.wo.forward(&out)
    }

    fn collect_resident<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.wqkv
            .collect_resident(out, !self.wqkv.prefers_bf16_matmul_few());
        self.wo
            .collect_resident(out, !self.wo.prefers_bf16_matmul_few());
        if let Some(qn) = &self.q_norm {
            out.push(qn.weight_ref());
        }
        if let Some(kn) = &self.k_norm {
            out.push(kn.weight_ref());
        }
    }
}

enum DualARFfnGateUp {
    Stacked(Linear),
    Separate { w1: Linear, w3: Linear },
}

struct DualARBlock {
    attention: DualARAttention,
    gate_up: DualARFfnGateUp,
    w2: Linear,
    attention_norm: RMSNorm,
    ffn_norm: RMSNorm,
}

impl DualARBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &LmWeights,
        prefix: &str,
        dim: i64,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: i64,
        intermediate_size: i64,
        rope_base: f64,
        qkv_bias: bool,
        o_bias: bool,
        qk_norm: bool,
        norm_eps: f64,
    ) -> Result<Self> {
        let attention = DualARAttention::load(
            w,
            &format!("{prefix}.attention"),
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
            qkv_bias,
            o_bias,
            qk_norm,
            norm_eps,
        )?;
        let w1 = w.linear(
            &format!("{prefix}.feed_forward.w1"),
            intermediate_size,
            dim,
            false,
        )?;
        let w2 = w.linear(
            &format!("{prefix}.feed_forward.w2"),
            dim,
            intermediate_size,
            false,
        )?;
        let w3 = w.linear(
            &format!("{prefix}.feed_forward.w3"),
            intermediate_size,
            dim,
            false,
        )?;
        let gate_up = match Linear::try_stack_output(&w1, &w3)? {
            Some(w13) => DualARFfnGateUp::Stacked(w13),
            None => DualARFfnGateUp::Separate { w1, w3 },
        };
        let attention_norm = w.rms_norm(&format!("{prefix}.attention_norm"), dim, norm_eps)?;
        let ffn_norm = w.rms_norm(&format!("{prefix}.ffn_norm"), dim, norm_eps)?;
        Ok(Self {
            attention,
            gate_up,
            w2,
            attention_norm,
            ffn_norm,
        })
    }

    fn forward_residual(
        &self,
        x: &MxArray,
        pending_delta: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        hoisted_offsets: Option<(i32, &MxArray)>,
    ) -> Result<(MxArray, MxArray)> {
        let (stream, normed) = match pending_delta {
            Some(delta) => rms_residual_add(&self.attention_norm, x, delta)?,
            None => (x.clone(), self.attention_norm.forward(x)?),
        };
        let attn = self.attention.forward(&normed, cache, hoisted_offsets)?;
        let (h, fn_in) = rms_residual_add(&self.ffn_norm, &stream, &attn)?;
        let activated = match &self.gate_up {
            DualARFfnGateUp::Stacked(w13) => {
                Activations::swiglu_from_stacked(&w13.forward(&fn_in)?)?
            }
            DualARFfnGateUp::Separate { w1, w3 } => {
                Activations::swiglu_compiled(&w1.forward(&fn_in)?, &w3.forward(&fn_in)?)?
            }
        };
        let ffn = self.w2.forward(&activated)?;
        Ok((h, ffn))
    }

    fn collect_resident<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.attention.collect_resident(out);
        match &self.gate_up {
            DualARFfnGateUp::Stacked(w13) => {
                w13.collect_resident(out, !w13.prefers_bf16_matmul_few());
            }
            DualARFfnGateUp::Separate { w1, w3 } => {
                w1.collect_resident(out, !w1.prefers_bf16_matmul_few());
                w3.collect_resident(out, !w3.prefers_bf16_matmul_few());
            }
        }
        self.w2
            .collect_resident(out, !self.w2.prefers_bf16_matmul_few());
        out.push(self.attention_norm.weight_ref());
        out.push(self.ffn_norm.weight_ref());
    }
}

/// Fish S2-Pro Dual-AR Transformer (Slow-AR 36L + Fast-AR 4L).
pub struct DualARTransformer {
    pub config: FishS2ProConfig,
    embeddings: Embedding,
    codebook_embeddings: Embedding,
    codebook_offsets: MxArray,
    layers: Vec<DualARBlock>,
    norm: RMSNorm,
    output: Option<Linear>,
    /// Pre-sliced `[1 + audio_vocab_size, dim]` LM head covering
    /// `[im_end_id, semantic_start_token_id..=semantic_end_token_id]` (dense or quantized).
    allowed_lm_head: Option<(i32, Linear)>,
    fast_project_in: Option<Linear>,
    fast_embeddings: Embedding,
    fast_layers: Vec<DualARBlock>,
    fast_norm: RMSNorm,
    fast_output: Linear,
    /// Pre-allocated `[1]` i32 RoPE offset scalars (`0..=num_codebooks + 1`) for
    /// non-CUDA Fast-AR steps (`bsz == 1`), avoiding per-step host-to-device allocs.
    fast_step_offsets: Vec<MxArray>,
}

impl DualARTransformer {
    pub fn load(w: &LmWeights, config: FishS2ProConfig) -> Result<Self> {
        let eos_id = config.eos_token_id;
        Self::load_with_eos(w, config, eos_id)
    }

    pub(crate) fn load_with_eos(
        w: &LmWeights,
        config: FishS2ProConfig,
        im_end_id: i32,
    ) -> Result<Self> {
        config.validate()?;
        let tc = &config.text_config;
        let ac = &config.audio_decoder_config;

        let embeddings = w.embedding("embeddings", tc.vocab_size, tc.dim)?;
        let codebook_embeddings = w.embedding(
            "codebook_embeddings",
            ac.vocab_size * ac.num_codebooks,
            tc.dim,
        )?;
        let offset_vals: Vec<i32> = (0..ac.num_codebooks)
            .map(|i| (i * ac.vocab_size) as i32)
            .collect();
        let codebook_offsets = MxArray::from_int32(&offset_vals, &[1, ac.num_codebooks as i64, 1])?;

        let mut layers = Vec::with_capacity(tc.n_layer);
        for i in 0..tc.n_layer {
            layers.push(DualARBlock::load(
                w,
                &format!("layers.{i}"),
                tc.dim,
                tc.n_head,
                tc.n_local_heads,
                tc.head_dim,
                tc.intermediate_size,
                tc.rope_base,
                tc.attention_qkv_bias,
                tc.attention_o_bias,
                tc.attention_qk_norm,
                tc.norm_eps,
            )?);
        }
        let norm = w.rms_norm("norm", tc.dim, tc.norm_eps)?;
        let output = if !tc.tie_word_embeddings {
            Some(w.linear("output", tc.vocab_size as i64, tc.dim, false)?)
        } else {
            None
        };

        let fast_project_in = if tc.dim != ac.dim {
            Some(w.linear("fast_project_in", ac.dim, tc.dim, false)?)
        } else {
            None
        };
        let fast_embeddings = w.embedding("fast_embeddings", ac.vocab_size, ac.dim)?;
        let mut fast_layers = Vec::with_capacity(ac.n_layer);
        for i in 0..ac.n_layer {
            fast_layers.push(DualARBlock::load(
                w,
                &format!("fast_layers.{i}"),
                ac.dim,
                ac.n_head,
                ac.n_local_heads,
                ac.head_dim,
                ac.intermediate_size,
                ac.rope_base,
                ac.attention_qkv_bias,
                ac.attention_o_bias,
                ac.attention_qk_norm,
                ac.norm_eps,
            )?);
        }
        let fast_norm = w.rms_norm("fast_norm", ac.dim, ac.norm_eps)?;
        let fast_output = w.linear("fast_output", ac.vocab_size as i64, ac.dim, false)?;
        let fast_offset_count = ac.num_codebooks.saturating_add(2);
        let mut fast_step_offsets = Vec::with_capacity(fast_offset_count);
        for off in 0..fast_offset_count {
            fast_step_offsets.push(MxArray::from_int32(&[off as i32], &[1])?);
        }

        let mut model = Self {
            config,
            embeddings,
            codebook_embeddings,
            codebook_offsets,
            layers,
            norm,
            output,
            allowed_lm_head: None,
            fast_project_in,
            fast_embeddings,
            fast_layers,
            fast_norm,
            fast_output,
            fast_step_offsets,
        };
        model.prepare_allowed_lm_head(im_end_id)?;
        Ok(model)
    }

    /// Pre-slice the LM head (dense or packed-quantized) to `[1 + audio_vocab_size, dim]`
    /// for the constrained Slow-AR decoding set (`[im_end_id, semantic_start..=semantic_end]`).
    pub fn prepare_allowed_lm_head(&mut self, im_end_id: i32) -> Result<()> {
        let vocab_size = self.config.text_config.vocab_size as i64;
        if im_end_id < 0 || i64::from(im_end_id) >= vocab_size {
            return Err(Error::from_reason(format!(
                "im_end_id {im_end_id} out of range 0..{vocab_size}"
            )));
        }
        let first_row = i64::from(im_end_id);
        let sem_start = i64::from(self.config.semantic_start_token_id);
        let sem_end_excl = i64::from(self.config.semantic_end_token_id) + 1;

        let sliced = if let Some(out) = &self.output {
            out.slice_rows_concat(first_row, sem_start, sem_end_excl)?
        } else {
            let slice_concat = |arr: &MxArray| -> Result<MxArray> {
                let r0 = arr.slice_axis(0, first_row, first_row + 1)?;
                let rest = arr.slice_axis(0, sem_start, sem_end_excl)?;
                MxArray::concatenate(&r0, &rest, 0)
            };
            match self.embeddings.raw_view() {
                Some(EmbeddingRawView::Dense(w_full)) => {
                    Some(Linear::from_weights(&slice_concat(w_full)?, None)?)
                }
                Some(EmbeddingRawView::QuantizedPacked {
                    weight,
                    scales,
                    biases,
                    group_size,
                    bits,
                    mode,
                }) => {
                    let total_rows = u32::try_from(1 + (sem_end_excl - sem_start))
                        .map_err(|_| Error::from_reason("allowed_lm_head row count overflow"))?;
                    let in_u32 = u32::try_from(self.config.text_config.dim)
                        .map_err(|_| Error::from_reason("allowed_lm_head dim overflow"))?;
                    let sw = slice_concat(weight)?;
                    let ss = slice_concat(scales)?;
                    let sb = biases.map(slice_concat).transpose()?;
                    Some(Linear::from_quantized_parts(
                        sw, ss, sb, None, in_u32, total_rows, group_size, bits, mode,
                    )?)
                }
                None => None,
            }
        };

        self.allowed_lm_head = sliced.map(|head| (im_end_id, head));
        Ok(())
    }

    /// Collect all resident and derived arrays actively used by `DualARTransformer`
    /// for batched load-time materialization (skipping unused `weight_t` views when
    /// `bf16_matmul_few` is active and skipping lazy dequant graphs on quantized layers).
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        collect_embedding_resident(&self.embeddings, out);
        collect_embedding_resident(&self.codebook_embeddings, out);
        out.push(&self.codebook_offsets);
        for layer in &self.layers {
            layer.collect_resident(out);
        }
        out.push(self.norm.weight_ref());
        if let Some(output) = &self.output {
            output.collect_resident(out, !output.prefers_bf16_matmul_few());
        }
        if let Some((_, allowed)) = &self.allowed_lm_head {
            allowed.collect_resident(out, !allowed.prefers_bf16_matmul_few());
        }
        if let Some(proj) = &self.fast_project_in {
            proj.collect_resident(out, !proj.prefers_bf16_matmul_few());
        }
        collect_embedding_resident(&self.fast_embeddings, out);
        for layer in &self.fast_layers {
            layer.collect_resident(out);
        }
        out.push(self.fast_norm.weight_ref());
        self.fast_output
            .collect_resident(out, !self.fast_output.prefers_bf16_matmul_few());
        for off in &self.fast_step_offsets {
            out.push(off);
        }
    }

    pub fn make_slow_cache(&self) -> Result<Vec<KVCache>> {
        (0..self.layers.len())
            .map(|_| KVCache::with_growth_step(SLOW_KV_GROWTH_STEP))
            .collect()
    }

    pub fn make_fast_cache(&self) -> Result<Vec<KVCache>> {
        let step = self.config.audio_decoder_config.num_codebooks + 2;
        let mut caches = Vec::with_capacity(self.fast_layers.len());
        for _ in 0..self.fast_layers.len() {
            let mut cache = KVCache::with_growth_step(step)?;
            cache.reserve(step as i64)?;
            caches.push(cache);
        }
        Ok(caches)
    }

    /// Embed `[B, num_codebooks + 1, T]` i32 prompt/step tokens with exact
    /// `1 / sqrt(num_codebooks + 1)` scaling on semantic positions.
    pub fn embed(&self, inp: &MxArray) -> Result<MxArray> {
        self.embed_inner(inp, false)
    }

    /// Fast-path `T=1` (or all-semantic) decode embedding skipping `semantic_mask`,
    /// `zeros`, and `where_` ops when all positions are guaranteed semantic tokens.
    pub fn embed_semantic_step(&self, inp: &MxArray) -> Result<MxArray> {
        self.embed_inner(inp, true)
    }

    fn embed_inner(&self, inp: &MxArray, guaranteed_semantic: bool) -> Result<MxArray> {
        let shape = inp.shape()?;
        let num_codebooks = self.config.audio_decoder_config.num_codebooks as i64;
        if shape.len() != 3 || shape[1] != num_codebooks + 1 {
            return Err(Error::from_reason(format!(
                "DualARTransformer::embed expects [B, {}, T], got {:?}",
                num_codebooks + 1,
                shape.as_ref()
            )));
        }
        let (bsz, seqlen) = (shape[0], shape[2]);
        let semantic_ids = inp.slice_axis(1, 0, 1)?.reshape(&[bsz, seqlen])?;
        let codebook_rows = inp.slice_axis(1, 1, num_codebooks + 1)?; // [B, C, T]

        let shifted = codebook_rows.add(&self.codebook_offsets)?; // [B, C, T]
        let vq_sum = self
            .codebook_embeddings
            .forward(&shifted)? // [B, C, T, dim]
            .sum(Some(&[1]), Some(false))?; // [B, T, dim]
        let text_emb = self.embeddings.forward(&semantic_ids)?;
        let scale = ((num_codebooks + 1) as f64).sqrt();

        if guaranteed_semantic {
            return text_emb.add(&vq_sum)?.div_scalar(scale);
        }

        let sem_start = MxArray::scalar_int(self.config.semantic_start_token_id)?;
        let sem_end = MxArray::scalar_int(self.config.semantic_end_token_id)?;
        let semantic_mask = semantic_ids
            .greater_equal(&sem_start)?
            .logical_and(&semantic_ids.less_equal(&sem_end)?)?
            .reshape(&[bsz, seqlen, 1])?;

        let zero = MxArray::zeros(&[1, 1, 1], Some(vq_sum.dtype()?))?;
        let vq_masked = semantic_mask.where_(&vq_sum, &zero)?;
        let x = text_emb.add(&vq_masked)?;

        let x_scaled = x.div_scalar(scale)?;
        semantic_mask.where_(&x_scaled, &x)
    }

    fn run_slow_layers_residual(
        &self,
        inp: &MxArray,
        mut cache: Option<&mut [KVCache]>,
        guaranteed_semantic: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(c) = &cache
            && c.len() != self.layers.len()
        {
            return Err(Error::from_reason(format!(
                "Slow KV cache length {} != {} layers",
                c.len(),
                self.layers.len()
            )));
        }
        let mut stream = self.embed_inner(inp, guaranteed_semantic)?;
        let hoisted_offsets = if self.config.text_config.head_dim % 32 == 0
            && !(crate::accelerator::cuda_ops_available() && cache.is_some())
        {
            let bsz = stream.shape_at(0)?;
            let off = cache
                .as_deref()
                .and_then(|c| c.first())
                .map_or(0, KVCache::get_offset);
            Some((off, MxArray::from_int32(&vec![off; bsz as usize], &[bsz])?))
        } else {
            None
        };
        let hoisted_ref = hoisted_offsets.as_ref().map(|(off, arr)| (*off, arr));
        let mut pending: Option<MxArray> = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c[idx]);
            let (next_stream, next_delta) =
                layer.forward_residual(&stream, pending.as_ref(), layer_cache, hoisted_ref)?;
            stream = next_stream;
            pending = Some(next_delta);
        }
        Ok((stream, pending))
    }

    /// Prefill only the Slow-AR KV caches (for voice prefix caching), avoiding
    /// final norm / LM head / last-layer FFN evaluation when only KV buffers are read.
    pub fn prefill_slow_kv(&self, inp: &MxArray, cache: &mut [KVCache]) -> Result<()> {
        let _ = self.run_slow_layers_residual(inp, Some(cache), false)?;
        Ok(())
    }

    fn project_full_logits(&self, slow_out: &MxArray) -> Result<MxArray> {
        match &self.output {
            Some(out) => out.forward(slow_out),
            None => self.embeddings.as_linear(slow_out),
        }
    }

    fn project_fast_hidden(&self, slow_out: &MxArray) -> Result<MxArray> {
        match &self.fast_project_in {
            Some(proj) => proj.forward(slow_out),
            None => Ok(slow_out.clone()),
        }
    }

    /// Full Slow-AR forward returning `(full_logits [B, T_out, vocab], hidden_states [B, T_out, fast_dim])`.
    pub fn forward_slow(
        &self,
        inp: &MxArray,
        cache: Option<&mut [KVCache]>,
        last_token_only: bool,
    ) -> Result<(MxArray, MxArray)> {
        let (mut stream, mut pending) = self.run_slow_layers_residual(inp, cache, false)?;
        if last_token_only {
            let seqlen = stream.shape_at(1)?;
            if seqlen > 1 {
                stream = stream.slice_axis(1, seqlen - 1, seqlen)?;
                pending = pending
                    .map(|d| d.slice_axis(1, seqlen - 1, seqlen))
                    .transpose()?;
            }
        }
        let slow_out = match pending {
            Some(delta) => rms_residual_add(&self.norm, &stream, &delta)?.1,
            None => self.norm.forward(&stream)?,
        };
        let logits = self.project_full_logits(&slow_out)?;
        let hidden = self.project_fast_hidden(&slow_out)?;
        Ok((logits, hidden))
    }

    /// Optimized Slow-AR step for generation: returns `(allowed_logits [1, 1 + audio_vocab], hidden_state [1, 1, fast_dim])`
    /// where column 0 of `allowed_logits` is `im_end_id` and columns `1..=audio_vocab` are semantic tokens.
    pub fn forward_slow_allowed(
        &self,
        inp: &MxArray,
        cache: &mut [KVCache],
        im_end_id: i32,
    ) -> Result<(MxArray, MxArray)> {
        self.forward_slow_allowed_step(inp, cache, im_end_id, false)
    }

    fn forward_slow_allowed_step(
        &self,
        inp: &MxArray,
        cache: &mut [KVCache],
        im_end_id: i32,
        guaranteed_semantic: bool,
    ) -> Result<(MxArray, MxArray)> {
        let (mut stream, mut pending) =
            self.run_slow_layers_residual(inp, Some(cache), guaranteed_semantic)?;
        let seqlen = stream.shape_at(1)?;
        if seqlen > 1 {
            stream = stream.slice_axis(1, seqlen - 1, seqlen)?;
            pending = pending
                .map(|d| d.slice_axis(1, seqlen - 1, seqlen))
                .transpose()?;
        }
        let slow_out = match pending {
            Some(delta) => rms_residual_add(&self.norm, &stream, &delta)?.1,
            None => self.norm.forward(&stream)?,
        };
        let hidden = self.project_fast_hidden(&slow_out)?;
        let allowed_count = 1 + self.config.audio_decoder_config.vocab_size as i64;

        let allowed_logits = match &self.allowed_lm_head {
            Some((cached_eos, head)) if *cached_eos == im_end_id => {
                head.forward(&slow_out)?.reshape(&[1, allowed_count])?
            }
            _ => {
                let full = self.project_full_logits(&slow_out)?; // [1, 1, V]
                let eos = full.slice_axis(2, i64::from(im_end_id), i64::from(im_end_id) + 1)?;
                let sem = full.slice_axis(
                    2,
                    i64::from(self.config.semantic_start_token_id),
                    i64::from(self.config.semantic_end_token_id) + 1,
                )?;
                MxArray::concatenate(&eos, &sem, 2)?.reshape(&[1, allowed_count])?
            }
        };
        Ok((allowed_logits, hidden))
    }

    /// Run one Fast-AR step on `x` (`[B, T, fast_dim]`) with `fast_cache`, returning
    /// `[B, audio_vocab_size]` logits from the last position.
    pub fn fast_forward_step(&self, x: &MxArray, fast_cache: &mut [KVCache]) -> Result<MxArray> {
        if fast_cache.len() != self.fast_layers.len() {
            return Err(Error::from_reason(format!(
                "Fast KV cache length {} != {} layers",
                fast_cache.len(),
                self.fast_layers.len()
            )));
        }
        let mut stream = x.clone();
        let owned_hoisted_offsets;
        let hoisted_ref = if self.config.audio_decoder_config.head_dim % 32 == 0
            && !crate::accelerator::cuda_ops_available()
        {
            let bsz = stream.shape_at(0)?;
            let off = fast_cache.first().map_or(0, KVCache::get_offset);
            if bsz == 1
                && let Ok(idx) = usize::try_from(off)
                && let Some(cached) = self.fast_step_offsets.get(idx)
            {
                Some((off, cached))
            } else {
                owned_hoisted_offsets = MxArray::from_int32(&vec![off; bsz as usize], &[bsz])?;
                Some((off, &owned_hoisted_offsets))
            }
        } else {
            None
        };
        let mut pending: Option<MxArray> = None;
        for (layer, cache) in self.fast_layers.iter().zip(fast_cache.iter_mut()) {
            let (next_stream, next_delta) =
                layer.forward_residual(&stream, pending.as_ref(), Some(cache), hoisted_ref)?;
            stream = next_stream;
            pending = Some(next_delta);
        }
        let seqlen = stream.shape_at(1)?;
        if seqlen > 1 {
            stream = stream.slice_axis(1, seqlen - 1, seqlen)?;
            pending = pending
                .map(|d| d.slice_axis(1, seqlen - 1, seqlen))
                .transpose()?;
        }
        let normed = match pending {
            Some(delta) => rms_residual_add(&self.fast_norm, &stream, &delta)?.1,
            None => self.fast_norm.forward(&stream)?,
        };
        let logits = self.fast_output.forward(&normed)?; // [B, 1, audio_vocab]
        let bsz = logits.shape_at(0)?;
        let vocab = logits.shape_at(2)?;
        logits.reshape(&[bsz, vocab])
    }

    /// Generate all `num_codebooks` codes (`[1, num_codebooks, 1]` i32) for one frame
    /// completely on GPU given Slow-AR `hidden_state` (`[1, 1, fast_dim]`) and GPU-resident
    /// `semantic_code_0` (`[1, 1]` i32).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_fast_codebooks(
        &self,
        hidden_state: &MxArray,
        semantic_code_0: &MxArray,
        fast_cache: &mut [KVCache],
        temperature: f64,
        top_p: f64,
        top_k: i32,
        rng: &mut StdRng,
    ) -> Result<MxArray> {
        let ctx = FishSamplerConstants::new(
            self.config.semantic_start_token_id,
            self.config.audio_decoder_config.vocab_size,
            top_p,
        )?;
        self.generate_fast_codebooks_with_ctx(
            hidden_state,
            semantic_code_0,
            fast_cache,
            temperature,
            top_p,
            top_k,
            rng,
            &ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_fast_codebooks_with_ctx(
        &self,
        hidden_state: &MxArray,
        semantic_code_0: &MxArray,
        fast_cache: &mut [KVCache],
        temperature: f64,
        top_p: f64,
        top_k: i32,
        rng: &mut StdRng,
        ctx: &FishSamplerConstants,
    ) -> Result<MxArray> {
        let num_codebooks = self.config.audio_decoder_config.num_codebooks;
        let code0_arr = if semantic_code_0.shape()?.as_ref() == [1, 1] {
            if semantic_code_0.dtype()? == DType::Int32 {
                semantic_code_0.clone()
            } else {
                semantic_code_0.astype(DType::Int32)?
            }
        } else if semantic_code_0.size()? == 1 {
            let reshaped = semantic_code_0.reshape(&[1, 1])?;
            if reshaped.dtype()? == DType::Int32 {
                reshaped
            } else {
                reshaped.astype(DType::Int32)?
            }
        } else {
            return Err(Error::from_reason(format!(
                "generate_fast_codebooks expects scalar or [1, 1] semantic_code_0, got {:?}",
                semantic_code_0.shape()?.as_ref()
            )));
        };
        if num_codebooks <= 1 {
            return code0_arr.reshape(&[1, 1, 1]);
        }

        for cache in fast_cache.iter_mut() {
            cache.reset_keep_capacity();
        }

        // Feed [hidden_state (pos=0), fast_embeddings(code_0) (pos=1)] in a single
        // causal pass — produces identical KV at pos 0 & 1 and logits for code_1.
        let mut emb0 = self.fast_embeddings.forward(&code0_arr)?; // [1, 1, fast_dim]
        let hidden_dt = hidden_state.dtype()?;
        if emb0.dtype()? != hidden_dt {
            emb0 = emb0.astype(hidden_dt)?;
        }
        let prefill_x = MxArray::concatenate(hidden_state, &emb0, 1)?;
        let logits_1 = self.fast_forward_step(&prefill_x, fast_cache)?;
        let mut cur_code =
            sample_fish_logits_with_ctx(&logits_1, temperature, top_p, top_k, rng, ctx)?;

        let mut codes: Vec<MxArray> = Vec::with_capacity(num_codebooks);
        codes.push(code0_arr);
        codes.push(cur_code.clone());

        for _ in 2..num_codebooks {
            let mut fast_in = self.fast_embeddings.forward(&cur_code)?;
            if fast_in.dtype()? != hidden_dt {
                fast_in = fast_in.astype(hidden_dt)?;
            }
            let logits = self.fast_forward_step(&fast_in, fast_cache)?;
            cur_code = sample_fish_logits_with_ctx(&logits, temperature, top_p, top_k, rng, ctx)?;
            codes.push(cur_code.clone());
        }

        let refs: Vec<&MxArray> = codes.iter().collect();
        MxArray::concatenate_many(refs, Some(1))?.reshape(&[1, num_codebooks as i64, 1])
    }
}

// ============================================================================
// Exact Fish Sampling (top-p / top-k before temperature) + GPU-Resident RAS
// ============================================================================

const FUSED_FISH_SAMPLE_MAX_VOCAB: i64 = 4100;

struct FishSamplerConstants {
    zero_i32: MxArray,
    one_i32: MxArray,
    neg_one_i32: MxArray,
    sem_start_i32: MxArray,
    max_audio_code_i32: MxArray,
    zero_f32: MxArray,
    rank0_false: MxArray,
    neg_inf: MxArray,
    top_p: MxArray,
    ras_top_p: MxArray,
}

impl FishSamplerConstants {
    fn new(sem_start: i32, audio_vocab_size: usize, top_p: f64) -> Result<Self> {
        Ok(Self {
            zero_i32: MxArray::scalar_int(0)?,
            one_i32: MxArray::scalar_int(1)?,
            neg_one_i32: MxArray::scalar_int(-1)?,
            sem_start_i32: MxArray::scalar_int(sem_start)?,
            max_audio_code_i32: MxArray::scalar_int(audio_vocab_size.saturating_sub(1) as i32)?,
            zero_f32: MxArray::scalar_float(0.0)?,
            rank0_false: MxArray::from_bool(&[false], &[1, 1])?,
            neg_inf: MxArray::scalar_float(-f64::INFINITY)?,
            top_p: MxArray::scalar_float(top_p)?,
            ras_top_p: MxArray::scalar_float(RAS_HIGH_TOP_P)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fused_sample_fish_logits(
    logits: &MxArray,
    u_normal: f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    ras_window: Option<&MxArray>,
    use_ras: bool,
    u_high: f32,
    high_temp: f64,
    high_top_p: f64,
    eos_index: i32,
) -> Result<Option<MxArray>> {
    let mut out_ptr = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_sample_fish_logits(
            logits.as_raw_ptr(),
            u_normal,
            temperature as f32,
            top_p as f32,
            top_k,
            ras_window.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            use_ras,
            u_high,
            high_temp as f32,
            high_top_p as f32,
            eos_index,
            &mut out_ptr,
        )
    };
    if !ok || out_ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(out_ptr, "sample_fish_logits")?))
}

#[allow(clippy::too_many_arguments)]
fn filter_and_draw_from_sorted(
    top_logits: &MxArray,
    top_indices: &MxArray,
    cum_probs: Option<&MxArray>,
    vocab: i64,
    k: i64,
    temperature: f64,
    top_p: f64,
    top_p_scalar: &MxArray,
    u: f32,
    ctx: &FishSamplerConstants,
) -> Result<MxArray> {
    let filtered = if top_p < 1.0 {
        let cum =
            cum_probs.ok_or_else(|| Error::from_reason("cum_probs required when top_p < 1.0"))?;
        let remove_raw = cum.greater(top_p_scalar)?;
        let remove = if k > 1 {
            MxArray::concatenate(&ctx.rank0_false, &remove_raw.slice_axis(1, 1, k)?, 1)?
        } else {
            ctx.rank0_false.clone()
        };
        remove.where_(&ctx.neg_inf, top_logits)?
    } else {
        top_logits.clone()
    };
    let scaled = if (temperature - 1.0).abs() <= 1e-12 {
        filtered
    } else {
        filtered.div_scalar(temperature.max(1e-5))?
    };
    let probs_k = Activations::softmax(&scaled, Some(-1))?;
    // Scatter kept probabilities back into vocab index order [1, V] and run
    // inverse-CDF with `u` so the pure-MLX fallback matches the fused Metal
    // `sample_fish_logits` kernel token-for-token for identical uniform draws.
    let zero_v = MxArray::zeros(&[1, vocab], Some(DType::Float32))?;
    let probs_v = zero_v.put_along_axis(top_indices, &probs_k, -1)?;
    let cdf_v = probs_v.cumsum(-1)?;
    let idx_v =
        MxArray::arange(0.0, vocab as f64, Some(1.0), Some(DType::Int32))?.reshape(&[1, vocab])?;
    let vocab_i32_val = i32::try_from(vocab)
        .map_err(|_| Error::from_reason("sample_fish_logits vocab exceeds i32"))?;
    let vocab_i32 = MxArray::scalar_int(vocab_i32_val)?;
    let u_scalar = MxArray::scalar_float(f64::from(u))?;
    let pos_mask = probs_v
        .isfinite()?
        .logical_and(&probs_v.greater(&ctx.zero_f32)?)?;
    let hit_mask = pos_mask.logical_and(&cdf_v.greater(&u_scalar)?)?;
    let first_hit = hit_mask
        .where_(&idx_v, &vocab_i32)?
        .min(Some(&[-1]), Some(true))?;
    let last_pos = pos_mask
        .where_(&idx_v, &ctx.neg_one_i32)?
        .max(Some(&[-1]), Some(true))?;
    first_hit.less(&vocab_i32)?.where_(&first_hit, &last_pos)
}

#[allow(clippy::too_many_arguments)]
fn sample_fish_logits_pure_mlx_inner(
    logits: &MxArray,
    u_normal: f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    ctx: &FishSamplerConstants,
) -> Result<MxArray> {
    if temperature <= 1e-6 {
        return logits.argmax(-1, Some(true))?.astype(DType::Int32);
    }
    let logits_f32 = if logits.dtype()? == DType::Float32 {
        logits.clone()
    } else {
        logits.astype(DType::Float32)?
    };
    let shape = logits_f32.shape()?;
    if shape.len() != 2 || shape[0] != 1 || shape[1] <= 0 {
        return Err(Error::from_reason(format!(
            "sample_fish_logits expects [1, V] logits, got {:?}",
            shape.as_ref()
        )));
    }
    let vocab = shape[1];
    let k = if top_k > 0 && i64::from(top_k) < vocab {
        i64::from(top_k)
    } else {
        vocab
    };

    let sorted_indices = logits_f32.negative()?.argsort(Some(-1))?;
    let sorted_logits = logits_f32.take_along_axis(&sorted_indices, -1)?;

    let top_logits = if k < vocab {
        sorted_logits.slice_axis(1, 0, k)?
    } else {
        sorted_logits.clone()
    };
    let top_indices = if k < vocab {
        sorted_indices.slice_axis(1, 0, k)?
    } else {
        sorted_indices
    };
    let cum_probs = if top_p < 1.0 {
        let probs_full = Activations::softmax(&sorted_logits, Some(-1))?;
        let top_probs = if k < vocab {
            probs_full.slice_axis(1, 0, k)?
        } else {
            probs_full
        };
        Some(top_probs.cumsum(-1)?)
    } else {
        None
    };

    filter_and_draw_from_sorted(
        &top_logits,
        &top_indices,
        cum_probs.as_ref(),
        vocab,
        k,
        temperature,
        top_p,
        &ctx.top_p,
        u_normal,
        ctx,
    )
}

fn sample_fish_logits_with_ctx(
    logits: &MxArray,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    rng: &mut StdRng,
    ctx: &FishSamplerConstants,
) -> Result<MxArray> {
    if temperature <= 1e-6 {
        return logits.argmax(-1, Some(true))?.astype(DType::Int32);
    }
    let shape = logits.shape()?;
    if shape.len() != 2 || shape[0] != 1 || shape[1] <= 0 {
        return Err(Error::from_reason(format!(
            "sample_fish_logits expects [1, V] logits, got {:?}",
            shape.as_ref()
        )));
    }
    let vocab = shape[1];
    let u_normal: f32 = rng.random();
    if vocab <= FUSED_FISH_SAMPLE_MAX_VOCAB
        && let Some(token) = try_fused_sample_fish_logits(
            logits,
            u_normal,
            temperature,
            top_p,
            top_k,
            None,
            false,
            0.0,
            1.0,
            1.0,
            0,
        )?
    {
        return Ok(token);
    }
    sample_fish_logits_pure_mlx_inner(logits, u_normal, temperature, top_p, top_k, ctx)
}

/// Sample a `[1, 1]` i32 token from `[1, V]` logits using Fish S2-Pro's exact
/// filter ordering: top-k + top-p on raw temperature-1 probabilities, always
/// keeping the top-1 token, then dividing filtered logits by `max(temperature, 1e-5)`.
pub fn sample_fish_logits(
    logits: &MxArray,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    rng: &mut StdRng,
) -> Result<MxArray> {
    if temperature <= 1e-6 {
        return logits.argmax(-1, Some(true))?.astype(DType::Int32);
    }
    let ctx = FishSamplerConstants::new(0, 1, top_p)?;
    sample_fish_logits_with_ctx(logits, temperature, top_p, top_k, rng, &ctx)
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn sample_fish_logits_pure_mlx(
    logits: &MxArray,
    u_normal: f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
) -> Result<MxArray> {
    let ctx = FishSamplerConstants::new(0, 1, top_p)?;
    sample_fish_logits_pure_mlx_inner(logits, u_normal, temperature, top_p, top_k, &ctx)
}

/// GPU-resident single-sort Repetition Aware Sampling (RAS) over constrained
/// `[1, 1 + audio_vocab_size]` Slow-AR logits (column `0` = EOS, columns `1..=V` = semantic).
///
/// On Metal (`V <= 4100`), executes the normal draw, RAS repeat check, and
/// conditional high-temperature resample in a single threadgroup dispatch
/// (`mlx_sample_fish_logits`). On non-Metal / wider vocabularies, falls back to
/// the single-sort pure-MLX GPU path with identical semantics.
#[allow(clippy::too_many_arguments)]
pub fn sample_semantic_with_ras_gpu(
    allowed_logits: &MxArray,
    ras_window: &MxArray,
    allow_ras: bool,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    rng: &mut StdRng,
) -> Result<(MxArray, MxArray)> {
    let ctx = FishSamplerConstants::new(0, 1, top_p)?;
    sample_semantic_with_ras_gpu_ctx(
        allowed_logits,
        ras_window,
        allow_ras,
        temperature,
        top_p,
        top_k,
        rng,
        &ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_semantic_with_ras_gpu_pure_mlx_inner(
    allowed_logits: &MxArray,
    ras_window: &MxArray,
    allow_ras: bool,
    u_normal: f32,
    u_high: f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    ctx: &FishSamplerConstants,
) -> Result<(MxArray, MxArray)> {
    let logits_f32 = if allowed_logits.dtype()? == DType::Float32 {
        allowed_logits.clone()
    } else {
        allowed_logits.astype(DType::Float32)?
    };
    let shape = logits_f32.shape()?;
    if shape.len() != 2 || shape[0] != 1 || shape[1] <= 0 {
        return Err(Error::from_reason(format!(
            "sample_semantic_with_ras_gpu expects [1, V] logits, got {:?}",
            shape.as_ref()
        )));
    }
    let selected_idx = if !allow_ras {
        sample_fish_logits_pure_mlx_inner(&logits_f32, u_normal, temperature, top_p, top_k, ctx)?
    } else {
        let vocab = shape[1];
        let k = if top_k > 0 && i64::from(top_k) < vocab {
            i64::from(top_k)
        } else {
            vocab
        };
        // Single argsort + single softmax + single cumsum shared by normal & RAS draws.
        let sorted_indices = logits_f32.negative()?.argsort(Some(-1))?;
        let sorted_logits = logits_f32.take_along_axis(&sorted_indices, -1)?;
        let top_indices = if k < vocab {
            sorted_indices.slice_axis(1, 0, k)?
        } else {
            sorted_indices
        };
        let top_logits = if k < vocab {
            sorted_logits.slice_axis(1, 0, k)?
        } else {
            sorted_logits.clone()
        };
        let probs_full = Activations::softmax(&sorted_logits, Some(-1))?;
        let top_probs = if k < vocab {
            probs_full.slice_axis(1, 0, k)?
        } else {
            probs_full
        };
        let cum_probs = top_probs.cumsum(-1)?;

        let normal_idx = if temperature <= 1e-6 {
            logits_f32.argmax(-1, Some(true))?.astype(DType::Int32)?
        } else {
            filter_and_draw_from_sorted(
                &top_logits,
                &top_indices,
                Some(&cum_probs),
                vocab,
                k,
                temperature,
                top_p,
                &ctx.top_p,
                u_normal,
                ctx,
            )?
        };
        let high_idx = filter_and_draw_from_sorted(
            &top_logits,
            &top_indices,
            Some(&cum_probs),
            vocab,
            k,
            RAS_HIGH_TEMP,
            RAS_HIGH_TOP_P,
            &ctx.ras_top_p,
            u_high,
            ctx,
        )?;

        let has_match = ras_window
            .equal(&normal_idx)?
            .astype(DType::Int32)?
            .sum(Some(&[1]), Some(true))?
            .greater(&ctx.zero_i32)?;
        let is_not_eos = normal_idx.not_equal(&ctx.zero_i32)?;
        let is_repeat = has_match.logical_and(&is_not_eos)?;
        is_repeat.where_(&high_idx, &normal_idx)?
    };

    let next_window = MxArray::concatenate(
        &ras_window.slice_axis(1, 1, RAS_WIN_SIZE as i64)?,
        &selected_idx,
        1,
    )?;
    Ok((selected_idx, next_window))
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn sample_semantic_with_ras_gpu_pure_mlx(
    allowed_logits: &MxArray,
    ras_window: &MxArray,
    allow_ras: bool,
    u_normal: f32,
    u_high: f32,
    temperature: f64,
    top_p: f64,
    top_k: i32,
) -> Result<(MxArray, MxArray)> {
    let ctx = FishSamplerConstants::new(0, 1, top_p)?;
    sample_semantic_with_ras_gpu_pure_mlx_inner(
        allowed_logits,
        ras_window,
        allow_ras,
        u_normal,
        u_high,
        temperature,
        top_p,
        top_k,
        &ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn sample_semantic_with_ras_gpu_ctx(
    allowed_logits: &MxArray,
    ras_window: &MxArray,
    allow_ras: bool,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    rng: &mut StdRng,
    ctx: &FishSamplerConstants,
) -> Result<(MxArray, MxArray)> {
    let shape = allowed_logits.shape()?;
    if shape.len() != 2 || shape[0] != 1 || shape[1] <= 0 {
        return Err(Error::from_reason(format!(
            "sample_semantic_with_ras_gpu expects [1, V] logits, got {:?}",
            shape.as_ref()
        )));
    }
    let vocab = shape[1];
    if !allow_ras {
        let selected_idx =
            sample_fish_logits_with_ctx(allowed_logits, temperature, top_p, top_k, rng, ctx)?;
        let next_window = MxArray::concatenate(
            &ras_window.slice_axis(1, 1, RAS_WIN_SIZE as i64)?,
            &selected_idx,
            1,
        )?;
        return Ok((selected_idx, next_window));
    }
    let u_normal: f32 = rng.random();
    let u_high: f32 = rng.random();
    if vocab <= FUSED_FISH_SAMPLE_MAX_VOCAB
        && let Some(selected_idx) = try_fused_sample_fish_logits(
            allowed_logits,
            u_normal,
            temperature,
            top_p,
            top_k,
            Some(ras_window),
            true,
            u_high,
            RAS_HIGH_TEMP,
            RAS_HIGH_TOP_P,
            0,
        )?
    {
        let next_window = MxArray::concatenate(
            &ras_window.slice_axis(1, 1, RAS_WIN_SIZE as i64)?,
            &selected_idx,
            1,
        )?;
        return Ok((selected_idx, next_window));
    }
    sample_semantic_with_ras_gpu_pure_mlx_inner(
        allowed_logits,
        ras_window,
        true,
        u_normal,
        u_high,
        temperature,
        top_p,
        top_k,
        ctx,
    )
}

/// Sample one Slow-AR semantic token (or `im_end_id`) from constrained
/// `[1, 1 + audio_vocab_size]` logits with Repetition Aware Sampling (RAS).
#[allow(clippy::too_many_arguments)]
pub fn sample_semantic_with_ras(
    allowed_logits: &MxArray,
    im_end_id: i32,
    semantic_start_id: i32,
    audio_vocab_size: usize,
    previous_semantic_tokens: &VecDeque<i32>,
    temperature: f64,
    top_p: f64,
    top_k: i32,
    rng: &mut StdRng,
) -> Result<i32> {
    let map_idx = |idx: i32| -> Result<i32> {
        if idx < 0 || (idx as usize) > audio_vocab_size {
            return Err(Error::from_reason(format!(
                "Fish S2-Pro sampled invalid allowed-vocab index {idx} (non-finite logits?)"
            )));
        }
        if idx == 0 {
            Ok(im_end_id)
        } else {
            Ok(semantic_start_id + (idx - 1))
        }
    };

    let normal_arr = sample_fish_logits(allowed_logits, temperature, top_p, top_k, rng)?;
    let normal_token = map_idx(normal_arr.item_at_int32(0)?)?;
    if normal_token == im_end_id || !previous_semantic_tokens.contains(&normal_token) {
        return Ok(normal_token);
    }

    let high_arr = sample_fish_logits(allowed_logits, RAS_HIGH_TEMP, RAS_HIGH_TOP_P, top_k, rng)?;
    map_idx(high_arr.item_at_int32(0)?)
}

fn adjust_speed_pcm(samples: Vec<f32>, speed: f64) -> Vec<f32> {
    if (speed - 1.0).abs() <= 1e-6 || samples.is_empty() {
        return samples;
    }
    let old_len = samples.len();
    let new_len = ((old_len as f64) / speed).floor().max(1.0) as usize;
    if new_len == 1 {
        return vec![samples[0]];
    }
    let mut out = Vec::with_capacity(new_len);
    let step = (old_len - 1) as f64 / (new_len - 1) as f64;
    for i in 0..new_len {
        let pos = (i as f64) * step;
        let left = (pos.floor() as usize).min(old_len - 1);
        let right = (left + 1).min(old_len - 1);
        let frac = (pos - left as f64) as f32;
        out.push(samples[left] * (1.0 - frac) + samples[right] * frac);
    }
    out
}

fn emit_pcm_chunk(
    pcm: &MxArray,
    speed: f64,
    started: &Instant,
    first_pcm_ms: &mut Option<f64>,
    blocked_ms: &mut f64,
    emit: &mut impl FnMut(Vec<f32>) -> Result<()>,
) -> Result<()> {
    let samples = adjust_speed_pcm(pcm.to_float32_vec()?, speed);
    if first_pcm_ms.is_none() {
        *first_pcm_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
    }
    let wait = Instant::now();
    emit(samples)?;
    *blocked_ms += wait.elapsed().as_secs_f64() * 1000.0;
    Ok(())
}

// ============================================================================
// Complete FishS2ProModel (DualAR + Tokenizer + FishDacCodec + VoiceStore)
// ============================================================================

pub struct FishS2ProModel {
    pub config: FishS2ProConfig,
    pub dual_ar: DualARTransformer,
    pub tokenizer: FishTokenizer,
    pub codec: FishDacCodec,
    voices: FishVoiceStore<FishVoiceCondition>,
    voice_prefix_cache: Mutex<VoicePrefixCache>,
    voice_prefix_hits: AtomicUsize,
}

impl FishS2ProModel {
    /// Construct a `FishS2ProModel` from pre-built components (useful for synthetic tests).
    pub fn from_parts(
        config: FishS2ProConfig,
        dual_ar: DualARTransformer,
        tokenizer: FishTokenizer,
        codec: FishDacCodec,
    ) -> Self {
        Self::from_parts_inner(
            config,
            dual_ar,
            tokenizer,
            codec,
            MAX_MODEL_VOICE_PREFIX_ENTRIES,
            MAX_MODEL_VOICE_PREFIX_BYTES,
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn from_parts_with_prefix_limits(
        config: FishS2ProConfig,
        dual_ar: DualARTransformer,
        tokenizer: FishTokenizer,
        codec: FishDacCodec,
        max_prefix_entries: usize,
        max_prefix_bytes: u64,
    ) -> Self {
        Self::from_parts_inner(
            config,
            dual_ar,
            tokenizer,
            codec,
            max_prefix_entries,
            max_prefix_bytes,
        )
    }

    fn from_parts_inner(
        config: FishS2ProConfig,
        dual_ar: DualARTransformer,
        tokenizer: FishTokenizer,
        codec: FishDacCodec,
        max_prefix_entries: usize,
        max_prefix_bytes: u64,
    ) -> Self {
        Self {
            config,
            dual_ar,
            tokenizer,
            codec,
            voices: FishVoiceStore::new(VOICE_LIMITS),
            voice_prefix_cache: Mutex::new(VoicePrefixCache::new(
                max_prefix_entries,
                max_prefix_bytes,
            )),
            voice_prefix_hits: AtomicUsize::new(0),
        }
    }

    pub fn load(dir: &Path) -> Result<(Self, u64)> {
        // Single config.json read shared between FishS2ProConfig and FishDacConfig.
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| Error::from_reason(format!("{}: {e}", cfg_path.display())))?;
        let raw_cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| Error::from_reason(format!("{}: {e}", cfg_path.display())))?;
        let config: FishS2ProConfig = serde_json::from_value(raw_cfg.clone())
            .map_err(|e| Error::from_reason(format!("{}: {e}", cfg_path.display())))?;
        config.validate()?;
        let dac_cfg = FishDacConfig::from_config_value(&raw_cfg)?;

        let tokenizer = FishTokenizer::load(dir)?;
        let lm_weights = LmWeights::load(dir, config.quantization.as_ref())?;
        let lm_bytes = lm_weights.bytes()?;

        // Build DualAR with tokenizer's exact im_end_id once (no duplicate head slice).
        let dual_ar =
            DualARTransformer::load_with_eos(&lm_weights, config.clone(), tokenizer.im_end_id())?;
        // Drop raw LM sources before byte-budgeted materialization so merged
        // tensors (e.g. stacked [w1; w3]) free their temporary inputs per chunk.
        drop(lm_weights);

        let mut lm_to_eval: Vec<&MxArray> = Vec::new();
        dual_ar.collect_derived(&mut lm_to_eval);
        eval_chunks(&lm_to_eval)?;

        // Load and materialize ONLY decode-side Fish DAC weights; the encoder
        // loads lazily on the first `prepare_voice()` / `encode_mono()` call.
        let mlx_layout = config.mlx_node_tts_format == Some(1);
        let (codec, codec_decode_bytes) = FishDacCodec::load_from_dir(dir, mlx_layout, dac_cfg)?;

        let total_bytes = lm_bytes.saturating_add(codec_decode_bytes);
        let model = Self::from_parts(config, dual_ar, tokenizer, codec);
        Ok((model, total_bytes))
    }

    pub fn metadata(&self) -> String {
        serde_json::json!({
            "family": "fish_s2_pro",
            "modelType": self.config.model_type,
            "sampleRate": self.config.sample_rate,
            "channels": 1,
            "samplesPerFrame": self.codec.frame_length(),
            "numCodebooks": self.config.audio_decoder_config.num_codebooks,
            "voiceCloning": true,
            "audioStreaming": true
        })
        .to_string()
    }

    pub fn voice_ids(&self) -> impl Iterator<Item = String> + '_ {
        self.voices.ids()
    }

    fn purge_voice_prefixes(&self, keys: &[VoiceKey]) {
        if keys.is_empty() {
            return;
        }
        let mut cache = self
            .voice_prefix_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for &key in keys {
            cache.purge_voice(key);
        }
    }

    pub fn release_voice(&mut self, id: &str) {
        if let Some(key) = self.voices.release(id) {
            self.voice_prefix_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .purge_voice(key);
        }
    }

    /// Number of cloned-voice Slow-AR prefix cache hits observed by this model.
    pub fn voice_prefix_cache_hits(&self) -> usize {
        self.voice_prefix_hits.load(Ordering::Relaxed)
    }

    /// Total live KV bytes currently retained in the model-wide voice prefix cache.
    pub fn cached_voice_prefix_bytes(&self) -> u64 {
        self.voice_prefix_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes()
    }

    /// Whether a prepared voice currently holds a cached Slow-AR KV prefix for `instruct`.
    pub fn has_cached_voice_prefix(&self, id: &str, instruct: Option<&str>) -> bool {
        let normalized = instruct.map(str::trim).filter(|s| !s.is_empty());
        let Some((key, _)) = self.voices.get_with_key(id) else {
            return false;
        };
        self.voice_prefix_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_prefix(key, normalized)
    }

    /// Encode a reference audio clip (mono f32 at `sample_rate`) + transcript
    /// into a cached voice condition and return its voice ID.
    pub fn prepare_voice(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        transcript: String,
        cancelled: &AtomicBool,
    ) -> Result<String> {
        check_cancelled(cancelled)?;
        if sample_rate == 0 || audio.is_empty() || audio.iter().any(|x| !x.is_finite()) {
            return Err(Error::new(
                napi::Status::InvalidArg,
                "Reference audio and sample rate must be valid and non-empty",
            ));
        }
        let max_ref_seconds = 60usize;
        if audio.len() / (sample_rate as usize) > max_ref_seconds {
            return Err(Error::new(
                napi::Status::InvalidArg,
                format!("Reference audio exceeds maximum duration of {max_ref_seconds} seconds"),
            ));
        }

        let key = voice_key(&audio, sample_rate, &transcript);
        if let Some((id, purged)) = self.voices.reuse(key) {
            self.purge_voice_prefixes(&purged);
            return Ok(id);
        }

        let resampled =
            mlx_audio::dsp::resample_mono_cow(&audio, sample_rate, self.config.sample_rate);
        check_cancelled(cancelled)?;

        let (codes, num_codebooks, num_frames) = {
            let _cuda_graphs_guard = crate::accelerator::CudaGraphsGuard::disable_for_prefill();
            let codes_2d = self.codec.encode_mono(&resampled)?;
            let shape = codes_2d.shape()?;
            let num_codebooks = shape[0] as usize;
            let num_frames = shape[1] as usize;
            let expected_cb = self.config.audio_decoder_config.num_codebooks;
            if num_codebooks != expected_cb || num_frames == 0 {
                return Err(Error::from_reason(format!(
                    "Fish DAC encode produced unexpected code shape [{num_codebooks}, {num_frames}] (expected {expected_cb} codebooks)"
                )));
            }
            let codes = codes_2d.to_int32()?.to_vec();
            (codes, num_codebooks, num_frames)
        };
        check_cancelled(cancelled)?;

        let condition = FishVoiceCondition::new(codes, num_codebooks, num_frames, transcript);
        let bytes = condition.nbytes();
        let (id, purged) = self.voices.insert(key, condition, bytes);
        self.purge_voice_prefixes(&purged);
        Ok(id)
    }

    /// Stream synthesized 44.1 kHz mono PCM chunks to `emit`.
    pub fn generate(
        &self,
        text: &str,
        options: FishS2ProOptions,
        cancelled: &AtomicBool,
        mut emit: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<FishGenerationStats> {
        let started = Instant::now();
        if text.trim().is_empty() {
            return Err(Error::from_reason("Cannot synthesize empty text"));
        }
        let temperature = options.temperature.unwrap_or(DEFAULT_TEMPERATURE);
        let top_p = options.top_p.unwrap_or(DEFAULT_TOP_P);
        let top_k = options.top_k.unwrap_or(DEFAULT_TOP_K);
        let max_frames = options.max_frames.unwrap_or(DEFAULT_MAX_FRAMES);
        let chunk_frames = options
            .chunk_frames
            .unwrap_or(DEFAULT_CHUNK_FRAMES)
            .min(max_frames.max(1));
        let chunk_length = options.chunk_length.unwrap_or(DEFAULT_CHUNK_LENGTH).max(1);
        let speed = options.speed.unwrap_or(1.0);

        if !temperature.is_finite()
            || temperature < 0.0
            || top_k < 0
            || !top_p.is_finite()
            || top_p <= 0.0
            || top_p > 1.0
            || max_frames == 0
            || chunk_frames == 0
            || !speed.is_finite()
            || !(0.25..=4.0).contains(&speed)
        {
            return Err(Error::from_reason("Invalid Fish S2-Pro generation options"));
        }

        let voice_ref = match options.prepared_voice_id.as_deref() {
            Some(id) => Some(self.voices.get_with_key(id).ok_or_else(|| {
                Error::from_reason("Prepared voice does not belong to this Fish S2-Pro model")
            })?),
            None => None,
        };

        let ref_slices: Vec<ReferenceVoiceSlice<'_>> = match voice_ref {
            Some((_, v)) => vec![ReferenceVoiceSlice {
                transcript: &v.transcript,
                codes: &v.codes,
                num_codebooks: v.num_codebooks,
                num_frames: v.num_frames,
            }],
            None => Vec::new(),
        };

        let style_key: Option<String> = options
            .instruct
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let base_conversation = Conversation::build_base(&ref_slices, style_key.as_deref())?;
        let batches = split_generation_text(text, chunk_length);
        let mut conversation = base_conversation.clone();

        let mut rng =
            StdRng::seed_from_u64(options.seed.map(u64::from).unwrap_or_else(rand::random));
        let im_end_id = self.tokenizer.im_end_id();
        let num_codebooks = self.config.audio_decoder_config.num_codebooks;
        let audio_vocab_size = self.config.audio_decoder_config.vocab_size;
        let sem_start = self.config.semantic_start_token_id;
        let max_seq_len = self.config.text_config.max_seq_len;

        let sampler_ctx = FishSamplerConstants::new(sem_start, audio_vocab_size, top_p)?;
        let use_overlap = crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available();
        let lead = 1usize;

        let mut first_pcm_ms: Option<f64> = None;
        let mut blocked_ms = 0.0f64;
        let mut finish_reason: &'static str = "eos";
        let mut remaining_frames = max_frames;

        for (batch_idx, batch_text) in batches.iter().enumerate() {
            // Derive an isolated per-batch RNG so a discarded lookahead frame at EOS
            // cannot shift the RNG stream of subsequent text batches (keeps overlap
            // and serial execution seed-identical across multi-batch utterances).
            let mut batch_rng = StdRng::seed_from_u64(rng.random::<u64>());
            if cancelled.load(Ordering::Acquire) {
                finish_reason = "cancelled";
                break;
            }
            if remaining_frames == 0 {
                finish_reason = "length";
                break;
            }

            conversation.push_user_text(batch_text.clone());
            let mut prompt_conv = conversation.clone();
            prompt_conv.push_assistant_voice_open();

            // For voice cloning, reuse (or populate) the prefilled Slow-AR KV
            // prefix for `base_conversation` (system + reference clip + instruct)
            // so repeated utterances skip re-prefilling the reference audio clip.
            let (mut slow_cache, mut slow_input, batch_budget) = if let Some((voice_key, _)) =
                voice_ref
            {
                let suffix_conv = Conversation {
                    messages: prompt_conv.messages[1..].to_vec(),
                };
                let suffix_encoded =
                    suffix_conv.encode_for_inference(&self.tokenizer, sem_start, num_codebooks)?;
                let suffix_len = suffix_encoded.seq_len;
                let suffix_mx = suffix_encoded.to_mx_array()?;

                let hit = {
                    let mut prefix_cache = self
                        .voice_prefix_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    prefix_cache.lookup_and_fork(voice_key, style_key.as_deref(), |prefix_len| {
                        let total_prompt = prefix_len.saturating_add(suffix_len);
                        if total_prompt >= max_seq_len {
                            return Err(Error::from_reason(format!(
                                "Fish S2-Pro prompt length ({total_prompt}) exceeds max_seq_len ({max_seq_len})"
                            )));
                        }
                        let budget = remaining_frames.min(max_seq_len - total_prompt);
                        Ok(suffix_len.saturating_add(budget.min(SLOW_KV_RESERVE_HORIZON)))
                    })?
                };

                if let Some((forked_cache, prefix_len)) = hit {
                    self.voice_prefix_hits.fetch_add(1, Ordering::Relaxed);
                    let total_prompt = prefix_len + suffix_len;
                    let budget = remaining_frames.min(max_seq_len - total_prompt);
                    (forked_cache, suffix_mx, budget)
                } else {
                    let base_encoded = base_conversation.encode_for_inference(
                        &self.tokenizer,
                        sem_start,
                        num_codebooks,
                    )?;
                    let prefix_len = base_encoded.seq_len;
                    let total_prompt = prefix_len.saturating_add(suffix_len);
                    if total_prompt >= max_seq_len {
                        return Err(Error::from_reason(format!(
                            "Fish S2-Pro prompt length ({total_prompt}) exceeds max_seq_len ({max_seq_len})"
                        )));
                    }
                    let budget = remaining_frames.min(max_seq_len - total_prompt);
                    let extra_rows = suffix_len.saturating_add(budget.min(SLOW_KV_RESERVE_HORIZON));

                    let mut base_cache = self.dual_ar.make_slow_cache()?;
                    for c in &mut base_cache {
                        c.reserve(prefix_len as i64)?;
                    }
                    let prefix_bytes: u64 = {
                        let _cuda_graphs_guard =
                            crate::accelerator::CudaGraphsGuard::disable_for_prefill();
                        self.dual_ar
                            .prefill_slow_kv(&base_encoded.to_mx_array()?, &mut base_cache)?;
                        for c in &mut base_cache {
                            c.compact()?;
                        }
                        let kv_refs: Vec<&MxArray> = base_cache
                            .iter()
                            .flat_map(|c| [c.keys_ref(), c.values_ref()].into_iter().flatten())
                            .collect();
                        MxArray::eval_arrays(&kv_refs)?;
                        kv_refs.iter().map(|a| a.nbytes() as u64).sum()
                    };

                    let mut forked = Vec::with_capacity(base_cache.len());
                    for c in &base_cache {
                        forked.push(c.fork_with_extra_capacity(extra_rows)?);
                    }
                    self.voice_prefix_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            voice_key,
                            style_key.clone(),
                            prefix_len,
                            base_cache,
                            prefix_bytes,
                        );
                    (forked, suffix_mx, budget)
                }
            } else {
                let encoded =
                    prompt_conv.encode_for_inference(&self.tokenizer, sem_start, num_codebooks)?;
                if encoded.seq_len >= max_seq_len {
                    return Err(Error::from_reason(format!(
                        "Fish S2-Pro prompt length ({}) exceeds max_seq_len ({max_seq_len})",
                        encoded.seq_len
                    )));
                }
                let budget = remaining_frames.min(max_seq_len - encoded.seq_len);
                let prompt_mx = encoded.to_mx_array()?;
                let mut slow_cache = self.dual_ar.make_slow_cache()?;
                let reserve_len = (encoded.seq_len + budget.min(SLOW_KV_RESERVE_HORIZON)) as i64;
                for c in &mut slow_cache {
                    c.reserve(reserve_len)?;
                }
                (slow_cache, prompt_mx, budget)
            };

            let _decode_cap = crate::cache_limit::coordinator().push_decode_limit(
                crate::cache_limit::decode_cache_limit(estimate_step_transient(
                    &self.config,
                    self.codec.frame_length(),
                    chunk_frames.max(lead),
                )),
            );

            let mut fast_cache = self.dual_ar.make_fast_cache()?;
            let mut dac_state = self.codec.new_decode_state();

            let mut ras_window =
                MxArray::from_int32(&[-1i32; RAS_WIN_SIZE], &[1, RAS_WIN_SIZE as i64])?;
            let mut pending_frames: Vec<MxArray> = Vec::with_capacity(chunk_frames.max(lead));
            let mut deferred_pcm: Option<MxArray> = None;
            let keep_history = batch_idx + 1 < batches.len();
            let mut batch_codes_flat: Vec<MxArray> = Vec::new();
            let mut hit_eos = false;
            let mut generated_in_batch = 0usize;
            let mut width = lead;
            let mut in_flight: Option<(MxArray, MxArray)> = None;

            {
                let mut retire = |frame_codes: MxArray,
                                  allowed_idx_arr: MxArray,
                                  emit_now: bool|
                 -> Result<bool> {
                    let allowed_idx = allowed_idx_arr.item_at_int32(0)?;
                    if let Some(pcm) = deferred_pcm.take() {
                        emit_pcm_chunk(
                            &pcm,
                            speed,
                            &started,
                            &mut first_pcm_ms,
                            &mut blocked_ms,
                            &mut emit,
                        )?;
                    }
                    if allowed_idx < 0 || (allowed_idx as usize) > audio_vocab_size {
                        return Err(Error::from_reason(format!(
                            "Fish S2-Pro sampled invalid allowed-vocab index {allowed_idx} (non-finite logits?)"
                        )));
                    }
                    if allowed_idx == 0 {
                        return Ok(false);
                    }
                    generated_in_batch += 1;
                    pending_frames.push(frame_codes.clone());
                    if keep_history {
                        batch_codes_flat.push(frame_codes);
                    }
                    if pending_frames.len() >= width {
                        let refs: Vec<&MxArray> = pending_frames.iter().collect();
                        let chunk_codes = MxArray::concatenate_many(refs, Some(2))?;
                        pending_frames.clear();
                        width = chunk_frames;
                        let pcm = self.codec.streaming_step(&chunk_codes, &mut dac_state)?;
                        if emit_now || !use_overlap {
                            emit_pcm_chunk(
                                &pcm,
                                speed,
                                &started,
                                &mut first_pcm_ms,
                                &mut blocked_ms,
                                &mut emit,
                            )?;
                        } else {
                            let mut to_eval: Vec<&MxArray> = Vec::with_capacity(64);
                            to_eval.push(&pcm);
                            to_eval.extend(dac_state.retained_arrays());
                            MxArray::async_eval_arrays_with_context(
                                &to_eval,
                                "fish_s2_pro_overlap",
                            )?;
                            deferred_pcm = Some(pcm);
                        }
                    }
                    Ok(true)
                };

                for step in 0..batch_budget {
                    if cancelled.load(Ordering::Acquire) {
                        finish_reason = "cancelled";
                        break;
                    }

                    // Retire chunk 0 (`lead = 1`) synchronously BEFORE building frame 1 so
                    // chunk 0's PCM is never queued behind another LM frame (minimum firstPcmMs).
                    if use_overlap
                        && step == lead
                        && let Some((prev_codes, prev_idx)) = in_flight.take()
                        && !retire(prev_codes, prev_idx, true)?
                    {
                        hit_eos = true;
                        break;
                    }

                    let _prefill_cuda_graphs_guard = (step == 0 && slow_input.shape_at(2)? > 1)
                        .then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

                    let mut build_frame = || -> Result<(MxArray, MxArray, MxArray, MxArray)> {
                        let (allowed_logits, hidden_state) =
                            self.dual_ar.forward_slow_allowed_step(
                                &slow_input,
                                &mut slow_cache,
                                im_end_id,
                                step > 0,
                            )?;

                        let (selected_idx, next_ras_window) = sample_semantic_with_ras_gpu_ctx(
                            &allowed_logits,
                            &ras_window,
                            step > 0,
                            temperature,
                            top_p,
                            top_k,
                            &mut batch_rng,
                            &sampler_ctx,
                        )?;

                        let sem_code = selected_idx
                            .sub(&sampler_ctx.one_i32)?
                            .maximum(&sampler_ctx.zero_i32)?
                            .minimum(&sampler_ctx.max_audio_code_i32)?; // [1, 1] i32
                        let frame_codes = self.dual_ar.generate_fast_codebooks_with_ctx(
                            &hidden_state,
                            &sem_code,
                            &mut fast_cache,
                            temperature,
                            top_p,
                            top_k,
                            &mut batch_rng,
                            &sampler_ctx,
                        )?; // [1, num_codebooks, 1]

                        let sem_token_id = sem_code
                            .add(&sampler_ctx.sem_start_i32)?
                            .reshape(&[1, 1, 1])?;
                        let next_slow_input = MxArray::concatenate(&sem_token_id, &frame_codes, 1)?;
                        if use_overlap {
                            MxArray::async_eval_arrays_with_context(
                                &[
                                    &frame_codes,
                                    &selected_idx,
                                    &next_slow_input,
                                    &next_ras_window,
                                ],
                                "fish_s2_pro_overlap",
                            )?;
                        }
                        Ok((frame_codes, selected_idx, next_slow_input, next_ras_window))
                    };

                    if use_overlap {
                        match build_frame() {
                            Ok((frame_codes, selected_idx, next_slow_input, next_ras_window)) => {
                                slow_input = next_slow_input;
                                ras_window = next_ras_window;
                                if let Some((prev_codes, prev_idx)) = in_flight.take()
                                    && !retire(prev_codes, prev_idx, false)?
                                {
                                    hit_eos = true;
                                    break;
                                }
                                in_flight = Some((frame_codes, selected_idx));
                            }
                            Err(err) => {
                                // A lookahead frame may fail after the previous in-flight frame
                                // already sampled EOS; retire the previous frame first so EOS
                                // terminates cleanly (and flushes deferred_pcm) instead of
                                // surfacing a spurious error from an unneeded successor frame.
                                if let Some((prev_codes, prev_idx)) = in_flight.take()
                                    && !retire(prev_codes, prev_idx, false)?
                                {
                                    hit_eos = true;
                                    break;
                                }
                                return Err(err);
                            }
                        }
                    } else {
                        let (frame_codes, selected_idx, next_slow_input, next_ras_window) =
                            build_frame()?;
                        slow_input = next_slow_input;
                        ras_window = next_ras_window;
                        MxArray::eval_arrays(&[
                            &frame_codes,
                            &selected_idx,
                            &slow_input,
                            &ras_window,
                        ])?;
                        if !retire(frame_codes, selected_idx, true)? {
                            hit_eos = true;
                            break;
                        }
                    }
                }

                if !cancelled.load(Ordering::Acquire)
                    && let Some((last_codes, last_idx)) = in_flight.take()
                    && !retire(last_codes, last_idx, true)?
                {
                    hit_eos = true;
                }
            }

            if cancelled.load(Ordering::Acquire) {
                finish_reason = "cancelled";
                break;
            }

            if let Some(pcm) = deferred_pcm.take() {
                emit_pcm_chunk(
                    &pcm,
                    speed,
                    &started,
                    &mut first_pcm_ms,
                    &mut blocked_ms,
                    &mut emit,
                )?;
            }

            if !pending_frames.is_empty() {
                let refs: Vec<&MxArray> = pending_frames.iter().collect();
                let chunk_codes = MxArray::concatenate_many(refs, Some(2))?;
                pending_frames.clear();
                let pcm = self.codec.streaming_step(&chunk_codes, &mut dac_state)?;
                emit_pcm_chunk(
                    &pcm,
                    speed,
                    &started,
                    &mut first_pcm_ms,
                    &mut blocked_ms,
                    &mut emit,
                )?;
            }

            remaining_frames = remaining_frames.saturating_sub(generated_in_batch);
            if !hit_eos && generated_in_batch >= batch_budget {
                finish_reason = "length";
                break;
            }

            if keep_history && !batch_codes_flat.is_empty() {
                let refs: Vec<&MxArray> = batch_codes_flat.iter().collect();
                let all_batch = MxArray::concatenate_many(refs, Some(2))?; // [1, C, T_gen]
                let n_gen = all_batch.shape_at(2)? as usize;
                let flat = all_batch.to_int32()?.to_vec();
                conversation.push_assistant_voice_turn(flat, num_codebooks, n_gen);
            }
        }

        Ok(FishGenerationStats {
            synthesis_ms: (started.elapsed().as_secs_f64() * 1000.0 - blocked_ms).max(0.0),
            first_pcm_ms,
            reason: finish_reason,
        })
    }
}

pub(crate) fn check_cancelled(cancelled: &AtomicBool) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        Err(Error::from_reason("TTS cancelled"))
    } else {
        Ok(())
    }
}

fn estimate_step_transient(
    config: &FishS2ProConfig,
    frame_length: usize,
    chunk_frames: usize,
) -> u64 {
    let tc = &config.text_config;
    let ac = &config.audio_decoder_config;
    let slow_scratch = ((tc.dim + tc.intermediate_size) as u64)
        .saturating_mul(3)
        .saturating_mul(2);
    let fast_scratch = ((ac.dim + ac.intermediate_size) as u64)
        .saturating_mul(3)
        .saturating_mul(2)
        .saturating_mul(ac.num_codebooks as u64);
    let logits = ((ac.vocab_size + 1) as u64).saturating_mul(8);
    let frames = (chunk_frames as u64).max(1);
    let conv_stack = frames
        .saturating_mul(frame_length as u64)
        .saturating_mul(1536)
        .saturating_mul(4);
    let pcm = frames.saturating_mul(frame_length as u64).saturating_mul(8);
    slow_scratch
        .saturating_add(fast_scratch)
        .saturating_add(logits)
        .saturating_add(conv_stack)
        .saturating_add(pcm)
}
