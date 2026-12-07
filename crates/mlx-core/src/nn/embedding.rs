use crate::array::{DType, MxArray};
use crate::quant::prism_hadamard::HadamardTransform;
use mlx_sys as sys;
use napi::bindgen_prelude::*;
#[cfg(test)]
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

// ============================================
// Embedding Layer (supports quantized weights)
// ============================================

/// Packed-quantized backend for an `Embedding`.
///
/// Mirrors `QuantizedBackend` in `nn/linear.rs`: the packed
/// `weight`/`scales`/(`biases`) tensors are retained AS-IS — never
/// pre-dequantized into a dense table — so a quantized embedding stays
/// packed-resident (real memory savings of `vocab × hidden × 2` bytes for a
/// large vocab). `forward` does a per-row gather-then-dequant (only the looked-
/// up rows are dequantized) and `as_linear` runs `mlx_quantized_matmul` for the
/// tied lm_head. `mode` is the quantization mode string (affine, MX/NVFP, or
/// native GGUF K/IQ) threaded into both ops.
struct QuantizedEmbeddingBackend {
    /// Packed quantized weight `[num_embeddings, packed_dim]`.
    weight: MxArray,
    /// Quantization scales.
    scales: MxArray,
    /// Affine biases or native K/IQ floating super-block sidecars; `None` for
    /// MXFP4/MXFP8/NVFP4 or bias-free symmetric Q8_0 (`w = scale * (q_u8 - 128)`).
    biases: Option<MxArray>,
    group_size: i32,
    bits: i32,
    mode: String,
    /// Optional target dtype after dequantizing gathered rows (e.g. cast
    /// FP16-scale symmetric Q8_0 embeddings to BF16).
    output_dtype: Option<DType>,
}

#[inline]
fn is_sym_q8_g32(q: &QuantizedEmbeddingBackend) -> bool {
    q.mode == "affine" && q.biases.is_none() && q.bits == 8 && q.group_size == 32
}

/// Dequantize symmetric Q8_0 (`(q_u8 - 128) * scale`) via FP32 so `f16` scales
/// (11-bit mantissa) × 8-bit `uint8` remain bit-exact without intermediate FP16
/// rounding or subnormal loss before the single final cast to `target_dt`.
fn dequantize_sym_q8_g32(weight: &MxArray, scales: &MxArray, target_dt: DType) -> Result<MxArray> {
    let s_f32 = scales.astype(DType::Float32)?;
    let b_f32 = s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?;
    let out_f32 = dequantize(weight, &s_f32, Some(&b_f32), 32, 8, "affine")?;
    if target_dt == DType::Float32 {
        Ok(out_f32)
    } else {
        out_f32.astype(target_dt)
    }
}

/// Row-sharded backend for a dense bf16 embedding table whose single tensor
/// exceeds the Metal per-buffer cap (e.g. gemma-4-E2B's ~4GB
/// `embed_tokens_per_layer.weight` on a memory-constrained device, where the
/// whole-tensor materialize eval cannot allocate one buffer).
///
/// The table `[vocab, cols]` is split along axis 0 into `shards`, each a
/// sub-cap `[rows_s, cols]` array (`rows_s <= rows_per_shard`, the last shard
/// shorter). Because every token's full embedding is one contiguous axis-0 row,
/// each token lands entirely inside one shard, so the gather reconstructs the
/// exact bytes of `take(full_table, ids, 0)` (see `forward_sharded`).
#[derive(Clone)]
struct ShardedEmbedding {
    /// Sub-cap row blocks; concatenated along axis 0 they are the full table.
    shards: Vec<MxArray>,
    /// Uniform axis-0 stride: shard `s` covers rows `[s*rows_per_shard, …)`.
    rows_per_shard: i64,
}

#[derive(Clone)]
struct GgufQ8_0MmapEmbedding {
    buf: MxArray,
    byte_offset: u64,
}

/// Borrowed view of an [`Embedding`]'s raw storage when it can be consumed directly
/// by fused lookup kernels (plain dense table or packed-quantized table without
/// sharding, mmap, or Hadamard rotation).
pub(crate) enum EmbeddingRawView<'a> {
    Dense(&'a MxArray),
    QuantizedPacked {
        weight: &'a MxArray,
        scales: &'a MxArray,
        biases: Option<&'a MxArray>,
        group_size: i32,
        bits: i32,
        mode: &'a str,
    },
}

pub struct Embedding {
    /// Dense (bf16) weight. For a plain bf16 embedding this is the lookup
    /// table. For a PACKED-quantized embedding (`quantized_packed` set) this is
    /// kept ONLY as a small placeholder (the real table lives packed in
    /// `quantized_packed`); it is never read on the forward/logits paths.
    ///
    /// NOTE: the legacy `load_quantized()` compatibility path still
    /// PRE-dequantizes the full table into this field.
    weight: MxArray,
    num_embeddings: u32,
    embedding_dim: u32,
    /// True when weights were loaded via `load_quantized()` (legacy
    /// pre-dequantized path) OR `load_quantized_packed()` (packed path).
    is_quantized_flag: bool,
    /// Packed-quantized backend (set via `load_quantized_packed()`). When
    /// present, `forward`/`as_linear` use the packed tensors instead of the
    /// dense `weight`.
    quantized_packed: Option<QuantizedEmbeddingBackend>,
    /// Row-sharded backend (set only via `set_sharded()`). When present,
    /// `forward` gathers across the sub-cap shards instead of reading the dense
    /// `weight`; used for tables too large to materialize as one Metal buffer.
    sharded: Option<ShardedEmbedding>,
    /// Zero-copy read-only mmap GGUF Q8_0 table (set via `load_gguf_q8_0_mmap()`).
    gguf_q8_0_mmap: Option<GgufQ8_0MmapEmbedding>,
    hadamard: Option<HadamardTransform>,
    /// Test-only tripwire shared by clones. Production inference must never
    /// call `get_weight()` on a packed embedding because that constructs a
    /// full `[vocab, hidden]` dequantization graph.
    #[cfg(test)]
    packed_full_dequant_calls: Arc<AtomicUsize>,
}

impl Embedding {
    /// Construct only the embedding metadata plus a tiny placeholder. Loaders
    /// that immediately install mmap-backed dense or packed weights avoid
    /// building a checkpoint-sized random initialization graph first.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new_uninitialized(num_embeddings: u32, embedding_dim: u32) -> Result<Self> {
        Self::new_uninitialized_inner(num_embeddings, embedding_dim)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new_uninitialized(num_embeddings: u32, embedding_dim: u32) -> Result<Self> {
        Self::new_uninitialized_inner(num_embeddings, embedding_dim)
    }

    fn new_uninitialized_inner(num_embeddings: u32, embedding_dim: u32) -> Result<Self> {
        Ok(Self {
            weight: MxArray::zeros(&[1, 1], None)?,
            num_embeddings,
            embedding_dim,
            is_quantized_flag: false,
            quantized_packed: None,
            sharded: None,
            gguf_q8_0_mmap: None,
            hadamard: None,
            #[cfg(test)]
            packed_full_dequant_calls: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Create a new Embedding layer
    pub fn new(num_embeddings: u32, embedding_dim: u32) -> Result<Self> {
        // Initialize with normal distribution
        let shape = [num_embeddings as i64, embedding_dim as i64];
        let weight = MxArray::random_normal(&shape, 0.0, 0.02, None)?;

        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            is_quantized_flag: false,
            quantized_packed: None,
            sharded: None,
            gguf_q8_0_mmap: None,
            hadamard: None,
            #[cfg(test)]
            packed_full_dequant_calls: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Forward pass: look up embeddings for indices.
    ///
    /// For a PACKED-quantized embedding (`load_quantized_packed`), gathers the
    /// rows of `weight`/`scales`/(`biases`) selected by `indices` on axis 0,
    /// THEN dequantizes ONLY the gathered rows — matching MLX's
    /// `QuantizedEmbedding.__call__` (gather-then-dequant, the memory/speed win).
    /// Otherwise uses the dense `weight` table (pre-dequantized for the legacy
    /// `load_quantized` path, or plain bf16).
    pub fn forward(&self, indices: &MxArray) -> Result<MxArray> {
        if let Some(ref m) = self.gguf_q8_0_mmap {
            return crate::quant::gguf_mmap::mmap_q8_0_gather_rows(
                indices,
                &m.buf,
                m.byte_offset,
                i64::from(self.num_embeddings),
                i64::from(self.embedding_dim),
            );
        }
        if let Some(ref q) = self.quantized_packed {
            // Gather the selected rows of EACH packed tensor on axis 0, then
            // dequantize the gathered rows along the last axis.
            let gathered_w = q.weight.take(indices, 0)?;
            let gathered_s = q.scales.take(indices, 0)?;
            let gathered = if is_sym_q8_g32(q) {
                let target_dt = q.output_dtype.unwrap_or(gathered_s.dtype()?);
                dequantize_sym_q8_g32(&gathered_w, &gathered_s, target_dt)?
            } else {
                let gathered_b = match q.biases {
                    Some(ref b) => Some(b.take(indices, 0)?),
                    None => None,
                };
                let mut g = dequantize(
                    &gathered_w,
                    &gathered_s,
                    gathered_b.as_ref(),
                    q.group_size,
                    q.bits,
                    &q.mode,
                )?;
                if let Some(target_dt) = q.output_dtype
                    && g.dtype()? != target_dt
                {
                    g = g.astype(target_dt)?;
                }
                g
            };
            return match self.hadamard.as_ref() {
                Some(t) => t.apply(&gathered, true),
                None => Ok(gathered),
            };
        }
        if let Some(ref sh) = self.sharded {
            return forward_sharded(sh, indices);
        }
        self.weight.take(indices, 0)
    }

    /// Apply this embedding as a linear (tied lm_head) projection:
    /// `logits = x @ table^T`.
    ///
    /// For a PACKED-quantized embedding, runs `mlx_quantized_matmul` with
    /// `transpose=true` on the packed tensors (matching MLX's
    /// `QuantizedEmbedding.as_linear`), so the dense table is NEVER
    /// materialized. For a dense (plain bf16 or legacy pre-dequantized)
    /// embedding, computes `x @ weight^T` — numerically equal to the previous
    /// `x @ get_weight().T` tied-head matmul, so callers can route uniformly
    /// through `as_linear`.
    pub fn as_linear(&self, x: &MxArray) -> Result<MxArray> {
        if self.gguf_q8_0_mmap.is_some() {
            return Err(Error::from_reason(
                "as_linear is not supported for GGUF Q8_0 mmap embeddings",
            ));
        }
        let transformed = self
            .hadamard
            .as_ref()
            .map(|t| t.apply(x, false))
            .transpose()?;
        let x = transformed.as_ref().unwrap_or(x);
        if let Some(ref q) = self.quantized_packed {
            if is_sym_q8_g32(q) {
                let x_dtype = x.dtype()?;
                let ndim = x.ndim()?;
                if x_dtype == DType::BFloat16 && ndim >= 2 {
                    let k = x.shape_at(ndim - 1)?;
                    let m = if k > 0 { x.size()? as i64 / k } else { 0 };
                    if crate::accelerator::cuda_ops_available() && k >= 32 && k % 32 == 0 {
                        let raw = if (1..=32).contains(&m) {
                            unsafe {
                                sys::mlx_affine_q8_few_cuda(
                                    x.as_raw_ptr(),
                                    q.weight.as_raw_ptr(),
                                    q.scales.as_raw_ptr(),
                                    std::ptr::null_mut(),
                                )
                            }
                        } else if (33..=65535).contains(&m) && q.scales.dtype()? == DType::Float16 {
                            unsafe {
                                sys::mlx_qwen4_q8_prefill_cuda(
                                    x.as_raw_ptr(),
                                    q.weight.as_raw_ptr(),
                                    q.scales.as_raw_ptr(),
                                    std::ptr::null_mut(),
                                    -1,
                                    false,
                                )
                            }
                        } else {
                            std::ptr::null_mut()
                        };
                        if !raw.is_null() {
                            return MxArray::from_handle(raw, "embedding_as_linear_sym_q8_cuda");
                        }
                    }
                    if crate::accelerator::metal_ops_available()
                        && q.scales.dtype()? == DType::Float16
                        && (9..=2048).contains(&m)
                        && k >= 32
                        && k % 32 == 0
                        && q.weight.ndim()? == 2
                    {
                        let shape = x.shape()?;
                        let x_2d = if shape.len() == 2 {
                            x.clone()
                        } else {
                            x.reshape(&[m, k])?
                        };
                        let raw = unsafe {
                            sys::mlx_inkling2_q8_sym_matmul_bf16(
                                x_2d.as_raw_ptr(),
                                q.weight.as_raw_ptr(),
                                q.scales.as_raw_ptr(),
                                false,
                            )
                        };
                        if !raw.is_null() {
                            let out_2d =
                                MxArray::from_handle(raw, "embedding_as_linear_sym_q8_metal")?;
                            if shape.len() == 2 {
                                return Ok(out_2d);
                            }
                            let mut out_shape: Vec<i64> = shape.as_ref().to_vec();
                            if let Some(last) = out_shape.last_mut() {
                                *last = q.weight.shape_at(0)?;
                            }
                            return out_2d.reshape(&out_shape);
                        }
                    }
                }
                let s_f32 = q.scales.astype(DType::Float32)?;
                let syn_b = s_f32.mul_scalar(-128.0)?.astype(DType::Float32)?;
                let mode_c = std::ffi::CString::new(q.mode.as_str())
                    .map_err(|_| Error::from_reason("Invalid embedding quantize mode string"))?;
                let handle = unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        q.weight.as_raw_ptr(),
                        s_f32.as_raw_ptr(),
                        syn_b.as_raw_ptr(),
                        true, // transpose: logits = x @ weight^T
                        q.group_size,
                        q.bits,
                        mode_c.as_ptr(),
                    )
                };
                let mut out = MxArray::from_handle(handle, "embedding_as_linear")?;
                if out.dtype()? != x_dtype {
                    out = out.astype(x_dtype)?;
                }
                return Ok(out);
            }
            let mode_c = std::ffi::CString::new(q.mode.as_str())
                .map_err(|_| Error::from_reason("Invalid embedding quantize mode string"))?;
            let biases_ptr = q
                .biases
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
            let handle = unsafe {
                sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    q.weight.as_raw_ptr(),
                    q.scales.as_raw_ptr(),
                    biases_ptr,
                    true, // transpose: logits = x @ weight^T
                    q.group_size,
                    q.bits,
                    mode_c.as_ptr(),
                )
            };
            return MxArray::from_handle(handle, "embedding_as_linear");
        }
        // Dense path: x @ weight^T (equivalent to the prior tied-head matmul).
        let weight_t = self.weight.transpose(Some(&[1, 0]))?;
        x.matmul(&weight_t)
    }

    /// Load pretrained embeddings (dense bf16)
    pub fn load_weight(&mut self, weight: &MxArray) -> Result<()> {
        let ndim = weight.ndim()?;
        if ndim != 2
            || weight.shape_at(0)? != self.num_embeddings as i64
            || weight.shape_at(1)? != self.embedding_dim as i64
        {
            return Err(Error::from_reason(format!(
                "Embedding weight shape mismatch: expected [{}, {}], got {:?}",
                self.num_embeddings,
                self.embedding_dim,
                weight.shape()?.as_ref()
            )));
        }
        self.weight = weight.clone();
        self.is_quantized_flag = false;
        self.quantized_packed = None;
        self.sharded = None;
        self.gguf_q8_0_mmap = None;
        self.hadamard = None;
        #[cfg(test)]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Install a row-sharded dense table (axis-0 row blocks). Used when the full
    /// table is too large to materialize as one Metal buffer; `forward` then
    /// gathers across the shards. `shards` concatenated along axis 0 must equal
    /// the full `[num_embeddings, embedding_dim]` table, and `rows_per_shard` is
    /// the uniform axis-0 stride (every shard but the last has this many rows).
    pub fn set_sharded(&mut self, shards: Vec<MxArray>, rows_per_shard: i64) -> Result<()> {
        if shards.is_empty() {
            return Err(Error::from_reason("set_sharded: shards must be non-empty"));
        }
        if rows_per_shard <= 0 {
            return Err(Error::from_reason(
                "set_sharded: rows_per_shard must be > 0",
            ));
        }
        // The dense `load_weight` shape check is skipped on this path, so enforce
        // the same contract the gather relies on: the shards must reconstruct the
        // full `[num_embeddings, embedding_dim]` table. `forward_sharded` reads
        // each shard's base row as `index * rows_per_shard`, so every shard but
        // the last must have exactly `rows_per_shard` rows; the last holds the
        // remainder. Reject a drifted checkpoint here instead of silently
        // gathering wrong rows or failing later in the projection.
        let last = shards.len() - 1;
        let mut total_rows: i64 = 0;
        for (i, shard) in shards.iter().enumerate() {
            if shard.ndim()? != 2 {
                return Err(Error::from_reason(format!(
                    "set_sharded: shard {i} must be 2-D, got {:?}",
                    shard.shape()?.as_ref()
                )));
            }
            let cols = shard.shape_at(1)?;
            if cols != self.embedding_dim as i64 {
                return Err(Error::from_reason(format!(
                    "set_sharded: shard {i} has {cols} columns, expected {}",
                    self.embedding_dim
                )));
            }
            let rows = shard.shape_at(0)?;
            if i != last && rows != rows_per_shard {
                return Err(Error::from_reason(format!(
                    "set_sharded: non-final shard {i} has {rows} rows, expected stride {rows_per_shard}"
                )));
            }
            if i == last && (rows < 1 || rows > rows_per_shard) {
                return Err(Error::from_reason(format!(
                    "set_sharded: final shard {i} has {rows} rows, expected 1..={rows_per_shard}"
                )));
            }
            total_rows = total_rows.saturating_add(rows);
        }
        if total_rows != self.num_embeddings as i64 {
            return Err(Error::from_reason(format!(
                "set_sharded: shard rows sum to {total_rows}, expected {}",
                self.num_embeddings
            )));
        }
        self.sharded = Some(ShardedEmbedding {
            shards,
            rows_per_shard,
        });
        self.is_quantized_flag = false;
        self.quantized_packed = None;
        self.gguf_q8_0_mmap = None;
        self.hadamard = None;
        #[cfg(test)]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// The sharded table's sub-cap arrays (empty when not sharded). Lets the
    /// loader feed them to the chunked weight-materialize pass, since they live
    /// outside the `params` map the rest of the weights are materialized from.
    pub fn shard_arrays(&self) -> &[MxArray] {
        match self.sharded {
            Some(ref sh) => &sh.shards,
            None => &[],
        }
    }

    /// Return the resident MLX weight arrays actually backing this embedding
    /// without triggering on-demand full-table dequantization for packed
    /// quantized embeddings.
    pub(crate) fn resident_weight_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::new();
        if let Some(ref m) = self.gguf_q8_0_mmap {
            arrays.push(m.buf.clone());
        } else if let Some(ref q) = self.quantized_packed {
            arrays.push(q.weight.clone());
            arrays.push(q.scales.clone());
            if let Some(ref b) = q.biases {
                arrays.push(b.clone());
            }
        } else if let Some(ref sh) = self.sharded {
            arrays.extend(sh.shards.iter().cloned());
        } else {
            arrays.push(self.weight.clone());
        }
        if let Some(ref h) = self.hadamard {
            arrays.push(h.signs.clone());
        }
        arrays
    }

    /// Load quantized embedding weights (LEGACY pre-dequantized path).
    ///
    /// Pre-dequantizes the full table into `self.weight` — the packed
    /// weight/scales/biases are NOT retained. Kept as an exact compatibility
    /// fallback for callers that still require a dense table. `mode` is the quantization mode string
    /// (affine, MXFP/NVFP, or native GGUF K/IQ) the dequant is decoded with —
    /// the caller passes the mode resolved from the checkpoint, so a K/IQ
    /// table decodes with its actual format instead of being misread as
    /// affine. Do not route new callers here; use `load_quantized_packed` for
    /// memory savings.
    pub fn load_quantized(
        &mut self,
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<()> {
        // Verify num_embeddings matches
        if weight.shape_at(0)? != self.num_embeddings as i64 {
            return Err(Error::from_reason(format!(
                "Quantized embedding num_embeddings mismatch: expected {}, got {}",
                self.num_embeddings,
                weight.shape_at(0)?
            )));
        }

        // Pre-dequantize the full table and store as the dense weight.
        // This is needed for get_weight() (used by tied embeddings, compiled path, etc.)
        let dequantized = if biases.is_none() && mode == "affine" && bits == 8 && group_size == 32 {
            dequantize_sym_q8_g32(weight, scales, scales.dtype()?)?
        } else {
            dequantize(weight, scales, biases, group_size, bits, mode)?
        };
        self.weight = dequantized;
        self.is_quantized_flag = true;
        self.quantized_packed = None;
        self.gguf_q8_0_mmap = None;
        self.hadamard = None;
        #[cfg(test)]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Load PACKED-quantized embedding weights.
    ///
    /// Retains the packed `weight`/`scales`/(`biases`) AS-IS — does NOT
    /// dequantize the table. `forward` gather-then-dequantizes only the looked-
    /// up rows; `as_linear` runs `mlx_quantized_matmul`. The dense table is
    /// never materialized, so the embedding stays packed-resident. Supports all
    /// modes accepted by MLX quantized matmul/dequantize, including native GGUF
    /// K/IQ; MXFP/NVFP pass `biases = None`.
    ///
    /// `self.weight` is left as a small placeholder (never read on the
    /// packed forward/logits paths).
    pub fn load_quantized_packed(
        &mut self,
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<()> {
        if weight.shape_at(0)? != self.num_embeddings as i64 {
            return Err(Error::from_reason(format!(
                "Packed quantized embedding num_embeddings mismatch: expected {}, got {}",
                self.num_embeddings,
                weight.shape_at(0)?
            )));
        }
        self.quantized_packed = Some(QuantizedEmbeddingBackend {
            weight: weight.clone(),
            scales: scales.clone(),
            biases: biases.cloned(),
            group_size,
            bits,
            mode: mode.to_string(),
            output_dtype: None,
        });
        self.is_quantized_flag = true;
        // Drop the full-shape `[vocab, hidden]` dense `weight` graph allocated by
        // `new()` (a `random_normal` node): the packed backend is now the sole
        // source of truth, so replace it with a genuinely tiny placeholder. This
        // guarantees no full dense table can ever be materialized off `self.weight`
        // (whether via an accidental eval of the lazy graph or a stray
        // `get_weight()` caller) — the real table only exists packed. `get_weight()`
        // dequantizes on demand from the packed backend, so it never reads this
        // placeholder for packed embeddings.
        self.weight = MxArray::zeros(&[1, 1], Some(crate::array::DType::BFloat16))?;
        self.gguf_q8_0_mmap = None;
        self.hadamard = None;
        #[cfg(test)]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Set the target output dtype for a packed-quantized embedding (e.g. cast
    /// FP16-scale symmetric Q8_0 dequantized embeddings to BF16).
    pub(crate) fn set_packed_output_dtype(&mut self, dtype: DType) {
        if let Some(ref mut q) = self.quantized_packed {
            q.output_dtype = Some(dtype);
        }
    }

    /// Install a zero-copy read-only mmap GGUF Q8_0 embedding table (`34 B` per
    /// 32-element block, 2-byte aligned at `byte_offset`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn load_gguf_q8_0_mmap(&mut self, buf: &MxArray, byte_offset: u64) -> Result<()> {
        self.load_gguf_q8_0_mmap_inner(buf, byte_offset)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load_gguf_q8_0_mmap(&mut self, buf: &MxArray, byte_offset: u64) -> Result<()> {
        self.load_gguf_q8_0_mmap_inner(buf, byte_offset)
    }

    fn load_gguf_q8_0_mmap_inner(&mut self, buf: &MxArray, byte_offset: u64) -> Result<()> {
        if self.num_embeddings == 0
            || self.embedding_dim == 0
            || !self.embedding_dim.is_multiple_of(32)
        {
            return Err(Error::from_reason(format!(
                "GGUF Q8_0 mmap embedding requires non-empty shape with dim % 32 == 0, got [{}, {}]",
                self.num_embeddings, self.embedding_dim
            )));
        }
        if buf.dtype()? != crate::array::DType::Uint8 || !byte_offset.is_multiple_of(2) {
            return Err(Error::from_reason(
                "GGUF Q8_0 mmap embedding requires a 2-byte-aligned uint8 buffer",
            ));
        }
        let need = u64::from(self.num_embeddings)
            .checked_mul(u64::from(self.embedding_dim / 32) * 34)
            .and_then(|n| byte_offset.checked_add(n))
            .ok_or_else(|| Error::from_reason("GGUF Q8_0 mmap embedding size overflows u64"))?;
        if need > buf.nbytes() as u64 {
            return Err(Error::from_reason(format!(
                "GGUF Q8_0 mmap embedding needs {need} bytes, buffer has {}",
                buf.nbytes()
            )));
        }
        self.gguf_q8_0_mmap = Some(GgufQ8_0MmapEmbedding {
            buf: buf.clone(),
            byte_offset,
        });
        self.is_quantized_flag = true;
        self.quantized_packed = None;
        self.sharded = None;
        self.hadamard = None;
        self.weight = MxArray::zeros(&[1, 1], Some(crate::array::DType::BFloat16))?;
        #[cfg(test)]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn set_hadamard(&mut self, transform: HadamardTransform) -> Result<()> {
        let Some(q) = self.quantized_packed.as_ref() else {
            return Err(Error::from_reason(
                "prism_hadamard: embedding rotation requires a packed-quantized embedding backend",
            ));
        };
        if q.mode != "affine" || q.bits != 2 || q.group_size != 128 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: embedding rotation requires an affine 2-bit group-size-128 table; got mode={} bits={} group_size={}",
                q.mode, q.bits, q.group_size
            )));
        }
        self.hadamard = Some(transform);
        Ok(())
    }

    /// Promote settled CUDA pinned-host embedding weights into GPU device memory.
    /// Returns the total promoted byte count (`0` on non-CUDA builds or when already resident).
    pub(crate) fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        let mut promoted = 0usize;
        if let Some(ref mut q) = self.quantized_packed {
            promoted += q.weight.promote_cuda_device()?;
            promoted += q.scales.promote_cuda_device()?;
            if let Some(ref mut b) = q.biases {
                promoted += b.promote_cuda_device()?;
            }
        } else if let Some(ref mut sh) = self.sharded {
            for shard in &mut sh.shards {
                promoted += shard.promote_cuda_device()?;
            }
        } else if self.gguf_q8_0_mmap.is_none() {
            promoted += self.weight.promote_cuda_device()?;
        }
        Ok(promoted)
    }

    /// Get the embedding weight matrix (always returns dense bf16).
    ///
    /// - Plain bf16 / LEGACY pre-dequantized embeddings: returns the dense
    ///   `self.weight` table directly.
    /// - PACKED-quantized embeddings (`load_quantized_packed`): `self.weight` is
    ///   only a tiny placeholder, so this DEQUANTIZES the full table on demand
    ///   from the packed backend and returns CORRECT `[vocab, hidden]` data — it
    ///   never returns the placeholder. The dense table is materialized only if a
    ///   caller actually evals the result; production logits paths use
    ///   `as_linear` (a `mlx_quantized_matmul` on the packed tensors) and never
    ///   hit this, so no full dense table is resident under normal inference.
    pub fn get_weight(&self) -> MxArray {
        if let Some(ref q) = self.quantized_packed {
            #[cfg(test)]
            self.packed_full_dequant_calls
                .fetch_add(1, Ordering::Relaxed);
            // Dequantize the full packed table on demand. `unwrap_or_else` keeps
            // this getter infallible: on the (effectively impossible) dequant
            // error for already-validated packed data, fall back to the
            // placeholder rather than panicking — correctness-critical callers
            // route through `as_linear`, not `get_weight()`.
            let dequant = (|| -> Result<MxArray> {
                if is_sym_q8_g32(q) {
                    let target_dt = q.output_dtype.unwrap_or(q.scales.dtype()?);
                    return dequantize_sym_q8_g32(&q.weight, &q.scales, target_dt);
                }
                let mut w = dequantize(
                    &q.weight,
                    &q.scales,
                    q.biases.as_ref(),
                    q.group_size,
                    q.bits,
                    &q.mode,
                )?;
                if let Some(target_dt) = q.output_dtype
                    && w.dtype()? != target_dt
                {
                    w = w.astype(target_dt)?;
                }
                Ok(w)
            })();
            return dequant.unwrap_or_else(|_| self.weight.clone());
        }
        self.weight.clone()
    }

    /// Set the embedding weight matrix (alias for load_weight for consistency)
    pub fn set_weight(&mut self, weight: &MxArray) -> Result<()> {
        self.load_weight(weight)
    }

    /// Get the embedding dimension
    pub fn embedding_dim(&self) -> u32 {
        self.embedding_dim
    }

    /// Get the vocabulary size without materializing the embedding table.
    pub fn num_embeddings(&self) -> u32 {
        self.num_embeddings
    }

    /// Whether this embedding uses quantized weights (either path)
    pub fn is_quantized(&self) -> bool {
        self.is_quantized_flag
    }

    /// Whether this embedding holds a PACKED-quantized backend
    /// (`load_quantized_packed`). When true, the tied-head logits path must use
    /// `as_linear`; `get_weight()` is an explicit compatibility/export accessor
    /// that constructs a full-table dequantization graph on demand.
    pub fn is_packed_quantized(&self) -> bool {
        self.quantized_packed.is_some()
    }

    /// Borrow the raw underlying dense or packed-quantized tensors when no
    /// sharding, mmap, or Hadamard post-transform is active. Never triggers
    /// full-table dequantization.
    pub(crate) fn raw_view(&self) -> Option<EmbeddingRawView<'_>> {
        if self.gguf_q8_0_mmap.is_some() || self.sharded.is_some() || self.hadamard.is_some() {
            return None;
        }
        if let Some(ref q) = self.quantized_packed {
            return Some(EmbeddingRawView::QuantizedPacked {
                weight: &q.weight,
                scales: &q.scales,
                biases: q.biases.as_ref(),
                group_size: q.group_size,
                bits: q.bits,
                mode: q.mode.as_str(),
            });
        }
        Some(EmbeddingRawView::Dense(&self.weight))
    }

    /// Number of packed full-table dequantization graphs requested through
    /// `get_weight()`. Shared across clones so focused inference tests can
    /// prove that every path stayed on `forward()` / `as_linear()`.
    #[cfg(test)]
    pub(crate) fn packed_full_dequant_calls(&self) -> usize {
        self.packed_full_dequant_calls.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn has_hadamard(&self) -> bool {
        self.hadamard.is_some()
    }
}

impl Clone for Embedding {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            num_embeddings: self.num_embeddings,
            embedding_dim: self.embedding_dim,
            is_quantized_flag: self.is_quantized_flag,
            quantized_packed: self
                .quantized_packed
                .as_ref()
                .map(|q| QuantizedEmbeddingBackend {
                    weight: q.weight.clone(),
                    scales: q.scales.clone(),
                    biases: q.biases.clone(),
                    group_size: q.group_size,
                    bits: q.bits,
                    mode: q.mode.clone(),
                    output_dtype: q.output_dtype,
                }),
            sharded: self.sharded.clone(),
            gguf_q8_0_mmap: self.gguf_q8_0_mmap.clone(),
            hadamard: self.hadamard.clone(),
            #[cfg(test)]
            packed_full_dequant_calls: Arc::clone(&self.packed_full_dequant_calls),
        }
    }
}

impl Embedding {
    /// Create an Embedding layer from pre-loaded weight
    ///
    /// # Arguments
    /// * `weight` - Embedding matrix [num_embeddings, embedding_dim]
    pub fn from_weight(weight: &MxArray) -> Result<Self> {
        let shape = weight.shape()?;
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "Embedding weight must be 2D, got shape {:?}",
                shape.as_ref()
            )));
        }

        Ok(Self {
            weight: weight.clone(),
            num_embeddings: shape[0] as u32,
            embedding_dim: shape[1] as u32,
            is_quantized_flag: false,
            quantized_packed: None,
            sharded: None,
            gguf_q8_0_mmap: None,
            hadamard: None,
            #[cfg(test)]
            packed_full_dequant_calls: Arc::new(AtomicUsize::new(0)),
        })
    }
}

/// Gather embedding rows across a row-sharded table, byte-identical to
/// `take(full_table, indices, axis=0)`.
///
/// `indices` are assumed already in range `[0, vocab)` (the gemma4 PLE path
/// pre-masks OOV ids to 0). For each token id `t`, exactly one shard `s*`
/// satisfies `base_s <= t < base_s + rows_s`, and `shards[s*][t - base_s]` is
/// the same bytes as row `t` of the full table (shards are a pure axis-0
/// partition). The reconstruction uses only `take` and `where_` — both pure
/// data movement, no arithmetic on the bf16 values — so the result is bitwise
/// identical to the unsharded gather. Per-shard index clamping only keeps each
/// `take` in-bounds; out-of-shard candidates are discarded by the mask.
///
/// Bit-exactness caveat: Metal's `where_` (select) flushes bf16 denormals
/// (~1e-38) to zero, so a denormal weight reads back as 0 here while a dense
/// `take` preserves it. This is numerically negligible and irrelevant for real
/// weights (trained tables hold no denormals, and the PLE forward's immediate
/// `* sqrt(ple_dim)` would flush them anyway); normals, ±0, NaN and ±Inf are
/// preserved exactly. Paged and flat both gather through here, so the behavior
/// is identical across cache backends.
fn forward_sharded(sh: &ShardedEmbedding, indices: &MxArray) -> Result<MxArray> {
    let stride = sh.rows_per_shard;

    // Mask broadcast shape: indices.shape ++ [1], so a per-token bool selects
    // across the trailing embedding-dim axis of the gathered rows.
    let mut mask_shape: Vec<i64> = indices.shape()?.as_ref().to_vec();
    mask_shape.push(1);

    // Seed with shard 0 (base 0). Ids beyond shard 0 read a clamped (wrong) row
    // here, but every such id is overwritten by its own shard's `where_` below.
    let rows0 = sh.shards[0].shape_at(0)?;
    let max0 = MxArray::scalar_int((rows0 - 1) as i32)?;
    let local0 = indices.minimum(&max0)?;
    let mut result = sh.shards[0].take(&local0, 0)?;

    let zero = MxArray::scalar_int(0)?;
    for (s, shard) in sh.shards.iter().enumerate().skip(1) {
        let base = (s as i64) * stride;
        let rows_s = shard.shape_at(0)?;

        let base_arr = MxArray::scalar_int(base as i32)?;
        let hi_arr = MxArray::scalar_int((base + rows_s) as i32)?;
        let in_shard = indices
            .greater_equal(&base_arr)?
            .logical_and(&indices.less(&hi_arr)?)?
            .reshape(&mask_shape)?;

        let neg_base = MxArray::scalar_int(-(base as i32))?;
        let max_local = MxArray::scalar_int((rows_s - 1) as i32)?;
        let local = indices
            .add(&neg_base)?
            .maximum(&zero)?
            .minimum(&max_local)?;
        let cand = shard.take(&local, 0)?;

        result = in_shard.where_(&cand, &result)?;
    }
    Ok(result)
}

/// Dequantize a tensor using MLX's dequantize op, threading the quant `mode`.
fn dequantize(
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<MxArray> {
    let biases_ptr = biases.map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
    let mode_owned;
    let mode_ptr = match mode {
        "affine" => c"affine".as_ptr(),
        "nvfp4" => c"nvfp4".as_ptr(),
        "mxfp4" => c"mxfp4".as_ptr(),
        "mxfp8" => c"mxfp8".as_ptr(),
        _ => {
            mode_owned = std::ffi::CString::new(mode)
                .map_err(|_| Error::from_reason("Invalid embedding dequantize mode string"))?;
            mode_owned.as_ptr()
        }
    };
    let handle = unsafe {
        sys::mlx_dequantize(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases_ptr,
            group_size,
            bits,
            -1, // Use input dtype (bf16 from scales)
            mode_ptr,
        )
    };
    MxArray::from_handle(handle, "dequantize_embedding")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Affine-quantize a 2D bf16 weight via `mlx_quantize`, returning
    /// `(packed_weight, scales, biases)`.
    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        assert!(!out_b.is_null(), "affine quantize must return biases");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    /// MXFP8-quantize a 2D bf16 weight, returning `(packed_weight, scales)`
    /// (mxfp8 has no biases).
    fn quantize_mxfp8(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                32, // mxfp8 group_size
                8,  // mxfp8 bits
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp8 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    fn to_f32_vec(a: &MxArray) -> Vec<f32> {
        a.astype(DType::Float32)
            .expect("astype f32")
            .to_float32()
            .expect("to_float32")
            .to_vec()
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "length mismatch");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// PACKED affine embedding: `forward(indices)` (gather-then-dequant) must
    /// equal dequantize-full-table-THEN-gather within quant tolerance.
    #[test]
    fn packed_affine_forward_matches_dequant_full_then_gather() {
        let vocab = 8i64;
        let hidden = 64i64; // one affine group of 64
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
            .expect("load packed affine");
        assert!(emb.is_packed_quantized());

        let idx = MxArray::from_int32(&[0, 3, 7, 1], &[4]).expect("idx");

        // gather-then-dequant (our forward)
        let got = emb.forward(&idx).expect("forward");
        assert_eq!(
            emb.packed_full_dequant_calls(),
            0,
            "packed forward must not request a full-table dequantization"
        );
        // dequant-full-table-then-gather (reference)
        let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
        let ref_rows = full.take(&idx, 0).expect("gather ref");

        let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_rows));
        assert!(
            max_err < 1e-3,
            "packed affine forward must match dequant-then-gather: max_err={max_err}"
        );
    }

    /// Gemma4 untied `embed_tokens` footprint optimization: loading the quantized
    /// table via `load_quantized_packed` (gather-then-dequant, ~168 MiB packed)
    /// instead of the legacy dense `load_quantized` (dequant-whole-table-then-
    /// gather, ~1.34 GiB bf16) must be BYTE-IDENTICAL at the lookup — at gemma4's
    /// 2-bit affine `embed_tokens` shape class. Unlike
    /// `packed_affine_forward_matches_dequant_full_then_gather` (max_err < 1e-3),
    /// this asserts EXACT equality: affine dequant is per-element with no
    /// cross-row reduction, so gather-then-dequant equals dequant-then-gather
    /// bit-for-bit. Guards the `persistence.rs` untied embed_tokens packed-load
    /// change.
    #[test]
    fn packed_affine_2bit_lookup_byte_identical_to_legacy_dense() {
        let vocab = 16i64;
        let hidden = 64i64; // one affine group of 64 at 2-bit (gemma4 embed_tokens class)
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 2);

        let idx = MxArray::from_int32(&[0, 5, 15, 3, 8], &[5]).expect("idx");

        // Legacy dense path: load_quantized dequantizes the whole table, then forward gathers.
        let mut emb_dense = Embedding::new(vocab as u32, hidden as u32).expect("new dense");
        emb_dense
            .load_quantized(&qw, &qs, Some(&qb), 64, 2, "affine")
            .expect("load dense");
        let out_dense = emb_dense.forward(&idx).expect("forward dense");

        // Packed path: load_quantized_packed keeps it packed; forward gathers rows then dequantizes.
        let mut emb_packed = Embedding::new(vocab as u32, hidden as u32).expect("new packed");
        emb_packed
            .load_quantized_packed(&qw, &qs, Some(&qb), 64, 2, "affine")
            .expect("load packed");
        assert!(emb_packed.is_packed_quantized());
        let out_packed = emb_packed.forward(&idx).expect("forward packed");

        let a = to_f32_vec(&out_dense);
        let b = to_f32_vec(&out_packed);
        assert_eq!(a.len(), b.len(), "lookup shape mismatch");
        let max_err = max_abs_err(&a, &b);
        assert_eq!(
            max_err, 0.0,
            "packed 2-bit affine lookup must be byte-identical to legacy dense: max_err={max_err}"
        );
    }

    /// PACKED embedding must NOT keep the full `[vocab, hidden]` dense table from
    /// `new()` resident: `load_quantized_packed` replaces `self.weight` with a
    /// tiny placeholder, and `get_weight()` dequantizes the FULL table on demand
    /// from the packed backend — returning correct `[vocab, hidden]` data, never
    /// the placeholder or the stale random init. (Regression for the Codex [high]
    /// finding: the packed path previously left the full random table installed.)
    #[test]
    fn packed_get_weight_dequantizes_not_placeholder() {
        let vocab = 8i64;
        let hidden = 64i64; // one affine group of 64
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
            .expect("load packed affine");
        assert!(emb.is_packed_quantized());

        // The on-disk placeholder is tiny — the full dense table is NOT resident.
        assert_eq!(
            emb.weight.shape().expect("placeholder shape").as_ref(),
            &[1, 1],
            "packed load must replace self.weight with a [1,1] placeholder"
        );

        // get_weight() must return the CORRECT full table (shape + values), via
        // on-demand dequant — NOT the [1,1] placeholder, NOT stale random init.
        let got = emb.get_weight();
        assert_eq!(
            emb.packed_full_dequant_calls(),
            1,
            "the tripwire must observe an explicit packed get_weight() call"
        );
        assert_eq!(
            got.shape().expect("get_weight shape").as_ref(),
            &[vocab, hidden],
            "packed get_weight() must return the full [vocab, hidden] table"
        );
        let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
        let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&full));
        assert!(
            max_err < 1e-6,
            "packed get_weight() must equal the on-demand dequantized table: max_err={max_err}"
        );
    }

    /// PACKED mxfp8 embedding: same gather-then-dequant equivalence (mode-aware,
    /// no biases).
    #[test]
    fn packed_mxfp8_forward_matches_dequant_full_then_gather() {
        let vocab = 8i64;
        let hidden = 64i64; // two mxfp8 groups of 32
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.03).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs) = quantize_mxfp8(&dense);

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&qw, &qs, None, 32, 8, "mxfp8")
            .expect("load packed mxfp8");

        let idx = MxArray::from_int32(&[2, 5, 0], &[3]).expect("idx");
        let got = emb.forward(&idx).expect("forward");
        let full = dequantize(&qw, &qs, None, 32, 8, "mxfp8").expect("dequant full");
        let ref_rows = full.take(&idx, 0).expect("gather ref");

        let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_rows));
        assert!(
            max_err < 1e-3,
            "packed mxfp8 forward must match dequant-then-gather: max_err={max_err}"
        );
    }

    /// PACKED q4k/q6k/q2k/iq2xxs/iq1m embeddings (the GGUF K-quant import path): a repacked
    /// `token_embd` group loaded via `load_quantized_packed` must
    /// gather-then-dequant in `forward` and quantized-matmul in `as_linear`,
    /// both returning finite values that match a reference `mlx_dequantize` in
    /// the corresponding K-quant mode. Regression guard for this branch: the embedding
    /// consumers used to hardcode "affine", which cannot decode a K-quant group
    /// (its integer `.scales` fail affine's floating-scale check), so a K-quant
    /// embedding could not load end-to-end. Q4_K is the exact UD-Q4_K_XL input
    /// embedding format; Q6_K covers the tied-head-capable symmetric layout;
    /// IQ2_XXS, IQ1_M and IQ3_S cover the grid formats (the Unsloth UD-IQ*
    /// mixes' `token_embd`), whose `.weight` is native grid-index words
    /// (IQ3_S: three words per unit, the third its sign bits).
    /// Q2_K is the 2-bit mix's `token_embd` candidate (two 16-value groups per
    /// 32-code unit, (sc, m) nibble pairs). All groups are built through the
    /// production repacker from synthetic ggml super-block bytes, so the whole
    /// import→decode chain is exercised.
    #[test]
    fn packed_q4k_q6k_q2k_and_grid_forward_and_as_linear_match_reference_dequant() {
        use crate::utils::gguf_kquant::{KQuantFormat, KQuantScales, QK_K, repack_kquant};

        let vocab = 6i64;
        let hidden = 256i64; // one K-quant super-block per row
        let k = hidden as usize;
        let rows = vocab as usize;
        for (fmt, group_size, bits) in [
            (KQuantFormat::Q4K, 32, 4),
            (KQuantFormat::Q6K, 16, 6),
            (KQuantFormat::Q2K, 16, 2),
            (KQuantFormat::IQ2XXS, 32, 1),
            (KQuantFormat::IQ1M, 32, 1),
            (KQuantFormat::IQ3S, 32, 3),
        ] {
            let mode = fmt.mlx_mode();
            let block_bytes = fmt.block_bytes();
            let sb_per_row = k / QK_K;

            // A fixed-seed LCG fills the code planes and sub-scales. Force
            // each floating super-block scale to a small finite value: Q4_K
            // stores `(d,dmin)` at bytes 0..4, Q6_K stores `d` at 208 and
            // Q2_K `(d,dmin)` at 80..84.
            let mut blocks: Vec<u8> = {
                let mut state = 0xC0FFEEu64 ^ fmt.gguf_type() as u64;
                (0..rows * sb_per_row * block_bytes)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (state >> 33) as u8
                    })
                    .collect()
            };
            for sb in 0..(rows * sb_per_row) {
                let base = sb * block_bytes;
                match fmt {
                    KQuantFormat::Q4K => {
                        blocks[base] = 0x00;
                        blocks[base + 1] = 0x34; // d = f16 0.25
                        blocks[base + 2] = 0x00;
                        blocks[base + 3] = 0x30; // dmin = f16 0.125
                    }
                    KQuantFormat::Q6K => {
                        blocks[base + 208] = 0x00;
                        blocks[base + 209] = 0x34; // d = f16 0.25
                    }
                    KQuantFormat::Q2K => {
                        blocks[base + 80] = 0x00;
                        blocks[base + 81] = 0x34; // d = f16 0.25
                        blocks[base + 82] = 0x00;
                        blocks[base + 83] = 0x30; // dmin = f16 0.125
                    }
                    KQuantFormat::IQ2XXS | KQuantFormat::IQ3S => {
                        blocks[base] = 0x00;
                        blocks[base + 1] = 0x34; // d = f16 0.25
                    }
                    KQuantFormat::IQ1M => {
                        // d = f16 0.25 (0x3400) spread over the top nibbles
                        // of the four scale halfwords at 48..56.
                        for i in 0..4 {
                            let at = base + 48 + 2 * i;
                            let sc = u16::from_le_bytes([blocks[at], blocks[at + 1]]) & 0x0FFF;
                            let sc = sc | (((0x3400u16 >> (4 * i)) & 0xF) << 12);
                            blocks[at..at + 2].copy_from_slice(&sc.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let arrays = repack_kquant(fmt, &blocks, rows, k)
                .unwrap_or_else(|err| panic!("repack {mode}: {err}"));
            let weight = MxArray::from_uint32(&arrays.weight, &[vocab, fmt.weight_cols(k) as i64])
                .expect("weight");
            let scales = match &arrays.scales {
                KQuantScales::Signed(v) => {
                    MxArray::from_int8(v, &[vocab, fmt.scales_cols(k) as i64])
                }
                KQuantScales::Unsigned(v) => {
                    MxArray::from_uint8(v, &[vocab, fmt.scales_cols(k) as i64])
                }
            }
            .expect("scales");
            let biases = MxArray::from_float16(&arrays.biases, &[vocab, fmt.biases_cols(k) as i64])
                .expect("biases");

            let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
            emb.load_quantized_packed(&weight, &scales, Some(&biases), group_size, bits, mode)
                .unwrap_or_else(|err| panic!("load packed {mode}: {err}"));
            assert!(emb.is_packed_quantized());

            // Reference: dequantize the full table once in the same mode.
            let full = dequantize(&weight, &scales, Some(&biases), group_size, bits, mode)
                .unwrap_or_else(|err| panic!("dequant full {mode}: {err}"));

            // K-quant dequant is row-independent, so gather-then-dequant must
            // equal dequant-then-gather bit-for-bit.
            let idx = MxArray::from_int32(&[0, 3, 5, 1], &[4]).expect("idx");
            let got = emb
                .forward(&idx)
                .unwrap_or_else(|err| panic!("forward {mode}: {err}"));
            let got_v = to_f32_vec(&got);
            assert!(
                got_v.iter().all(|v| v.is_finite()),
                "{mode} forward produced non-finite values"
            );
            let ref_rows = full.take(&idx, 0).expect("gather ref");
            let max_err = max_abs_err(&got_v, &to_f32_vec(&ref_rows));
            assert_eq!(
                max_err, 0.0,
                "packed {mode} gather-dequant must equal dequant-then-gather: max_err={max_err}"
            );

            // Also exercise the tied-head path. The exact target is untied,
            // but this proves that keeping Q4_K packed does not strand a tied
            // checkpoint on an unsupported backend.
            let xdata: Vec<f32> = (0..(2 * hidden))
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            let x = MxArray::from_float32(&xdata, &[2, hidden])
                .expect("x")
                .astype(DType::BFloat16)
                .expect("x bf16");
            let logits = emb
                .as_linear(&x)
                .unwrap_or_else(|err| panic!("as_linear {mode}: {err}"));
            let logits_v = to_f32_vec(&logits);
            assert_eq!(logits_v.len(), (2 * vocab) as usize, "logits shape");
            assert!(
                logits_v.iter().all(|v| v.is_finite()),
                "{mode} as_linear produced non-finite values"
            );

            // The reference side is a bf16 GEMM, so skip only on hosts whose
            // half-GEMM canary is broken. Use a relative tolerance because the
            // dense table is rounded to bf16 before the K=256 matmul.
            if !crate::test_support::half_gemm_untrustworthy() {
                let full_t = full.transpose(Some(&[1, 0])).expect("transpose");
                let ref_logits = x.matmul(&full_t).expect("ref matmul");
                let ref_v = to_f32_vec(&ref_logits);
                let scale = ref_v.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
                let lmax = max_abs_err(&logits_v, &ref_v);
                assert!(
                    lmax <= 5e-2 * scale,
                    "packed {mode} as_linear must match x @ dequant(table)^T within bf16 \
                     GEMM tolerance: max_err={lmax}, ref_scale={scale}"
                );
            }
        }
    }

    /// PACKED affine embedding: `as_linear(x)` must match `x @ dequant(table)^T`
    /// within quantized_matmul tolerance (the tied-head path).
    ///
    /// Skips on hosts whose half-precision GEMM fails the
    /// `test_support::half_gemm_untrustworthy` canary: the REFERENCE side of
    /// this parity — `x @ dequant(table)^T`, a bf16 `[2,64] @ [64,8]` GEMM
    /// with K=64 — is exactly the NAX unaligned-K garbage class on gen>=17
    /// GPUs. Probed against a host-f64 truth built from the dequantized
    /// table and bf16-rounded x: the bf16 GEMM reference errs 0.0825 (the
    /// entire observed test failure of max_err=0.08248; truth max |logit| is
    /// only 0.024) while `as_linear`'s quantized_matmul errs 1.6e-4. The
    /// packed as_linear path under test is CORRECT here — the oracle it is
    /// compared against is the broken side — so skipping is honest and the
    /// tied-head guarantee is unaffected.
    #[test]
    fn packed_affine_as_linear_matches_dense_matmul() {
        if crate::test_support::half_gemm_untrustworthy() {
            eprintln!(
                "skipping packed_affine_as_linear_matches_dense_matmul: \
                 half-precision GEMM fails the K=64/N=64 canary on this host \
                 (vendored-MLX NAX unaligned-K bug); the bf16 dense-matmul \
                 REFERENCE side of this parity is garbage here while \
                 as_linear itself matches a host-f64 truth to 1.6e-4"
            );
            return;
        }
        let vocab = 8i64;
        let hidden = 64i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
            .expect("load packed affine");

        // x: [batch=2, hidden]
        let xdata: Vec<f32> = (0..(2 * hidden))
            .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
            .collect();
        let x = MxArray::from_float32(&xdata, &[2, hidden])
            .expect("x")
            .astype(DType::BFloat16)
            .expect("x bf16");

        let got = emb.as_linear(&x).expect("as_linear"); // [2, vocab]
        assert_eq!(
            emb.packed_full_dequant_calls(),
            0,
            "packed tied-head projection must not request a full-table dequantization"
        );
        // Reference: x @ dequant(table)^T
        let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
        let full_t = full.transpose(Some(&[1, 0])).expect("transpose");
        let ref_logits = x.matmul(&full_t).expect("ref matmul");

        let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_logits));
        // quantized_matmul vs dense-dequant matmul differ only by kernel
        // rounding; a loose ceiling still catches a wrong transpose/mode.
        assert!(
            max_err < 5e-2,
            "packed affine as_linear must match x @ dequant(table)^T: max_err={max_err}"
        );
    }

    /// DENSE embedding: `as_linear(x)` must EQUAL `x @ get_weight()^T` exactly
    /// (same op graph). This is the tied-head equivalence the lfm2 logits path
    /// relies on whenever the embedding is plain bf16.
    #[test]
    fn dense_as_linear_equals_get_weight_matmul() {
        let vocab = 8i64;
        let hidden = 16i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let table = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("table")
            .astype(DType::BFloat16)
            .expect("bf16");

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_weight(&table).expect("load dense");
        assert!(!emb.is_packed_quantized());

        let xdata: Vec<f32> = (0..(3 * hidden))
            .map(|i| ((i % 4) as f32 - 1.5) * 0.2)
            .collect();
        let x = MxArray::from_float32(&xdata, &[3, hidden])
            .expect("x")
            .astype(DType::BFloat16)
            .expect("x bf16");

        let got = emb.as_linear(&x).expect("as_linear");
        // Previous tied-head computation: x @ get_weight()^T.
        let w = emb.get_weight();
        let w_t = w.transpose(Some(&[1, 0])).expect("transpose");
        let prev = x.matmul(&w_t).expect("prev matmul");

        let got_v = to_f32_vec(&got);
        let prev_v = to_f32_vec(&prev);
        assert_eq!(
            got_v, prev_v,
            "dense as_linear must EQUAL x @ get_weight()^T"
        );
    }

    /// Sharded gather must be BYTE-IDENTICAL to a dense `take(weight, ids, 0)`,
    /// including for special bf16 bit patterns (NaN / ±0 / ±Inf) that any
    /// value-domain op (e.g. a mask-multiply-sum) would perturb. Stresses shard
    /// boundaries, repeats, out-of-order ids, and a short final shard.
    ///
    /// bf16 denormals are intentionally excluded: Metal's `where_` flushes them
    /// to zero (see `forward_sharded`), they don't occur in real weights, and
    /// the PLE forward's `* sqrt(ple_dim)` would flush them anyway.
    #[test]
    fn sharded_forward_matches_dense_take_byte_identical() {
        const V: usize = 7;
        const C: usize = 3;
        // Row-major [V, C] bf16 bit patterns; rows 3 and 5 carry NaN/±Inf/-0 so
        // a bitwise mistake (e.g. mask-multiply-sum) would show up.
        let w: Vec<u16> = vec![
            0x3f00, 0x3f80, 0x4000, // row 0: 0.5, 1.0, 2.0
            0x4040, 0x40a0, 0xc080, // row 1
            0x4110, 0x4150, 0x4190, // row 2
            0x7fc0, 0x7f80, 0xff80, // row 3: NaN, +Inf, -Inf
            0x41f0, 0x4210, 0x4230, // row 4
            0x8000, 0x3e80, 0xbf80, // row 5: -0, 0.25, -1.0
            0x4310, 0x4330, 0x4350, // row 6
        ];
        let full = MxArray::from_bfloat16(&w, &[V as i64, C as i64]).expect("full");

        // Shard along axis 0 with stride 2: rows [0,1] [2,3] [4,5] [6].
        let rows_per_shard = 2usize;
        let mut shards = Vec::new();
        let mut base = 0usize;
        while base < V {
            let rows_s = (V - base).min(rows_per_shard);
            let slice = &w[base * C..(base + rows_s) * C];
            shards.push(MxArray::from_bfloat16(slice, &[rows_s as i64, C as i64]).expect("shard"));
            base += rows_s;
        }
        assert_eq!(shards.len(), 4, "expected 4 shards (last short)");

        let mut emb = Embedding::new(V as u32, C as u32).expect("emb");
        emb.set_sharded(shards, rows_per_shard as i64)
            .expect("set_sharded");

        // Cover every shard, both boundary rows of each, repeats, reverse order,
        // and the special-pattern rows 3 and 5.
        let ids_i32: Vec<i32> = vec![0, 6, 3, 5, 2, 1, 4, 6, 0, 3, 5];
        let ids = MxArray::from_int32(&ids_i32, &[ids_i32.len() as i64]).expect("ids");

        let dense = full.take(&ids, 0).expect("dense take");
        let got = emb.forward(&ids).expect("sharded forward");

        let dense_u16 = dense.to_uint16_native().expect("dense bytes");
        let got_u16 = got.to_uint16_native().expect("sharded bytes");
        assert_eq!(
            got_u16, dense_u16,
            "sharded gather must be byte-identical to dense take"
        );
    }

    /// `set_sharded` must reject shards that don't reconstruct the configured
    /// `[num_embeddings, embedding_dim]` table — the dense `load_weight` shape
    /// check is skipped on the sharded path, so a drifted checkpoint would
    /// otherwise install silently and gather wrong rows.
    #[test]
    fn set_sharded_rejects_shape_mismatch() {
        let z =
            |rows: i64, cols: i64| MxArray::zeros(&[rows, cols], Some(DType::BFloat16)).expect("z");

        // Row count short of num_embeddings (2 + 2 = 4, expected 7).
        let mut emb = Embedding::new(7, 3).expect("emb");
        let err = emb.set_sharded(vec![z(2, 3), z(2, 3)], 2).unwrap_err();
        assert!(
            err.reason.contains("rows sum to 4"),
            "row-coverage mismatch must error, got: {}",
            err.reason
        );

        // Wrong column width (4 != embedding_dim 3).
        let mut emb = Embedding::new(4, 3).expect("emb");
        let err = emb.set_sharded(vec![z(2, 4), z(2, 4)], 2).unwrap_err();
        assert!(
            err.reason.contains("columns, expected 3"),
            "column mismatch must error, got: {}",
            err.reason
        );

        // Non-final shard not equal to the stride breaks the base-row math.
        let mut emb = Embedding::new(5, 3).expect("emb");
        let err = emb.set_sharded(vec![z(3, 3), z(2, 3)], 2).unwrap_err();
        assert!(
            err.reason.contains("non-final shard 0 has 3 rows"),
            "non-final stride mismatch must error, got: {}",
            err.reason
        );

        // The well-formed [2,2,1] partition of 5 rows still passes.
        let mut emb = Embedding::new(5, 3).expect("emb");
        emb.set_sharded(vec![z(2, 3), z(2, 3), z(1, 3)], 2)
            .expect("well-formed shards must install");
    }

    #[test]
    fn resident_weight_arrays_never_dequantizes_packed_embeddings() {
        let vocab = 8i64;
        let hidden = 64i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
        let dense = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
            .expect("load packed affine");

        let arrays = emb.resident_weight_arrays();
        assert_eq!(
            arrays.len(),
            3,
            "packed affine returns weight+scales+biases"
        );
        assert_eq!(
            emb.packed_full_dequant_calls(),
            0,
            "resident_weight_arrays must never call get_weight() or trigger full dequant"
        );

        let mut dense_emb = Embedding::new(vocab as u32, hidden as u32).expect("new dense");
        dense_emb.load_weight(&dense).expect("load dense");
        assert_eq!(dense_emb.resident_weight_arrays().len(), 1);
    }

    /// PACKED symmetric Q8_0 embedding (`mode = "affine"`, `bits = 8`,
    /// `group_size = 32`, `biases = None`, `scales: Float16`, XOR-0x80 packed
    /// signed int8 bytes in `Uint32`, `output_dtype = BFloat16`):
    /// - `forward(indices)` returns `BFloat16` matching the exact dense BF16
    ///   reference `((q_u8 - 128) * scale_f16) as bf16` without full dequant.
    /// - `as_linear(x)` returns `BFloat16` matching `x @ ref_dense^T` across:
    ///   - 2D small-row `[2, 128]` (CUDA `mlx_affine_q8_few_cuda`)
    ///   - 2D prefill `[40, 128]` (CUDA `mlx_qwen4_q8_prefill_cuda` / Metal NAX
    ///     `mlx_inkling2_q8_sym_matmul_bf16`)
    ///   - 3D `[2, 20, 128]` (3D shape preservation & Metal NAX 2D flattening)
    /// - `get_weight()` returns `BFloat16` matching the full dense reference.
    #[test]
    fn packed_symmetric_q8_forward_as_linear_and_get_weight_match_reference() {
        let vocab = 96i64;
        let hidden = 128i64;
        let group_size = 32usize;
        let groups_per_row = (hidden as usize) / group_size;
        let words_per_row = (hidden as usize) / 4;

        let mut rng = 0x51A7_E801_9E37_79B9u64;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let mut scales_u16 = Vec::with_capacity((vocab as usize) * groups_per_row);
        let mut scales_f32 = Vec::with_capacity((vocab as usize) * groups_per_row);
        for g in 0..(vocab as usize * groups_per_row) {
            let u01 = (next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
            // Include small scales (~1e-4, including f16 subnormals on row 0) where
            // intermediate FP16 dequantization would lose precision before BF16 cast.
            let raw_scale = if g == 0 {
                1.5e-5
            } else if g % 5 == 0 {
                1e-4 + u01 * 5e-4
            } else {
                0.004 + u01 * 0.016
            };
            let f16_val = half::f16::from_f32(raw_scale);
            scales_u16.push(f16_val.to_bits());
            scales_f32.push(f16_val.to_f32());
        }

        let mut packed_w = Vec::with_capacity((vocab as usize) * words_per_row);
        let mut ref_dense_f32 = Vec::with_capacity((vocab * hidden) as usize);
        for r in 0..(vocab as usize) {
            for w in 0..words_per_row {
                let raw_bytes = next_u32().to_le_bytes();
                let mut packed_bytes = [0u8; 4];
                for (lane, (&raw_b, dst)) in
                    raw_bytes.iter().zip(packed_bytes.iter_mut()).enumerate()
                {
                    let q_i8 = raw_b as i8;
                    let q_u8 = (q_i8 as u8) ^ 0x80;
                    *dst = q_u8;
                    let col = w * 4 + lane;
                    let scale = scales_f32[r * groups_per_row + col / group_size];
                    ref_dense_f32.push((i32::from(q_u8) - 128) as f32 * scale);
                }
                packed_w.push(u32::from_le_bytes(packed_bytes));
            }
        }

        let weight =
            MxArray::from_uint32(&packed_w, &[vocab, words_per_row as i64]).expect("weight");
        let scales =
            MxArray::from_float16(&scales_u16, &[vocab, groups_per_row as i64]).expect("scales");
        let ref_dense = MxArray::from_float32(&ref_dense_f32, &[vocab, hidden])
            .expect("ref_dense f32")
            .astype(DType::BFloat16)
            .expect("ref_dense bf16");

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&weight, &scales, None, 32, 8, "affine")
            .expect("load packed sym q8");
        emb.set_packed_output_dtype(DType::BFloat16);
        assert!(emb.is_packed_quantized());

        // 1. forward(&indices): gather-then-dequant must return BF16 and match dense lookup.
        let idx = MxArray::from_int32(&[0, 17, 45, 95, 3, 64], &[6]).expect("idx");
        let got_fwd = emb.forward(&idx).expect("forward");
        assert_eq!(
            got_fwd.dtype().expect("forward dtype"),
            DType::BFloat16,
            "symmetric Q8_0 forward must output BFloat16"
        );
        assert_eq!(
            got_fwd.shape().expect("forward shape").as_ref(),
            &[6, hidden]
        );
        assert_eq!(
            emb.packed_full_dequant_calls(),
            0,
            "packed forward must not trigger full-table dequantization"
        );
        let ref_rows = ref_dense.take(&idx, 0).expect("ref take");
        let got_fwd_v = to_f32_vec(&got_fwd);
        let ref_rows_v = to_f32_vec(&ref_rows);
        assert!(
            got_fwd_v.iter().all(|v| v.is_finite()),
            "symmetric Q8_0 forward produced non-finite values"
        );
        let got_fwd_bits: Vec<u32> = got_fwd_v.iter().map(|v| v.to_bits()).collect();
        let ref_rows_bits: Vec<u32> = ref_rows_v.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_fwd_bits, ref_rows_bits,
            "symmetric Q8_0 forward must be bit-exact with FP32 (q_u8 - 128) * scale -> BF16"
        );

        // 2. as_linear(&x): verify 2D small-row, 2D prefill, and 3D prefill against x @ ref_dense^T.
        // Compute the reference matmul in FP32 so parity runs cleanly even on hosts where
        // half-precision GEMM fails the K=128 NAX canary.
        let ref_dense_t_f32 = ref_dense
            .astype(DType::Float32)
            .expect("ref_dense f32")
            .transpose(Some(&[1, 0]))
            .expect("ref_dense transpose");
        for (label, x_shape, out_shape) in [
            ("2d_small_row", &[2i64, hidden][..], &[2i64, vocab][..]),
            ("2d_prefill", &[40i64, hidden][..], &[40i64, vocab][..]),
            (
                "3d_prefill",
                &[2i64, 20, hidden][..],
                &[2i64, 20, vocab][..],
            ),
        ] {
            let x_elems = x_shape.iter().copied().product::<i64>() as usize;
            let x_data: Vec<f32> = (0..x_elems)
                .map(|_| {
                    let u01 = (next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
                    u01 * 0.5 - 0.2 // non-zero mean to catch a missing -128 offset
                })
                .collect();
            let x = MxArray::from_float32(&x_data, x_shape)
                .expect("x f32")
                .astype(DType::BFloat16)
                .expect("x bf16");

            let got = emb
                .as_linear(&x)
                .unwrap_or_else(|err| panic!("as_linear {label}: {err}"));
            assert_eq!(
                got.dtype().expect("as_linear dtype"),
                DType::BFloat16,
                "symmetric Q8_0 as_linear {label} must output BFloat16"
            );
            assert_eq!(
                got.shape().expect("as_linear shape").as_ref(),
                out_shape,
                "symmetric Q8_0 as_linear {label} shape mismatch"
            );
            assert_eq!(
                emb.packed_full_dequant_calls(),
                0,
                "packed as_linear {label} must not trigger full-table dequantization"
            );

            let ref_logits = x
                .astype(DType::Float32)
                .expect("x f32")
                .matmul(&ref_dense_t_f32)
                .expect("ref matmul");
            let got_v = to_f32_vec(&got);
            let ref_v = to_f32_vec(&ref_logits);
            assert!(
                got_v.iter().all(|v| v.is_finite()),
                "symmetric Q8_0 as_linear {label} produced non-finite values"
            );
            let scale = crate::test_support::max_abs(&ref_v).max(1.0);
            let lmax = max_abs_err(&got_v, &ref_v);
            assert!(
                lmax <= 5e-2 * scale,
                "symmetric Q8_0 as_linear {label} mismatch: max_err={lmax}, ref_scale={scale}"
            );
        }

        // 3. get_weight(): on-demand full dequant must return BF16 and match dense reference.
        let got_w = emb.get_weight();
        assert_eq!(
            emb.packed_full_dequant_calls(),
            1,
            "get_weight() must record one on-demand full dequant call"
        );
        assert_eq!(
            got_w.dtype().expect("get_weight dtype"),
            DType::BFloat16,
            "symmetric Q8_0 get_weight() must output BFloat16"
        );
        assert_eq!(
            got_w.shape().expect("get_weight shape").as_ref(),
            &[vocab, hidden],
            "symmetric Q8_0 get_weight() shape mismatch"
        );
        let got_w_v = to_f32_vec(&got_w);
        let ref_w_v = to_f32_vec(&ref_dense);
        assert!(
            got_w_v.iter().all(|v| v.is_finite()),
            "symmetric Q8_0 get_weight() produced non-finite values"
        );
        let got_w_bits: Vec<u32> = got_w_v.iter().map(|v| v.to_bits()).collect();
        let ref_w_bits: Vec<u32> = ref_w_v.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_w_bits, ref_w_bits,
            "symmetric Q8_0 get_weight() must be bit-exact with FP32 (q_u8 - 128) * scale -> BF16"
        );

        // 4. Large-scale FP16 fallback regression: scale=1024.0 overflows `-128 * scale`
        //    in FP16 (-131072 -> -inf), so the affine fallback must promote scales &
        //    derived bias to FP32 and stay finite (q_u8=129 => weight +1024.0).
        let big_w = MxArray::from_uint32(&[0x8181_8181u32; 8], &[1, 8]).expect("big_w");
        let big_s = MxArray::from_float16(&[half::f16::from_f32(1024.0).to_bits()], &[1, 1])
            .expect("big_s");
        let mut big_emb = Embedding::new(1, 32).expect("big_emb");
        big_emb
            .load_quantized_packed(&big_w, &big_s, None, 32, 8, "affine")
            .expect("load big sym q8");
        let mut x_one = vec![0.0f32; 32];
        x_one[0] = 1.0;
        let x_f32 = MxArray::from_float32(&x_one, &[1, 32]).expect("x_f32");
        let big_out = big_emb.as_linear(&x_f32).expect("big as_linear fallback");
        let big_val = to_f32_vec(&big_out)[0];
        assert!(
            big_val.is_finite() && (big_val - 1024.0).abs() < 1e-2,
            "large-scale symmetric Q8 fallback must stay finite (expected 1024.0, got {big_val})"
        );
    }
}
