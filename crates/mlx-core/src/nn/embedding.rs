use crate::array::{DType, MxArray};
use crate::quant::prism_hadamard::HadamardTransform;
use mlx_sys as sys;
use napi::bindgen_prelude::*;
#[cfg(any(test, feature = "test-hooks"))]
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
    /// Optional per-tensor scalar `[1]` F32 outer scale (e.g. ModelOpt NVFP4
    /// `weight_scale_2`), multiplied in FP32 after dequantize / matmul. `None`
    /// keeps the existing path 100% zero-overhead.
    outer_scale: Option<MxArray>,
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
    #[cfg(any(test, feature = "test-hooks"))]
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
            #[cfg(any(test, feature = "test-hooks"))]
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
            #[cfg(any(test, feature = "test-hooks"))]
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
                if let Some(ref outer) = q.outer_scale {
                    let orig_dt = g.dtype()?;
                    let g_f32 = if orig_dt == DType::Float32 {
                        g
                    } else {
                        g.astype(DType::Float32)?
                    };
                    let scaled = g_f32.mul(outer)?;
                    let target_dt = q.output_dtype.unwrap_or(orig_dt);
                    g = if target_dt == DType::Float32 {
                        scaled
                    } else {
                        scaled.astype(target_dt)?
                    };
                } else if let Some(target_dt) = q.output_dtype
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
            let input_dtype = x.dtype()?;
            let x_f32_owned;
            let x_qmm = if q.outer_scale.is_some() && input_dtype == DType::Float16 {
                x_f32_owned = x.astype(DType::Float32)?;
                &x_f32_owned
            } else {
                x
            };
            let handle = unsafe {
                sys::mlx_quantized_matmul(
                    x_qmm.as_raw_ptr(),
                    q.weight.as_raw_ptr(),
                    q.scales.as_raw_ptr(),
                    biases_ptr,
                    true, // transpose: logits = x @ weight^T
                    q.group_size,
                    q.bits,
                    mode_c.as_ptr(),
                )
            };
            let mut out = MxArray::from_handle(handle, "embedding_as_linear")?;
            if let Some(ref outer) = q.outer_scale {
                let out_f32 = if out.dtype()? == DType::Float32 {
                    out
                } else {
                    out.astype(DType::Float32)?
                };
                out = out_f32.mul(outer)?;
                if out.dtype()? != input_dtype {
                    out = out.astype(input_dtype)?;
                }
            }
            return Ok(out);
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
        #[cfg(any(test, feature = "test-hooks"))]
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
        #[cfg(any(test, feature = "test-hooks"))]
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn resident_weight_arrays(&self) -> Vec<MxArray> {
        self.resident_weight_arrays_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn resident_weight_arrays(&self) -> Vec<MxArray> {
        self.resident_weight_arrays_inner()
    }

    fn resident_weight_arrays_inner(&self) -> Vec<MxArray> {
        let mut arrays = Vec::new();
        if let Some(ref m) = self.gguf_q8_0_mmap {
            arrays.push(m.buf.clone());
        } else if let Some(ref q) = self.quantized_packed {
            arrays.push(q.weight.clone());
            arrays.push(q.scales.clone());
            if let Some(ref b) = q.biases {
                arrays.push(b.clone());
            }
            if let Some(ref os) = q.outer_scale {
                arrays.push(os.clone());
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
        #[cfg(any(test, feature = "test-hooks"))]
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
            outer_scale: None,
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
        #[cfg(any(test, feature = "test-hooks"))]
        self.packed_full_dequant_calls.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Set the target output dtype for a packed-quantized embedding (e.g. cast
    /// FP16-scale symmetric Q8_0 dequantized embeddings to BF16).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_packed_output_dtype(&mut self, dtype: DType) {
        self.set_packed_output_dtype_inner(dtype);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_packed_output_dtype(&mut self, dtype: DType) {
        self.set_packed_output_dtype_inner(dtype);
    }

    fn set_packed_output_dtype_inner(&mut self, dtype: DType) {
        if let Some(ref mut q) = self.quantized_packed {
            q.output_dtype = Some(dtype);
        }
    }

    /// Attach a per-tensor scalar outer scale (e.g. ModelOpt NVFP4
    /// `weight_scale_2`) to a packed-quantized embedding. Multiplies
    /// dequantized gathered rows (and `as_linear` outputs) in FP32 before
    /// casting to the target output dtype.
    pub fn with_outer_scale(mut self, outer_scale: MxArray) -> Result<Self> {
        self.set_outer_scale(outer_scale)?;
        Ok(self)
    }

    /// Set a per-tensor scalar outer scale on a packed-quantized embedding.
    pub fn set_outer_scale(&mut self, outer_scale: MxArray) -> Result<()> {
        let Some(ref mut q) = self.quantized_packed else {
            return Err(Error::from_reason(
                "Embedding::set_outer_scale requires a packed-quantized embedding backend",
            ));
        };
        let outer_f32 = if outer_scale.dtype()? == DType::Float32 {
            outer_scale
        } else {
            outer_scale.astype(DType::Float32)?
        };
        if outer_f32.size()? != 1 {
            return Err(Error::from_reason(format!(
                "Embedding outer_scale must be a scalar, got shape {:?}",
                outer_f32.shape()?.as_ref()
            )));
        }
        q.outer_scale = Some(outer_f32.reshape(&[1])?);
        Ok(())
    }

    /// Optional per-tensor scalar `[1]` F32 outer scale attached to a
    /// packed-quantized embedding.
    pub fn outer_scale(&self) -> Option<&MxArray> {
        self.quantized_packed
            .as_ref()
            .and_then(|q| q.outer_scale.as_ref())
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
        #[cfg(any(test, feature = "test-hooks"))]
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
            if let Some(ref mut os) = q.outer_scale {
                promoted += os.promote_cuda_device()?;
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
            #[cfg(any(test, feature = "test-hooks"))]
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
                if let Some(ref outer) = q.outer_scale {
                    let orig_dt = w.dtype()?;
                    let w_f32 = if orig_dt == DType::Float32 {
                        w
                    } else {
                        w.astype(DType::Float32)?
                    };
                    let scaled = w_f32.mul(outer)?;
                    let target_dt = q.output_dtype.unwrap_or(orig_dt);
                    w = if target_dt == DType::Float32 {
                        scaled
                    } else {
                        scaled.astype(target_dt)?
                    };
                } else if let Some(target_dt) = q.output_dtype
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
            if q.outer_scale.is_some() {
                return None;
            }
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
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn packed_full_dequant_calls(&self) -> usize {
        self.packed_full_dequant_calls.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_hadamard(&self) -> bool {
        self.hadamard.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn raw_weight_for_test(&self) -> &MxArray {
        &self.weight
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
                    outer_scale: q.outer_scale.clone(),
                }),
            sharded: self.sharded.clone(),
            gguf_q8_0_mmap: self.gguf_q8_0_mmap.clone(),
            hadamard: self.hadamard.clone(),
            #[cfg(any(test, feature = "test-hooks"))]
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
            #[cfg(any(test, feature = "test-hooks"))]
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn dequantize(
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<MxArray> {
    dequantize_inner(weight, scales, biases, group_size, bits, mode)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn dequantize(
    weight: &MxArray,
    scales: &MxArray,
    biases: Option<&MxArray>,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> Result<MxArray> {
    dequantize_inner(weight, scales, biases, group_size, bits, mode)
}

fn dequantize_inner(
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
