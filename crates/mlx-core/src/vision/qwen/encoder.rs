/// Qwen Vision Encoder
///
/// Assembles existing shared vision components (VisionAttention, VisionMLP,
/// VisionEncoderLayer, SpatialProjector, VisionRotaryEmbedding) into a full
/// vision encoder for Qwen VLMs.
///
/// Architecture: patch_embed → + pos_embed → 27 blocks with 2D RoPE → merger
use crate::array::MxArray;
use crate::vision::embeddings::PatchEmbedding;
use crate::vision::encoder::VisionEncoderLayer;
use crate::vision::projector::SpatialProjector;
use crate::vision::rope_vision::{
    VisionRotaryEmbedding, precompute_rotary_cos_sin, precompute_rotary_cos_sin_half,
};
use napi::bindgen_prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Minimum patch count before materializing and trimming the allocator cache
/// after every vision transformer block on unified-memory or >=24 GiB CUDA
/// GPUs. Typical images (e.g. Clairic `max_pixels = 1.6M` → at most 6,250
/// patches, 53.8 MB BF16 FC1) fuse cleanly into one lazy graph evaluated by
/// the caller, avoiding 27 GPU-CPU syncs and allocator pool trims per image.
const CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE: i64 = 32_768;
/// Lower per-layer materialization threshold for smaller (<24 GiB) discrete
/// CUDA GPUs to keep peak vision activation memory bounded.
const CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL: i64 = 8_192;
/// Device memory threshold (24 GiB) selecting the larger CUDA vision layer
/// barrier cutoff.
const CUDA_VISION_LARGE_MEM_BYTES: u64 = 24u64 * 1024 * 1024 * 1024;
/// Patch cutoff above which Metal vision encoder materializes and clears cache
/// after every block on >=32 GiB unified-memory Macs (defers per-layer barriers
/// for typical Qwen4 12×1,024 = 12,288 patch batches and Qwen3.5 turns).
const METAL_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE: i64 = 16_384;
/// Patch cutoff for 24–32 GiB Metal Macs.
const METAL_VISION_LAYER_BARRIER_MIN_PATCHES_MEDIUM: i64 = 8_192;
/// Patch cutoff for <24 GiB Metal Macs to keep peak activation memory bounded.
const METAL_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL: i64 = 4_096;
/// Device memory thresholds (32 GiB / 24 GiB) selecting the Metal vision layer
/// barrier cutoff.
const METAL_VISION_LARGE_MEM_BYTES: u64 = 32u64 * 1024 * 1024 * 1024;
const METAL_VISION_MEDIUM_MEM_BYTES: u64 = 24u64 * 1024 * 1024 * 1024;

/// Decide whether to materialize the vision residual stream and clear the
/// allocator cache after every vision transformer layer.
///
/// CPU-only hosts always materialize per layer. CUDA defers per-layer barriers
/// below a device memory-scaled patch threshold. Metal keeps per-layer
/// materialization enabled by default (preserving Clairic and non-BF16 callers'
/// upstream F32 precision and single-layer transient memory budgets) and defers
/// barriers when the caller opted into `metal_bf16_fast_path` (Qwen3.5 BF16 and
/// Qwen4 bounded microbatches).
#[cfg(not(feature = "test-hooks"))]
fn should_materialize_vision_per_layer(
    total_seq_len: i64,
    cuda_ops: bool,
    metal_ops: bool,
    metal_bf16_fast_path: bool,
    is_unified_memory: bool,
    total_device_bytes: u64,
) -> bool {
    should_materialize_vision_per_layer_impl(
        total_seq_len,
        cuda_ops,
        metal_ops,
        metal_bf16_fast_path,
        is_unified_memory,
        total_device_bytes,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn should_materialize_vision_per_layer(
    total_seq_len: i64,
    cuda_ops: bool,
    metal_ops: bool,
    metal_bf16_fast_path: bool,
    is_unified_memory: bool,
    total_device_bytes: u64,
) -> bool {
    should_materialize_vision_per_layer_impl(
        total_seq_len,
        cuda_ops,
        metal_ops,
        metal_bf16_fast_path,
        is_unified_memory,
        total_device_bytes,
    )
}

fn should_materialize_vision_per_layer_impl(
    total_seq_len: i64,
    cuda_ops: bool,
    metal_ops: bool,
    metal_bf16_fast_path: bool,
    is_unified_memory: bool,
    total_device_bytes: u64,
) -> bool {
    if cuda_ops {
        let threshold = if is_unified_memory || total_device_bytes >= CUDA_VISION_LARGE_MEM_BYTES {
            CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE
        } else {
            CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL
        };
        return total_seq_len > threshold;
    }
    if metal_ops && metal_bf16_fast_path {
        let threshold = if total_device_bytes >= METAL_VISION_LARGE_MEM_BYTES {
            METAL_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE
        } else if total_device_bytes >= METAL_VISION_MEDIUM_MEM_BYTES {
            METAL_VISION_LAYER_BARRIER_MIN_PATCHES_MEDIUM
        } else {
            METAL_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL
        };
        return total_seq_len > threshold;
    }
    true
}

/// Qwen Vision Encoder configuration
#[derive(Debug, Clone)]
pub struct QwenVisionConfig {
    pub hidden_size: i32,        // 1152
    pub intermediate_size: i32,  // 4304
    pub num_heads: i32,          // 16
    pub num_layers: i32,         // 27
    pub patch_size: i32,         // 16
    pub spatial_merge_size: i32, // 2
    pub image_size: i32,         // 768 (reference)
    pub out_hidden_size: i32,    // 4096 (matches text hidden_size)
}

impl Default for QwenVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            num_layers: 27,
            patch_size: 16,
            spatial_merge_size: 2,
            image_size: 768,
            out_hidden_size: 4096,
        }
    }
}

/// Qwen Vision Encoder
///
/// Processes images into vision features compatible with the text model.
pub struct QwenVisionEncoder {
    config: QwenVisionConfig,
    /// Patch embedding: Conv2d extracting patches from images
    patch_embed: Arc<PatchEmbedding>,
    /// Learned position embeddings [num_pos, hidden_size]
    pos_embed: Option<Arc<MxArray>>,
    /// Transformer encoder layers
    layers: Vec<Arc<VisionEncoderLayer>>,
    /// 2D rotary position embeddings
    rotary_pos_emb: Arc<VisionRotaryEmbedding>,
    /// Spatial projector: merges patches and projects to text model dimension
    merger: Option<Arc<SpatialProjector>>,
    /// Opt-in Metal fast path (default `false`): casts patch-embed inputs to
    /// BF16/FP16 matching `patch_embed` weights and defers per-layer barriers
    /// below memory-scaled Metal patch cutoffs. Defaults to `false` so Clairic
    /// and F16/F32 callers preserve upstream F32 precision, persistent SSD
    /// cache compatibility, and single-layer transient memory budgets; BF16
    /// Qwen3.5 and Qwen4 loaders explicitly opt in.
    metal_bf16_fast_path: bool,
}

impl QwenVisionEncoder {
    /// Create a new vision encoder (layers and weights added separately).
    pub fn new(config: QwenVisionConfig) -> Result<Self> {
        let head_dim = config.hidden_size / config.num_heads;
        let rotary_pos_emb = VisionRotaryEmbedding::new((head_dim / 2) as u32, None);

        // Create a dummy patch embedding (weights loaded later)
        let patch_size = config.patch_size as u32;
        let dummy_weight = MxArray::zeros(
            &[
                config.hidden_size as i64,
                patch_size as i64,
                patch_size as i64,
                3,
            ],
            None,
        )?;
        let patch_embed = PatchEmbedding::new(patch_size, &dummy_weight, None)?;

        Ok(Self {
            config,
            patch_embed: Arc::new(patch_embed),
            pos_embed: None,
            layers: Vec::new(),
            rotary_pos_emb: Arc::new(rotary_pos_emb),
            merger: None,
            metal_bf16_fast_path: false,
        })
    }

    /// Opt in or out of the Metal BF16 patch-embed cast and memory-scaled
    /// deferred layer barrier fast path (builder form). Defaults to `false`.
    pub fn with_metal_bf16_fast_path(mut self, enabled: bool) -> Self {
        self.metal_bf16_fast_path = enabled;
        self
    }

    /// Opt in or out of the Metal BF16 patch-embed cast and memory-scaled
    /// deferred layer barrier fast path. Defaults to `false`.
    pub fn set_metal_bf16_fast_path(&mut self, enabled: bool) {
        self.metal_bf16_fast_path = enabled;
    }

    /// Vision encoder configuration.
    #[inline]
    pub fn config(&self) -> &QwenVisionConfig {
        &self.config
    }

    /// Whether the opt-in Metal BF16 fast path is enabled on this encoder.
    #[inline]
    pub fn metal_bf16_fast_path(&self) -> bool {
        self.metal_bf16_fast_path
    }

    /// Whether the Metal BF16/FP16 vision fast path is actively in effect on
    /// this host (opt-in enabled, Metal ops available, and `patch_embed`
    /// weights in BF16 or FP16).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn metal_bf16_fast_path_active(&self) -> bool {
        self.metal_bf16_fast_path_active_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn metal_bf16_fast_path_active(&self) -> bool {
        self.metal_bf16_fast_path_active_impl()
    }

    fn metal_bf16_fast_path_active_impl(&self) -> bool {
        self.metal_bf16_fast_path
            && crate::accelerator::metal_ops_available()
            && matches!(
                self.patch_embed.weight().dtype().ok(),
                Some(crate::array::DType::BFloat16 | crate::array::DType::Float16)
            )
    }

    /// Dtype of the loaded patch-embedding convolution kernel.
    pub fn patch_embed_dtype(&self) -> Result<crate::array::DType> {
        self.patch_embed.weight().dtype()
    }

    /// Activation dtype actually used inside the vision transformer blocks
    /// given `input_dtype` for `pixel_values`.
    pub(crate) fn effective_activation_dtype(
        &self,
        input_dtype: crate::array::DType,
    ) -> Result<crate::array::DType> {
        if crate::accelerator::cuda_ops_available()
            || (self.metal_bf16_fast_path && crate::accelerator::metal_ops_available())
        {
            let weight_dtype = self.patch_embed.weight().dtype()?;
            if matches!(
                weight_dtype,
                crate::array::DType::BFloat16 | crate::array::DType::Float16
            ) {
                return Ok(weight_dtype);
            }
        }
        Ok(input_dtype)
    }

    /// Patch-count threshold below which this encoder defers per-layer
    /// materialization on the active GPU backend, or `None` when per-layer
    /// materialization is always active (CPU, default Metal, or F32 weights).
    pub(crate) fn deferred_layer_barrier_max_patches(&self) -> Option<i64> {
        let cuda_ops = crate::accelerator::cuda_ops_available();
        let caps = crate::accelerator::caps();
        if cuda_ops {
            return Some(
                if caps.is_unified_memory || caps.total_device_bytes >= CUDA_VISION_LARGE_MEM_BYTES
                {
                    CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE
                } else {
                    CUDA_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL
                },
            );
        }
        if self.metal_bf16_fast_path_active() {
            return Some(if caps.total_device_bytes >= METAL_VISION_LARGE_MEM_BYTES {
                METAL_VISION_LAYER_BARRIER_MIN_PATCHES_LARGE
            } else if caps.total_device_bytes >= METAL_VISION_MEDIUM_MEM_BYTES {
                METAL_VISION_LAYER_BARRIER_MIN_PATCHES_MEDIUM
            } else {
                METAL_VISION_LAYER_BARRIER_MIN_PATCHES_SMALL
            });
        }
        None
    }

    /// Widths used by the vision transformer's largest per-patch
    /// intermediates. The request planner combines these with the live input
    /// dtype and allocator headroom to bound cache-miss microbatches.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn memory_widths(&self) -> (u64, u64, u64) {
        self.memory_widths_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn memory_widths(&self) -> (u64, u64, u64) {
        self.memory_widths_impl()
    }

    fn memory_widths_impl(&self) -> (u64, u64, u64) {
        (
            u64::try_from(self.config.hidden_size).unwrap_or(0),
            u64::try_from(self.config.intermediate_size).unwrap_or(0),
            u64::try_from(self.config.out_hidden_size).unwrap_or(0),
        )
    }

    /// Set patch embedding weights (and optional Conv bias)
    pub fn set_patch_embed(&mut self, weight: &MxArray, bias: Option<&MxArray>) -> Result<()> {
        self.patch_embed = Arc::new(PatchEmbedding::new(
            self.config.patch_size as u32,
            weight,
            bias,
        )?);
        Ok(())
    }

    /// Set position embedding weights
    pub fn set_pos_embed(&mut self, weight: &MxArray) {
        self.pos_embed = Some(Arc::new(weight.clone()));
    }

    /// Add an encoder layer
    pub fn add_layer(&mut self, layer: &VisionEncoderLayer) {
        self.layers.push(Arc::new(layer.clone()));
    }

    /// Set the merger (spatial projector)
    pub fn set_merger(&mut self, merger: SpatialProjector) {
        self.merger = Some(Arc::new(merger));
    }

    /// Extract all vision encoder parameters as a flat map.
    ///
    /// Keys use the `visual.` prefix so they round-trip through save/load
    /// (load detects keys starting with `visual.`).
    /// Internal keys mirror the load convention: `patch_embed.proj.weight`,
    /// `pos_embed.weight`, `blocks.{i}.attn.qkv.weight`, etc.
    pub fn get_parameters(&self) -> HashMap<String, MxArray> {
        let mut params = HashMap::new();

        // Patch embedding
        params.insert(
            "visual.patch_embed.proj.weight".to_string(),
            self.patch_embed.weight(),
        );
        if let Some(b) = self.patch_embed.bias() {
            params.insert("visual.patch_embed.proj.bias".to_string(), b);
        }

        // Position embedding
        if let Some(ref pe) = self.pos_embed {
            params.insert("visual.pos_embed.weight".to_string(), pe.as_ref().clone());
        }

        // Encoder layers
        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("visual.blocks.{}", i);

            // Attention
            let attn = layer.self_attn();
            params.insert(format!("{}.attn.qkv.weight", prefix), attn.get_qkv_weight());
            if let Some(b) = attn.get_qkv_bias() {
                params.insert(format!("{}.attn.qkv.bias", prefix), b);
            }
            params.insert(
                format!("{}.attn.proj.weight", prefix),
                attn.get_out_proj_weight(),
            );
            if let Some(b) = attn.get_out_proj_bias() {
                params.insert(format!("{}.attn.proj.bias", prefix), b);
            }

            // MLP
            let mlp = layer.mlp();
            params.insert(
                format!("{}.mlp.linear_fc1.weight", prefix),
                mlp.get_fc1_weight(),
            );
            if let Some(b) = mlp.get_fc1_bias() {
                params.insert(format!("{}.mlp.linear_fc1.bias", prefix), b);
            }
            params.insert(
                format!("{}.mlp.linear_fc2.weight", prefix),
                mlp.get_fc2_weight(),
            );
            if let Some(b) = mlp.get_fc2_bias() {
                params.insert(format!("{}.mlp.linear_fc2.bias", prefix), b);
            }

            // Layer norms
            let ln1 = layer.layer_norm1();
            params.insert(format!("{}.norm1.weight", prefix), ln1.get_weight());
            params.insert(format!("{}.norm1.bias", prefix), ln1.get_bias());

            let ln2 = layer.layer_norm2();
            params.insert(format!("{}.norm2.weight", prefix), ln2.get_weight());
            params.insert(format!("{}.norm2.bias", prefix), ln2.get_bias());
        }

        // Merger (spatial projector)
        if let Some(ref merger) = self.merger {
            let norm = merger.pre_norm();
            params.insert("visual.merger.norm.weight".to_string(), norm.get_weight());
            params.insert("visual.merger.norm.bias".to_string(), norm.get_bias());

            let l1 = merger.linear_1();
            params.insert(
                "visual.merger.linear_fc1.weight".to_string(),
                l1.get_weight(),
            );
            if let Some(b) = l1.get_bias() {
                params.insert("visual.merger.linear_fc1.bias".to_string(), b);
            }

            let l2 = merger.linear_2();
            params.insert(
                "visual.merger.linear_fc2.weight".to_string(),
                l2.get_weight(),
            );
            if let Some(b) = l2.get_bias() {
                params.insert("visual.merger.linear_fc2.bias".to_string(), b);
            }
        }

        params
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `hidden_states` - Pixel patches [batch, seq_len, channels, patch_h, patch_w]
    /// * `grid_thw` - Grid dimensions [num_images, 3] with [t, h, w] per image
    ///
    /// # Returns
    /// Vision features [total_merged_patches, out_hidden_size]
    pub fn forward(&self, hidden_states: &MxArray, grid_thw: &MxArray) -> Result<MxArray> {
        self.forward_with_layer_barrier_override(hidden_states, grid_thw, false)
    }

    /// Forward pass with an optional caller override forcing per-layer
    /// materialization and allocator cache clears regardless of the static
    /// backend/memory patch threshold (e.g. when live allocator headroom is
    /// tight).
    ///
    /// # Arguments
    /// * `pixel_values` - Pixel patches [batch, seq_len, channels, patch_h, patch_w]
    /// * `grid_thw` - Grid dimensions [num_images, 3] with [t, h, w] per image
    /// * `force_per_layer_barrier` - When `true`, materialize and clear the
    ///   allocator cache after every encoder block even below the static patch
    ///   threshold.
    ///
    /// # Returns
    /// Vision features [total_merged_patches, out_hidden_size]
    pub fn forward_with_layer_barrier_override(
        &self,
        pixel_values: &MxArray,
        grid_thw: &MxArray,
        force_per_layer_barrier: bool,
    ) -> Result<MxArray> {
        let grid_shape = grid_thw.shape()?;
        if grid_shape.len() != 2 || grid_shape[1] != 3 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "grid_thw must have shape [num_images, 3], got {:?}",
                    grid_shape.as_ref()
                ),
            ));
        }
        let num_images = grid_shape[0] as usize;
        if num_images == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "grid_thw must contain at least one image",
            ));
        }
        let grid_data = grid_thw.to_int32()?;
        let grids: Vec<[i32; 3]> = (0..num_images)
            .map(|i| [grid_data[i * 3], grid_data[i * 3 + 1], grid_data[i * 3 + 2]])
            .collect();
        self.forward_with_grids_and_layer_barrier_override_impl(
            pixel_values,
            &grids,
            force_per_layer_barrier,
        )
    }

    /// Forward pass taking CPU-side `[t, h, w]` grids directly so callers that
    /// already know image grids on CPU avoid every `grid_thw.to_int32()` sync
    /// across position interpolation, 2D RoPE, segment boundaries, and spatial
    /// projection.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_with_grids_and_layer_barrier_override(
        &self,
        pixel_values: &MxArray,
        grids_raw: &[[i32; 3]],
        force_per_layer_barrier: bool,
    ) -> Result<MxArray> {
        self.forward_with_grids_and_layer_barrier_override_impl(
            pixel_values,
            grids_raw,
            force_per_layer_barrier,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_with_grids_and_layer_barrier_override(
        &self,
        pixel_values: &MxArray,
        grids_raw: &[[i32; 3]],
        force_per_layer_barrier: bool,
    ) -> Result<MxArray> {
        self.forward_with_grids_and_layer_barrier_override_impl(
            pixel_values,
            grids_raw,
            force_per_layer_barrier,
        )
    }

    fn forward_with_grids_and_layer_barrier_override_impl(
        &self,
        pixel_values: &MxArray,
        grids_raw: &[[i32; 3]],
        force_per_layer_barrier: bool,
    ) -> Result<MxArray> {
        let num_images = grids_raw.len();
        if num_images == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "grid_thw must contain at least one image",
            ));
        }

        let shape = pixel_values.shape()?;
        let batch = shape[0];
        let seq_len = shape[1];
        let channels = shape[2];
        let patch_h = shape[3];
        let patch_w = shape[4];

        // Reshape and transpose for Conv2d: [N, C, H, W] → [N, H, W, C] (NHWC)
        let flat_input = pixel_values.reshape(&[batch * seq_len, channels, patch_h, patch_w])?;
        let mut flat_input = flat_input.transpose(Some(&[0, 2, 3, 1]))?;
        let flat_dtype = flat_input.dtype()?;
        let target_act_dtype = self.effective_activation_dtype(flat_dtype)?;
        if flat_dtype != target_act_dtype {
            flat_input = flat_input.astype(target_act_dtype)?;
        }

        // Patch embedding
        let patch_embeds = self.patch_embed.forward(&flat_input)?;
        let embed_dim = patch_embeds.shape()?[2];
        let embeddings = patch_embeds.reshape(&[batch, seq_len, embed_dim])?;
        let embeddings = embeddings.squeeze(Some(&[0]))?;

        // Add position embeddings per image (with bilinear interpolation)
        let mut h = if let Some(ref pos_embed) = self.pos_embed {
            // Add interpolated position embeddings, memoizing bilinear
            // interpolation and dtype cast by (h_dim, w_dim) across images so
            // uniform multi-page batches compute interpolation only once.
            let embed_dtype = embeddings.dtype()?;
            let mut pos_cache: HashMap<(u32, u32), MxArray> = HashMap::new();
            let mut pos_parts: Vec<MxArray> = Vec::with_capacity(num_images);
            let mut total_pos_tokens = 0i64;

            for &[t_raw, h_raw, w_raw] in grids_raw {
                let t = i64::from(t_raw);
                let h_dim = i64::from(h_raw);
                let w_dim = i64::from(w_raw);
                total_pos_tokens += t * h_dim * w_dim;

                let grid_key = (h_dim as u32, w_dim as u32);
                let base_pos = if let Some(cached) = pos_cache.get(&grid_key) {
                    cached.clone()
                } else {
                    let interp = self.interpolate_pos_embed(pos_embed, grid_key.0, grid_key.1)?;
                    let cast = if interp.dtype()? != embed_dtype {
                        interp.astype(embed_dtype)?
                    } else {
                        interp
                    };
                    if num_images > 1 {
                        pos_cache.insert(grid_key, cast.clone());
                    }
                    cast
                };
                let pos = if t > 1 {
                    let pos_refs: Vec<&MxArray> = (0..t).map(|_| &base_pos).collect();
                    MxArray::concatenate_many(pos_refs, Some(0))?
                } else {
                    base_pos
                };
                pos_parts.push(pos);
            }

            let all_pos = if pos_parts.len() == 1 {
                pos_parts.remove(0)
            } else {
                let refs: Vec<&MxArray> = pos_parts.iter().collect();
                MxArray::concatenate_many(refs, Some(0))?
            };
            if total_pos_tokens == embeddings.shape()?[0] {
                embeddings.add(&all_pos)?
            } else {
                embeddings
                    .slice_axis(0, 0, total_pos_tokens)?
                    .add(&all_pos)?
            }
        } else {
            embeddings
        };

        // Compute 2D rotary position embeddings and hoist (cos, sin) once for all layers.
        // On CUDA, keep untiled half-dim [S, D/2] FP32 (cos, sin) for the fused
        // QKV-split + 2D Vision RoPE kernel.
        let cuda_ops = crate::accelerator::cuda_ops_available();
        let rotary_pos_emb = compute_rot_pos_emb_2d_from_grids(&self.rotary_pos_emb, grids_raw)?;
        let head_dim = self.config.hidden_size / self.config.num_heads;
        let use_half_cos_sin = cuda_ops
            && head_dim > 0
            && head_dim % 2 == 0
            && rotary_pos_emb.shape()?.as_ref().get(1).copied() == Some((head_dim / 2) as i64);
        let (rot_cos, rot_sin) = if use_half_cos_sin {
            precompute_rotary_cos_sin_half(&rotary_pos_emb)?
        } else {
            precompute_rotary_cos_sin(&rotary_pos_emb)?
        };

        // Build cumulative image/frame boundaries. Qwen vision attention is
        // block-diagonal across these segments. Keep the boundaries on the CPU
        // and dispatch one fused SDPA per segment (or a single batched SDPA when
        // all segments share the same length) rather than allocating a
        // `[total_patches, total_patches]` additive mask.
        let total_seq_len = h.shape()?[0];
        let segment_boundaries =
            build_vision_segment_boundaries_from_grids(grids_raw, total_seq_len)?;

        // Forward through encoder layers. MLX builds lazy graphs, so leaving all
        // 27 blocks attached to the final merger output retains every layer's
        // QKV and expanded MLP activations until the caller evaluates the final
        // feature tensor. CPU-only hosts and default Metal callers keep
        // per-layer materialization enabled unconditionally. CUDA (and Metal
        // when `metal_bf16_fast_path` is explicitly enabled) defer per-layer
        // materialization below their device memory-scaled patch cutoffs so
        // typical images and bounded microbatches fuse into one lazy graph
        // evaluated by the caller.
        let metal_ops = crate::accelerator::metal_ops_available();
        let metal_bf16_active = self.metal_bf16_fast_path_active();
        let caps = crate::accelerator::caps();
        let materialize_per_layer = force_per_layer_barrier
            || should_materialize_vision_per_layer(
                total_seq_len,
                cuda_ops,
                metal_ops,
                metal_bf16_active,
                caps.is_unified_memory,
                caps.total_device_bytes,
            );
        if !materialize_per_layer && !self.layers.is_empty() {
            // Fuse each block's trailing `h + mlp_output` residual add into the
            // next block's `layer_norm1` in a single kernel dispatch.
            let mut normed = self.layers[0].layer_norm1().forward(&h)?;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let (h_after_attn, mlp_output) = layer.forward_segmented_from_normed(
                    &h,
                    &normed,
                    &segment_boundaries,
                    Some((&rot_cos, &rot_sin)),
                )?;
                if let Some(next_layer) = self.layers.get(layer_idx + 1) {
                    let next_ln1 = next_layer.layer_norm1();
                    if let Some((next_h, next_normed)) =
                        next_ln1.forward_bias_residual_add(&mlp_output, None, &h_after_attn)
                    {
                        h = next_h;
                        normed = next_normed;
                    } else {
                        h = h_after_attn.add(&mlp_output)?;
                        normed = next_ln1.forward(&h)?;
                    }
                } else {
                    h = h_after_attn.add(&mlp_output)?;
                }
            }
        } else {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                h = layer.forward_segmented_with_cos_sin(
                    &h,
                    &segment_boundaries,
                    Some((&rot_cos, &rot_sin)),
                )?;
                if materialize_per_layer {
                    let context = format!("qwen3_5_vision_layer_{layer_idx}");
                    MxArray::eval_arrays_with_context(&[&h], &context).map_err(|error| {
                        Error::from_reason(format!(
                            "Qwen vision layer {layer_idx} materialization failed: {error}"
                        ))
                    })?;
                    if force_per_layer_barrier {
                        crate::array::clear_cache();
                    } else {
                        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                    }
                    tracing::debug!(
                        target: "mlx_core::inference",
                        event = "vision_layer_materialized",
                        layer = layer_idx,
                        patch_count = total_seq_len,
                        "Qwen vision layer residual materialized"
                    );
                }
            }
        }

        // Spatial projector (reduces token count by merge_size^2)
        let merger = self
            .merger
            .as_ref()
            .ok_or_else(|| Error::from_reason("Vision encoder merger not initialized"))?;
        merger.forward_with_grids(&h, grids_raw)
    }

    /// Interpolate position embeddings to target grid size
    fn interpolate_pos_embed(
        &self,
        pos_embed: &MxArray,
        target_h: u32,
        target_w: u32,
    ) -> Result<MxArray> {
        let pos_shape = pos_embed.shape()?;
        let num_positions = pos_shape[0];
        let embed_dim = pos_shape[1];

        let base_size = (num_positions as f64).sqrt() as i64;
        let target_patches = (target_h * target_w) as i64;

        if base_size * base_size == num_positions
            && target_h as i64 == base_size
            && target_w as i64 == base_size
        {
            return Ok(pos_embed.clone());
        }

        // Reshape to 2D grid and interpolate
        let pos_2d = pos_embed.reshape(&[base_size, base_size, embed_dim])?;
        let interpolated = crate::vision::interpolate::bilinear_interpolate(
            &pos_2d,
            target_h as i64,
            target_w as i64,
        )?;
        interpolated.reshape(&[target_patches, embed_dim])
    }
}

impl Clone for QwenVisionEncoder {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            patch_embed: self.patch_embed.clone(),
            pos_embed: self.pos_embed.clone(),
            layers: self.layers.clone(),
            rotary_pos_emb: self.rotary_pos_emb.clone(),
            merger: self.merger.clone(),
            metal_bf16_fast_path: self.metal_bf16_fast_path,
        }
    }
}

fn compute_rot_pos_emb_2d_from_grids(
    rotary_pos_emb: &VisionRotaryEmbedding,
    grids_raw: &[[i32; 3]],
) -> Result<MxArray> {
    let mut total_patches = 0usize;
    let mut max_size_i32 = 1i32;
    for &[t, h, w] in grids_raw {
        if t < 0 || h <= 0 || w <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Invalid vision grid [{t}, {h}, {w}] for 2D rotary embeddings"),
            ));
        }
        let patches = usize::try_from(
            i64::from(t)
                .checked_mul(i64::from(h))
                .and_then(|n| n.checked_mul(i64::from(w)))
                .ok_or_else(|| Error::from_reason("Vision rotary grid patch count overflow"))?,
        )
        .map_err(|_| Error::from_reason("Vision rotary grid patch count overflow"))?;
        total_patches = total_patches
            .checked_add(patches)
            .ok_or_else(|| Error::from_reason("Vision rotary total patch count overflow"))?;
        max_size_i32 = max_size_i32.max(h).max(w);
    }

    let mut height_ids: Vec<i32> = Vec::with_capacity(total_patches);
    let mut width_ids: Vec<i32> = Vec::with_capacity(total_patches);

    for &[t, h, w] in grids_raw {
        for _ in 0..t {
            for y in 0..h {
                for x in 0..w {
                    height_ids.push(y);
                    width_ids.push(x);
                }
            }
        }
    }

    let h_ids = MxArray::from_int32(&height_ids, &[height_ids.len() as i64])?;
    let w_ids = MxArray::from_int32(&width_ids, &[width_ids.len() as i64])?;
    let freqs = rotary_pos_emb.forward(max_size_i32 as u32)?;
    let h_freqs = freqs.take(&h_ids, 0)?;
    let w_freqs = freqs.take(&w_ids, 0)?;
    MxArray::concatenate_many(vec![&h_freqs, &w_freqs], Some(-1))
}

fn build_vision_segment_boundaries_from_grids(
    grids_raw: &[[i32; 3]],
    total_seq_len: i64,
) -> Result<Vec<i64>> {
    let mut segment_boundaries: Vec<i64> = vec![0];
    for &[t, h_dim, w_dim] in grids_raw {
        let t = i64::from(t);
        let h_dim = i64::from(h_dim);
        let w_dim = i64::from(w_dim);
        let segment_len = h_dim
            .checked_mul(w_dim)
            .ok_or_else(|| Error::from_reason("Vision segment length overflow"))?;
        for _ in 0..t {
            let prev = *segment_boundaries.last().unwrap_or(&0);
            segment_boundaries.push(
                prev.checked_add(segment_len).ok_or_else(|| {
                    Error::from_reason("Vision cumulative segment length overflow")
                })?,
            );
        }
    }
    if segment_boundaries.last().copied() != Some(total_seq_len) {
        return Err(Error::from_reason(format!(
            "Vision grid covers {} patches but patch embedding produced {total_seq_len}",
            segment_boundaries.last().copied().unwrap_or(0),
        )));
    }
    Ok(segment_boundaries)
}
