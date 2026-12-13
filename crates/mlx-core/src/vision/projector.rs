//! Spatial Projector
//!
//! Internal implementation - not exposed to TypeScript.
//! Projects vision features to the language model dimension,
//! reducing token count by merging spatial patches.

use crate::array::MxArray;
use crate::nn::activations::Activations;
use crate::nn::{LayerNorm, Linear};
use napi::bindgen_prelude::*;
use std::sync::Arc;

/// Spatial Merge Projector (internal)
///
/// Reduces the number of vision tokens by merging spatial patches,
/// then projects to the language model dimension.
pub struct SpatialProjector {
    /// Pre-projection LayerNorm
    pre_norm: Arc<LayerNorm>,
    /// First linear layer (after spatial merge)
    linear_1: Arc<Linear>,
    /// Second linear layer (output projection)
    linear_2: Arc<Linear>,
    /// Spatial merge size (e.g., 2 merges 2x2 patches into 1)
    spatial_merge_size: u32,
}

impl SpatialProjector {
    /// Create a new Spatial Projector
    ///
    /// # Arguments
    /// * `dim` - Vision model dimension
    /// * `context_dim` - Language model dimension (output dimension)
    /// * `spatial_merge_size` - How many patches to merge (e.g., 2 for 2x2)
    /// * `pre_norm_weight` - LayerNorm weight [dim]
    /// * `pre_norm_bias` - LayerNorm bias [dim]
    /// * `linear_1_weight` - First linear weight [hidden, dim * merge^2]
    /// * `linear_1_bias` - First linear bias [hidden]
    /// * `linear_2_weight` - Second linear weight [context_dim, hidden]
    /// * `linear_2_bias` - Second linear bias [context_dim]
    pub fn new(
        spatial_merge_size: u32,
        pre_norm_weight: &MxArray,
        pre_norm_bias: &MxArray,
        linear_1_weight: &MxArray,
        linear_1_bias: &MxArray,
        linear_2_weight: &MxArray,
        linear_2_bias: &MxArray,
    ) -> Result<Self> {
        let pre_norm = LayerNorm::from_weights(pre_norm_weight, Some(pre_norm_bias), Some(1e-6))?;
        let linear_1 = Linear::from_weights(linear_1_weight, Some(linear_1_bias))?;
        let linear_2 = Linear::from_weights(linear_2_weight, Some(linear_2_bias))?;

        Ok(Self {
            pre_norm: Arc::new(pre_norm),
            linear_1: Arc::new(linear_1),
            linear_2: Arc::new(linear_2),
            spatial_merge_size,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Vision features [total_patches, dim]
    /// * `grid_thw` - Grid dimensions [num_images, 3] where each row is [t, h, w]
    ///
    /// # Returns
    /// * Projected features [total_merged_patches, context_dim]
    pub fn forward(&self, x: &MxArray, grid_thw: &MxArray) -> Result<MxArray> {
        // Validate grid_thw shape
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

        // Get grid values once and delegate to the zero-sync CPU-grid path.
        let grid_data = grid_thw.to_int32()?;
        let grids: Vec<[i32; 3]> = (0..num_images)
            .map(|i| [grid_data[i * 3], grid_data[i * 3 + 1], grid_data[i * 3 + 2]])
            .collect();
        self.forward_with_grids(x, &grids)
    }

    /// Forward pass taking CPU-side `[t, h, w]` grids directly without a
    /// `grid_thw.to_int32()` GPU sync.
    pub(crate) fn forward_with_grids(&self, x: &MxArray, grids: &[[i32; 3]]) -> Result<MxArray> {
        let num_images = grids.len();
        if num_images == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "grid_thw must contain at least one image",
            ));
        }

        let merge = self.spatial_merge_size as i64;

        // Validate grid dimensions up front and compute total patch rows.
        let mut total_patches = 0i64;
        for (img_idx, &[t_raw, h_raw, w_raw]) in grids.iter().enumerate() {
            let t = i64::from(t_raw);
            let h = i64::from(h_raw);
            let w = i64::from(w_raw);

            if h % merge != 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Image {} height ({}) must be divisible by spatial_merge_size ({})",
                        img_idx, h, merge
                    ),
                ));
            }
            if w % merge != 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Image {} width ({}) must be divisible by spatial_merge_size ({})",
                        img_idx, w, merge
                    ),
                ));
            }
            total_patches += t * h * w;
        }

        // `pre_norm` (LayerNorm) is strictly row-wise across the last axis, so
        // hoist it once over all patch rows instead of running K separate norms.
        let x_rows = x.shape()?[0];
        let x_for_norm = if x_rows == total_patches {
            x.clone()
        } else {
            x.slice_axis(0, 0, total_patches)?
        };
        let x_normed = self.pre_norm.forward(&x_for_norm)?;
        let dim = x_normed.shape()?[1];
        let merged_dim = merge * merge * dim;

        // Merge each image's spatial patches and collect into one contiguous batch.
        let mut merged_parts: Vec<MxArray> = Vec::with_capacity(num_images);
        let mut start_idx = 0i64;

        for &[t_raw, h_raw, w_raw] in grids {
            let t = i64::from(t_raw);
            let h = i64::from(h_raw);
            let w = i64::from(w_raw);

            let num_patches = t * h * w;
            let end_idx = start_idx + num_patches;

            let x_img = if num_images == 1 {
                x_normed.clone()
            } else {
                x_normed.slice_axis(0, start_idx, end_idx)?
            };

            let h_block = h / merge;
            let w_block = w / merge;

            // Reshape for spatial merge:
            // [t*h*w, d] -> [t, h_block, merge, w_block, merge, d]
            let x_reshaped = x_img.reshape(&[t, h_block, merge, w_block, merge, dim])?;

            // Transpose to group merge dimensions together:
            // [t, h_block, w_block, merge, merge, d]
            let x_transposed = x_reshaped.transpose(Some(&[0, 1, 3, 2, 4, 5]))?;

            // Flatten merged patches:
            // [t * h_block * w_block, merge * merge * d]
            let merged_patches = t * h_block * w_block;
            let x_flat = x_transposed.reshape(&[merged_patches, merged_dim])?;

            merged_parts.push(x_flat);
            start_idx = end_idx;
        }

        // Concatenate all merged patches and run ONE MLP pass (linear_1 -> GELU -> linear_2)
        // across all images instead of K separate GEMM pairs.
        let all_merged = if merged_parts.len() == 1 {
            merged_parts.remove(0)
        } else {
            let refs: Vec<&MxArray> = merged_parts.iter().collect();
            MxArray::concatenate_many(refs, Some(0))?
        };
        let hidden = self.linear_1.forward(&all_merged)?;
        let activated = Activations::gelu(&hidden)?;
        self.linear_2.forward(&activated)
    }

    /// Get the pre-norm LayerNorm
    pub fn pre_norm(&self) -> &LayerNorm {
        &self.pre_norm
    }

    /// Get the first linear layer
    pub fn linear_1(&self) -> &Linear {
        &self.linear_1
    }

    /// Get the second linear layer
    pub fn linear_2(&self) -> &Linear {
        &self.linear_2
    }

    /// Get the spatial merge size
    pub fn spatial_merge_size(&self) -> u32 {
        self.spatial_merge_size
    }
}
