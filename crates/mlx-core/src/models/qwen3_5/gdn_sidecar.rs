//! Qwen3.5 (dense + MoE) GDN recurrent state as bytes: the GDN cell span of
//! a DFlash2 state object (Splash `stateSpans`), and the `gdn` geometry its
//! namespace and layout name.
//!
//! Each GDN layer writes ONE blob, `conv_state` bytes then `recurrent_state`
//! bytes, in layer order. No f32 round trip: 16-bit state goes out via
//! `to_uint16_native` and back via `from_bfloat16` / `from_float16`; the f32
//! recurrent state via `to_float32` / `from_float32`. The conv history's
//! element type is the GDN activation dtype (the embedding's output dtype); the
//! recurrent state is ALWAYS f32 ([`RECURRENT_DTYPE`]). Encoding re-checks each
//! array's dtype and shape and refuses (fail closed) on any mismatch rather
//! than mislabel.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::config::Qwen3_5Config;
use super::layer_cache::Qwen3_5LayerCache;

/// One blob per GDN layer (conv ++ recurrent), so exactly one tensor per layer.
pub const TENSORS_PER_LAYER: u32 = 1;

/// The recurrent state is carried in f32 by every GDN kernel regardless of the
/// activation dtype, so its sidecar element type is fixed rather than taken
/// from the pool.
pub const RECURRENT_DTYPE: DType = DType::Float32;

/// Decoder indices of the GDN (linear-attention) layers, ascending — the exact
/// order the payload's `tensors[gdn_ordinal]` is indexed by. Must be identical
/// on the capture and install sides or an install silently misaligns.
pub fn gdn_layers(config: &Qwen3_5Config) -> Vec<usize> {
    (0..config.num_layers.max(0) as usize)
        .filter(|&i| config.is_linear_layer(i))
        .collect()
}

/// Map a dtype label (`"BFloat16"` / `"Float16"` / `"Float32"`) to the concrete
/// [`DType`]; `None` for anything the sidecar codec cannot round-trip
/// bit-exactly.
pub fn dtype_from_label(label: &str) -> Option<DType> {
    match label {
        "BFloat16" => Some(DType::BFloat16),
        "Float16" => Some(DType::Float16),
        "Float32" => Some(DType::Float32),
        _ => None,
    }
}

/// The label [`dtype_from_label`] reads back for `dtype`; `None` for a dtype
/// the codec cannot round-trip bit-exactly.
pub fn sidecar_dtype_label(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::BFloat16 => Some("BFloat16"),
        DType::Float16 => Some("Float16"),
        DType::Float32 => Some("Float32"),
        _ => None,
    }
}

fn element_size(dtype: DType) -> usize {
    match dtype {
        DType::Float32 => std::mem::size_of::<f32>(),
        DType::BFloat16 | DType::Float16 => std::mem::size_of::<u16>(),
        other => unreachable!("sidecar dtype {other:?} is rejected by dtype_from_label"),
    }
}

/// Geometry of qwen3_5's out-of-pool GDN state, derived once from the config +
/// the activation dtype.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GdnSidecarGeometry {
    /// Count of GDN (linear-attention) layers = `gdn_layers(config).len()`.
    pub gdn_layers: u32,
    /// `linear_conv_kernel_dim - 1` — the conv-state row count (`[1, K-1, conv_dim]`).
    pub conv_rows: u32,
    /// `linear_conv_dim()` — the conv-state channel count.
    pub conv_dim: u32,
    /// `linear_num_value_heads` — recurrent state `Hv` axis.
    pub num_v_heads: u32,
    /// `linear_value_head_dim` — recurrent state `Dv` axis.
    pub v_head_dim: u32,
    /// `linear_key_head_dim` — recurrent state `Dk` axis.
    pub k_head_dim: u32,
    /// Conv-history element dtype label: the GDN activation dtype, fixed at
    /// load. The recurrent state is always [`RECURRENT_DTYPE`].
    pub dtype: String,
}

impl GdnSidecarGeometry {
    fn dtype(&self) -> Option<DType> {
        dtype_from_label(&self.dtype)
    }

    /// `conv_state` element count = `(K-1) * conv_dim`.
    pub fn conv_elements(&self) -> Option<usize> {
        (self.conv_rows as usize).checked_mul(self.conv_dim as usize)
    }

    /// `recurrent_state` element count = `Hv * Dv * Dk`.
    pub fn recurrent_elements(&self) -> Option<usize> {
        (self.num_v_heads as usize)
            .checked_mul(self.v_head_dim as usize)?
            .checked_mul(self.k_head_dim as usize)
    }

    /// Byte length of the conv-history half of the per-layer blob.
    pub fn conv_bytes(&self) -> Option<usize> {
        self.conv_elements()?
            .checked_mul(element_size(self.dtype()?))
    }

    /// Bytes of the whole cell: every GDN layer's blob (Splash
    /// `GdnStateLayout`; 153,944,064 on the 27B).
    pub fn cell_bytes(&self) -> Option<u64> {
        u64::try_from(self.bytes_per_tensor()?)
            .ok()?
            .checked_mul(u64::from(self.gdn_layers))
    }

    /// Byte length of the single per-layer blob = conv bytes ++ recurrent bytes.
    pub fn bytes_per_tensor(&self) -> Option<usize> {
        self.conv_bytes()?.checked_add(
            self.recurrent_elements()?
                .checked_mul(element_size(RECURRENT_DTYPE))?,
        )
    }

    pub fn conv_shape(&self) -> [i64; 3] {
        [1, self.conv_rows as i64, self.conv_dim as i64]
    }

    pub fn recurrent_shape(&self) -> [i64; 4] {
        [
            1,
            self.num_v_heads as i64,
            self.v_head_dim as i64,
            self.k_head_dim as i64,
        ]
    }

    /// The namespace's `gdn` line: layers, conv history, conv channels, value
    /// heads, value and key head dims (Splash `persistentCacheNamespace`).
    pub fn namespace_gdn(&self) -> [u32; 6] {
        [
            self.gdn_layers,
            self.conv_rows,
            self.conv_dim,
            self.num_v_heads,
            self.v_head_dim,
            self.k_head_dim,
        ]
    }

    /// Geometry bytes folded into the cold-tier fingerprint.
    ///
    /// [`crate::cold_tier::ColdTierGeometry`] describes the POOL, which for
    /// qwen3_5 covers only the full-attention layers, so two configs with the
    /// same full-attention pool but a different GDN geometry would produce the
    /// same pool geometry. The serialized `Qwen3_5Config` already carries every
    /// `linear_*` field, but binding them here makes the sidecar's identity
    /// independent of that blob's serde surface ever changing.
    ///
    /// `v2`: the recurrent half is f32 (`rec_dtype`), so every `v1` sidecar
    /// (bf16 recurrent) misses instead of being misread.
    pub fn fingerprint_component(&self) -> Vec<u8> {
        format!(
            "qwen3_5-gdn-sidecar:v2:layers={}:conv_rows={}:conv_dim={}:v_heads={}:v_dim={}:k_dim={}:dtype={}:rec_dtype={:?}:tensors={}",
            self.gdn_layers,
            self.conv_rows,
            self.conv_dim,
            self.num_v_heads,
            self.v_head_dim,
            self.k_head_dim,
            self.dtype,
            RECURRENT_DTYPE,
            TENSORS_PER_LAYER,
        )
        .into_bytes()
    }
}

/// Derive the sidecar geometry, or `None` when this checkpoint has no
/// out-of-pool GDN state to persist (no linear layers, a conv kernel of 1, or a
/// nonsensical head geometry) or a dtype the codec cannot round-trip. `None`
/// means "install no policy": the restore walk then reconciles nothing and the
/// GDN state is recomputed.
pub fn geometry(config: &Qwen3_5Config, activation: DType) -> Option<GdnSidecarGeometry> {
    let gdn_layers = u32::try_from(gdn_layers(config).len()).ok()?;
    if gdn_layers == 0 {
        return None;
    }
    let label = sidecar_dtype_label(activation)?;
    // `[1, K-1, conv_dim]`: a kernel of 1 leaves K-1 = 0, which is not a
    // representable (positive) dim.
    let conv_rows = u32::try_from(config.linear_conv_kernel_dim - 1).ok()?;
    let conv_dim = u32::try_from(config.linear_conv_dim()).ok()?;
    let num_v_heads = u32::try_from(config.linear_num_value_heads).ok()?;
    let v_head_dim = u32::try_from(config.linear_value_head_dim).ok()?;
    let k_head_dim = u32::try_from(config.linear_key_head_dim).ok()?;
    if conv_rows == 0 || conv_dim == 0 || num_v_heads == 0 || v_head_dim == 0 || k_head_dim == 0 {
        return None;
    }
    let geo = GdnSidecarGeometry {
        gdn_layers,
        conv_rows,
        conv_dim,
        num_v_heads,
        v_head_dim,
        k_head_dim,
        dtype: label.to_string(),
    };
    // A geometry whose payload cannot be sized is not persistable at all.
    geo.bytes_per_tensor()?;
    Some(geo)
}

/// Writes one GDN array (`conv_state` or `recurrent_state`) into `out`, whose
/// length is the array's bytes. `Ok(false)` when the array does not match the
/// geometry (dtype, shape, element count): writing bytes that do not match the
/// label would restore wrong state instead of missing.
fn encode_array(
    array: &MxArray,
    expected_dtype: DType,
    expected_shape: &[i64],
    out: &mut [u8],
) -> Result<bool> {
    if array.dtype()? != expected_dtype || array.shape()?.as_ref() != expected_shape {
        return Ok(false);
    }
    match expected_dtype {
        DType::BFloat16 | DType::Float16 => {
            let raw = array.to_uint16_native()?;
            let (chunks, rest) = out.as_chunks_mut::<{ std::mem::size_of::<u16>() }>();
            if raw.len() != chunks.len() || !rest.is_empty() {
                return Ok(false);
            }
            for (chunk, value) in chunks.iter_mut().zip(raw.iter()) {
                *chunk = value.to_le_bytes();
            }
        }
        DType::Float32 => {
            let raw = array.to_float32()?;
            let (chunks, rest) = out.as_chunks_mut::<{ std::mem::size_of::<f32>() }>();
            if raw.len() != chunks.len() || !rest.is_empty() {
                return Ok(false);
            }
            for (chunk, value) in chunks.iter_mut().zip(raw.iter()) {
                *chunk = value.to_le_bytes();
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Writes the materialized GDN caches into `cell`, layer-major: per GDN layer
/// its conv bytes, then its recurrent bytes. `cell` must be exactly
/// [`GdnSidecarGeometry::cell_bytes`] long. `Ok(false)` when the state does
/// not match the geometry: a missing slot, a wrong dtype, or a shape that is
/// not `[1, K-1, conv_dim]` / `[1, Hv, Dv, Dk]`.
///
/// The caller must have materialized the caches first.
#[allow(dead_code)]
pub fn encode_into(
    config: &Qwen3_5Config,
    geo: &GdnSidecarGeometry,
    caches: &[Qwen3_5LayerCache],
    cell: &mut [u8],
) -> Result<bool> {
    let layers = gdn_layers(config);
    if layers.len() != geo.gdn_layers as usize || caches.len() != config.num_layers.max(0) as usize
    {
        return Ok(false);
    }
    let (Some(dtype), Some(conv_bytes), Some(bytes_per_tensor), Some(cell_bytes)) = (
        geo.dtype(),
        geo.conv_bytes(),
        geo.bytes_per_tensor(),
        geo.cell_bytes(),
    ) else {
        return Ok(false);
    };
    if cell.len() as u64 != cell_bytes {
        return Ok(false);
    }
    let conv_shape = geo.conv_shape();
    let rec_shape = geo.recurrent_shape();
    for (&layer_idx, blob) in layers.iter().zip(cell.chunks_exact_mut(bytes_per_tensor)) {
        let Some(Qwen3_5LayerCache::Linear(arrays)) = caches.get(layer_idx) else {
            return Ok(false);
        };
        let (Some(conv), Some(rec)) = (arrays.get(0), arrays.get(1)) else {
            return Ok(false);
        };
        let (conv_out, rec_out) = blob.split_at_mut(conv_bytes);
        if !encode_array(conv, dtype, &conv_shape, conv_out)?
            || !encode_array(rec, RECURRENT_DTYPE, &rec_shape, rec_out)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Rebuild one GDN array from a byte slice of the layer blob.
fn decode_array(
    bytes: &[u8],
    dtype: DType,
    shape: &[i64],
    elements: usize,
) -> Result<Option<MxArray>> {
    let esz = element_size(dtype);
    if bytes.len() != elements.saturating_mul(esz) {
        return Ok(None);
    }
    let array = match dtype {
        DType::BFloat16 | DType::Float16 => {
            let raw: Vec<u16> = bytes
                .as_chunks::<{ std::mem::size_of::<u16>() }>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            if dtype == DType::BFloat16 {
                MxArray::from_bfloat16(&raw, shape)?
            } else {
                MxArray::from_float16(&raw, shape)?
            }
        }
        DType::Float32 => {
            let raw: Vec<f32> = bytes
                .as_chunks::<{ std::mem::size_of::<f32>() }>()
                .0
                .iter()
                .map(|quad| f32::from_le_bytes(*quad))
                .collect();
            MxArray::from_float32(&raw, shape)?
        }
        _ => return Ok(None),
    };
    Ok(Some(array))
}

/// Rebuild the full-length layer-cache vector from a GDN cell written by
/// [`encode_into`]. Full-attention layers become fresh
/// [`Qwen3_5LayerCache::FullAttention`] shells (their K/V lives in the paged
/// pool). `None` when `cell` is not this geometry's cell.
#[allow(dead_code)]
pub fn decode_caches(
    config: &Qwen3_5Config,
    geo: &GdnSidecarGeometry,
    cell: &[u8],
) -> Result<Option<Vec<Qwen3_5LayerCache>>> {
    let layers = gdn_layers(config);
    if layers.len() != geo.gdn_layers as usize {
        return Ok(None);
    }
    let (
        Some(dtype),
        Some(conv_elements),
        Some(rec_elements),
        Some(conv_bytes),
        Some(bytes_per_tensor),
        Some(cell_bytes),
    ) = (
        geo.dtype(),
        geo.conv_elements(),
        geo.recurrent_elements(),
        geo.conv_bytes(),
        geo.bytes_per_tensor(),
        geo.cell_bytes(),
    )
    else {
        return Ok(None);
    };
    if cell.len() as u64 != cell_bytes {
        return Ok(None);
    }
    let conv_shape = geo.conv_shape();
    let rec_shape = geo.recurrent_shape();

    let mut caches: Vec<Qwen3_5LayerCache> = Qwen3_5LayerCache::fresh_layer_caches(config);
    for (&layer_idx, blob) in layers.iter().zip(cell.chunks_exact(bytes_per_tensor)) {
        let (conv_slice, rec_slice) = blob.split_at(conv_bytes);
        let Some(conv) = decode_array(conv_slice, dtype, &conv_shape, conv_elements)? else {
            return Ok(None);
        };
        let Some(rec) = decode_array(rec_slice, RECURRENT_DTYPE, &rec_shape, rec_elements)? else {
            return Ok(None);
        };
        let Some(Qwen3_5LayerCache::Linear(arrays)) = caches.get_mut(layer_idx) else {
            return Ok(None);
        };
        arrays.set(0, conv)?;
        arrays.set(1, rec)?;
    }
    Ok(Some(caches))
}
