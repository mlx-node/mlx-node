/**
 * SafeTensors Format Loader
 *
 * Loads weights from the SafeTensors format (https://github.com/huggingface/safetensors).
 *
 * SafeTensors Format:
 * - 8 bytes: Header length N (u64, little-endian)
 * - N bytes: JSON header with tensor metadata
 * - Remaining bytes: Raw tensor data in the order specified in header
 *
 * Header JSON format:
 * {
 *   "tensor_name": {
 *     "dtype": "F32"|"F16"|"BF16"|"I32"|...,
 *     "shape": [dim1, dim2, ...],
 *     "data_offsets": [start, end]
 *   },
 *   ...
 *   "__metadata__": { ... }  // Optional metadata
 * }
 */
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Weak};

use napi::bindgen_prelude::*;
use serde::{Deserialize, Serialize};

use crate::array::{DType, MxArray, MxHandle};

/// Supported tensor data types in SafeTensors format
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[allow(non_camel_case_types)]
pub enum SafeTensorDType {
    F32,     // float32
    F16,     // float16
    BF16,    // bfloat16
    I32,     // int32
    I64,     // int64
    U8,      // uint8
    U32,     // uint32 (packed quantized weights)
    I8,      // int8
    F64,     // float64
    BOOL,    // boolean
    F8_E4M3, // FP8 E4M3 (8-bit float, used by DeepSeek/Qwen FP8 models)
}

impl SafeTensorDType {
    /// Get the byte size of this dtype
    pub fn byte_size(&self) -> usize {
        match self {
            SafeTensorDType::F32 => 4,
            SafeTensorDType::F16 => 2,
            SafeTensorDType::BF16 => 2,
            SafeTensorDType::I32 => 4,
            SafeTensorDType::I64 => 8,
            SafeTensorDType::U8 => 1,
            SafeTensorDType::U32 => 4,
            SafeTensorDType::I8 => 1,
            SafeTensorDType::F64 => 8,
            SafeTensorDType::BOOL => 1,
            SafeTensorDType::F8_E4M3 => 1,
        }
    }
}

/// Tensor metadata from SafeTensors header
#[derive(Debug, Clone, Deserialize)]
pub struct TensorInfo {
    pub dtype: SafeTensorDType,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2], // [start, end]
}

impl TensorInfo {
    /// Calculate the total number of elements
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Calculate expected byte size
    pub fn byte_size(&self) -> usize {
        self.numel() * self.dtype.byte_size()
    }

    /// Validate that offsets match expected size
    pub fn validate(&self) -> Result<()> {
        let expected_bytes = self.byte_size();
        let actual_bytes = self.data_offsets[1] - self.data_offsets[0];

        if expected_bytes != actual_bytes {
            return Err(Error::from_reason(format!(
                "Tensor size mismatch: expected {} bytes, got {}",
                expected_bytes, actual_bytes
            )));
        }

        Ok(())
    }
}

/// SafeTensors file structure
pub struct SafeTensorsFile {
    pub tensors: HashMap<String, TensorInfo>,
    pub metadata: Option<serde_json::Value>,
    data_offset: usize, // Offset where tensor data begins
}

impl SafeTensorsFile {
    /// Load SafeTensors file from path
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| Error::from_reason(format!("Failed to open file: {}", e)))?;

        // Read header length (first 8 bytes, little-endian u64)
        let mut header_len_bytes = [0u8; 8];
        file.read_exact(&mut header_len_bytes)
            .map_err(|e| Error::from_reason(format!("Failed to read header length: {}", e)))?;

        let header_len = u64::from_le_bytes(header_len_bytes) as usize;

        // Validate header length (prevent absurdly large allocations)
        if header_len > 100_000_000 {
            // 100MB max header
            return Err(Error::from_reason(format!(
                "Invalid header length: {} bytes (too large)",
                header_len
            )));
        }

        // Read header JSON
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| Error::from_reason(format!("Failed to read header: {}", e)))?;

        let header_str = String::from_utf8(header_bytes)
            .map_err(|e| Error::from_reason(format!("Invalid UTF-8 in header: {}", e)))?;

        // Parse JSON header
        let header: serde_json::Value = serde_json::from_str(&header_str)
            .map_err(|e| Error::from_reason(format!("Failed to parse header JSON: {}", e)))?;

        let header_obj = header
            .as_object()
            .ok_or_else(|| Error::from_reason("Header must be a JSON object".to_string()))?;

        // Extract tensors and metadata
        let mut tensors = HashMap::new();
        let mut metadata = None;

        for (key, value) in header_obj.iter() {
            if key == "__metadata__" {
                metadata = Some(value.clone());
            } else {
                // Parse tensor info
                let tensor_info: TensorInfo =
                    serde_json::from_value(value.clone()).map_err(|e| {
                        Error::from_reason(format!(
                            "Failed to parse tensor info for {}: {}",
                            key, e
                        ))
                    })?;

                // Validate tensor info
                tensor_info.validate()?;

                tensors.insert(key.clone(), tensor_info);
            }
        }

        // Data starts after header
        let data_offset = 8 + header_len;

        Ok(SafeTensorsFile {
            tensors,
            metadata,
            data_offset,
        })
    }

    /// Load all tensors into MxArrays
    pub fn load_tensors<P: AsRef<Path>>(&self, path: P) -> Result<HashMap<String, MxArray>> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| Error::from_reason(format!("Failed to open file: {}", e)))?;

        let mut result = HashMap::new();

        for (name, info) in self.tensors.iter() {
            let array = self.load_tensor(&mut file, name, info)?;
            result.insert(name.clone(), array);
        }

        Ok(result)
    }

    /// Load a single tensor
    fn load_tensor(&self, file: &mut File, name: &str, info: &TensorInfo) -> Result<MxArray> {
        // Seek to tensor data
        let absolute_offset = self.data_offset + info.data_offsets[0];
        file.seek(SeekFrom::Start(absolute_offset as u64))
            .map_err(|e| Error::from_reason(format!("Failed to seek to tensor {}: {}", name, e)))?;

        // Read tensor data
        let byte_size = info.byte_size();
        let mut buffer = vec![0u8; byte_size];
        file.read_exact(&mut buffer).map_err(|e| {
            Error::from_reason(format!("Failed to read tensor data for {}: {}", name, e))
        })?;

        // Convert to MxArray based on dtype
        let shape: Vec<i64> = info.shape.iter().map(|&x| x as i64).collect();

        match &info.dtype {
            SafeTensorDType::F32 => {
                // Convert bytes to f32 array
                let float_data = bytes_to_f32(&buffer);
                MxArray::from_float32(&float_data, &shape)
            }
            SafeTensorDType::F16 => {
                // Load f16 directly without f32 conversion - saves ~2x memory
                let u16_data = bytes_to_u16(&buffer);
                MxArray::from_float16(&u16_data, &shape)
            }
            SafeTensorDType::BF16 => {
                // Load bf16 directly without f32 conversion - saves ~2x memory
                // Previously this created 3 copies: f32 Vec + f32 MxArray + bf16 MxArray
                // Now we create just 1 copy: bf16 MxArray directly from raw bytes
                let u16_data = bytes_to_u16(&buffer);
                MxArray::from_bfloat16(&u16_data, &shape)
            }
            SafeTensorDType::I32 => {
                // Convert bytes to i32 array
                let int_data = bytes_to_i32(&buffer);
                MxArray::from_int32(&int_data, &shape)
            }
            SafeTensorDType::F8_E4M3 | SafeTensorDType::U8 => {
                // Load as raw uint8 - FP8 dequantization or MXFP8 scales
                MxArray::from_uint8(&buffer, &shape)
            }
            SafeTensorDType::I8 => {
                // Load as raw int8 - sym8 per-channel symmetric quantized
                // weights. Bit-reinterpret the bytes (from_int8), NOT
                // from_uint8 + astype (that converts numerically: 0xFF would
                // become 255, not -1).
                let i8_data: &[i8] = unsafe {
                    std::slice::from_raw_parts(buffer.as_ptr() as *const i8, buffer.len())
                };
                MxArray::from_int8(i8_data, &shape)
            }
            SafeTensorDType::U32 => {
                // Load as uint32 - packed quantized weights
                let u32_data = bytes_to_u32(&buffer);
                MxArray::from_uint32(&u32_data, &shape)
            }
            _ => Err(Error::from_reason(format!(
                "Unsupported dtype for tensor {}: {:?}. Supported: F32, F16, BF16, I8, I32, U8, U32, F8_E4M3",
                name, info.dtype
            ))),
        }
    }

    /// Get information about all tensors
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Get total number of parameters
    pub fn num_parameters(&self) -> usize {
        self.tensors.values().map(|t| t.numel()).sum()
    }
}

// Helper functions for byte conversion

/// Convert bytes to f32 array (little-endian)
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Convert bytes to i32 array (little-endian)
fn bytes_to_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

/// Convert bytes to u32 array (little-endian)
/// Used for packed quantized weight loading
fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

/// Convert bytes to u16 array (little-endian)
/// Used for direct bf16/f16 loading without f32 conversion
fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| u16::from_le_bytes(*chunk))
        .collect()
}

// ============================================================================
// SafeTensors Writer
// ============================================================================

/// Maximum shard size in bytes (5 GB), matching mlx-lm and mlx-vlm.
const MAX_SHARD_SIZE: usize = 5 << 30;

/// Default minimum byte size at which a passthrough tensor is written by
/// reading the source file directly instead of materializing it through MLX.
///
/// Chosen safely below the smallest real Metal per-buffer cap (3.5 GiB on the
/// memory-constrained CI runner that triggered the original OOM). A whole-tensor
/// MLX `eval()` over a tensor at or above this size risks allocating one Metal
/// buffer that trips `metal::malloc`. Below it, the normal `array_to_bytes`
/// path is unchanged.
const DEFAULT_RAW_PASSTHROUGH_THRESHOLD_BYTES: u64 = 2 << 30; // 2 GiB

/// Resolve the raw-passthrough byte threshold, honoring the
/// `MLX_CONVERT_RAW_THRESHOLD_BYTES` override (used by tests / large-tensor
/// debugging). Falls back to [`DEFAULT_RAW_PASSTHROUGH_THRESHOLD_BYTES`] when
/// the var is unset or unparseable.
fn raw_passthrough_threshold_bytes() -> u64 {
    std::env::var("MLX_CONVERT_RAW_THRESHOLD_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_RAW_PASSTHROUGH_THRESHOLD_BYTES)
}

/// Where to find a dest tensor's raw bytes in a SOURCE safetensors file.
///
/// A dest tensor is eligible for this path only when convert proved it is an
/// unmodified passthrough of a source tensor (same MLX array handle after
/// sanitize ⇒ no astype / quant / slice / stack happened) AND it is a 2-byte
/// float (bf16/f16), whose safetensors on-disk encoding is a pure
/// little-endian bit layout identical to what the MLX writer would emit.
/// The bytes are therefore byte-identical to `array_to_bytes` by construction.
#[derive(Debug, Clone)]
pub struct PassthroughSource {
    /// Absolute path to the source safetensors shard file.
    pub file_path: std::path::PathBuf,
    /// Absolute byte offset of this tensor's data within the file
    /// (`8 + header_len + data_offsets[begin]`).
    pub file_offset: u64,
    /// Tensor byte length (`data_offsets[end] - data_offsets[begin]`).
    pub byte_len: usize,
    /// Source dtype, used as a cheap pre-read guard against the dest header.
    pub dtype: DType,
}

/// A recorded source tensor's provenance, keyed during convert by the loaded
/// MLX array's raw handle pointer.
///
/// `alive` is weak on purpose. It still proves identity — an entry whose source
/// was dropped fails to upgrade, so a recycled handle address can never match as
/// a false passthrough — but it does not keep the source resident. A strong
/// clone did: this map lives until immediately before the save, so any recorded
/// tensor that convert later transforms or quantizes had its dense bytes pinned
/// for the whole run.
pub struct SourceProvenance {
    alive: Weak<MxHandle>,
    pub source: PassthroughSource,
}

impl SourceProvenance {
    /// True when `dest` is the very array this entry was recorded for.
    ///
    /// A failed upgrade means the source is gone, which is exactly when its
    /// handle address may have been recycled by a later allocation.
    pub fn matches(&self, dest: &MxArray) -> bool {
        self.alive
            .upgrade()
            .is_some_and(|handle| Arc::ptr_eq(&handle, &dest.handle))
    }
}

/// For one SOURCE safetensors file, record the on-disk location of every tensor
/// that is still present (by name) in `loaded`, keyed by the loaded MLX array's
/// raw handle pointer (as `usize`).
///
/// This is the basis of convert's passthrough provenance: the handle pointer is
/// stable for the lifetime of the lazily-loaded array, and a pure HashMap rename
/// preserves it (move, no clone of the underlying array), whereas any transform
/// (`astype` / quantize / slice / stack) constructs a NEW array with a new
/// handle. So a dest tensor whose handle is still in this map is provably an
/// unmodified passthrough of this file's tensor.
///
/// Only 2-byte float source tensors (bf16/f16) are recorded — their safetensors
/// on-disk bytes are a pure little-endian bit layout byte-identical to what the
/// MLX writer emits. Other dtypes are excluded conservatively.
///
/// Tensors below [`raw_passthrough_threshold_bytes`] are also excluded. The
/// writer's raw path demands `dest_len >= raw_threshold` AND
/// `src.byte_len == dest_len`, so a smaller entry can never be consulted.
/// Excluding a tensor cannot produce a false passthrough: an entry that was
/// never inserted has no pointer for a recycled address to collide with.
pub fn record_passthrough_sources<P: AsRef<Path>>(
    source_file: P,
    loaded: &HashMap<String, MxArray>,
    out: &mut HashMap<usize, SourceProvenance>,
) -> Result<()> {
    record_passthrough_sources_with(source_file, loaded, out, raw_passthrough_threshold_bytes())
}

/// [`record_passthrough_sources`] with the size gate lifted into an argument.
///
/// The threshold is a parameter purely so it is assertable without
/// `std::env::set_var`, which is `unsafe` against any concurrent `getenv` and
/// would also reach the sibling tests that call [`save_safetensors`], since the
/// writer resolves the same variable on its own raw path.
pub(crate) fn record_passthrough_sources_with<P: AsRef<Path>>(
    source_file: P,
    loaded: &HashMap<String, MxArray>,
    out: &mut HashMap<usize, SourceProvenance>,
    raw_threshold: u64,
) -> Result<()> {
    let path = source_file.as_ref();
    let st = SafeTensorsFile::load(path)?;
    for (name, info) in st.tensors.iter() {
        let Some(array) = loaded.get(name) else {
            continue;
        };
        // Only bf16/f16 — see fn doc.
        let dtype = match info.dtype {
            SafeTensorDType::BF16 => DType::BFloat16,
            SafeTensorDType::F16 => DType::Float16,
            _ => continue,
        };
        let byte_len = info.data_offsets[1] - info.data_offsets[0];
        // Unusable below the writer's size gate. See fn doc.
        if (byte_len as u64) < raw_threshold {
            continue;
        }
        let file_offset = (st.data_offset + info.data_offsets[0]) as u64;
        // Weak, not a clone: see `SourceProvenance`.
        out.insert(
            array.as_raw_ptr() as usize,
            SourceProvenance {
                alive: Arc::downgrade(&array.handle),
                source: PassthroughSource {
                    file_path: path.to_path_buf(),
                    file_offset,
                    byte_len,
                    dtype,
                },
            },
        );
    }
    Ok(())
}

/// Read a passthrough tensor's raw bytes straight from the source file via FFI,
/// constructing no MLX array (so no Metal per-buffer cap applies). The host
/// `Vec` is sized to the tensor; host RAM has no per-buffer cap.
fn read_passthrough_bytes(src: &PassthroughSource) -> Result<Vec<u8>> {
    use mlx_sys as sys;

    let path_str = src
        .file_path
        .to_str()
        .ok_or_else(|| Error::from_reason("Passthrough source path is not valid UTF-8"))?;
    let c_path = std::ffi::CString::new(path_str)
        .map_err(|_| Error::from_reason("Passthrough source path contains null byte"))?;

    let mut buf = vec![0u8; src.byte_len];
    let ok = unsafe {
        sys::mlx_safetensor_read_raw(
            c_path.as_ptr(),
            src.file_offset,
            buf.as_mut_ptr(),
            buf.len(),
        )
    };
    if !ok {
        return Err(Error::from_reason(format!(
            "Failed to read passthrough tensor bytes from {} (offset={}, len={})",
            path_str, src.file_offset, src.byte_len
        )));
    }
    Ok(buf)
}

/// Load a dense bf16 2-D tensor as axis-0 row shards, each `<= shard_byte_budget`
/// bytes, streaming the rows straight from the source file (no whole-tensor MLX
/// array is ever built, so the Metal per-buffer cap never applies).
///
/// Returns `(shards, rows_per_shard)`: `shards` concatenated along axis 0 equal
/// the full `[vocab, cols]` table; `rows_per_shard` is the uniform axis-0 stride
/// (every shard but the last has exactly this many rows). Used for tables like
/// gemma-4-E2B's ~4GB `embed_tokens_per_layer.weight` that exceed the cap.
/// The canonical checkpoint `.safetensors` under `dir`, matching exactly what
/// the main loader (`crate::engine::persistence::load_all_safetensors`) reads:
/// a single `weights.safetensors`/`model.safetensors` when present, otherwise
/// the sorted `model-*-of-*.safetensors` shards. Stray or auxiliary
/// `.safetensors` files in the directory are deliberately ignored so a sharded
/// lookup resolves against the same files that produced the sanitized params.
pub(crate) fn checkpoint_safetensors_files(
    dir: &std::path::Path,
) -> Result<Vec<std::path::PathBuf>> {
    for single in ["weights.safetensors", "model.safetensors"] {
        let p = dir.join(single);
        if p.exists() {
            return Ok(vec![p]);
        }
    }
    let mut shards: Vec<std::path::PathBuf> = Vec::new();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| Error::from_reason(format!("Failed to read model directory: {e}")))?;
    for entry in entries {
        let entry = entry
            .map_err(|e| Error::from_reason(format!("Failed to read directory entry: {e}")))?;
        let name = entry.file_name().to_string_lossy().to_string();
        let is_shard = (name.starts_with("model-") || name.starts_with("model.safetensors-"))
            && name.ends_with(".safetensors")
            && name.contains("-of-");
        if is_shard {
            shards.push(entry.path());
        }
    }
    shards.sort();
    Ok(shards)
}

pub(crate) fn load_bf16_tensor_sharded(
    model_dir: &std::path::Path,
    key: &str,
    shard_byte_budget: usize,
) -> Result<(Vec<MxArray>, i64)> {
    use mlx_sys as sys;

    // Locate the file holding `key`, reading only each file's header for the
    // data offset + shape + dtype, and only over the canonical checkpoint files
    // (`checkpoint_safetensors_files`) so a stray `.safetensors` can neither win
    // the lookup nor abort it. `key` is the sanitized (prefix-stripped) name,
    // but checkpoints store tensors under their raw names (gemma-4 wraps
    // everything in `model.language_model.`). Resolution is decided GLOBALLY
    // across the shard files rather than file-by-file — file order is
    // unspecified and a tensor lives in exactly one shard:
    //   * an exact `key` match anywhere wins over any `*.{key}` suffix match;
    //   * a `*.{key}` suffix match is taken only when no exact match exists;
    //   * 2+ exact matches, or 2+ suffix matches with no exact, is a loud error
    //     rather than silently gathering the wrong tensor.
    let suffix = format!(".{key}");
    let mut exact: Vec<(std::path::PathBuf, TensorInfo, usize)> = Vec::new();
    let mut suffixed: Vec<(std::path::PathBuf, String, TensorInfo, usize)> = Vec::new();
    for p in checkpoint_safetensors_files(model_dir)? {
        let st = SafeTensorsFile::load(&p)?;
        if let Some(info) = st.tensors.get(key) {
            exact.push((p.clone(), info.clone(), st.data_offset));
        }
        for (name, info) in &st.tensors {
            if name != key && name.ends_with(&suffix) {
                suffixed.push((p.clone(), name.clone(), info.clone(), st.data_offset));
            }
        }
    }
    let (file_path, info, data_offset) = if exact.len() > 1 {
        return Err(Error::from_reason(format!(
            "tensor {key} appears as an exact key in {} safetensors under {model_dir:?}; refusing to guess",
            exact.len()
        )));
    } else if let Some(hit) = exact.pop() {
        hit
    } else if suffixed.len() > 1 {
        let names: Vec<&str> = suffixed
            .iter()
            .map(|(_, name, _, _)| name.as_str())
            .collect();
        return Err(Error::from_reason(format!(
            "ambiguous `*.{key}` suffix matched {} tensors under {model_dir:?}: {names:?}; refusing to guess",
            names.len()
        )));
    } else if let Some((p, _name, info, off)) = suffixed.pop() {
        (p, info, off)
    } else {
        return Err(Error::from_reason(format!(
            "tensor {key} (or a `*.{key}` suffix) not found in any safetensors under {model_dir:?}"
        )));
    };

    if !matches!(info.dtype, SafeTensorDType::BF16) {
        return Err(Error::from_reason(format!(
            "load_bf16_tensor_sharded: {key} is {:?}, expected BF16",
            info.dtype
        )));
    }
    if info.shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "load_bf16_tensor_sharded: {key} is {}-D, expected 2-D",
            info.shape.len()
        )));
    }
    let vocab = info.shape[0] as i64;
    let cols = info.shape[1] as i64;
    let row_bytes = cols as usize * 2; // bf16 = 2 bytes/element
    if row_bytes == 0 {
        return Err(Error::from_reason(format!(
            "load_bf16_tensor_sharded: {key} has zero columns"
        )));
    }
    let rows_per_shard = ((shard_byte_budget / row_bytes).max(1)) as i64;
    // Absolute file offset where this tensor's data begins.
    let tensor_base = (data_offset + info.data_offsets[0]) as u64;

    let path_str = file_path
        .to_str()
        .ok_or_else(|| Error::from_reason("safetensors path is not valid UTF-8"))?;
    let c_path = std::ffi::CString::new(path_str)
        .map_err(|_| Error::from_reason("safetensors path contains a null byte"))?;

    let mut shards: Vec<MxArray> = Vec::new();
    let mut base: i64 = 0;
    while base < vocab {
        let rows_s = (vocab - base).min(rows_per_shard);
        let shard_offset = tensor_base + (base as u64) * (row_bytes as u64);
        let shard_len = rows_s as usize * row_bytes;
        let mut buf = vec![0u8; shard_len];
        let ok = unsafe {
            sys::mlx_safetensor_read_raw(c_path.as_ptr(), shard_offset, buf.as_mut_ptr(), buf.len())
        };
        if !ok {
            return Err(Error::from_reason(format!(
                "Failed to read shard of {key} from {path_str} (offset={shard_offset}, len={shard_len})"
            )));
        }
        let u16_data = bytes_to_u16(&buf);
        shards.push(MxArray::from_bfloat16(&u16_data, &[rows_s, cols])?);
        base += rows_s;
    }
    Ok((shards, rows_per_shard))
}

/// Snapshot MLX's allocator counters in MB. Returns `(active, peak, cache)`.
/// Each accessor is fallible (returns -1 if the Metal allocator is
/// uninitialised, e.g. CPU-only host or convert path that never touched the
/// GPU), in which case we report `0` so the log line still emits cleanly.
fn current_mlx_memory_stats_mb() -> (u64, u64, u64) {
    use mlx_sys as sys;
    let to_mb = |bytes: u64| bytes / (1u64 << 20);
    let mut active: u64 = 0;
    let mut peak: u64 = 0;
    let mut cache: u64 = 0;
    unsafe {
        let _ = sys::mlx_get_active_memory(&mut active);
        let _ = sys::mlx_get_peak_memory(&mut peak);
        let _ = sys::mlx_get_cache_memory(&mut cache);
    }
    (to_mb(active), to_mb(peak), to_mb(cache))
}

/// Save tensors to SafeTensors format.
///
/// Uses a two-pass streaming approach to avoid materializing all tensor bytes
/// in memory at once — critical for large models (e.g. 27B params / 52 GB).
///
/// Pass 1: Compute byte sizes from array metadata (no evaluation), build header.
/// Pass 2: Write header, then stream each tensor's bytes to disk one at a time.
///
/// `tensors` is borrowed `&mut` so each entry can be `.remove(name)`d after
/// its bytes hit disk. Dropping the `MxArray` releases the MLX-allocated
/// backing buffer immediately, which is critical for very large MoE
/// checkpoints — otherwise materialized contiguous buffers for 144+ expert
/// tensors stay live across the whole sharded save and exhaust RAM
/// (observed: 162 GB MLX active memory at shard 34 of 49 on a 128 GB host,
/// triggering silent OOM-kill).
fn save_safetensors_single<P: AsRef<Path>>(
    path: P,
    tensors: &mut HashMap<String, MxArray>,
    names: &[String],
    metadata: Option<serde_json::Value>,
    passthrough: Option<&HashMap<String, PassthroughSource>>,
) -> Result<()> {
    use std::io::{BufWriter, Write};

    let raw_threshold = raw_passthrough_threshold_bytes();

    // --- Pass 1: Build header from metadata only (no tensor evaluation) ---
    let mut header = serde_json::Map::new();
    let mut current_offset = 0usize;

    for name in names {
        let array = tensors
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("tensor '{name}' missing from map")))?;
        let shape = array.shape()?;
        let shape_vec: Vec<usize> = shape.as_ref().iter().map(|&x| x as usize).collect();
        let dtype = array.dtype()?;

        // Compute byte size without evaluating the array
        let size = array.size()? as usize;
        let byte_size = size * dtype.byte_size();

        let tensor_info = serde_json::json!({
            "dtype": dtype_to_safetensor_str(dtype),
            "shape": shape_vec,
            "data_offsets": [current_offset, current_offset + byte_size]
        });

        header.insert(name.clone(), tensor_info);
        current_offset += byte_size;
    }

    if let Some(meta) = metadata {
        header.insert("__metadata__".to_string(), meta);
    }

    let header_json = serde_json::to_string(&header)
        .map_err(|e| Error::from_reason(format!("Failed to serialize header: {}", e)))?;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    // --- Pass 2: Stream header + tensor data to file ---
    let file = File::create(path.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to create file: {}", e)))?;
    let mut writer = BufWriter::new(file);

    writer
        .write_all(&header_len.to_le_bytes())
        .map_err(|e| Error::from_reason(format!("Failed to write header length: {}", e)))?;

    writer
        .write_all(header_bytes)
        .map_err(|e| Error::from_reason(format!("Failed to write header: {}", e)))?;

    // Stream each tensor: materialize → write → drop.
    // - DEBUG: per-tensor timing (off in production)
    // - INFO:  any single tensor that took >2 s to materialize, since on a
    //          GPU stream that means we're approaching the macOS Metal
    //          command-buffer watchdog (~5 s) and on a CPU stream it means
    //          we're likely paging in a cold mmap region — both are signal
    //          you want in production logs.
    let trace_enabled = tracing::enabled!(tracing::Level::DEBUG);
    for name in names {
        let array = tensors
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("tensor '{name}' missing from map")))?;
        let t0 = std::time::Instant::now();
        if trace_enabled {
            let dtype = array.dtype().ok();
            let shape = array.shape().ok();
            tracing::debug!(
                tensor = %name,
                ?dtype,
                shape = ?shape.as_ref().map(|s| s.as_ref().to_vec()),
                "materializing tensor"
            );
        }
        // Compute this tensor's dest byte size + dtype from metadata (no eval).
        // Used both to gate the raw-passthrough path by size and to validate a
        // passthrough source against the dest header before trusting the file.
        let dest_dtype = array.dtype().ok();
        let dest_byte_size = match (array.size().ok(), dest_dtype) {
            (Some(size), Some(dt)) => Some(size as usize * dt.byte_size()),
            _ => None,
        };

        // Oversized passthrough fast path: for a verified unmodified passthrough
        // of a source tensor whose byte size exceeds the threshold, read its
        // bytes straight from the source file (no MLX array → no Metal
        // per-buffer cap). Only taken when the source's dtype + byte length
        // match the dest header exactly; any mismatch falls back to the
        // standard `array_to_bytes` path.
        let raw_bytes = match (
            passthrough.and_then(|m| m.get(name)),
            dest_byte_size,
            dest_dtype,
        ) {
            (Some(src), Some(dest_len), Some(dest_dt))
                if dest_len as u64 >= raw_threshold
                    && src.byte_len == dest_len
                    && src.dtype == dest_dt =>
            {
                let bytes = read_passthrough_bytes(src).map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to read passthrough tensor '{}' from source: {}",
                        name, e
                    ))
                })?;
                tracing::info!(
                    tensor = %name,
                    bytes = bytes.len(),
                    source = %src.file_path.display(),
                    "wrote oversized tensor via direct source file read (bypassed MLX)"
                );
                if std::env::var("MLX_CONVERT_RAW_DEBUG").is_ok() {
                    eprintln!(
                        "[raw-passthrough] tensor={} bytes={} source={}",
                        name,
                        bytes.len(),
                        src.file_path.display()
                    );
                }
                Some(bytes)
            }
            _ => None,
        };

        let bytes = match raw_bytes {
            Some(b) => b,
            None => array_to_bytes(array).map_err(|e| {
                let dtype = array.dtype().ok();
                let shape = array.shape().ok();
                Error::from_reason(format!(
                    "Failed to serialize tensor '{}' (dtype={:?}, shape={:?}): {}",
                    name,
                    dtype,
                    shape.as_ref().map(|s| s.as_ref()),
                    e
                ))
            })?,
        };
        let elapsed = t0.elapsed();
        if trace_enabled {
            tracing::debug!(
                tensor = %name,
                bytes = bytes.len(),
                elapsed_ms = elapsed.as_millis() as u64,
                "tensor written"
            );
        } else if elapsed.as_millis() >= 2000 {
            tracing::info!(
                tensor = %name,
                bytes = bytes.len(),
                elapsed_ms = elapsed.as_millis() as u64,
                "slow tensor materialization"
            );
        }
        writer
            .write_all(&bytes)
            .map_err(|e| Error::from_reason(format!("Failed to write tensor {}: {}", name, e)))?;
        drop(bytes);

        // Release the MLX backing buffer for this tensor now that its bytes
        // are on disk. See the function-level doc on `tensors: &mut` for the
        // reason this is load-bearing on huge MoE checkpoints.
        tensors.remove(name);
    }

    writer
        .flush()
        .map_err(|e| Error::from_reason(format!("Failed to flush file: {}", e)))?;

    Ok(())
}

/// Save tensors to a single SafeTensors file (legacy API for non-sharded use cases).
///
/// Note: drains `tensors` as it writes — see `save_safetensors_single`'s docs.
pub fn save_safetensors<P: AsRef<Path>>(
    path: P,
    tensors: &mut HashMap<String, MxArray>,
    metadata: Option<serde_json::Value>,
) -> Result<()> {
    let mut names: Vec<String> = tensors.keys().cloned().collect();
    names.sort();
    save_safetensors_single(path, tensors, &names, metadata, None)
}

/// Save tensors as sharded SafeTensors files with an index, matching mlx-lm/mlx-vlm output.
///
/// - Splits into 5GB shards: `model-00001-of-XXXXX.safetensors`
/// - If total size ≤ 5GB, writes a single `model.safetensors`
/// - Always writes `model.safetensors.index.json` with `{metadata: {total_size}, weight_map}`
/// - SafeTensors metadata is `{"format": "mlx"}` for compatibility
///
/// Note: drains `tensors` as it writes — see `save_safetensors_single`'s docs.
/// On return (success or failure) `tensors` may be partially drained; callers
/// shouldn't rely on its contents post-call.
pub fn save_safetensors_sharded(
    output_dir: &Path,
    tensors: &mut HashMap<String, MxArray>,
    passthrough: Option<&HashMap<String, PassthroughSource>>,
) -> Result<()> {
    use tracing::info;

    let metadata = serde_json::json!({"format": "mlx"});

    // Sort tensor names for deterministic output
    let mut all_names: Vec<String> = tensors.keys().cloned().collect();
    all_names.sort();

    // Compute per-tensor byte sizes
    let mut tensor_sizes: Vec<(String, usize)> = Vec::with_capacity(all_names.len());
    let mut total_size: usize = 0;
    for name in &all_names {
        let array = tensors
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("tensor '{name}' missing from map")))?;
        let size = array.size()? as usize;
        let byte_size = size * array.dtype()?.byte_size();
        tensor_sizes.push((name.clone(), byte_size));
        total_size += byte_size;
    }

    // Split into shards (greedy bin-packing like mlx-lm/mlx-vlm)
    let mut shards: Vec<Vec<String>> = Vec::new();
    let mut current_shard: Vec<String> = Vec::new();
    let mut current_size: usize = 0;

    for (name, byte_size) in &tensor_sizes {
        if !current_shard.is_empty() && current_size + byte_size > MAX_SHARD_SIZE {
            shards.push(std::mem::take(&mut current_shard));
            current_size = 0;
        }
        current_shard.push(name.clone());
        current_size += byte_size;
    }
    if !current_shard.is_empty() {
        shards.push(current_shard);
    }

    let num_shards = shards.len();
    info!(
        "Saving {} tensors ({:.2} GB) in {} shard(s)",
        all_names.len(),
        total_size as f64 / (1 << 30) as f64,
        num_shards
    );

    // Build weight_map and write each shard
    let mut weight_map: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();

    let convert_start = std::time::Instant::now();
    let mut bytes_written_total: u64 = 0;

    for (i, shard_names) in shards.iter().enumerate() {
        let shard_filename = if num_shards == 1 {
            "model.safetensors".to_string()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", i + 1, num_shards)
        };

        let shard_path = output_dir.join(&shard_filename);
        let mut shard_bytes: u64 = 0;
        for n in shard_names {
            let a = tensors
                .get(n)
                .ok_or_else(|| Error::from_reason(format!("tensor '{n}' missing from map")))?;
            shard_bytes += a.size()? * (a.dtype()?.byte_size() as u64);
        }
        info!(
            shard_index = i + 1,
            shard_count = num_shards,
            shard_file = %shard_filename,
            tensors = shard_names.len(),
            shard_mb = (shard_bytes as f64 / (1u64 << 20) as f64),
            "writing shard"
        );

        let shard_start = std::time::Instant::now();
        save_safetensors_single(
            &shard_path,
            tensors,
            shard_names,
            Some(metadata.clone()),
            passthrough,
        )?;
        let shard_elapsed = shard_start.elapsed();
        bytes_written_total += shard_bytes;
        let convert_elapsed_s = convert_start.elapsed().as_secs_f64().max(1e-6);

        // Snapshot MLX memory after each shard. Helps catch lazy-graph
        // accumulation, allocator leaks, or runaway page-cache growth that
        // could silently OOM the process mid-convert on huge MoE checkpoints.
        let (active_mb, peak_mb, cache_mb) = current_mlx_memory_stats_mb();
        info!(
            shard_index = i + 1,
            shard_count = num_shards,
            shard_file = %shard_filename,
            shard_ms = shard_elapsed.as_millis() as u64,
            shard_mb = (shard_bytes as f64 / (1u64 << 20) as f64),
            avg_mbps = (bytes_written_total as f64 / (1u64 << 20) as f64) / convert_elapsed_s,
            mlx_active_mb = active_mb,
            mlx_peak_mb = peak_mb,
            mlx_cache_mb = cache_mb,
            "shard written"
        );

        for name in shard_names {
            weight_map.insert(name.clone(), shard_filename.clone());
        }
    }

    // Write index file (always, even for single shard — matches mlx-lm behavior)
    let index = serde_json::json!({
        "metadata": {
            "total_size": total_size,
        },
        "weight_map": weight_map,
    });

    let index_path = output_dir.join("model.safetensors.index.json");
    let index_str = serde_json::to_string_pretty(&index)
        .map_err(|e| Error::from_reason(format!("Failed to serialize index: {}", e)))?;
    std::fs::write(&index_path, index_str)
        .map_err(|e| Error::from_reason(format!("Failed to write index: {}", e)))?;

    info!("  Wrote model.safetensors.index.json");

    Ok(())
}

/// Convert MxArray to bytes for SafeTensors format.
///
/// For bf16/f16 arrays, extracts raw 16-bit values directly via FFI instead of
/// round-tripping through f32, which would triple per-tensor memory usage.
fn array_to_bytes(array: &MxArray) -> Result<Vec<u8>> {
    let dtype = array.dtype()?;

    match dtype {
        DType::Float32 => {
            let data = array.to_float32()?;
            Ok(f32_to_bytes(&data))
        }
        DType::Float16 | DType::BFloat16 => {
            let u16_data = array.to_uint16_native()?;
            Ok(u16_to_bytes(&u16_data))
        }
        DType::Int32 => {
            let data = array.to_int32()?;
            Ok(i32_to_bytes(&data))
        }
        DType::Uint32 => {
            let data = array.to_uint32()?;
            Ok(data.iter().flat_map(|&x| x.to_le_bytes()).collect())
        }
        DType::Uint8 => {
            let data = array.to_uint8()?;
            Ok(data)
        }
        DType::Int8 => {
            // sym8 quantized weights: int8 bytes are bit-identical to their
            // unsigned reinterpretation, so the cast is lossless.
            let data = array.to_int8()?;
            Ok(data.into_iter().map(|x| x as u8).collect())
        }
    }
}

/// Convert dtype to SafeTensors string representation
fn dtype_to_safetensor_str(dtype: DType) -> String {
    match dtype {
        DType::Float32 => "F32".to_string(),
        DType::Float16 => "F16".to_string(),
        DType::BFloat16 => "BF16".to_string(),
        DType::Int32 => "I32".to_string(),
        DType::Uint32 => "U32".to_string(),
        DType::Uint8 => "U8".to_string(),
        DType::Int8 => "I8".to_string(),
    }
}

/// Convert f32 array to bytes (little-endian)
fn f32_to_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

/// Convert i32 array to bytes (little-endian)
fn i32_to_bytes(data: &[i32]) -> Vec<u8> {
    data.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

/// Convert u16 array to bytes (little-endian)
/// Used for writing bf16/f16 tensors extracted via direct FFI
fn u16_to_bytes(data: &[u16]) -> Vec<u8> {
    data.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

/// Active byte-size threshold above which SafeTensors loads bypass the OS
/// page cache (`F_NOCACHE`) on macOS. Returns `u64::MAX` when disabled or on
/// non-Apple platforms.
pub fn safetensors_nocache_threshold_bytes() -> u64 {
    unsafe { mlx_sys::mlx_safetensors_nocache_threshold_bytes() }
}

/// Load tensors from a safetensors file using MLX's native lazy loader.
/// Arrays are backed by deferred disk reads — data is only materialized on eval.
/// This uses near-zero memory at load time vs the eager `SafeTensorsFile::load_tensors`.
pub fn load_safetensors_lazy<P: AsRef<std::path::Path>>(
    path: P,
) -> Result<HashMap<String, crate::array::MxArray>> {
    load_safetensors_lazy_mode(path, 0)
}

fn load_safetensors_lazy_mode<P: AsRef<std::path::Path>>(
    path: P,
    nocache_mode: i32,
) -> Result<HashMap<String, crate::array::MxArray>> {
    use mlx_sys as sys;
    use std::collections::HashMap;

    let path_str = path
        .as_ref()
        .to_str()
        .ok_or_else(|| Error::from_reason("Path is not valid UTF-8"))?;
    let c_path = std::ffi::CString::new(path_str)
        .map_err(|_| Error::from_reason("Path contains null byte"))?;

    // Context struct passed through FFI callback
    struct LoadCtx {
        tensors: HashMap<String, crate::array::MxArray>,
    }

    unsafe extern "C-unwind" fn on_tensor(
        name: *const std::os::raw::c_char,
        name_len: usize,
        handle: *mut sys::mlx_array,
        ctx: *mut std::os::raw::c_void,
    ) {
        unsafe {
            let ctx = &mut *(ctx as *mut LoadCtx);
            let name_bytes = std::slice::from_raw_parts(name.cast::<u8>(), name_len);
            let name = String::from_utf8_lossy(name_bytes).to_string();
            if let Ok(arr) = crate::array::MxArray::from_handle(handle, "lazy_load") {
                ctx.tensors.insert(name, arr);
            }
        }
    }

    let mut ctx = LoadCtx {
        tensors: HashMap::new(),
    };

    let count = unsafe {
        sys::mlx_load_safetensors_with_nocache(
            c_path.as_ptr(),
            nocache_mode,
            on_tensor,
            &mut ctx as *mut LoadCtx as *mut std::os::raw::c_void,
        )
    };

    if count < 0 {
        return Err(Error::from_reason(format!(
            "Failed to load safetensors: {}",
            path_str
        )));
    }

    Ok(ctx.tensors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_byte_sizes() {
        assert_eq!(SafeTensorDType::F32.byte_size(), 4);
        assert_eq!(SafeTensorDType::F16.byte_size(), 2);
        assert_eq!(SafeTensorDType::BF16.byte_size(), 2);
        assert_eq!(SafeTensorDType::I32.byte_size(), 4);
    }

    #[test]
    fn test_bytes_to_f32() {
        let bytes = vec![0x00, 0x00, 0x80, 0x3f]; // 1.0 in little-endian f32
        let floats = bytes_to_f32(&bytes);
        assert_eq!(floats.len(), 1);
        assert_eq!(floats[0], 1.0);
    }

    #[test]
    fn test_bytes_to_i32() {
        let bytes = vec![0x0a, 0x00, 0x00, 0x00]; // 10 in little-endian i32
        let ints = bytes_to_i32(&bytes);
        assert_eq!(ints.len(), 1);
        assert_eq!(ints[0], 10);
    }

    // sym8 contract: an Int8 tensor written by save_safetensors must round-trip
    // bit-exactly through the eager SafeTensorsFile reader (I8 arm). Negative
    // values prove the bit-reinterpret path (from_uint8+astype would map
    // 0xFF -> 255, not -1).
    #[test]
    fn test_int8_save_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("st_i8_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("i8.safetensors");

        let vals: Vec<i8> = vec![-127, -1, 0, 1, 64, 127];
        let arr = MxArray::from_int8(&vals, &[2, 3]).unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::Int8);
        let mut tensors = HashMap::new();
        tensors.insert("w".to_string(), arr);
        save_safetensors(&path, &mut tensors, None).unwrap();

        let f = SafeTensorsFile::load(&path).unwrap();
        let loaded = f.load_tensors(&path).unwrap();
        let w = loaded.get("w").unwrap();
        assert_eq!(w.dtype().unwrap(), DType::Int8);
        assert_eq!(w.shape().unwrap().to_vec(), vec![2i64, 3]);
        assert_eq!(w.to_int8().unwrap(), vals);

        std::fs::remove_dir_all(&dir).ok();
    }

    // Byte-identity lock: a bf16 tensor's on-disk bytes read by the raw
    // source-file path (`mlx_safetensor_read_raw` via `read_passthrough_bytes`)
    // must be byte-identical to the bytes the MLX writer produces
    // (`array_to_bytes`). This is the invariant the convert OOM fix relies on —
    // routing an oversized passthrough tensor through the file read instead of
    // an MLX `eval()` must not change a single byte. Uses raw u16 bit patterns
    // (incl. NaN/Inf/denormal/sign-bit) to prove a pure bit-reinterpret, not a
    // numeric round-trip.
    #[test]
    fn test_passthrough_raw_read_matches_array_to_bytes_bf16() {
        let dir = std::env::temp_dir().join(format!("st_raw_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bf16.safetensors");

        // bf16 bit patterns: 0, +1.0, -1.0, +Inf, NaN, denormal, sign-only, max.
        let bits: Vec<u16> = vec![
            0x0000, 0x3F80, 0xBF80, 0x7F80, 0x7FC0, 0x0001, 0x8000, 0x7F7F, 0x4049, 0xC2F7, 0x1234,
            0xABCD,
        ];
        let arr = MxArray::from_bfloat16(&bits, &[3, 4]).unwrap();
        assert_eq!(arr.dtype().unwrap(), DType::BFloat16);
        let mut tensors = HashMap::new();
        tensors.insert("emb".to_string(), arr);
        save_safetensors(&path, &mut tensors, None).unwrap();

        // Parse the saved file header to locate the tensor's on-disk bytes.
        let st = SafeTensorsFile::load(&path).unwrap();
        let info = st.tensors.get("emb").unwrap();
        let byte_len = info.data_offsets[1] - info.data_offsets[0];
        let file_offset = (st.data_offset + info.data_offsets[0]) as u64;
        assert_eq!(byte_len, bits.len() * 2);

        // Path 1: MLX writer bytes via array_to_bytes on the reloaded array.
        let loaded = st.load_tensors(&path).unwrap();
        let mlx_bytes = array_to_bytes(loaded.get("emb").unwrap()).unwrap();

        // Path 2: raw source-file read via the new FFI.
        let raw_bytes = read_passthrough_bytes(&PassthroughSource {
            file_path: path.clone(),
            file_offset,
            byte_len,
            dtype: DType::BFloat16,
        })
        .unwrap();

        assert_eq!(
            raw_bytes, mlx_bytes,
            "raw source-file bytes must be byte-identical to the MLX writer bytes"
        );
        // And both must equal the original little-endian u16 input.
        let expected: Vec<u8> = bits.iter().flat_map(|&x| x.to_le_bytes()).collect();
        assert_eq!(raw_bytes, expected);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Provenance is only recorded for tensors the writer's raw path can
    /// actually use: below the threshold the writer never consults the entry.
    #[test]
    fn passthrough_provenance_skips_tensors_below_the_raw_threshold() {
        let dir = std::env::temp_dir().join(format!("st_prov_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");

        // Two bf16 tensors: "small" at 32 B, "big" at 512 B.
        let small = MxArray::from_bfloat16(&[0x3F80u16; 16], &[4, 4]).unwrap();
        let big = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert("small".to_string(), small);
        tensors.insert("big".to_string(), big);
        save_safetensors(&path, &mut tensors, None).unwrap();

        let loaded = SafeTensorsFile::load(&path)
            .unwrap()
            .load_tensors(&path)
            .unwrap();
        let small_ptr = loaded.get("small").unwrap().as_raw_ptr() as usize;
        let big_ptr = loaded.get("big").unwrap().as_raw_ptr() as usize;

        // Threshold between the two: 512 B >= 100 > 32 B.
        let mut out = HashMap::new();
        record_passthrough_sources_with(&path, &loaded, &mut out, 100).unwrap();

        assert!(
            out.contains_key(&big_ptr),
            "a tensor at or above the raw threshold must keep its provenance"
        );
        assert!(
            !out.contains_key(&small_ptr),
            "a sub-threshold tensor must NOT be recorded: the writer could never \
             use the entry"
        );
        assert_eq!(
            out.len(),
            1,
            "exactly one entry expected, got {}",
            out.len()
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Writes one bf16 tensor of `rows × cols` to a fresh temp dir and returns
    /// the dir plus the file path. Caller removes the dir.
    fn write_one_bf16_tensor(
        tag: &str,
        name: &str,
        rows: i64,
        cols: i64,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("st_prov_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let arr = MxArray::from_bfloat16(&vec![0x3F80u16; (rows * cols) as usize], &[rows, cols])
            .unwrap();
        let mut tensors = HashMap::new();
        tensors.insert(name.to_string(), arr);
        save_safetensors(&path, &mut tensors, None).unwrap();
        (dir, path)
    }

    /// The recorded entry must not own its source. Convert holds this map until
    /// immediately before the save, so a strong clone would keep every recorded
    /// tensor's dense bytes resident for the whole run.
    #[test]
    fn provenance_does_not_keep_its_source_resident() {
        use crate::array::memory::{get_active_memory, synchronize_and_clear_cache};

        // [4096, 8192] bf16 = 64 MiB. `get_active_memory` is process-wide, so
        // this measurement depends on `RUST_TEST_THREADS = "1"` in
        // `.cargo/config.toml`.
        const ROWS: i64 = 4096;
        const COLS: i64 = 8192;
        let dense = (ROWS * COLS) as f64 * 2.0;
        let (dir, path) = write_one_bf16_tensor("resident", "big", ROWS, COLS);

        synchronize_and_clear_cache();
        let baseline = get_active_memory();

        let loaded = SafeTensorsFile::load(&path)
            .unwrap()
            .load_tensors(&path)
            .unwrap();
        loaded.get("big").unwrap().eval();

        let mut out = HashMap::new();
        record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();
        // A recording that dropped the tensor would also free it, and would pass
        // the assertion below for the wrong reason.
        assert_eq!(out.len(), 1, "the tensor must have been recorded");

        synchronize_and_clear_cache();
        let with_dense = get_active_memory();

        // Instrument the control first: if the source never became resident,
        // the drop below would prove nothing.
        assert!(
            with_dense - baseline > dense * 0.5,
            "the source is not resident, so this test cannot measure a release: \
             baseline={baseline}, with_dense={with_dense}, dense={dense}"
        );

        // `out` is still alive: it is now the only thing that could hold the
        // source.
        drop(loaded);
        synchronize_and_clear_cache();
        let after = get_active_memory();

        assert!(
            after - baseline < dense * 0.25,
            "provenance kept the dense source resident: \
             baseline={baseline}, with_dense={with_dense}, after={after}, dense={dense}"
        );
        assert_eq!(out.len(), 1, "the entry must still be present");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Once the source is gone its handle address may be recycled by a later
    /// allocation, so a dead entry must never match.
    #[test]
    fn provenance_entry_stops_matching_when_its_source_dies() {
        let (dir, path) = write_one_bf16_tensor("dead", "big", 16, 16);

        let loaded = SafeTensorsFile::load(&path)
            .unwrap()
            .load_tensors(&path)
            .unwrap();
        let mut out = HashMap::new();
        record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();
        assert_eq!(out.len(), 1);

        drop(loaded);

        let other = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
        let prov = out.values().next().unwrap();
        assert!(
            !prov.matches(&other),
            "an entry whose source is gone must never match"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn provenance_matches_only_the_array_it_recorded() {
        let (dir, path) = write_one_bf16_tensor("identity", "big", 16, 16);

        let loaded = SafeTensorsFile::load(&path)
            .unwrap()
            .load_tensors(&path)
            .unwrap();
        let recorded = loaded.get("big").unwrap();
        let mut out = HashMap::new();
        record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();

        let prov = out.get(&(recorded.as_raw_ptr() as usize)).unwrap();
        assert!(prov.matches(recorded), "the recorded array must match");

        let other = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
        assert!(
            !prov.matches(&other),
            "a different live array must not match"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    // Streaming a bf16 table into axis-0 row shards must reconstruct the source
    // rows exactly — exercises the file discovery + per-shard offset math
    // (tensor_base + base*row_bytes) and the short final shard.
    #[test]
    fn load_bf16_tensor_sharded_matches_source_rows() {
        let dir = std::env::temp_dir().join(format!("st_shard_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");

        // [7, 4] bf16 with every element distinct, so a wrong offset is obvious.
        const V: usize = 7;
        const C: usize = 4;
        let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
        let arr = MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert("embed_tokens_per_layer.weight".to_string(), arr);
        save_safetensors(&path, &mut tensors, None).unwrap();

        // Budget = 2 rows (2*C*2 bytes) → rows_per_shard 2 → shards [2,2,2,1].
        let budget = 2 * C * 2;
        let (shards, rows_per_shard) =
            load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
        assert_eq!(rows_per_shard, 2);
        assert_eq!(shards.len(), 4);

        // Concatenated shard rows (in order) must equal the source, byte-exact.
        let mut got: Vec<u16> = Vec::new();
        for (s, shard) in shards.iter().enumerate() {
            let rows_s = if s < 3 { 2 } else { 1 };
            assert_eq!(shard.shape_at(0).unwrap(), rows_s as i64);
            assert_eq!(shard.shape_at(1).unwrap(), C as i64);
            got.extend(shard.to_uint16_native().unwrap());
        }
        assert_eq!(
            got, bits,
            "sharded load must reconstruct the source tensor rows exactly"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Checkpoints store tensors under their raw, prefixed names (gemma-4 wraps
    /// everything in `model.language_model.`), but callers pass the sanitized
    /// bare key. The loader must resolve the bare key against the unique
    /// `*.{key}` suffix in the file — without this, the gemma-4-E2B PLE shard
    /// load fails with "tensor not found".
    #[test]
    fn load_bf16_tensor_sharded_resolves_prefixed_key() {
        let dir = std::env::temp_dir().join(format!("st_shard_prefixed_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");

        const V: usize = 5;
        const C: usize = 3;
        let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
        let arr = MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap();
        let mut tensors = HashMap::new();
        // Stored under the raw prefixed name, exactly as gemma-4 ships it.
        tensors.insert(
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
            arr,
        );
        save_safetensors(&path, &mut tensors, None).unwrap();

        // Requested by the sanitized bare key — must resolve via the suffix.
        let budget = 2 * C * 2;
        let (shards, rows_per_shard) =
            load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
        assert_eq!(rows_per_shard, 2);
        assert_eq!(shards.len(), 3); // [2, 2, 1]

        let mut got: Vec<u16> = Vec::new();
        for shard in &shards {
            got.extend(shard.to_uint16_native().unwrap());
        }
        assert_eq!(
            got, bits,
            "prefixed-key resolution must reconstruct the source tensor exactly"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Resolution is global, not per-file: when one shard file holds the exact
    /// bare key and another holds a `*.{key}` suffix, the exact key must win
    /// regardless of `read_dir` order — a per-file break could otherwise pick
    /// the suffix from whichever file the OS happened to list first.
    #[test]
    fn load_bf16_tensor_sharded_exact_key_wins_across_files() {
        let dir = std::env::temp_dir().join(format!("st_shard_exact_wins_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        const V: usize = 4;
        const C: usize = 2;
        // Two distinct tensors in two separate files: a prefixed suffix-match
        // and the exact bare key. The loader must return the exact one.
        let suffix_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x5000 + i).collect();
        let exact_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

        // Canonical shard names so both files are in the checkpoint's file set.
        let mut a = HashMap::new();
        a.insert(
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&suffix_bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("model-00001-of-00002.safetensors"), &mut a, None).unwrap();

        let mut b = HashMap::new();
        b.insert(
            "embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&exact_bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("model-00002-of-00002.safetensors"), &mut b, None).unwrap();

        let budget = V * C * 2; // single shard
        let (shards, _) =
            load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
        let mut got: Vec<u16> = Vec::new();
        for shard in &shards {
            got.extend(shard.to_uint16_native().unwrap());
        }
        assert_eq!(
            got, exact_bits,
            "an exact key in any shard must win over a `*.{{key}}` suffix in another"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A `*.{key}` suffix that matches different tensors in different shard
    /// files (with no exact key anywhere) is ambiguous and must be a loud Err,
    /// never a silent pick of whichever file was listed first.
    #[test]
    fn load_bf16_tensor_sharded_ambiguous_suffix_across_files_errors() {
        let dir = std::env::temp_dir().join(format!("st_shard_ambig_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        const V: usize = 4;
        const C: usize = 2;
        let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

        // Canonical shard names so both files are in the checkpoint's file set.
        let mut a = HashMap::new();
        a.insert(
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("model-00001-of-00002.safetensors"), &mut a, None).unwrap();

        let mut b = HashMap::new();
        b.insert(
            "vision_model.embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("model-00002-of-00002.safetensors"), &mut b, None).unwrap();

        let budget = V * C * 2;
        match load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget) {
            Ok(_) => panic!("cross-file suffix ambiguity must fail loudly, not pick one"),
            Err(e) => assert!(
                e.reason.contains("ambiguous"),
                "error must name the ambiguity, got: {}",
                e.reason
            ),
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Resolution is scoped to the canonical checkpoint files only. A stray,
    /// non-canonically-named `.safetensors` that happens to hold the exact bare
    /// key must NOT win over (or abort) the real prefixed tensor in
    /// `model.safetensors` — it is invisible to the main loader, so it must be
    /// invisible here too.
    #[test]
    fn load_bf16_tensor_sharded_ignores_stray_non_checkpoint_file() {
        let dir = std::env::temp_dir().join(format!("st_shard_stray_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        const V: usize = 4;
        const C: usize = 2;
        let real_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
        let stray_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x5000 + i).collect();

        // The real tensor lives prefixed in the canonical model.safetensors.
        let mut real = HashMap::new();
        real.insert(
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&real_bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("model.safetensors"), &mut real, None).unwrap();

        // A stray file holds the exact bare key with different values; it is not
        // a canonical checkpoint file and must be ignored entirely.
        let mut stray = HashMap::new();
        stray.insert(
            "embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&stray_bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join("extra.safetensors"), &mut stray, None).unwrap();

        let budget = V * C * 2;
        let (shards, _) =
            load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
        let mut got: Vec<u16> = Vec::new();
        for shard in &shards {
            got.extend(shard.to_uint16_native().unwrap());
        }
        assert_eq!(
            got, real_bits,
            "must resolve the real prefixed tensor, not the stray exact-key file"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The same exact bare key in two canonical shard files is a malformed
    /// checkpoint (a single tensor lives in exactly one shard), so it must fail
    /// loudly rather than silently picking one.
    #[test]
    fn load_bf16_tensor_sharded_duplicate_exact_key_across_files_errors() {
        let dir = std::env::temp_dir().join(format!("st_shard_dupexact_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        const V: usize = 4;
        const C: usize = 2;
        let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

        for shard in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ] {
            let mut t = HashMap::new();
            t.insert(
                "embed_tokens_per_layer.weight".to_string(),
                MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
            );
            save_safetensors(dir.join(shard), &mut t, None).unwrap();
        }

        let budget = V * C * 2;
        match load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget) {
            Ok(_) => panic!("duplicate exact key across shards must fail loudly, not pick one"),
            Err(e) => assert!(
                e.reason.contains("exact key"),
                "error must name the duplicate exact key, got: {}",
                e.reason
            ),
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    // Out-of-range / mismatch requests must fail (return Err) rather than read
    // garbage — the writer guard relies on this to fall back to array_to_bytes.
    #[test]
    fn test_passthrough_raw_read_rejects_out_of_range() {
        let dir = std::env::temp_dir().join(format!("st_raw_oob_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bf16.safetensors");

        let bits: Vec<u16> = vec![0x3F80, 0xBF80];
        let arr = MxArray::from_bfloat16(&bits, &[2]).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert("emb".to_string(), arr);
        save_safetensors(&path, &mut tensors, None).unwrap();

        let st = SafeTensorsFile::load(&path).unwrap();
        let info = st.tensors.get("emb").unwrap();
        let file_offset = (st.data_offset + info.data_offsets[0]) as u64;

        // Ask for far more bytes than the file holds → must fail, not over-read.
        let res = read_passthrough_bytes(&PassthroughSource {
            file_path: path.clone(),
            file_offset,
            byte_len: 1 << 30,
            dtype: DType::BFloat16,
        });
        assert!(res.is_err(), "out-of-range read must return Err");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn checkpoint_safetensors_files_propagates_read_dir_errors() {
        let base =
            std::env::temp_dir().join(format!("st_checkpoint_read_dir_err_{}", std::process::id()));
        let missing = base.join("does_not_exist");
        assert!(
            checkpoint_safetensors_files(&missing).is_err(),
            "missing directory must return Err rather than empty Ok(vec![])"
        );

        std::fs::create_dir_all(&base).unwrap();
        let file_path = base.join("not_a_dir");
        std::fs::write(&file_path, b"x").unwrap();
        assert!(
            checkpoint_safetensors_files(&file_path).is_err(),
            "non-directory path must return Err rather than empty Ok(vec![])"
        );
        std::fs::remove_dir_all(&base).ok();
    }

    #[cfg(target_os = "macos")]
    fn count_resident_pages(path: &std::path::Path) -> (usize, usize) {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path).expect("open for mincore");
        let file_len = file.metadata().expect("metadata").len() as usize;
        assert!(file_len > 0, "mincore requires non-empty file");
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let n_pages = file_len.div_ceil(page_size);
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
        let mut vec = vec![0u8; n_pages];
        let rc = unsafe { libc::mincore(ptr, file_len, vec.as_mut_ptr() as *mut libc::c_char) };
        assert_eq!(rc, 0, "mincore failed");
        unsafe {
            libc::munmap(ptr, file_len);
        }
        let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
        (resident, n_pages)
    }

    #[cfg(target_os = "macos")]
    fn write_clean_nocache_file(path: &std::path::Path, data: &[u8]) {
        use std::os::unix::io::AsRawFd;
        const ALIGN: usize = 16 * 1024;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .expect("create clean nocache fixture");
        let fd = file.as_raw_fd();
        unsafe {
            assert_eq!(libc::fcntl(fd, libc::F_NOCACHE, 1), 0, "F_NOCACHE failed");
            let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
        }
        let aligned_len = data.len().next_multiple_of(ALIGN);
        let layout = std::alloc::Layout::from_size_align(aligned_len, ALIGN).unwrap();
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!raw.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), raw, data.len());
            let mut written = 0usize;
            while written < aligned_len {
                let n = libc::pwrite(
                    fd,
                    raw.add(written) as *const libc::c_void,
                    aligned_len - written,
                    written as libc::off_t,
                );
                assert!(n > 0, "pwrite failed");
                written += n as usize;
            }
            if data.len() != aligned_len {
                assert_eq!(libc::ftruncate(fd, data.len() as libc::off_t), 0);
            }
            std::alloc::dealloc(raw, layout);
        }
        file.sync_all().expect("fsync fixture");
    }

    #[cfg(target_os = "macos")]
    fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in entries {
            let start = offset;
            let end = start + bytes.len();
            offset = end;
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in entries {
            out.extend_from_slice(bytes);
        }
        out
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn nocache_safetensors_reader_zero_ubc_and_bit_exact() {
        let dir = std::env::temp_dir().join(format!(
            "st_nocache_mincore_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Build a >5 MiB safetensors blob with:
        // 1. small unaligned-offset tensor (< 16 KiB)
        // 2. > 4 MiB tensor crossing the 4 MiB bounce buffer boundary
        // 3. zero-byte tensor
        // 4. tail tensor reaching exact EOF (aligned to 16 KiB total file length)
        let small: Vec<u32> = (0..137u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
        let small_bytes: Vec<u8> = small.iter().flat_map(|v| v.to_le_bytes()).collect();

        let big_elems = (5 * 1024 * 1024) / 4; // 5 MiB (crosses 4 MiB bounce buffer)
        let big: Vec<u32> = (0..big_elems as u32)
            .map(|i| i.wrapping_mul(0x85EB_CA6B) ^ 0xA5A5_5A5A)
            .collect();
        let big_bytes: Vec<u8> = big.iter().flat_map(|v| v.to_le_bytes()).collect();

        let empty_bytes: Vec<u8> = Vec::new();

        // Choose tail length so the full file is an exact 16 KiB multiple
        // (avoids an ftruncate partial-tail page during clean fixture setup).
        let probe = build_safetensors_bytes(&[
            ("small", "U32", &[small.len()], &small_bytes),
            ("big", "U32", &[big.len()], &big_bytes),
            ("empty", "U32", &[0], &empty_bytes),
            ("tail", "U8", &[16384], &[0u8; 16384]),
        ]);
        let remainder = probe.len() % 16384;
        let tail_len = if remainder == 0 {
            16384
        } else {
            16384 + (16384 - remainder)
        };
        let tail_bytes: Vec<u8> = (0..tail_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let blob = build_safetensors_bytes(&[
            ("small", "U32", &[small.len()], &small_bytes),
            ("big", "U32", &[big.len()], &big_bytes),
            ("empty", "U32", &[0], &empty_bytes),
            ("tail", "U8", &[tail_len], &tail_bytes),
        ]);
        assert!(blob.len() > 5 * 1024 * 1024);

        let nocache_path = dir.join("nocache.safetensors");
        let cached_path = dir.join("cached.safetensors");
        write_clean_nocache_file(&nocache_path, &blob);
        write_clean_nocache_file(&cached_path, &blob);

        // Pre-check: neither fixture starts resident in macOS UBC.
        let (pre_nc, n_pages) = count_resident_pages(&nocache_path);
        assert_eq!(pre_nc, 0, "fixture must start with 0 resident pages");
        let (pre_cached, _) = count_resident_pages(&cached_path);
        assert_eq!(
            pre_cached, 0,
            "control fixture must start with 0 resident pages"
        );

        // Target: load with forced F_NOCACHE reader (mode = 1) + eval every tensor.
        let tensors = load_safetensors_lazy_mode(&nocache_path, 1).expect("nocache load");
        assert_eq!(tensors.len(), 4);
        assert_eq!(
            tensors["small"].to_uint32().unwrap().as_ref(),
            small.as_slice()
        );
        assert_eq!(tensors["big"].to_uint32().unwrap().as_ref(), big.as_slice());
        assert_eq!(tensors["empty"].size().unwrap(), 0);
        assert_eq!(tensors["tail"].to_uint8().unwrap(), tail_bytes);
        drop(tensors);

        let (post_nc, _) = count_resident_pages(&nocache_path);
        assert_eq!(
            post_nc, 0,
            "F_NOCACHE SafeTensors reader must leave 0/{n_pages} pages in UBC (got {post_nc})"
        );

        // Verify mlx_safetensor_read_raw also stays 0-UBC on the >1 MiB fixture.
        let header_len = u64::from_le_bytes(blob[0..8].try_into().unwrap()) as usize;
        let big_file_offset = (8 + header_len + small_bytes.len()) as u64;
        let raw_got = read_passthrough_bytes(&PassthroughSource {
            file_path: nocache_path.clone(),
            file_offset: big_file_offset,
            byte_len: big_bytes.len(),
            dtype: DType::Uint32,
        })
        .expect("raw nocache read");
        assert_eq!(raw_got, big_bytes);
        let (post_raw, _) = count_resident_pages(&nocache_path);
        assert_eq!(
            post_raw, 0,
            "mlx_safetensor_read_raw must leave 0/{n_pages} pages in UBC (got {post_raw})"
        );

        // Positive control: forced cached reader (mode = -1) MUST populate UBC.
        let ctrl_tensors = load_safetensors_lazy_mode(&cached_path, -1).expect("cached load");
        assert_eq!(
            ctrl_tensors["big"].to_uint32().unwrap().as_ref(),
            big.as_slice()
        );
        drop(ctrl_tensors);
        let (post_ctrl, _) = count_resident_pages(&cached_path);
        assert!(
            post_ctrl > 0,
            "positive control cached load must populate UBC (got 0/{n_pages})"
        );

        // Also verify unaligned non-16 KiB-multiple EOF safetensors files load bit-exactly
        // through NocacheFdReader (checks short pread at partial EOF page).
        let unaligned_tail: Vec<u8> = (0..1234usize)
            .map(|i| ((i * 17 + 3) & 0xFF) as u8)
            .collect();
        let unaligned_blob = build_safetensors_bytes(&[
            ("small", "U32", &[small.len()], &small_bytes),
            (
                "unaligned_tail",
                "U8",
                &[unaligned_tail.len()],
                &unaligned_tail,
            ),
        ]);
        assert_ne!(unaligned_blob.len() % 16384, 0);
        let unaligned_path = dir.join("unaligned_eof.safetensors");
        std::fs::write(&unaligned_path, &unaligned_blob).unwrap();
        let unaligned_loaded =
            load_safetensors_lazy_mode(&unaligned_path, 1).expect("unaligned eof nocache load");
        assert_eq!(
            unaligned_loaded["small"].to_uint32().unwrap().as_ref(),
            small.as_slice()
        );
        assert_eq!(
            unaligned_loaded["unaligned_tail"].to_uint8().unwrap(),
            unaligned_tail
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
