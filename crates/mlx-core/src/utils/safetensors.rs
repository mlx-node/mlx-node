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
        let actual_bytes = self.data_offsets[1]
            .checked_sub(self.data_offsets[0])
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Invalid tensor data_offsets: start {} > end {}",
                    self.data_offsets[0], self.data_offsets[1]
                ))
            })?;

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
        Self::load_from_file(&mut file)
    }

    /// Load SafeTensors header metadata from an already-open `File` (seeks to 0).
    pub fn load_from_file(file: &mut File) -> Result<Self> {
        file.seek(SeekFrom::Start(0)).map_err(|e| {
            Error::from_reason(format!(
                "Failed to seek to start of safetensors file: {}",
                e
            ))
        })?;

        // Read header length (first 8 bytes, little-endian u64)
        let mut header_len_bytes = [0u8; 8];
        file.read_exact(&mut header_len_bytes)
            .map_err(|e| Error::from_reason(format!("Failed to read header length: {}", e)))?;

        let header_len_u64 = u64::from_le_bytes(header_len_bytes);

        // Validate header length (prevent absurdly large allocations)
        if header_len_u64 > 100_000_000 {
            // 100MB max header
            return Err(Error::from_reason(format!(
                "Invalid header length: {} bytes (too large)",
                header_len_u64
            )));
        }
        let header_len = header_len_u64 as usize;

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
        self.load_tensors_filtered_from_file(&mut file, |_| true)
    }

    /// Load only tensors whose names satisfy `keep` from an already-open `File`.
    ///
    /// Matching tensors are read in ascending file-offset order so I/O stays sequential.
    pub fn load_tensors_filtered_from_file<F: Fn(&str) -> bool>(
        &self,
        file: &mut File,
        keep: F,
    ) -> Result<HashMap<String, MxArray>> {
        let mut matching: Vec<(&String, &TensorInfo)> = self
            .tensors
            .iter()
            .filter(|(name, _)| keep(name.as_str()))
            .collect();
        matching.sort_by_key(|(_, info)| info.data_offsets[0]);

        let mut result = HashMap::with_capacity(matching.len());

        for (name, info) in matching {
            let array = self.load_tensor(file, name, info)?;
            result.insert(name.clone(), array);
        }

        Ok(result)
    }

    /// Load a single tensor
    fn load_tensor(&self, file: &mut File, name: &str, info: &TensorInfo) -> Result<MxArray> {
        // Seek to tensor data
        let absolute_offset = (self.data_offset as u64)
            .checked_add(info.data_offsets[0] as u64)
            .ok_or_else(|| Error::from_reason(format!("Offset overflow for tensor {}", name)))?;
        file.seek(SeekFrom::Start(absolute_offset))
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

/// Sealed marker for little-endian scalar types with no padding bytes whose
/// in-memory representation matches SafeTensors' little-endian byte layout.
trait LeSafeTensorScalar: Copy {}

impl LeSafeTensorScalar for f32 {}
impl LeSafeTensorScalar for i32 {}
impl LeSafeTensorScalar for u32 {}
impl LeSafeTensorScalar for u16 {}
impl LeSafeTensorScalar for i8 {}

#[cfg(target_endian = "little")]
#[inline]
fn bytes_to_le_vec<T: LeSafeTensorScalar>(bytes: &[u8]) -> Vec<T> {
    let elem_size = std::mem::size_of::<T>();
    let count = bytes.len() / elem_size;
    let mut out = Vec::<T>::with_capacity(count);
    // SAFETY: `bytes` holds at least `count * elem_size` initialized bytes,
    // `out` has capacity `count`, and `T` is a plain little-endian scalar with
    // no padding bytes or invalid bit patterns.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            out.as_mut_ptr().cast::<u8>(),
            count * elem_size,
        );
        out.set_len(count);
    }
    out
}

#[cfg(target_endian = "little")]
#[inline]
fn slice_as_le_bytes<T: LeSafeTensorScalar>(data: &[T]) -> &[u8] {
    // SAFETY: `T` is a plain scalar with no padding bytes; on little-endian
    // targets its in-memory bytes match SafeTensors' little-endian layout.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

/// Convert bytes to f32 array (little-endian)
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    #[cfg(target_endian = "little")]
    {
        bytes_to_le_vec(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }
}

/// Convert bytes to i32 array (little-endian)
fn bytes_to_i32(bytes: &[u8]) -> Vec<i32> {
    #[cfg(target_endian = "little")]
    {
        bytes_to_le_vec(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| i32::from_le_bytes(*chunk))
            .collect()
    }
}

/// Convert bytes to u32 array (little-endian)
/// Used for packed quantized weight loading
fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    #[cfg(target_endian = "little")]
    {
        bytes_to_le_vec(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect()
    }
}

/// Convert bytes to u16 array (little-endian)
/// Used for direct bf16/f16 loading without f32 conversion
fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    #[cfg(target_endian = "little")]
    {
        bytes_to_le_vec(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| u16::from_le_bytes(*chunk))
            .collect()
    }
}

// ============================================================================
// SafeTensors Writer
// ============================================================================

/// Maximum shard size in bytes (5 GB), matching mlx-lm and mlx-vlm.
const MAX_SHARD_SIZE: usize = 5 << 30;

/// Default minimum byte size at which a passthrough tensor is written by
/// reading the source file directly instead of materializing it through MLX.
///
/// Set to 1 MiB so unmodified BF16/F16 passthrough tensors (such as kept-dense
/// vision/audio encoders, MTP layers, or unquantized LM weights) stream straight
/// from source shards without triggering MLX `eval()` + copy or risking Metal
/// per-buffer caps on multi-gigabyte tables. Below 1 MiB, small 1-D norms/biases
/// stay on the normal writer path to avoid per-tensor open/seek overhead.
const DEFAULT_RAW_PASSTHROUGH_THRESHOLD_BYTES: u64 = 1 << 20; // 1 MiB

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

/// Platform file identity used to detect concurrent atomic file replacement
/// during lazy loading and to reject source/destination aliasing before truncation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(not(unix))]
    canonical_path: std::path::PathBuf,
}

impl FileIdentity {
    /// Capture file identity for `path` (following symlinks, matching `File::open` / `File::create`).
    pub fn from_path<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::metadata(path.as_ref())?;
            Ok(Self {
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                canonical_path: std::fs::canonicalize(path.as_ref())?,
            })
        }
    }

    /// Capture file identity from an already-open `File` (via `fstat` on Unix;
    /// falls back to canonicalizing `fallback_path` on non-Unix).
    pub fn from_file(file: &File, fallback_path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let _ = fallback_path;
            let meta = file.metadata()?;
            Ok(Self {
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            Self::from_path(fallback_path)
        }
    }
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
    /// Pinned open handle to the source file, captured when recording provenance.
    /// When `Some`, reads go directly against this file descriptor so atomic
    /// file replacement or unlinking on disk cannot mix checkpoint versions.
    pub file: Option<Arc<File>>,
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
///
/// On non-Unix platforms (where [`FileIdentity`] lacks inode identity and
/// cannot detect atomic same-path replacement or hard-link aliases), this is
/// a no-op so callers cleanly fall back to the standard MLX writer.
pub fn record_passthrough_sources<P: AsRef<Path>>(
    source_file: P,
    loaded: &HashMap<String, MxArray>,
    out: &mut HashMap<usize, SourceProvenance>,
) -> Result<()> {
    record_passthrough_sources_with(source_file, loaded, out, raw_passthrough_threshold_bytes())
}

/// Like [`record_passthrough_sources`], but verifies that the opened and pinned
/// `File` matches `expected_identity` (captured before `load_safetensors_lazy`).
///
/// Returns `Err` without recording any entries if the file was atomically
/// replaced concurrently during loading, so callers skip passthrough for that
/// shard and let all tensors read from MLX's own handle.
///
/// On non-Unix platforms this is a no-op returning `Ok(())` without inserting
/// entries so callers fall back cleanly to the standard MLX writer.
pub fn record_passthrough_sources_verified<P: AsRef<Path>>(
    source_file: P,
    expected_identity: &FileIdentity,
    loaded: &HashMap<String, MxArray>,
    out: &mut HashMap<usize, SourceProvenance>,
) -> Result<()> {
    record_passthrough_sources_inner(
        source_file.as_ref(),
        Some(expected_identity),
        loaded,
        out,
        raw_passthrough_threshold_bytes(),
    )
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
    record_passthrough_sources_inner(source_file.as_ref(), None, loaded, out, raw_threshold)
}

fn record_passthrough_sources_inner(
    path: &Path,
    expected_identity: Option<&FileIdentity>,
    loaded: &HashMap<String, MxArray>,
    out: &mut HashMap<usize, SourceProvenance>,
    raw_threshold: u64,
) -> Result<()> {
    // On non-Unix platforms `FileIdentity` falls back to pathname
    // canonicalization, which cannot detect atomic replacement at the same
    // path or hard-link aliases. Skip passthrough recording there so the
    // writer cleanly falls back to the standard MLX path with zero
    // version-mixing or hard-link truncation risk.
    #[cfg(not(unix))]
    {
        let _ = (path, expected_identity, loaded, out, raw_threshold);
        Ok(())
    }

    #[cfg(unix)]
    {
        let mut file = File::open(path)
            .map_err(|e| Error::from_reason(format!("Failed to open {}: {}", path.display(), e)))?;
        if let Some(expected) = expected_identity {
            let actual = FileIdentity::from_file(&file, path).map_err(|e| {
                Error::from_reason(format!("Failed to inspect {}: {}", path.display(), e))
            })?;
            if &actual != expected {
                return Err(Error::from_reason(format!(
                    "Source file {} changed concurrently during load (file identity mismatch)",
                    path.display()
                )));
            }
        }
        let st = SafeTensorsFile::load_from_file(&mut file)?;
        let pinned = Arc::new(file);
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
            let byte_len = info.data_offsets[1]
                .checked_sub(info.data_offsets[0])
                .ok_or_else(|| {
                    Error::from_reason(format!("Invalid data_offsets for tensor {}", name))
                })?;
            // Unusable below the writer's size gate. See fn doc.
            if (byte_len as u64) < raw_threshold {
                continue;
            }
            let file_offset = (st.data_offset as u64)
                .checked_add(info.data_offsets[0] as u64)
                .ok_or_else(|| {
                    Error::from_reason(format!("Offset overflow for tensor {}", name))
                })?;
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
                        file: Some(Arc::clone(&pinned)),
                    },
                },
            );
        }
        Ok(())
    }
}

/// Read exactly `buf.len()` bytes from `file` starting at `offset` without
/// reopening the path on disk.
fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining = buf;
        let mut pos = offset;
        while !remaining.is_empty() {
            let n = file.seek_read(remaining, pos)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading pinned passthrough tensor",
                ));
            }
            pos = pos.checked_add(n as u64).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "file offset overflow while reading pinned passthrough tensor",
                )
            })?;
            remaining = &mut remaining[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)
    }
}

/// Read a passthrough tensor's raw bytes straight from the pinned open source
/// `File` handle (or via FFI fallback when `src.file` is `None`), constructing
/// no MLX array (so no Metal per-buffer cap applies). The host `Vec` is sized
/// to the tensor; host RAM has no per-buffer cap.
fn read_passthrough_bytes(src: &PassthroughSource) -> Result<Vec<u8>> {
    if let Some(ref file) = src.file {
        let file_len = file
            .metadata()
            .map_err(|e| {
                Error::from_reason(format!(
                    "Failed to stat pinned passthrough source {}: {}",
                    src.file_path.display(),
                    e
                ))
            })?
            .len();
        let end = src
            .file_offset
            .checked_add(src.byte_len as u64)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Passthrough byte range overflow for {} (offset={}, len={})",
                    src.file_path.display(),
                    src.file_offset,
                    src.byte_len
                ))
            })?;
        if end > file_len {
            return Err(Error::from_reason(format!(
                "Passthrough range [{}, {}) exceeds pinned source file size {} for {}",
                src.file_offset,
                end,
                file_len,
                src.file_path.display()
            )));
        }
        let mut buf = vec![0u8; src.byte_len];
        if !buf.is_empty() {
            read_exact_at_file(file.as_ref(), &mut buf, src.file_offset).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to read passthrough tensor bytes from pinned {} (offset={}, len={}): {}",
                    src.file_path.display(),
                    src.file_offset,
                    src.byte_len,
                    e
                ))
            })?;
        }
        return Ok(buf);
    }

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

/// Reject destination paths that alias any live passthrough source file BEFORE
/// `File::create` can truncate the underlying inode in place.
fn check_no_passthrough_alias(
    dest_path: &Path,
    passthrough: &HashMap<String, PassthroughSource>,
) -> Result<()> {
    if passthrough.is_empty() {
        return Ok(());
    }
    let dest_id = match FileIdentity::from_path(dest_path) {
        Ok(id) => id,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(Error::from_reason(format!(
                "Failed to inspect destination path {} before writing: {}",
                dest_path.display(),
                e
            )));
        }
    };

    let mut checked_fds: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut checked_paths: std::collections::HashSet<&Path> = std::collections::HashSet::new();

    for (tensor_name, src) in passthrough {
        let src_id = if let Some(ref file) = src.file {
            if !checked_fds.insert(Arc::as_ptr(file) as usize) {
                continue;
            }
            match FileIdentity::from_file(file.as_ref(), &src.file_path) {
                Ok(id) => Some(id),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => {
                    return Err(Error::from_reason(format!(
                        "Failed to inspect pinned passthrough source {} for tensor '{}': {}",
                        src.file_path.display(),
                        tensor_name,
                        e
                    )));
                }
            }
        } else {
            if !checked_paths.insert(src.file_path.as_path()) {
                continue;
            }
            match FileIdentity::from_path(&src.file_path) {
                Ok(id) => Some(id),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => {
                    return Err(Error::from_reason(format!(
                        "Failed to inspect passthrough source {} for tensor '{}': {}",
                        src.file_path.display(),
                        tensor_name,
                        e
                    )));
                }
            }
        };

        if src_id.as_ref() == Some(&dest_id) {
            return Err(Error::from_reason(format!(
                "Refusing to overwrite SafeTensors file {} in place: it aliases passthrough source {} (tensor '{}'). Write to a different output path.",
                dest_path.display(),
                src.file_path.display(),
                tensor_name
            )));
        }
    }

    Ok(())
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
/// the sorted `model-*-of-*.safetensors` / `model.safetensors-*-of-*.safetensors`
/// shards, and only if neither exists, canonical shards listed in
/// `model.safetensors.index.json` (e.g. `model-00001.safetensors`). Stray or
/// auxiliary `.safetensors` files in the directory are deliberately ignored so
/// a sharded lookup resolves against the same files that produced the sanitized
/// params.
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
    if !shards.is_empty() {
        return Ok(shards);
    }
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = std::fs::read_to_string(&index_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read safetensors index {}: {e}",
                index_path.display()
            ))
        })?;
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(weight_map) = parsed.get("weight_map").and_then(|v| v.as_object())
        {
            let mut shard_names = std::collections::BTreeSet::new();
            let mut all_canonical = !weight_map.is_empty();
            for value in weight_map.values() {
                let Some(name) = value.as_str() else {
                    all_canonical = false;
                    break;
                };
                if !is_canonical_safetensors_shard_name(name) {
                    all_canonical = false;
                    break;
                }
                shard_names.insert(name.to_string());
            }
            if all_canonical && !shard_names.is_empty() {
                let mut indexed_shards = Vec::with_capacity(shard_names.len());
                for name in shard_names {
                    let shard_path = dir.join(&name);
                    if !shard_path.is_file() {
                        return Err(Error::from_reason(format!(
                            "Safetensors index {} references missing shard {}",
                            index_path.display(),
                            shard_path.display()
                        )));
                    }
                    indexed_shards.push(shard_path);
                }
                return Ok(indexed_shards);
            }
        }
    }
    Ok(shards)
}

/// Canonical language-model safetensors shard filenames accepted from
/// `model.safetensors.index.json` (no path separators, no sidecar-only names
/// like `vision.safetensors`).
fn is_canonical_safetensors_shard_name(name: &str) -> bool {
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    if lower == "model.safetensors" || lower == "weights.safetensors" {
        return true;
    }
    let Some(stem) = lower.strip_suffix(".safetensors") else {
        return false;
    };
    let rest = if let Some(r) = stem.strip_prefix("model-") {
        r
    } else if let Some(r) = stem.strip_prefix("model.safetensors-") {
        r
    } else {
        return false;
    };
    if let Some((idx, total)) = rest.split_once("-of-") {
        !idx.is_empty()
            && !total.is_empty()
            && idx.bytes().all(|b| b.is_ascii_digit())
            && total.bytes().all(|b| b.is_ascii_digit())
    } else {
        !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
    }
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

    // Guard against in-place overwrite/aliasing BEFORE `File::create` can
    // truncate a passthrough source inode.
    if let Some(pt) = passthrough {
        check_no_passthrough_alias(path.as_ref(), pt)?;
    }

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
    let mut writer = BufWriter::with_capacity(4 << 20, file);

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

        // Direct source-file passthrough fast path: for a verified unmodified
        // passthrough of a source tensor whose byte size meets the threshold,
        // read its bytes straight from the source file (no MLX eval → no GPU
        // copy and no Metal per-buffer cap). Only taken when the source's dtype
        // + byte length match the dest header exactly; any mismatch falls back
        // to the standard `write_array_bytes` path.
        let written_bytes = match (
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
                if bytes.len() >= 256 << 20 {
                    tracing::info!(
                        tensor = %name,
                        bytes = bytes.len(),
                        source = %src.file_path.display(),
                        "wrote oversized tensor via direct source file read (bypassed MLX)"
                    );
                } else {
                    tracing::debug!(
                        tensor = %name,
                        bytes = bytes.len(),
                        source = %src.file_path.display(),
                        "wrote passthrough tensor via direct source file read (bypassed MLX)"
                    );
                }
                if std::env::var("MLX_CONVERT_RAW_DEBUG").is_ok() {
                    eprintln!(
                        "[raw-passthrough] tensor={} bytes={} source={}",
                        name,
                        bytes.len(),
                        src.file_path.display()
                    );
                }
                let len = bytes.len();
                writer.write_all(&bytes).map_err(|e| {
                    Error::from_reason(format!("Failed to write tensor {}: {}", name, e))
                })?;
                drop(bytes);
                len
            }
            _ => write_array_bytes(array, name, &mut writer)?,
        };
        let elapsed = t0.elapsed();
        if trace_enabled {
            tracing::debug!(
                tensor = %name,
                bytes = written_bytes,
                elapsed_ms = elapsed.as_millis() as u64,
                "tensor written"
            );
        } else if elapsed.as_millis() >= 2000 {
            tracing::info!(
                tensor = %name,
                bytes = written_bytes,
                elapsed_ms = elapsed.as_millis() as u64,
                "slow tensor materialization"
            );
        }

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
    // Pre-check every planned shard output path against passthrough sources
    // before writing shard 1 so a multi-shard save fails cleanly before
    // truncating or creating any file.
    if let Some(pt) = passthrough {
        for i in 0..num_shards {
            let shard_filename = if num_shards == 1 {
                "model.safetensors".to_string()
            } else {
                format!("model-{:05}-of-{:05}.safetensors", i + 1, num_shards)
            };
            check_no_passthrough_alias(&output_dir.join(&shard_filename), pt)?;
        }
    }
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

/// Stream an `MxArray`'s little-endian SafeTensors bytes directly to `writer`.
///
/// On little-endian hosts this writes the raw slice returned by `MxArray`
/// straight into `writer` with zero intermediate `Vec<u8>` allocation or
/// byte-swapping copy.
fn write_array_bytes<W: std::io::Write>(
    array: &MxArray,
    name: &str,
    writer: &mut W,
) -> Result<usize> {
    #[cfg(target_endian = "little")]
    {
        let serialize_err = |e: Error| {
            let dtype = array.dtype().ok();
            let shape = array.shape().ok();
            Error::from_reason(format!(
                "Failed to serialize tensor '{}' (dtype={:?}, shape={:?}): {}",
                name,
                dtype,
                shape.as_ref().map(|s| s.as_ref()),
                e
            ))
        };
        let write_err = |e: std::io::Error| {
            Error::from_reason(format!("Failed to write tensor {}: {}", name, e))
        };

        let dtype = array.dtype().map_err(serialize_err)?;
        match dtype {
            DType::Float32 => {
                let data = array.to_float32_vec().map_err(serialize_err)?;
                let bytes = slice_as_le_bytes(&data);
                writer.write_all(bytes).map_err(write_err)?;
                Ok(bytes.len())
            }
            DType::Float16 | DType::BFloat16 => {
                let data = array.to_uint16_native().map_err(serialize_err)?;
                let bytes = slice_as_le_bytes(&data);
                writer.write_all(bytes).map_err(write_err)?;
                Ok(bytes.len())
            }
            DType::Int32 => {
                let data = array.to_int32().map_err(serialize_err)?;
                let bytes = slice_as_le_bytes(&data);
                writer.write_all(bytes).map_err(write_err)?;
                Ok(bytes.len())
            }
            DType::Uint32 => {
                let data = array.to_uint32().map_err(serialize_err)?;
                let bytes = slice_as_le_bytes(&data);
                writer.write_all(bytes).map_err(write_err)?;
                Ok(bytes.len())
            }
            DType::Uint8 => {
                let data = array.to_uint8().map_err(serialize_err)?;
                writer.write_all(&data).map_err(write_err)?;
                Ok(data.len())
            }
            DType::Int8 => {
                let data = array.to_int8().map_err(serialize_err)?;
                let bytes = slice_as_le_bytes(&data);
                writer.write_all(bytes).map_err(write_err)?;
                Ok(bytes.len())
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bytes = array_to_bytes(array).map_err(|e| {
            let dtype = array.dtype().ok();
            let shape = array.shape().ok();
            Error::from_reason(format!(
                "Failed to serialize tensor '{}' (dtype={:?}, shape={:?}): {}",
                name,
                dtype,
                shape.as_ref().map(|s| s.as_ref()),
                e
            ))
        })?;
        writer
            .write_all(&bytes)
            .map_err(|e| Error::from_reason(format!("Failed to write tensor {}: {}", name, e)))?;
        Ok(bytes.len())
    }
}

/// Convert MxArray to bytes for SafeTensors format.
///
/// For bf16/f16 arrays, extracts raw 16-bit values directly via FFI instead of
/// round-tripping through f32, which would triple per-tensor memory usage.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn array_to_bytes(array: &MxArray) -> Result<Vec<u8>> {
    let dtype = array.dtype()?;

    match dtype {
        DType::Float32 => {
            let data = array.to_float32_vec()?;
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
            Ok(u32_to_bytes(&data))
        }
        DType::Uint8 => {
            let data = array.to_uint8()?;
            Ok(data)
        }
        DType::Int8 => {
            // sym8 quantized weights: int8 bytes are bit-identical to their
            // unsigned reinterpretation, so the cast is lossless.
            let data = array.to_int8()?;
            Ok(i8_to_bytes(&data))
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

/// Convert f32 array to bytes (little-endian) without iterator reallocations.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn f32_to_bytes(data: &[f32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        slice_as_le_bytes(data).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(data));
        for &x in data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Convert i32 array to bytes (little-endian) without iterator reallocations.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn i32_to_bytes(data: &[i32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        slice_as_le_bytes(data).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(data));
        for &x in data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Convert u32 array to bytes (little-endian) without iterator reallocations.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn u32_to_bytes(data: &[u32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        slice_as_le_bytes(data).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(data));
        for &x in data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Convert u16 array to bytes (little-endian) without iterator reallocations.
/// Used for writing bf16/f16 tensors extracted via direct FFI.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn u16_to_bytes(data: &[u16]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        slice_as_le_bytes(data).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(data));
        for &x in data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Reinterpret an `i8` slice as `u8` bytes without per-element iteration.
#[cfg(any(not(target_endian = "little"), test, feature = "test-hooks"))]
fn i8_to_bytes(data: &[i8]) -> Vec<u8> {
    // SAFETY: `i8` and `u8` have identical size (1), alignment (1), and all
    // bit patterns are valid for both types.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len()) };
    bytes.to_vec()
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

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod safetensors_test_hooks {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;

    use super::{PassthroughSource, SafeTensorsFile, SourceProvenance};

    pub fn data_offset(st: &SafeTensorsFile) -> usize {
        st.data_offset
    }

    pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        super::bytes_to_f32(bytes)
    }

    pub fn bytes_to_i32(bytes: &[u8]) -> Vec<i32> {
        super::bytes_to_i32(bytes)
    }

    pub fn array_to_bytes(array: &MxArray) -> Result<Vec<u8>> {
        super::array_to_bytes(array)
    }

    pub fn read_passthrough_bytes(src: &PassthroughSource) -> Result<Vec<u8>> {
        super::read_passthrough_bytes(src)
    }

    pub fn record_passthrough_sources_with<P: AsRef<Path>>(
        source_file: P,
        loaded: &HashMap<String, MxArray>,
        out: &mut HashMap<usize, SourceProvenance>,
        raw_threshold: u64,
    ) -> Result<()> {
        super::record_passthrough_sources_with(source_file, loaded, out, raw_threshold)
    }

    pub fn checkpoint_safetensors_files(dir: &Path) -> Result<Vec<PathBuf>> {
        super::checkpoint_safetensors_files(dir)
    }

    pub fn load_bf16_tensor_sharded(
        model_dir: &Path,
        key: &str,
        shard_byte_budget: usize,
    ) -> Result<(Vec<MxArray>, i64)> {
        super::load_bf16_tensor_sharded(model_dir, key, shard_byte_budget)
    }

    pub fn load_safetensors_lazy_mode<P: AsRef<Path>>(
        path: P,
        nocache_mode: i32,
    ) -> Result<HashMap<String, MxArray>> {
        super::load_safetensors_lazy_mode(path, nocache_mode)
    }
}
