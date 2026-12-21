//! Metal state management - device, residency library, pipeline states.
//!
//! Paged-attention and KV-write kernels live in `mlx-sys`'s `paged_attn.metallib`.
//! `MetalState` keeps the shared Metal device, command queue, and the tiny
//! embedded `residency_kick` metallib used by [`crate::residency`].

use metal::{ComputePipelineState, Device, Library};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// Embedded metallib bytes (compiled at build time)
#[cfg(mlx_node_metal_enabled)]
const METALLIB_BYTES: &[u8] = include_bytes!(env!("PAGED_ATTN_METALLIB"));

/// Global Metal state singleton
static METAL_STATE: OnceLock<Result<MetalState, String>> = OnceLock::new();

/// Cached Metal resources for paged attention
pub struct MetalState {
    /// Metal device
    pub device: Device,
    /// Compiled Metal library
    pub library: Library,
    /// Reusable command queue (avoids per-dispatch allocation)
    pub command_queue: metal::CommandQueue,
    /// Pipeline states keyed by kernel name (uses RwLock for interior mutability)
    pipelines: RwLock<HashMap<String, ComputePipelineState>>,
}

impl MetalState {
    /// Get the global Metal state singleton
    pub fn get() -> Result<&'static MetalState, String> {
        METAL_STATE
            .get_or_init(Self::init)
            .as_ref()
            .map_err(|e| e.clone())
    }

    /// Initialize Metal state
    fn init() -> Result<MetalState, String> {
        #[cfg(not(mlx_node_metal_enabled))]
        return Err("No Metal device found: Metal backend disabled at build time".to_string());

        #[cfg(mlx_node_metal_enabled)]
        {
            let device = Device::system_default().ok_or("No Metal device found")?;

            let library = device
                .new_library_with_data(METALLIB_BYTES)
                .map_err(|e| format!("Failed to load metallib: {}", e))?;

            let command_queue = device
                .try_new_command_queue()
                .ok_or_else(|| "Metal device returned no command queue".to_string())?;

            Ok(MetalState {
                device,
                library,
                command_queue,
                pipelines: RwLock::new(HashMap::new()),
            })
        }
    }

    /// Get or create a compute pipeline for a kernel
    ///
    /// FORKED: Kernels are now template-specialized, so we just load by name
    /// without needing to set function constants. The kernel name encodes
    /// all the options (e.g. the _alibi suffix).
    ///
    /// Pipelines are cached for performance - subsequent calls with the same
    /// kernel name return the cached pipeline.
    pub fn get_pipeline(&self, kernel_name: &str) -> Result<ComputePipelineState, String> {
        // Check cache first (read lock)
        {
            let cache = self
                .pipelines
                .read()
                .map_err(|e| format!("Lock poisoned: {}", e))?;
            if let Some(pipeline) = cache.get(kernel_name) {
                return Ok(pipeline.clone());
            }
        }

        // Cache miss - create new pipeline (write lock)
        let mut cache = self
            .pipelines
            .write()
            .map_err(|e| format!("Lock poisoned: {}", e))?;

        // Double-check after acquiring write lock (another thread may have inserted)
        if let Some(pipeline) = cache.get(kernel_name) {
            return Ok(pipeline.clone());
        }

        // FORKED: No function constants needed - kernels are template-specialized
        let function = self
            .library
            .get_function(kernel_name, None)
            .map_err(|e| format!("Kernel '{}' not found: {}", kernel_name, e))?;

        let pipeline = self
            .device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| format!("Failed to create pipeline for '{}': {}", kernel_name, e))?;

        // Insert into cache
        cache.insert(kernel_name.to_string(), pipeline.clone());

        Ok(pipeline)
    }
}

/// Data types supported by Metal / CUDA paged-KV kernels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalDtype {
    Float32,
    Float16,
    BFloat16,
    /// Splash `kv::Format::Int8`: symmetric int8 with one f32 scale per
    /// token, head and side (`splash_store_kv_row`).
    Int8,
    /// Native CUDA NVFP4 KV cache: packed 4-bit E2M1 nibbles (`uint8`, 2 elems/byte)
    /// with one UE4M3 scale byte per 16 elements (`uint8`, `head_size / 16` bytes/row).
    Nvfp4,
    /// Native CUDA FP8 E4M3 index-plane storage (`uint8`, 1 byte/element, signed E4M3).
    Fp8E4M3,
    /// Native CUDA per-128 power-of-two FP8 E4M3FN KV / index-plane storage
    /// (`uint8`, 1 byte/element) with one UE8M0 scale byte per 128 elements
    /// (`uint8`, `head_size / 128` bytes/row).
    Fp8E4M3Ue8m0,
}

impl MetalDtype {
    /// Get the Metal kernel type string
    pub fn type_string(&self) -> &'static str {
        match self {
            MetalDtype::Float32 => "float",
            MetalDtype::Float16 => "half",
            MetalDtype::BFloat16 => "bfloat16_t",
            MetalDtype::Int8 => "char",
            MetalDtype::Nvfp4 | MetalDtype::Fp8E4M3 | MetalDtype::Fp8E4M3Ue8m0 => "uchar",
        }
    }

    /// Get storage element size in bytes.
    ///
    /// Note: for [`MetalDtype::Nvfp4`], storage planes pack two 4-bit E2M1
    /// values per `uint8` byte (`1` byte per packed element); use
    /// [`Self::row_data_bytes`] for per-row byte sizing.
    pub fn size(&self) -> usize {
        match self {
            MetalDtype::Float32 => 4,
            MetalDtype::Float16 | MetalDtype::BFloat16 => 2,
            MetalDtype::Int8
            | MetalDtype::Nvfp4
            | MetalDtype::Fp8E4M3
            | MetalDtype::Fp8E4M3Ue8m0 => 1,
        }
    }

    /// Dtype of the rows written into and read out of a cache of this
    /// dtype. Splash io is always bf16 for int8, nvfp4, and fp8 caches.
    pub fn io_dtype(&self) -> MetalDtype {
        match self {
            MetalDtype::Int8
            | MetalDtype::Nvfp4
            | MetalDtype::Fp8E4M3
            | MetalDtype::Fp8E4M3Ue8m0 => MetalDtype::BFloat16,
            other => *other,
        }
    }

    /// Fixed scale bytes per token, head and side for dtypes whose scale size
    /// is independent of `head_size` (an f32 per row for int8, 0 otherwise).
    ///
    /// For geometry-dependent scale formats like [`MetalDtype::Nvfp4`] and
    /// [`MetalDtype::Fp8E4M3Ue8m0`], use [`Self::row_scale_bytes`] and
    /// [`Self::has_scales`].
    pub fn scale_bytes(&self) -> usize {
        match self {
            MetalDtype::Int8 => 4,
            _ => 0,
        }
    }

    /// Data-plane bytes for one `(token, head)` row of `head_size` logical
    /// elements on one side (K or V).
    pub fn row_data_bytes(self, head_size: u32) -> Result<u64, String> {
        match self {
            MetalDtype::Nvfp4 => {
                if head_size == 0 || !head_size.is_multiple_of(16) {
                    return Err(format!(
                        "MetalDtype::Nvfp4 requires head_size > 0 and divisible by 16; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 2))
            }
            MetalDtype::Fp8E4M3Ue8m0 => {
                if head_size == 0 || !head_size.is_multiple_of(128) {
                    return Err(format!(
                        "MetalDtype::Fp8E4M3Ue8m0 requires head_size > 0 and divisible by 128; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size))
            }
            MetalDtype::Fp8E4M3 | MetalDtype::Int8 => Ok(u64::from(head_size)),
            MetalDtype::Float16 | MetalDtype::BFloat16 => Ok(u64::from(head_size) * 2),
            MetalDtype::Float32 => Ok(u64::from(head_size) * 4),
        }
    }

    /// Scale-plane bytes for one `(token, head)` row of `head_size` logical
    /// elements on one side (K or V).
    pub fn row_scale_bytes(self, head_size: u32) -> Result<u64, String> {
        match self {
            MetalDtype::Int8 => Ok(4),
            MetalDtype::Nvfp4 => {
                if head_size == 0 || !head_size.is_multiple_of(16) {
                    return Err(format!(
                        "MetalDtype::Nvfp4 requires head_size > 0 and divisible by 16; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 16))
            }
            MetalDtype::Fp8E4M3Ue8m0 => {
                if head_size == 0 || !head_size.is_multiple_of(128) {
                    return Err(format!(
                        "MetalDtype::Fp8E4M3Ue8m0 requires head_size > 0 and divisible by 128; got {head_size}"
                    ));
                }
                Ok(u64::from(head_size / 128))
            }
            MetalDtype::Float32
            | MetalDtype::Float16
            | MetalDtype::BFloat16
            | MetalDtype::Fp8E4M3 => Ok(0),
        }
    }

    /// Whether a KV cache of this dtype allocates dedicated K/V scale planes.
    pub fn has_scales(self) -> bool {
        matches!(self, Self::Int8 | Self::Nvfp4 | Self::Fp8E4M3Ue8m0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_state_init() {
        match MetalState::get() {
            Ok(_) => {}
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_metal_state_init: {e}");
            }
            Err(e) => panic!("unexpected MetalState::get failure: {e}"),
        }
    }

    const TEST_CHILD: &str = "MLX_PAGED_ATTN_TEST_CHILD";

    /// This process is the child [`run_child_with_tmpdir`] started for `name`.
    fn is_child(name: &str) -> bool {
        std::env::var(TEST_CHILD).is_ok_and(|child| child == name)
    }

    /// Runs test `name` alone in a child test process whose `TMPDIR` is
    /// `tmpdir`. `MetalState` is a process-wide singleton, so only a fresh
    /// process loads the library again.
    fn run_child_with_tmpdir(name: &str, tmpdir: &std::path::Path) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--test-threads=1"])
            .env(TEST_CHILD, name)
            .env("TMPDIR", tmpdir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{name} in its own process:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mlx-paged-attn-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Loads the library and builds one pipeline; `false` on a host with no
    /// Metal device.
    fn load_and_build(test: &str) -> bool {
        let state = match MetalState::get() {
            Ok(state) => state,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping {test}: {e}");
                return false;
            }
            Err(e) => panic!("{test}: MetalState::get: {e}"),
        };
        if let Err(e) = state.get_pipeline("residency_kick") {
            panic!("{test}: residency_kick: {e}");
        }
        true
    }

    /// The library loads with a temp dir that does not exist: init needs no
    /// file.
    #[test]
    fn metal_state_needs_no_temp_dir() {
        const NAME: &str = "metal::state::tests::metal_state_needs_no_temp_dir";
        if is_child(NAME) {
            let tmpdir = std::env::temp_dir();
            assert!(!tmpdir.exists(), "{} exists", tmpdir.display());
            load_and_build(NAME);
            return;
        }
        let parent = scratch_dir("no-tmp");
        run_child_with_tmpdir(NAME, &parent.join("missing"));
        let _ = std::fs::remove_dir_all(&parent);
    }

    /// Init writes nothing into the temp dir.
    #[test]
    fn metal_state_writes_no_file() {
        const NAME: &str = "metal::state::tests::metal_state_writes_no_file";
        if is_child(NAME) {
            let tmpdir = std::env::temp_dir();
            if load_and_build(NAME) {
                let left: Vec<_> = std::fs::read_dir(&tmpdir)
                    .unwrap()
                    .filter_map(|entry| entry.ok().map(|entry| entry.file_name()))
                    .collect();
                assert!(left.is_empty(), "init wrote into the temp dir: {left:?}");
            }
            return;
        }
        let dir = scratch_dir("empty-tmp");
        run_child_with_tmpdir(NAME, &dir);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
