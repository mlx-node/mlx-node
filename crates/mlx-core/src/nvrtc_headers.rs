//! Packaged Windows app: runtime DLL search-directory registration and NVRTC's
//! bundled CUDA headers in place of a shipped CUDA toolkit tree.
//!
//! On every addon load, this hook registers the addon, NVRTC, and cuDNN
//! directories via `AddDllDirectory` so dynamic bare-name loads
//! (`nvrtc-builtins64_*.dll`, `nvJitLink_130_0.dll`, `cudnn_*64_9.dll`) succeed
//! in hosts like Electron that restrict DLL lookup with
//! `SetDefaultDllDirectories`.
//!
//! When the packaged app also names a per-user folder in [`HEADERS_DIR_ENV`],
//! the addon preloads the matching `nvrtc-builtins` DLL, installs NVRTC's
//! bundled CUDA headers there, and points `CUDA_HOME` at them
//! (`crates/mlx-sys/src/cuda/mlx_nvrtc_headers_cuda.cpp`). Without the
//! variable, header installation is skipped after registering the runtime DLL
//! directories.
//!
//! Both steps run from the single module-exports hook, which NAPI calls while
//! it registers the addon, before `require()` returns: no JS call can reach
//! MLX, and so no JIT compile or cuDNN/NVRTC dynamic load can happen before it.
//! A `#[module_init]` ctor runs earlier but inside `DllMain`, under the loader
//! lock, where `AddDllDirectory` / `LoadLibrary` must not run.

use std::ffi::{CStr, OsString};
use std::os::windows::ffi::OsStrExt;
use std::sync::OnceLock;

use napi::bindgen_prelude::Object;
use napi_derive::napi;

/// Set only by the packaged Windows app (`packages/desktop`, and the probe in
/// `packages/dashboard/src/api/handlers/host.ts`).
pub const HEADERS_DIR_ENV: &str = "MLX_NVRTC_HEADERS_DIR";

#[napi(module_exports)]
pub fn install_nvrtc_bundled_headers(_exports: Object<'_>) -> napi::Result<()> {
    // Always register the runtime DLL directories first so dynamic loads
    // (`nvrtc-builtins64_*.dll`, `nvJitLink_130_0.dll`, `cudnn_*64_9.dll`)
    // work under `SetDefaultDllDirectories` even when `HEADERS_DIR_ENV` is
    // unset, and before `install()` runs NVRTC bundled-header extraction.
    // The C++ side caches successfully registered directories under a mutex,
    // so calling this directly is O(1) after the first call and remains
    // retryable if an earlier attempt failed.
    register_runtime_dll_dirs().map_err(napi::Error::from_reason)?;

    let Some(root) = std::env::var_os(HEADERS_DIR_ENV).filter(|root| !root.is_empty()) else {
        return Ok(());
    };
    // Each worker thread registers the addon again; the install and the
    // `CUDA_HOME` it sets are per process.
    static INSTALLED: OnceLock<Result<(), String>> = OnceLock::new();
    INSTALLED
        .get_or_init(|| install(&root))
        .clone()
        .map_err(napi::Error::from_reason)
}

fn register_runtime_dll_dirs() -> Result<(), String> {
    let mut error = [0u8; 4096];
    // SAFETY: `error` outlives the call; the C++ side catches every exception
    // and NUL-terminates `error` within its length.
    let registered = unsafe {
        mlx_sys::mlx_windows_register_runtime_dll_dirs(error.as_mut_ptr().cast(), error.len())
    };
    if registered {
        return Ok(());
    }
    let reason = CStr::from_bytes_until_nul(&error)
        .map(|reason| reason.to_string_lossy().into_owned())
        .unwrap_or_default();
    Err(format!(
        "cannot register Windows runtime DLL search directories: {reason}"
    ))
}

fn install(root: &OsString) -> Result<(), String> {
    let wide: Vec<u16> = root.encode_wide().collect();
    let mut error = [0u8; 4096];
    // SAFETY: `wide` and `error` outlive the call; the C++ side catches every
    // exception and NUL-terminates `error` within its length.
    let installed = unsafe {
        mlx_sys::mlx_nvrtc_install_bundled_headers(
            wide.as_ptr(),
            wide.len(),
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if installed {
        return Ok(());
    }
    let reason = CStr::from_bytes_until_nul(&error)
        .map(|reason| reason.to_string_lossy().into_owned())
        .unwrap_or_default();
    Err(format!(
        "cannot prepare the CUDA headers for NVRTC ({HEADERS_DIR_ENV}={}): {reason}",
        root.display()
    ))
}
