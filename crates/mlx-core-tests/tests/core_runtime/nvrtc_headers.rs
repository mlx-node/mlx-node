//! Windows runtime DLL search-directory registration and NVRTC bundled-header
//! installation tests.
//!
//! Spawns a fresh subprocess before calling `SetDefaultDllDirectories` so the
//! process-global DLL search policy does not taint sibling tests in the parent
//! runner.

use std::ffi::{CStr, OsString, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::process::Command;

const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;
const CHILD_SENTINEL_ENV: &str = "MLX_TEST_NVRTC_RESTRICTED_DLL_DIRS_CHILD";

unsafe extern "system" {
    fn SetDefaultDllDirectories(directory_flags: u32) -> i32;
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
    fn GetModuleFileNameW(h_module: *mut c_void, lp_filename: *mut u16, n_size: u32) -> u32;
}

fn to_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn module_dir(dll_name: &str) -> Option<PathBuf> {
    let wide = to_wide_nul(dll_name);
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        return None;
    }
    let mut cap = 260usize;
    loop {
        let mut buf = vec![0u16; cap];
        let len =
            unsafe { GetModuleFileNameW(handle, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len == 0 {
            return None;
        }
        if len < buf.len() {
            buf.truncate(len);
            let path = PathBuf::from(OsString::from_wide(&buf));
            return path.parent().map(Path::to_path_buf);
        }
        if cap >= 32768 {
            return None;
        }
        cap = (cap * 2).min(32768);
    }
}

fn find_nvrtc_builtins_name(dir: &Path) -> Option<String> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let lower = name_str.to_ascii_lowercase();
        if lower.starts_with("nvrtc-builtins64_") && lower.ends_with(".dll") {
            return Some(name_str.to_owned());
        }
    }
    None
}

fn is_loaded(dll_name: &str) -> bool {
    let wide = to_wide_nul(dll_name);
    !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null()
}

fn normalize_dir_for_compare(path: &Path) -> String {
    let s = path.to_string_lossy();
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    stripped.trim_end_matches(['\\', '/']).to_ascii_lowercase()
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn register_runtime_dll_dirs_checked() {
    let mut error_buf = [0u8; 4096];
    let ok = unsafe {
        mlx_sys::mlx_windows_register_runtime_dll_dirs(
            error_buf.as_mut_ptr().cast(),
            error_buf.len(),
        )
    };
    if !ok {
        let reason = CStr::from_bytes_until_nul(&error_buf)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        panic!("mlx_windows_register_runtime_dll_dirs failed: {reason}");
    }
}

#[test]
fn register_runtime_dll_dirs_is_idempotent() {
    for _ in 0..4 {
        register_runtime_dll_dirs_checked();
    }
}

#[test]
fn windows_runtime_dll_dirs_and_nvrtc_headers_under_restricted_search() {
    let exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(exe)
        .args([
            "--exact",
            "nvrtc_headers::child_restricted_default_dll_directories",
            "--ignored",
            "--nocapture",
        ])
        .env(CHILD_SENTINEL_ENV, "1")
        .output()
        .expect("spawn child test");
    assert!(
        output.status.success(),
        "child restricted-DLL-dirs test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "invoked in a fresh subprocess by windows_runtime_dll_dirs_and_nvrtc_headers_under_restricted_search"]
fn child_restricted_default_dll_directories() {
    if std::env::var_os(CHILD_SENTINEL_ENV).is_none() {
        return;
    }

    // 1. Restrict Win32 DLL lookup the same way Electron / hardened hosts do:
    //    `%PATH%` is ignored for dynamic bare-name loads; only app dir,
    //    System32, and directories registered via `AddDllDirectory` are
    //    searched.
    let set_ok = unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) };
    assert_ne!(
        set_ok,
        0,
        "SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) failed: {}",
        std::io::Error::last_os_error()
    );

    // 2. Locate an unloaded sibling DLL beside `nvrtc64_130_0.dll` (preferring
    //    `nvJitLink_130_0.dll`, falling back to `nvrtc-builtins64_*.dll`).
    let nvrtc_dir = module_dir("nvrtc64_130_0.dll")
        .expect("nvrtc64_130_0.dll must be loaded in the test process");
    let exe_dir = std::env::current_exe()
        .expect("current_exe")
        .parent()
        .expect("exe parent")
        .to_path_buf();

    let mut probe_dll: Option<String> = None;
    let nvjitlink = "nvJitLink_130_0.dll";
    if nvrtc_dir.join(nvjitlink).is_file() && !is_loaded(nvjitlink) {
        probe_dll = Some(nvjitlink.to_owned());
    } else if let Some(builtins) = find_nvrtc_builtins_name(&nvrtc_dir) {
        probe_dll = Some(builtins);
    }
    let probe_dll = probe_dll.unwrap_or_else(|| {
        panic!(
            "expected nvJitLink_130_0.dll or nvrtc-builtins64_*.dll in {}",
            nvrtc_dir.display()
        )
    });
    let probe_wide = to_wide_nul(&probe_dll);

    // If the probe DLL is neither already loaded nor colocated in the exe dir,
    // verify that restricted search blocks it BEFORE we register runtime dirs.
    let colocated_in_exe_dir = normalize_dir_for_compare(&nvrtc_dir)
        == normalize_dir_for_compare(&exe_dir)
        || exe_dir.join(&probe_dll).is_file();
    if !is_loaded(&probe_dll) && !colocated_in_exe_dir {
        let before = unsafe { LoadLibraryW(probe_wide.as_ptr()) };
        assert!(
            before.is_null(),
            "expected LoadLibraryW({probe_dll}) to fail before AddDllDirectory under restricted default dirs"
        );
    }

    // 3. Register runtime DLL directories (and verify idempotency) and confirm
    //    bare-name `LoadLibraryW` now resolves the probe DLL via
    //    `AddDllDirectory` alone.
    register_runtime_dll_dirs_checked();
    register_runtime_dll_dirs_checked();
    let after = unsafe { LoadLibraryW(probe_wide.as_ptr()) };
    assert!(
        !after.is_null(),
        "LoadLibraryW({probe_dll}) failed after mlx_windows_register_runtime_dll_dirs(): {}",
        std::io::Error::last_os_error()
    );
    unsafe {
        FreeLibrary(after);
    }

    // 4. Install NVRTC bundled CUDA headers into a fresh temp directory under
    //    the restricted DLL search policy and verify `CUDA_HOME` + marker.
    let temp_root = std::env::temp_dir().join(format!(
        "mlx_nvrtc_headers_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos()
    ));
    let _guard = TempDirGuard(temp_root.clone());

    let wide_root: Vec<u16> = temp_root.as_os_str().encode_wide().collect();
    let mut error_buf = [0u8; 4096];
    let ok = unsafe {
        mlx_sys::mlx_nvrtc_install_bundled_headers(
            wide_root.as_ptr(),
            wide_root.len(),
            error_buf.as_mut_ptr().cast(),
            error_buf.len(),
        )
    };
    if !ok {
        let reason = CStr::from_bytes_until_nul(&error_buf)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        panic!("mlx_nvrtc_install_bundled_headers failed under restricted DLL search: {reason}");
    }

    let cuda_home = std::env::var_os("CUDA_HOME").expect("CUDA_HOME must be set after install");
    let cuda_home_path = PathBuf::from(&cuda_home);
    assert!(
        cuda_home_path.starts_with(&temp_root),
        "expected CUDA_HOME ({}) to be under temp root ({})",
        cuda_home_path.display(),
        temp_root.display()
    );
    let marker = cuda_home_path
        .join("include")
        .join(".nvrtc_headers_version");
    assert!(
        marker.is_file(),
        "expected NVRTC headers version marker at {}",
        marker.display()
    );
}

#[test]
fn nvrtc_headers_accepts_byte_identical_preloaded_builtins_copy() {
    let temp_root = std::env::temp_dir().join(format!(
        "mlx_nvrtc_builtins_copy_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos()
    ));
    let _guard = TempDirGuard(temp_root.clone());

    let exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(exe)
        .args([
            "--exact",
            "nvrtc_headers::child_byte_identical_preloaded_builtins",
            "--ignored",
            "--nocapture",
        ])
        .env(CHILD_SENTINEL_ENV, &temp_root)
        .output()
        .expect("spawn child test");
    assert!(
        output.status.success(),
        "child byte-identical builtins test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "invoked in a fresh subprocess by nvrtc_headers_accepts_byte_identical_preloaded_builtins_copy"]
fn child_byte_identical_preloaded_builtins() {
    let Some(temp_root_os) = std::env::var_os(CHILD_SENTINEL_ENV) else {
        return;
    };
    let temp_root = PathBuf::from(temp_root_os);

    let nvrtc_dir = module_dir("nvrtc64_130_0.dll")
        .expect("nvrtc64_130_0.dll must be loaded in the test process");
    let builtins_name = find_nvrtc_builtins_name(&nvrtc_dir)
        .expect("expected nvrtc-builtins64_*.dll beside nvrtc64_130_0.dll");
    let src_builtins = nvrtc_dir.join(&builtins_name);

    let copy_dir = temp_root.join("other_dir");
    std::fs::create_dir_all(&copy_dir).expect("create temp copy dir");
    let copied_builtins = copy_dir.join(&builtins_name);
    std::fs::copy(&src_builtins, &copied_builtins).expect("copy nvrtc-builtins dll");

    let copied_wide: Vec<u16> = copied_builtins
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let preloaded = unsafe { LoadLibraryW(copied_wide.as_ptr()) };
    assert!(
        !preloaded.is_null(),
        "LoadLibraryW({}) failed: {}",
        copied_builtins.display(),
        std::io::Error::last_os_error()
    );

    let headers_root = temp_root.join("headers");
    let wide_root: Vec<u16> = headers_root.as_os_str().encode_wide().collect();
    let mut error_buf = [0u8; 4096];
    let ok = unsafe {
        mlx_sys::mlx_nvrtc_install_bundled_headers(
            wide_root.as_ptr(),
            wide_root.len(),
            error_buf.as_mut_ptr().cast(),
            error_buf.len(),
        )
    };
    if !ok {
        let reason = CStr::from_bytes_until_nul(&error_buf)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        panic!("expected byte-identical preloaded builtins copy to succeed, got: {reason}");
    }

    let cuda_home = std::env::var_os("CUDA_HOME").expect("CUDA_HOME must be set after install");
    let marker = PathBuf::from(&cuda_home)
        .join("include")
        .join(".nvrtc_headers_version");
    assert!(
        marker.is_file(),
        "expected NVRTC headers version marker at {}",
        marker.display()
    );

    unsafe {
        FreeLibrary(preloaded);
    }
}
