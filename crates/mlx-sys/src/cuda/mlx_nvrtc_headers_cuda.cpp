// Packaged Windows app: the CUDA headers MLX's NVRTC JIT needs come from NVRTC
// itself, not from a CUDA toolkit tree shipped with the app.
//
// MLX reads `%CUDA_HOME%\include` once, at its first JIT compile
// (`include_paths` in mlx/backend/cuda/jit_module.cpp), and throws "Can not
// find locations of CUDA headers" when it is missing. NVRTC 13.3+ carries these
// headers inside nvrtc-builtins and extracts them on request. They go to
// `<root>\<bundle key>\include` and CUDA_HOME is pointed at
// `<root>\<bundle key>`, so one folder only ever holds the headers of one
// NVRTC build.

#if defined(_WIN32) && defined(MLX_NODE_CUDA_ENABLED)

#include <windows.h>

#include <nvrtc.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_set>

namespace {

namespace fs = std::filesystem;

std::wstring module_directory(HMODULE mod) {
  if (!mod) return {};
  constexpr size_t kMaxCapacity = 32768;
  size_t capacity = MAX_PATH;
  std::wstring buffer;
  for (;;) {
    buffer.assign(capacity, L'\0');
    const DWORD len = GetModuleFileNameW(
        mod, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (len == 0) return {};
    if (len < buffer.size()) {
      buffer.resize(len);
      break;
    }
    if (capacity >= kMaxCapacity) return {};
    capacity = std::min(capacity * 2, kMaxCapacity);
  }
  return fs::path(buffer).parent_path().wstring();
}

bool is_ascii_alpha(wchar_t c) {
  return (c >= L'A' && c <= L'Z') || (c >= L'a' && c <= L'z');
}

// Node loads `.node` addons via `path.toNamespacedPath()`, which adds `\\?\`
// extended-length prefixes. Strip `\\?\UNC\...` -> `\\...` and `\\?\X:\...` ->
// `X:\...` before calling `AddDllDirectory` / `LoadLibraryExW`, leaving
// `\\?\Volume{...}` paths intact.
std::wstring strip_extended_length_prefix(const std::wstring& path) {
  if (path.size() < 4 || path.compare(0, 4, L"\\\\?\\") != 0) {
    return path;
  }
  if (path.size() >= 8 && (path[4] == L'U' || path[4] == L'u') &&
      (path[5] == L'N' || path[5] == L'n') &&
      (path[6] == L'C' || path[6] == L'c') &&
      (path[7] == L'\\' || path[7] == L'/')) {
    return L"\\\\" + path.substr(8);
  }
  if (path.size() >= 7 && is_ascii_alpha(path[4]) && path[5] == L':' &&
      (path[6] == L'\\' || path[6] == L'/')) {
    return path.substr(4);
  }
  return path;
}

std::wstring canonical_dir_key(const std::wstring& dir) {
  std::wstring s = dir;
  for (wchar_t& ch : s) {
    if (ch == L'/') ch = L'\\';
  }
  while (!s.empty() && s.back() == L'\\') {
    // Keep the trailing backslash for drive roots (`X:\`) and prefixed roots
    // (`\\?\X:\`).
    if (s.size() >= 3 && s[s.size() - 2] == L':' &&
        is_ascii_alpha(s[s.size() - 3])) {
      break;
    }
    s.pop_back();
  }
  if (s.empty()) return {};
  const int needed = LCMapStringEx(
      LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, s.data(),
      static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr, 0);
  if (needed <= 0) return s;
  std::wstring lowered(static_cast<size_t>(needed), L'\0');
  const int written = LCMapStringEx(
      LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, s.data(),
      static_cast<int>(s.size()), lowered.data(), needed, nullptr, nullptr, 0);
  if (written <= 0) return s;
  lowered.resize(static_cast<size_t>(written));
  return lowered;
}

// Electron and other hardened Win32 hosts call `SetDefaultDllDirectories(...)`,
// which removes `%PATH%` from dynamic bare-name `LoadLibrary("<name>.dll")`
// lookups. Upstream MLX registers its runtime directories in a `/DELAYLOAD`
// hook (`mlx/backend/cuda/delayload.cpp`), which never runs when MLX is linked
// statically into the addon without `/DELAYLOAD`.
//
// Register the addon, NVRTC, and cuDNN directories with `AddDllDirectory` once
// per process so runtime dynamic loads (`nvrtc-builtins64_*.dll`,
// `nvJitLink_130_0.dll`, `cudnn_*64_9.dll`) resolve from the shipped runtime
// folder without ever calling `SetDefaultDllDirectories` (which would break
// `%PATH%` lookup in plain `node.exe` hosts).
void register_runtime_dll_dirs_once() {
  static std::once_flag once;
  std::call_once(once, []() {
    std::unordered_set<std::wstring> seen;
    auto add_module_dir = [&seen](HMODULE mod) {
      const std::wstring raw = module_directory(mod);
      if (raw.empty()) return;
      const std::wstring normalized = strip_extended_length_prefix(raw);
      const std::wstring key = canonical_dir_key(normalized);
      if (key.empty() || !seen.insert(key).second) return;
      if (!AddDllDirectory(normalized.c_str()) && normalized != raw) {
        AddDllDirectory(raw.c_str());
      }
    };

    HMODULE self = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&register_runtime_dll_dirs_once),
            &self)) {
      add_module_dir(self);
    }
    add_module_dir(GetModuleHandleW(L"nvrtc64_130_0.dll"));
    add_module_dir(GetModuleHandleW(L"cudnn64_9.dll"));
  });
}

std::string to_utf8(const std::wstring& wide) {
  if (wide.empty()) return {};
  const int size = WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0,
      nullptr, nullptr);
  if (size <= 0) return {};
  std::string out(static_cast<size_t>(size), '\0');
  WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), size,
      nullptr, nullptr);
  return out;
}

void write_error(char* out, size_t capacity, const std::string& message) {
  if (!out || capacity == 0) return;
  const size_t length = std::min(message.size(), capacity - 1);
  std::memcpy(out, message.data(), length);
  out[length] = '\0';
}

#ifdef NVRTC_INSTALL_HEADERS_FORCE_OVERWRITE

std::string describe(nvrtcResult rc, const char* log) {
  std::string text = nvrtcGetErrorString(rc);
  if (log && *log) text += std::string(": ") + log;
  return text;
}

// Preloads the exact sibling `nvrtc-builtins64_<major><minor>.dll` next to
// `nvrtc64_130_0.dll` before NVRTC performs its own bare-name `LoadLibrary`.
// This protects both hosts that call `SetDefaultDllDirectories` without
// `LOAD_LIBRARY_SEARCH_USER_DIRS` and plain `node.exe` hosts where `PATH`
// omits the addon directory or lists a different CUDA toolkit first.
void preload_nvrtc_builtins(HMODULE nvrtc, int major, int minor) {
  if (!nvrtc || major <= 0 || minor < 0) return;
  const std::wstring builtins_name = L"nvrtc-builtins64_" +
      std::to_wstring(major) + std::to_wstring(minor) + L".dll";
  if (GetModuleHandleW(builtins_name.c_str()) != nullptr) return;

  const std::wstring raw_dir = module_directory(nvrtc);
  if (raw_dir.empty()) return;
  const std::wstring normalized_dir = strip_extended_length_prefix(raw_dir);

  const fs::path normalized_path =
      (fs::path(normalized_dir) / builtins_name).make_preferred();
  std::error_code ec;
  if (fs::is_regular_file(normalized_path, ec)) {
    if (!LoadLibraryExW(
            normalized_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) &&
        normalized_dir != raw_dir) {
      const fs::path raw_path =
          (fs::path(raw_dir) / builtins_name).make_preferred();
      LoadLibraryExW(raw_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    return;
  }

  if (normalized_dir != raw_dir) {
    const fs::path raw_path =
        (fs::path(raw_dir) / builtins_name).make_preferred();
    ec.clear();
    if (fs::is_regular_file(raw_path, ec)) {
      LoadLibraryExW(raw_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
}

// Returns an empty string on success, else the reason.
std::string install(const fs::path& root) {
  register_runtime_dll_dirs_once();

  int major = 0;
  int minor = 0;
  nvrtcVersion(&major, &minor);
  const std::string version = std::to_string(major) + "." + std::to_string(minor);

  // Resolved at run time, not imported: an import would stop the addon from
  // loading at all next to an NVRTC older than 13.3. The name is the one the
  // app ships (WINDOWS_RUNTIME_DLLS in packages/desktop/scripts/windows-payload.ts).
  HMODULE nvrtc = GetModuleHandleW(L"nvrtc64_130_0.dll");
  if (!nvrtc) {
    return "nvrtc64_130_0.dll is not loaded in this process (NVRTC " + version +
        " answered nvrtcVersion)";
  }
  const auto get_info = reinterpret_cast<decltype(&nvrtcGetBundledHeadersInfo)>(
      GetProcAddress(nvrtc, "nvrtcGetBundledHeadersInfo"));
  const auto install_headers =
      reinterpret_cast<decltype(&nvrtcInstallBundledHeaders)>(
          GetProcAddress(nvrtc, "nvrtcInstallBundledHeaders"));
  if (!get_info || !install_headers) {
    return "NVRTC " + version +
        " has no bundled CUDA headers; the app needs NVRTC 13.3 or newer";
  }

  preload_nvrtc_builtins(nvrtc, major, minor);

  nvrtcBundledHeadersInfo info{};
  const char* log = nullptr;
  nvrtcResult rc = get_info(&info, &log);
  if (rc != NVRTC_SUCCESS) {
    return "NVRTC " + version +
        " could not describe its bundled CUDA headers: " + describe(rc, log);
  }
  if (!info.available) {
    return "NVRTC " + version + " carries no bundled CUDA headers";
  }

  // NVRTC's version marker records only the CUDA major.minor, and its install
  // skips any folder whose marker matches: two NVRTC 13.4 builds measured
  // with 2309 and 2273 headers would share a `13.4` folder. The file count and
  // size tell such builds apart.
  const fs::path home = root /
      (std::to_wstring(info.cudaVersionMajor) + L"." +
       std::to_wstring(info.cudaVersionMinor) + L"-" +
       std::to_wstring(info.numFiles) + L"-" +
       std::to_wstring(info.uncompressedSize));
  const fs::path include = home / L"include";

  // MLX reads CUDA_HOME from the narrow environment and hands NVRTC narrow
  // include paths, both in the ANSI code page, and NVRTC reads the install
  // path in that code page too (a UTF-8 path lands in a misspelled folder).
  // So set CUDA_HOME first and install into the narrow path MLX will use.
  // `_wputenv_s` updates the C runtime's copy that `std::getenv` reads;
  // SetEnvironmentVariableW alone would not.
  if (_wputenv_s(L"CUDA_HOME", home.c_str()) != 0) {
    return "could not set CUDA_HOME to " + to_utf8(home.wstring());
  }
  const char* seen = std::getenv("CUDA_HOME");
  if (!seen || fs::path(seen) != home) {
    return to_utf8(home.wstring()) +
        " cannot be written in this system's ANSI code page (" +
        std::to_string(GetACP()) + "), which MLX and NVRTC use for paths";
  }
  const std::string narrow_include = std::string(seen) + "\\include";
  // Creates the missing folders, skips the copy when the version marker
  // matches, and waits on NVRTC's file lock while another process installs.
  log = nullptr;
  rc = install_headers(
      narrow_include.c_str(), NVRTC_INSTALL_HEADERS_SKIP_IF_EXISTS, &log);
  if (rc != NVRTC_SUCCESS) {
    return "NVRTC " + version + " could not install its bundled CUDA headers into " +
        to_utf8(include.wstring()) + ": " + describe(rc, log);
  }
  // NVRTC writes the marker after the headers (a killed install leaves none),
  // so without it here the headers are not where MLX will look.
  const fs::path marker = include / L".nvrtc_headers_version";
  std::error_code ec;
  if (!fs::exists(marker, ec)) {
    return "NVRTC " + version + " reported its CUDA headers installed, but " +
        to_utf8(marker.wstring()) + " is missing";
  }
  return {};
}

#else

std::string install(const fs::path&) {
  return "this addon was built against CUDA headers older than 13.3, which "
         "have no NVRTC bundled-headers API";
}

#endif

}  // namespace

extern "C" void mlx_windows_register_runtime_dll_dirs() {
  try {
    register_runtime_dll_dirs_once();
  } catch (...) {
  }
}

extern "C" bool mlx_nvrtc_install_bundled_headers(
    const wchar_t* root,
    size_t root_len,
    char* error_out,
    size_t error_capacity) {
  try {
    const std::string error = install(fs::path(std::wstring(root, root_len)));
    if (error.empty()) return true;
    write_error(error_out, error_capacity, error);
  } catch (const std::exception& e) {
    write_error(
        error_out, error_capacity,
        std::string("could not install NVRTC's bundled CUDA headers: ") +
            e.what());
  } catch (...) {
    write_error(
        error_out, error_capacity,
        "could not install NVRTC's bundled CUDA headers");
  }
  return false;
}

#endif
