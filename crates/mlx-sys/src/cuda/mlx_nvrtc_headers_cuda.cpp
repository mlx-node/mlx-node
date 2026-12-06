// Packaged Windows app: the CUDA headers MLX's NVRTC JIT needs come from NVRTC
// itself, not from a CUDA toolkit tree shipped with the app.
//
// MLX reads `%CUDA_HOME%\include` once, at its first JIT compile
// (`include_path_args` in mlx/backend/cuda/jit_module.cpp), and throws "Can not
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
#include <string>

namespace {

namespace fs = std::filesystem;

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

// Returns an empty string on success, else the reason.
std::string install(const fs::path& root) {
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
