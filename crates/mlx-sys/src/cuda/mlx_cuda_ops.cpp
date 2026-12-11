#include "mlx_cuda_ops.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <functional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace mlx::core::cu {

namespace {

bool cuda_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

} // namespace

CUfunction jit_kernel(
    Device& device, std::string_view source, std::string_view entry) {
  struct Key {
    int dev;
    const char* src_ptr;
    size_t src_len;
    std::string_view entry;
    bool operator==(const Key& o) const noexcept {
      return dev == o.dev && src_ptr == o.src_ptr && src_len == o.src_len &&
          entry == o.entry;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
      size_t h = std::hash<int>{}(k.dev);
      h ^= std::hash<const void*>{}(k.src_ptr) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<size_t>{}(k.src_len) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<std::string_view>{}(k.entry) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct Cache {
    std::deque<std::string> entry_storage;
    std::unordered_map<Key, CUfunction, KeyHash> map;
  };
  thread_local Cache cache;
  const Key lookup{device.cuda_device(), source.data(), source.size(), entry};
  if (auto it = cache.map.find(lookup); it != cache.map.end()) {
    return it->second;
  }
  const auto source_hash = fnv1a_64(source);
  std::string safe_entry(entry);
  for (char& c : safe_entry) {
    switch (c) {
      case '<':
      case '>':
      case ':':
      case '"':
      case '/':
      case '\\':
      case '|':
      case '?':
      case '*':
      case ',':
      case ' ':
        c = '_';
        break;
      default:
        break;
    }
  }
  const bool use_disk_cache = cuda_disk_cache_enabled();
  const auto module_name = use_disk_cache
      ? (safe_entry + "_" + std::to_string(source_hash) + "_" +
         jit_cache_signature(device))
      : (safe_entry + "_" + std::to_string(source_hash) + "_" +
         std::to_string(device.compute_capability_major()) + "_" +
         std::to_string(device.compute_capability_minor()));
  auto& module = get_jit_module(
      device,
      module_name,
      [&] {
        return std::make_tuple(
            false,
            std::string(source),
            std::vector<std::string>{std::string(entry)});
      },
      /*use_disk_cache=*/use_disk_cache);
  CUfunction fn = module.get_kernel(std::string(entry));
  cache.entry_storage.emplace_back(entry);
  const Key stored{
      device.cuda_device(), source.data(), source.size(),
      std::string_view(cache.entry_storage.back())};
  cache.map.emplace(stored, fn);
  return fn;
}

} // namespace mlx::core::cu
#endif
