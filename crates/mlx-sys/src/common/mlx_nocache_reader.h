#pragma once

#include "mlx/io/load.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace mlx_node {

/// Active byte-size threshold above which SafeTensors loads use the
/// `F_NOCACHE` 16 KiB-aligned reader on macOS.
///
/// Controlled by:
/// - `MLX_SAFETENSORS_NOCACHE`: `auto` (default on macOS), `0`/`false`/`off`/`no`
///   (disables -> returns `UINT64_MAX`), or `1`/`true`/`on`/`yes` (forces all
///   shards -> returns `0`).
/// - `MLX_SAFETENSORS_NOCACHE_THRESHOLD_BYTES`: byte threshold in `auto` mode
///   (defaults to 1 MiB on macOS).
///
/// Always returns `UINT64_MAX` on non-Apple platforms.
uint64_t safetensors_nocache_threshold_bytes() noexcept;

/// Decides whether `path` should be opened with `NocacheFdReader`.
///
/// `mode`:
/// - `< 0`: force cached fallback (never use `NocacheFdReader`)
/// - `0`: auto (follow env vars + file size >= threshold)
/// - `> 0`: force `NocacheFdReader` on Apple platforms regardless of file size
bool should_use_nocache_reader(const char* path, int32_t mode) noexcept;

/// Opens `path` using a 16 KiB-aligned `F_NOCACHE` reader (Apple platforms).
/// Throws `std::runtime_error` on failure or on non-Apple platforms.
std::shared_ptr<mlx::core::io::Reader> make_nocache_fd_reader(
    const std::string& path);

/// Reads `[file_offset, file_offset + out_len)` from `path` using the
/// 16 KiB-aligned `F_NOCACHE` reader. Returns `false` on any I/O error,
/// bounds overflow, or short read (never throws).
bool nocache_read_raw_range(
    const char* path,
    uint64_t file_offset,
    uint8_t* out,
    size_t out_len) noexcept;

/// Pure-CPU self-test verifying `NocacheFdReader::read_range_parallel` drains
/// every background worker future BEFORE unwinding when the final calling-thread
/// slice (or a worker slice) throws. Requires a `>= 32 MiB` regular file at `path`.
bool nocache_reader_selftest_parallel_exception_drain(const char* path) noexcept;

}  // namespace mlx_node
