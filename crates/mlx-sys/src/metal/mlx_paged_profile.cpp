// Profile-run helpers for the vLLM-style auto-sized block pool.
//
// The profile-run sequence in `crates/mlx-paged-attn/src/profile.rs`:
//   1. reset peak memory counter
//   2. dummy forward at (batch=1, seq=max_position_embeddings)
//   3. eval + read peak memory
//   4. compute kv-cache budget = total_memory * util - peak - safety_margin
//   5. divide by per-block bytes -> num_blocks
//
// Steps 1, 3, 4 need three things from MLX/Metal that the existing FFI in
// `mlx_stream.cpp` already exposes (`mlx_get_peak_memory`,
// `mlx_reset_peak_memory`, `mlx_get_active_memory`). Step 4 also needs the
// total system memory — `device_info()["memory_size"]` — which is what this
// file adds.
//
// On non-Metal hosts `mlx_total_system_memory` falls back to the sysctl
// `hw.memsize` value if available, else returns 0 so the profile.rs caller
// can surface a clear error. This is the same `sysctlbyname("hw.memsize")`
// MLX itself uses inside `device_info.cpp`, so the values agree by
// construction; we just expose it through FFI without going through
// MLX's `device_info()` map (which cannot be called when Metal is
// unavailable).

#include "mlx_common.h"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__APPLE__)
#include "mlx/backend/metal/device.h"
#endif

extern "C" {

// Total physical system memory in bytes (Apple Silicon: unified memory
// shared with the GPU). On macOS this matches `device_info()["memory_size"]`
// when Metal is available; we read sysctl directly so the call works on
// pre-MLX-init paths and on no-Metal hosts.
//
// Fallible-FFI contract: returns 0 on success and writes the value through
// `out_value`. Returns -1 if sysctl fails or an exception is caught
// (`out_value` is left untouched on failure).
//
// Wrapped in a catch-all so any unexpected failure (sysctl currently never
// throws, but this is defense-in-depth: future MLX changes could add a
// memory-size helper that does) cannot unwind across the FFI boundary
// into Rust — that would abort the process via "Rust cannot catch
// foreign exceptions".
int32_t mlx_total_system_memory(uint64_t* out_value) {
#if defined(__APPLE__)
  try {
    size_t memsize = 0;
    size_t length = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &length, nullptr, 0) != 0) {
      return -1;
    }
    if (out_value != nullptr) {
      *out_value = static_cast<uint64_t>(memsize);
    }
    return 0;
  } catch (...) {
    return -1;
  }
#else
  (void)out_value;
  return -1;
#endif
}

// Wrap an existing MTL::Buffer (passed as `void*` for FFI) as an MLX
// `array` view — zero-copy, no host roundtrip — with an optional final-release
// callback (`release_cb(release_ctx)`).
//
// Used by `LayerKVPool` and `SsdKvPlanes` to expose per-layer Metal buffers as
// MLX-traceable inputs while keeping external KV byte accounting attached to
// each buffer's true final release across pool resizes, pool drops, and shared
// MLX aliases.
//
// Inputs:
// - `metal_buffer_ptr`: an `MTL::Buffer*` (the same pointer
//   `mlx_array_get_metal_buffer` returns). The function retains the
//   buffer for the array's lifetime, so the caller does NOT need to
//   keep the original holder alive — though typically callers will
//   anyway because the same buffer is shared with their own write path.
// - `dims`/`ndim`: shape of the view (caller is responsible for total
//   element count being consistent with the buffer's byte length / dtype
//   size — we don't sanity-check because the caller already knows the
//   pool's shape).
// - `dtype_code`: `BridgeDType` enum value matching the on-buffer element
//   dtype (Fp16/Bf16, or Int8 for an int8 cache).
// - `release_cb` / `release_ctx`: optional final-release callback.
//   **Unconditional ownership contract**: when `release_cb != nullptr`, C++
//   takes ownership of `release_ctx` immediately and guarantees invoking
//   `release_cb(release_ctx)` **exactly once** on every path:
//   - on success: inside the returned array's final `allocator::Data` deleter,
//     strictly AFTER `MTL::Buffer::release()`, once the last view/alias drops;
//   - on any failure (invalid arguments, Metal unavailable, or C++ exception):
//     before returning `nullptr`, so the caller must NOT also drop
//     `release_ctx` on a null return.
//   When `release_cb == nullptr`, the deleter uses a single-pointer closure
//   (zero extra overhead for non-KV callers).
//
// Returns a heap-allocated `mlx_array*` (caller frees via `mlx_array_delete`).
// Returns nullptr on Metal-unavailable hosts, null buffer pointers, or
// invalid args/exceptions.
//
// SAFETY / lifetime contract:
// `MTL::Buffer` is reference-counted via Apple's `NS::Referencing`
// (retain/release). We construct the `Deleter` before retaining the buffer,
// bump the refcount right before transferring ownership to `allocator::Data`,
// and the array's `Deleter` lambda calls `MTL::Buffer::release()` followed by
// `release_cb(release_ctx)` when the final `Data` reference drops. This makes
// both the GPU allocation and the caller's byte-accounting guard live until
// the last reference (pool or MLX view/alias) is released.
//
// We construct the `allocator::Buffer{void*}` from the MTL::Buffer*
// the same way MLX uses internally for its own metal-backed arrays
// (see `MetalAllocator::make_buffer`). MLX's `allocator::free`
// would do its own retain/release accounting against the MetalAllocator
// pool — but we bypass that path entirely by supplying our own
// deleter that calls `MTL::Buffer::release()` directly. The buffer
// was made by the caller (typically Rust's `metal::Device::try_new_buffer`),
// not by the MLX allocator, so MLX's pool accounting must NOT be
// invoked on it.
mlx_array* mlx_array_from_metal_buffer_view_with_deleter(
    void* metal_buffer_ptr,
    const int64_t* dims,
    size_t ndim,
    int32_t dtype_code,
    void (*release_cb)(void*),
    void* release_ctx) {
  struct ReleaseGuard {
    void (*cb)(void*);
    void* ctx;
    void disarm() noexcept {
      cb = nullptr;
      ctx = nullptr;
    }
    ~ReleaseGuard() noexcept {
      if (cb != nullptr) {
        cb(ctx);
      }
    }
  };

  ReleaseGuard ctx_guard{release_cb, release_ctx};

  if (!metal_buffer_ptr || !mlx::core::metal::is_available()) {
    return nullptr;
  }
  if (!dims || ndim == 0) {
    return nullptr;
  }

  try {
    mlx::core::Dtype dtype = to_mlx_dtype(dtype_code);
    mlx::core::Shape shape = make_shape(dims, ndim);
    auto buf = mlx::core::allocator::Buffer{metal_buffer_ptr};

#if defined(__APPLE__)
    auto* mtl_buffer = static_cast<MTL::Buffer*>(metal_buffer_ptr);
    // Build the `std::function` deleter BEFORE calling `mtl_buffer->retain()`
    // and BEFORE disarming `ctx_guard`: if a capturing closure allocates and
    // throws `std::bad_alloc`, neither `mtl_buffer` nor `ctx_guard` has been
    // transferred yet, so unwinding invokes `ctx_guard` once and leaves
    // `mtl_buffer`'s refcount untouched.
    mlx::core::allocator::Deleter retain_release;
    if (release_cb == nullptr) {
      retain_release = [mtl_buffer](mlx::core::allocator::Buffer) noexcept {
        mtl_buffer->release();
      };
    } else {
      retain_release = [mtl_buffer, release_cb, release_ctx](
                           mlx::core::allocator::Buffer) noexcept {
        // Release MLX's `MTL::Buffer` retain FIRST, then drop the caller's
        // tracking handle so the underlying buffer releases before external
        // byte accounting subtracts its length.
        mtl_buffer->release();
        release_cb(release_ctx);
      };
    }

    // Retain immediately before constructing `Data`. `Data`'s constructor
    // move-constructs `Deleter` (`std::function` move is `noexcept`), so from
    // this point onward `~Data()` unconditionally runs `retain_release` once
    // — including if `new mlx::core::array(...)` throws.
    mtl_buffer->retain();
    mlx::core::allocator::Data data(buf, std::move(retain_release));
    ctx_guard.disarm();
#else
    // Non-macOS: there is no MTL::Buffer to retain/release. This path is
    // unreachable because `mlx::core::metal::is_available()` returned false
    // above, but keeping it compiles cleanly for non-macOS builds.
    mlx::core::allocator::Deleter retain_release;
    if (release_cb == nullptr) {
      retain_release = [](mlx::core::allocator::Buffer) noexcept {};
    } else {
      retain_release = [release_cb, release_ctx](
                           mlx::core::allocator::Buffer) noexcept {
        release_cb(release_ctx);
      };
    }
    mlx::core::allocator::Data data(buf, std::move(retain_release));
    ctx_guard.disarm();
#endif

    auto* arr = new mlx::core::array(std::move(data), std::move(shape), dtype);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (...) {
    return nullptr;
  }
}

mlx_array* mlx_array_from_metal_buffer_view(
    void* metal_buffer_ptr,
    const int64_t* dims,
    size_t ndim,
    int32_t dtype_code) {
  return mlx_array_from_metal_buffer_view_with_deleter(
      metal_buffer_ptr, dims, ndim, dtype_code, nullptr, nullptr);
}

// MLX's max recommended working-set size in bytes (the GPU-visible budget
// MTLDevice reports as `recommendedMaxWorkingSetSize`). On Apple Silicon
// this is normally ~75% of unified memory; the memory plan's hard budget
// is derived from it.
//
// The value comes from `mlx::core::gpu::device_info()["max_recommended_
// working_set_size"]` (populated in `device_info.cpp`).
//
// Fallible-FFI contract (split status to disambiguate "missing key" from
// "Metal failure"):
//   - Returns 0 and writes the actual value through `out_value` on success.
//   - Returns 0 and writes `0` through `out_value` when Metal is
//     unavailable, the `device_info` map does not contain the
//     `max_recommended_working_set_size` entry, or the entry exists but
//     has the wrong type. These are the legitimate "no bound published"
//     cases — schema/version drift in `device_info.cpp` should NOT be
//     conflated with a Metal allocator failure.
//   - Returns -1 ONLY if a C++ exception is caught (`out_value` is left
//     untouched on this path). This is the genuine Metal-failure mode.
//
// Rust callers treat both 0 and -1 as "no working set": no memory plan.
int32_t mlx_max_recommended_working_set_size(uint64_t* out_value) {
  if (!mlx::core::metal::is_available()) {
    if (out_value != nullptr) {
      *out_value = 0;
    }
    return 0;
  }
  try {
    auto& info = mlx::core::gpu::device_info(0);
    auto it = info.find("max_recommended_working_set_size");
    if (it == info.end()) {
      // Schema/version drift: `device_info.cpp` no longer publishes this
      // key. Surface as success-with-zero.
      if (out_value != nullptr) {
        *out_value = 0;
      }
      return 0;
    }
    if (auto* p = std::get_if<size_t>(&it->second)) {
      if (out_value != nullptr) {
        *out_value = static_cast<uint64_t>(*p);
      }
      return 0;
    }
    // Wrong variant type — also schema/version drift. Same handling as
    // missing key: success-with-zero, NOT a Metal failure.
    if (out_value != nullptr) {
      *out_value = 0;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

}  // extern "C"
