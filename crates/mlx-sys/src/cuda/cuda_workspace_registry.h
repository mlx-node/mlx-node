#pragma once

// Process-wide registry of CUDA static workspace cleaners.
//
// Custom CUDA kernels keep small persistent per-(device, stream) workspaces in
// intentionally-leaked static maps to avoid per-step cudaMallocAsync churn and
// maintain CUDA Graph pointer stability. Every kernel using a persistent
// workspace array retains it via `encoder.add_temporary(arr)` so its backing
// storage stays alive until that stream's GPU completion callback fires even
// if another thread concurrently invokes `mlx_cuda_release_static_workspaces()`.
// On synchronized idle / model-unload drains (`mlx_clear_streams()`,
// `synchronize_and_clear_cache()`), all registered cleaners are invoked AFTER
// GPU stream synchronization and BEFORE `mlx::core::clear_cache()`
// (`cudaMemPoolTrimTo(0)`) so zero workspace allocations remain to pin
// default-mempool slabs or leak `active_memory_`.

#ifdef MLX_NODE_CUDA_ENABLED
void mlx_cuda_register_workspace_cleaner(void (*fn)());
#endif

extern "C" void mlx_cuda_release_static_workspaces() noexcept;
