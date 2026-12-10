# MLX fork

`crates/mlx-sys/mlx` is a git submodule of [mlx-node/mlx](https://github.com/mlx-node/mlx)
(`.gitmodules`). The pinned commit is upstream `ml-explore/mlx` main plus a short
patch stack. Everything that does not have to patch MLX lives in mlx-node, on top of
MLX's public C++ API.

```
ml-explore/mlx main  b38ebf459 (2026-12-10)
        │
        │  + 9 patches   fork fn-d1 (Metal perf, diagnostics, shapeless output_shapes)
        │  + 1 patch     thread-scoped TF32
        │  + 1 patch     per-graph compile_with_mode
        │  + 1 patch     CUDA cuBLASLt cache, WDDM host pool, graph capture caching, Win32 NVRTC
        │  + 1 patch     CUDA dynamic graph toggle & WDDM BufferCache / unified-RAM tuning
        │  + 1 patch     NVRTC colocated, Cargo 1.100, and CUDA 13 include-path lookup
        │  + 1 patch     harden #4802 int8 NAX affine quantization (Splash guards + bf16-only gate)
        │  + 1 patch     Windows: NVRTC include paths in a form NVRTC opens (4 commits)
        │  + 1 patch     trim_cache, FlatPtrTable barriers, O(1) fence dedup, deferred residency, lock-free cache release
        ▼
mlx-node/mlx         91b1276ea  ◄── gitlink at crates/mlx-sys/mlx
```

Name a patch by its subject and use its commit hash for the exact gitlink.

## The 17 patches

| #   | commit      | patch                                                                                                                                                                                                                                                                  | why it cannot live in mlx-node                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | upstream candidate |
| --- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| 1   | `76389cb10` | `output_shapes` for `Slice`, `Split`, `Pad`, `Depends`, `AsStrided`, `CustomKernel` (including explicit CUDA `CompileOptions::Data` zero)                                                                                                                              | Shapeless compile asks every primitive for its output shapes; these threw. They are virtual methods of MLX's own classes, and `CustomKernel` must store its declared shapes. DFlash2's shapeless verify graph needs them                                                                                                                                                                                                                                                                                                                                                                                                                               | yes                |
| 2   | `2476c8e16` | Array retention batched into one completion handler per command-buffer commit (was one ObjC block per primitive)                                                                                                                                                       | Lives inside `CommandEncoder` and `gpu::eval`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | yes                |
| 3   | `aff8e69a7` | FP `qmv_wide` instantiated for 6..8 vectors per threadgroup (affine `qmv_wide` moved upstream via `#4728`), FP tile cap 8 when N ≥ 2048; `MLX_QMM_SPLITK_MIN_M` override                                                                                               | The instantiation lists are in MLX's prebuilt metallib (`fp_quantized.metal`) and the choice is in MLX's `QuantizedMatmul::eval_gpu`. Moving it out means owning MLX's whole fp-quantized dispatch. Per-row reduction order is unchanged                                                                                                                                                                                                                                                                                                                                                                                                               | not proposed       |
| 4   | `a0d994da9` | `MLX_METAL_COMMAND_TRACE`: 1 `[metal-command]` per command buffer, `[mlx-evaluation]` per eval; 2 + `[metal-op]`; 3 + dtypes                                                                                                                                           | Lives inside `CommandEncoder::commit` (`mlx/backend/metal/device.cpp`), the `gpu::eval` loop (`mlx/backend/metal/eval.cpp`) and `eval_impl` (`mlx/transforms.cpp`). MLX has no per-primitive callback                                                                                                                                                                                                                                                                                                                                                                                                                                                  | no (diagnostics)   |
| 5   | `046a21508` | Barrier tracking: `prev_*` map each resource to the barrier epoch that recorded it; a barrier or `end_encoding` only bumps the epoch; `next_*` are per-dispatch lists (upgraded to `FlatPtrTable` in patch 17)                                                         | `CommandEncoder::maybeInsertBarrier` (`mlx/backend/metal/device.cpp`) swapped two `unordered_set`s and cleared one per dispatch; libc++ `clear()` zeroes a bucket array that never shrinks, 7% of the model thread as `__bzero` (still 1.3% with a bucket cap). Nothing is cleared on the dispatch path now; barriers and recorded resources are unchanged                                                                                                                                                                                                                                                                                             | yes                |
| 6   | `0a95bb59c` | Indirect expert dispatch: `CommandEncoder::dispatch_threadgroups_indirect` for grouped MoE grids, with the argument buffer registered as an input                                                                                                                      | The operation lives in `CommandEncoder`, which owns the Metal encoder and its barrier and dispatch accounting                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | not proposed       |
| 7   | `7df165e17` | Command trace binding: command-buffer and stream tags join primitive trace lines to completed GPU commands                                                                                                                                                             | Lives in the existing `CommandEncoder::commit` and `gpu::eval` trace paths; diagnostics only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | no (diagnostics)   |
| 8   | `f224778fc` | `MLX_METAL_SERIAL_ENCODER=1` selects serial compute dispatch for controlled experiments; concurrent dispatch remains the default                                                                                                                                       | Encoder creation is inside `CommandEncoder`; resource bookkeeping, cross-encoder fences and stream ordering stay in the same implementation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | not proposed       |
| 9   | `bf015bdbb` | Sparse input budget: `set_input_array_with_budget` supplies an explicit storage-unit scheduling estimate; repeated or shared bindings restore the full charge. Users: Splash MoE expert weights, paged-attention pool planes (charged by the blocks the tables reach)  | The scheduling estimate and discount restoration live in `CommandEncoder`'s private input-binding state. Actual resource tracking, hazards, retention and memory limits remain there too                                                                                                                                                                                                                                                                                                                                                                                                                                                               | not proposed       |
| 10  | `e0971af52` | `enable_tf32()` reads a per-thread override first; `set_thread_tf32(-1\|0\|1)` sets it (`mlx/utils.{h,cpp}`)                                                                                                                                                           | `enable_tf32()` was an inline process static read inside `eval_gpu` at every NAX GEMM, quantized and SDPA dispatch. The other routes are the process-wide `MLX_ENABLE_TF32` (Qwen3.8 Flash Next needs TF32 on) or per-primitive state. DeepSeek V4.1 Flash sets true f32 on its model thread (`Model::from_gguf`)                                                                                                                                                                                                                                                                                                                                      | yes                |
| 11  | `f02cfa51f` | `compile_with_mode()` compiles a function with a per-function `CompileMode` override (and matching cache-key erasure on destruction), leaving the global compile mode untouched                                                                                        | CUDA DFlash2 compiled draft replay requires `CompileMode::no_fuse` for BF16 rounding bit-parity with eager execution while Metal graphs and other compiled graphs stay fused. MLX's public `compile()` only reads the process-global `compile_mode()`.                                                                                                                                                                                                                                                                                                                                                                                                 | yes                |
| 12  | `a83669b8a` | cuBLASLt plan cache, WDDM pinned-host pool separation (`host_buffer_cache_`), cached CUDA graph key capture (the `sm_121` graph op cap moved upstream via `c8760d2a0`), and Win32 NVRTC/PTX fixes                                                                      | Lives inside MLX's internal `CudaAllocator`, `CommandEncoder`, `cublas_utils`, `delayload`, and `jit_module` (`mlx/backend/cuda/`). Separating `device == -1` pinned-host buffers from `device >= 0` pool buffers prevents WDDM GPU ops from silently reusing host-pinned memory, and cuBLASLt plan caching + Win32 NVRTC fixes sit inside MLX's own CUDA GEMM/JIT paths.                                                                                                                                                                                                                                                                              | yes                |
| 13  | `0274464d7` | Thread-safe `cu::get_use_cuda_graphs()` / `set_use_cuda_graphs(bool)` toggle; optional `BufferCache` `max_reuse_slack` applied strictly to buffers `>= 1 MiB`; `#ifdef _WIN32` 64 MiB slack, unified-RAM `total_memory_` (`GlobalMemoryStatusEx`), and 8 GiB pool cap  | `use_cuda_graphs()` is a file-local `static bool` read inside `CommandEncoder` (`device.cpp`) with no public setter to disable graph capture during large prefill while keeping it on for decode; `BufferCache::reuse_from_cache()` (`buffer_cache.h`) hardcodes `2 * page_size` slack inside private `CudaAllocator::buffer_cache_`; `total_memory_` and `free_limit_` (`allocator.cpp`) are private constructor-only fields read from `cudaMemGetInfo` (`8 GiB` WDDM carveout on RTX Spark) with no setter, causing cache thrashing on every miss above `7.6 GiB`. (Only the 4-line `max_pool_size_` cap could alternatively use `set_cache_limit`.) | yes                |
| 14  | `7d8bd9c8e` | NVRTC `include_path_args()` resolves colocated `<binary_dir>/include`, `<binary_dir>/../include`, Cargo >= 1.100 `<profile>/build/<pkg>/<hash>/out` -> `<profile>/include`, `MLX_CUDA_INCLUDE_DIR`, non-throwing `exists(..., ec)`, and `<cuda>/include/cccl` fallback | `include_path_args()` is an anonymous-namespace function inside `mlx/backend/cuda/jit_module.cpp`. Upstream unconditionally strips `current_binary_dir().parent_path()` on Linux (for `mlx/lib/libmlx.so`), which misses flat npm native addons that ship `include/{cccl,cute,cutlass}` next to the `.node` binary as well as Cargo >= 1.100 test binaries under `build/<pkg>/<hash>/out/`, and does not append CUDA 13's `<cuda>/include/cccl` fallback when bundled or build-time CCCL is absent.                                                                                                                                                    | yes                |
| 15  | `1c6b5e786` | Harden `#4802` `affine_quantize_rows` with Splash guards (bit-level NaN/Inf quiet-NaN propagation, `2^-100` subnormal floor, `precise::divide` + `[-127, 127]` `char` clamp, finite `sum_hi` guard) and restrict `use_qmm_int_nax` to `bfloat16`                       | Lives inside MLX's prebuilt `quantized_nax.h` (`affine_quantize_rows`) and `QuantizedMatmul` dispatcher (`mlx/backend/metal/quantized.cpp`). Upstream `#4802` turns on INT8 NAX affine prefill by default (`M >= 32`); without these guards, NaN/Inf drops to zero via `metal::max`, subnormals overflow `127/amax`, fast-math can wrap `char`, and `float16` overflows group sums above `65504` (`Inf - Inf -> NaN`).                                                                                                                                                                                                                                 | yes                |
| 16  | `bb1db75ce` | `5a68d79a3` + `323e9771c` + `f7f7627e9` + `bb1db75ce`. Windows: probes and walks use `\\?\` paths, env vars are read wide, and each `--include-path` is a drive/UNC path or 8.3 alias that survives the ANSI code page, preferring one that opens the deepest header   | Node's `require()` loads the `.node` through `path.toNamespacedPath`, so `dladdr` returns `\\?\C:\...\native`; patch 14 passed it (and a `\\?\` `CUDA_HOME` or `MLX_CUDA_INCLUDE_DIR`) to NVRTC, which appends `/cuda/std/tuple` with no `/` normalization under `\\?\`, so every CCCL kernel fails to JIT on a cold PTX cache. NVRTC reads paths in the ANSI code page (`std::getenv` drops characters outside it) and, with `LongPathsEnabled=0`, opens at most 259 characters. All of it is inside MLX's anonymous-namespace `include_paths()` (`mlx/backend/cuda/jit_module.cpp`), so no env or bridge code can change it                      | yes                |
| 17  | `91b1276ea` | `trim_cache()`, `FlatPtrTable` barrier tracking, O(1) fence dedup, `ResidencySets::ScopedDeferredCommit`, lock-free detached Metal/CUDA cache release with OOM-safe commit/allocator & stream-ordered CUDA `alloc_event`, and `allocator::max_reusable_size()`         | Lives inside MLX's core `Allocator`, `BufferCache`, Metal `CommandEncoder`/`ResidencySets`/`MetalAllocator`, CUDA `CudaAllocator`/`CommandEncoder`, and `eval_impl` (`mlx/transforms.cpp`). Partial LRU trimming (`trim_cache`), flat open-addressed pointer tables (`FlatPtrTable`) for Metal barrier & fence dedup, batching residency-set commits across `eval_impl`, releasing evicted Metal/CUDA buffers outside `mutex_` with stream-ordered `alloc_event` safety, and exposing `allocator::max_reusable_size()` all require direct access to MLX's internal allocator and encoder state.                                                               | yes                |

The active pin rebases the 9 remaining `fn-d1` commits onto upstream `b38ebf459`
(dropping the `sm_121` CUDA graph op cap hunk superseded by `#5027`, squashing
the former CUDA `CompileOptions::Data` fix into patch 1 `76389cb10`, dropping
the former custom-kernel library-key patch superseded by `#4568`, dropping the
affine `qmv_wide` hunk superseded by `#4728`, and dropping the Windows cuDNN
thread-exit patch superseded by `#4892`), and carries thread-scoped TF32
`e0971af52`, `compile_with_mode` `f02cfa51f`, CUDA cuBLASLt/WDDM/NVRTC
`a83669b8a`, dynamic CUDA graph toggle + WDDM BufferCache/unified-RAM
`0274464d7`, NVRTC colocated/Cargo-1.100/CUDA-13 include-path `7d8bd9c8e`,
`#4802` INT8 NAX affine quantization hardening `1c6b5e786`, the Windows NVRTC
include-path forms `5a68d79a3` + `323e9771c` + `f7f7627e9` + `bb1db75ce`, and
the allocator/Metal/CUDA `trim_cache` + `FlatPtrTable` + deferred residency +
lock-free cache release patch `91b1276ea` on top.
`build.rs` uses the checked-out submodule directly for CMake, bridge headers,
Metal kernels and generated preambles. There is no parent-repo patch stack or
generated patched source tree.

The bridge also prints `[mlx-compiled]` lines under `MLX_METAL_COMMAND_TRACE` ≥ 1
(`crates/mlx-sys/src/common/mlx_compiled_graph.cpp`). That part is ours, not a patch.

The persistent grouped-MoE workspace is parent bridge code, not an MLX patch:
`crates/mlx-sys/src/metal/mlx_splash_moe_workspace.{h,cpp}` keeps one validated profile
(16 slots, 8 MiB total) per execution thread and `Stream`. `GroupedMoe` remains the
only production acquisition path and captures `MLX_SPLASH_MOE_WORKSPACE` when the
primitive is constructed. Shapeless replay still recomputes eligibility and uses
fresh temporaries for ineligible shapes. The helper is restricted to the serial
grouped-MoE path because the public MLX API does not expose encoder concurrency
state.

The pool owns slots through an internal null-primitive array and pins them with
`CommandEncoder::retain_inputs` on every acquisition. Slots use ordinary tracked
input/output bindings for barriers and cross-encoder fences; they are never
`add_temporary` allocations, donated, rebound, or exposed as public outputs.
`drain(Stream)` synchronizes a live encoder before erasing its profile, and
`clear_streams_and_workspaces()` synchronizes every live profile stream before MLX
encoder teardown and pool teardown, including global encoders left by worker
`clear_streams()`. Profiles whose encoders were destroyed by ordinary
`clear_streams()` are reaped at the next first acquisition or cleanup call; the
encoder destructor has already synchronized them. Exception paths propagate
without a local synchronize so `eval_impl` can signal and finalize dependency
streams before waiting. Natural worker exit is covered by the same completion
pins and encoder destructor synchronization. The old fork API and its
private-field test hook are gone.

## What lives in mlx-node instead

These replace former fork patches and fork-only MLX APIs. They run as bridge
primitives over kernels that `build.rs` prebuilds into `paged_attn.metallib`, from
sources in `crates/mlx-sys/src/`. None of them is JIT-built.

| feature                                                                                                                                                                                 | sources                                                                                                                                                                     | Metal library                                                                                               | pin-bump gate                                                     |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| GGUF K-quants `q2k q3k q4k q5k q6k iq4nl iq4xs` (and the legacy `iq3s8`) and the grid formats `iq1s iq1m iq2xxs iq2xs iq2s iq3xxs iq3s`: matmul, `gather_qmm`, dequantize (CPU + Metal) | `common/mlx_kquant.{h,cpp}` (ops, validation, CPU reference), `metal/mlx_kquant_metal.cpp` (Metal dispatch), `metal/kquant/{kquant,kquant_nax,kquant_m8_nax,kquant_grid}.h` | prebuilt in `paged_attn.metallib` (`metal/kquant/*.metal`)                                                  | `kquant_golden_gate`                                              |
| BF16-x × F32-sidecar affine matmul; native `qmv_wide` for gs 32, 8 bits, 2..8 rows, gen ≥ 15                                                                                            | `metal/mlx_affine_mixed_qmm.{h,cpp}`, `metal/affine_mixed/affine_qmv_wide_mixed.metal`                                                                                      | prebuilt in `paged_attn.metallib` (`mlx_node_affine_qmv_wide_mixed_q8g32_nv<N>`)                            | `affine_mixed_golden_gate`                                        |
| Segmented verify SDPA (BF16, D=256) and its planners                                                                                                                                    | `metal/mlx_segmented_sdpa.{h,cpp}`, `metal/mlx_segmented_sdpa_plan.h`, `metal/segmented_sdpa/sdpa_segmented.metal`                                                          | prebuilt in `paged_attn.metallib` (`mlx_node_sdpa_segmented_*`); stage 2 is MLX's own `sdpa_vector_2pass_2` | `segmented_sdpa_golden_gate`                                      |
| D=256 full-SDPA probes `mlx_metal_d256_full_sdpa_{available,would_use}`                                                                                                                 | `metal/mlx_stream_metal.cpp`: a copy of upstream's `use_fallback` + `has_fused_kernel` (`mlx/backend/metal/scaled_dot_product_attention.cpp`)                               | none                                                                                                        | `qwen35_d256_sdpa` (re-read the upstream predicate on every bump) |
| Test-only hooks (counters, explicit-device entry points)                                                                                                                                | `metal/mlx_test_kquant.cpp`, `common/mlx_test_affine_mixed.cpp`, `metal/mlx_test_bridge_metallib.cpp`, `common/mlx_test_counters.h`                                         | -                                                                                                           | -                                                                 |

The K-quant kernels include MLX headers (`utils`, `steel/gemm/gemm`,
`quantized_utils`, `steel/gemm/gemm_nax`, ...) from the pinned tree: `build.rs`
compiles the K-quant `.metal` files against them and generates the source-text
preambles that other custom kernels reuse. An MLX bump can change these kernels
without any change in our files. The segmented SDPA and mixed-affine sources
include no MLX headers.

All bridge `.air` files use MLX's own kernel flags (`-fno-fast-math`, no `-O`, no
`-std`), not the paged-attention flags. Every `.air` file compiles at the deployment
target, 26.2 by default: the lowest one at which MLX builds its NAX kernels.
`build.rs` fails a Metal build below it, or with a macOS SDK below 26.2, instead of
letting MLX fall back to `MLX_METAL_NO_NAX`. There is no
JIT fallback: a missing kernel throws `PrebuiltKernelMissing`. Segmented SDPA keeps
it apart from "unsupported here": `mlx_segmented_sdpa_max_query_length` returns -1
(not 0) and the forward returns null, so Qwen3.5 verify errors instead of falling
back to concatenated K/V (`segmented_sdpa_missing_kernels`). The paged and MLX
metallib gates also require the MTLB header's declared size (u64 at offset 16) to
equal the file size, which catches a file cut after its name table. `kquant_metallib_names` and
`bridge_metallib_names` check every name the dispatchers can build against the
library, both ways, and build every pipeline, each segmented SDPA function-constant
specialization included.

## Removed, because upstream now has it

| was in mlx-node or the fork                                   | upstream replacement                                                                                                                                                                                                             |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `crates/mlx-sys/metal-residency/` overlay                     | `09ebe730b` (#4211): same split into residency sets. `MLX_RESIDENCY_SET_MAX_PCT` (default 5) and `MLX_RESIDENCY_DEBUG` (now read via `config::get`)                                                                              |
| custom-kernel hash overlay and `MLX_METAL_HASH_KERNEL_CACHE`  | `4ca8d5d5a` (#4568): `fast::GeneratedSourceCache` in `mlx/backend/common/custom_kernel.{h,cpp}` caches generated source + `source_hash`; `CustomKernel::eval_gpu` keys libraries as `"{name}_{source_hash:x}_{compile_options}"` |
| D=256 NAX SDPA fork commits                                   | `714a7efcb` (#3842), `f99e916be` (#4416) and follow-ups (`8e98fb8a4` / #4893 lowers half-precision fused threshold to `q >= 512` when `B*H >= 8`)                                                                                |
| `MLX_METAL_FORCE_NAX` (NAX kernels below a 26.2 floor)        | none needed: the floor is 26.2, where MLX builds the NAX kernels itself (`mlx/backend/metal/kernels/CMakeLists.txt`)                                                                                                             |
| GPU busy time (`gpu_total`) on per-primitive trace lines      | none. `MLX_METAL_COMMAND_TRACE` prints `gpuStart` / `gpuEnd` per command buffer                                                                                                                                                  |
| Residency set: copy the `NSError` text before its pool drains | `9503cb7e4` (#4623), same fix                                                                                                                                                                                                    |
| Custom kernel `library_name()` patch (`df35e4aa0`, old #5)    | `4ca8d5d5a` (#4568): `GeneratedSourceCache` caches source + `source_hash` at kernel construction; `CustomKernel::state()` exposes `source_hash_` at index 2                                                                      |
| Affine `qmv_wide` 6..8 row tiles (part of old #3)             | `007478f1a` (#4728): widens affine `qmv_wide` row tiles to 8 in `mlx/backend/metal/kernels/quantized.metal` and `quantized.cpp`                                                                                                  |
| Windows cuDNN thread-exit release (`849f89346`, old #13)      | `b86caa699` (#4892): `clear_streams()` synchronizes encoders, clears cuDNN graph caches, and destroys the cuDNN handle before thread exit                                                                                        |
| CUDA `sm_121` graph op cap (part of old #12)                  | `c8760d2a0` (#5027): raises the CUDA graph op cap on DGX/RTX Spark (`sm_121`) directly in `mlx/backend/cuda/device.cpp`                                                                                                          |

Other upstream improvements folded in on the `b38ebf459` rebase (in areas overlapping patch 17):
`b16ae4452` (#5024, fast `config::get`), `1a01e4bd9` (#5039, lock-free `over_memory_limit`),
`4d93a536f` (#5086, OOM-safe `BufferCache::recycle_to_cache`), `ddd116102` (#5009, OOM-safe
`CommandEncoder` state on allocation failure), and `fdc09b262` / `a2ae346c8` (#5028 / #5058,
`SmallUnorderedSet`).

## Bumping MLX

```
fork    1. commit MLX changes on fn-d1 and publish the branch
parent  2. move the gitlink to that commit, fix API drift, yarn build:native
        3. golden gates, every route                  must be equal, or attributed
        4. dev suites                                 cargo test, vp test
        5. metallib markers + canaries
        6. prebuilt MLX release + mlx-prebuilt.json   same PR
        7. benches, ABBA against the old addon
```

**1. Fork.** Make MLX changes as ordinary commits on `fn-d1` and publish that
branch before the parent PR needs them. Drop a patch only when upstream has the
same change. Check that the standalone CMake build passes with
`CMAKE_OSX_DEPLOYMENT_TARGET=26.2` and builds the NAX kernels (no
`NAX kernels require` warning).

**2. Parent.** `git -C crates/mlx-sys/mlx checkout <new sha>`, then `yarn build:native`.
The parent change is the gitlink plus any API fixes; do not add parent-repo patch
files. Read the upstream diff for every MLX function the bridge calls. A new optional
parameter can compile silently with a wrong argument in its slot (this happened to
`gather_qmm` when `global_scale` was added). Re-read the D=256 predicate in upstream
`scaled_dot_product_attention.cpp` against `metal/mlx_stream_metal.cpp`.

**3. Golden gates.** They are `#[ignore]` and their fixtures belong to an M5 Max
(`applegpu_g17s`); any other machine fails them by design. `MLX_METAL_GPU_ARCH` makes
MLX and our dispatchers route as another GPU class. Fixtures: `crates/mlx-core/tests/golden/`.
CI does not run them: run them locally on an M5 Max for every MLX bump and for every
change to the K-quant, mixed-affine or segmented SDPA kernels.

```sh
# "" = this machine (g17s); g17d / g17g = the other segmented SDPA classes
for a in "" applegpu_g17d applegpu_g17g; do
  MLX_METAL_GPU_ARCH=$a cargo test -p mlx-core --release --features e2e-tests --test kquant_golden_gate \
    --test affine_mixed_golden_gate --test segmented_sdpa_golden_gate -- --include-ignored
done
# routes with K-quant and mixed-affine fixtures only
for a in applegpu_g17p applegpu_g16s applegpu_g14s applegpu_g14d; do
  MLX_METAL_GPU_ARCH=$a cargo test -p mlx-core --release --features e2e-tests --test kquant_golden_gate \
    --test affine_mixed_golden_gate -- --include-ignored
done
```

The gates refuse to run when `MLX_SDPA_BLOCKS`, `MLX_QMM_SPLITK_MIN_M` or
`MLX_ENABLE_TF32` is set. Each module doc (`crates/mlx-core/tests/*_golden_gate.rs`)
lists its routes.

**Attributing a mismatch.** Every gate also counts which kernel families ran. A counter
failure means the route changed; a digest failure means the bits changed.

| failing lines                                                               | owner                                 | what to do                                                                                                                                                                            |
| --------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| K-quant (any), segmented kernels / widths / planners, mixed-affine `native` | our kernel or planner                 | Must not move. Find the cause: an MLX header we include as source text, MLX's `sdpa_vector_2pass_2`, or a host helper we call. Fix our side, or stop and ask. Never re-capture        |
| mixed-affine `promoted`                                                     | MLX's own F32 `QuantizedMatmul` graph | Name the upstream commit. Prove the kernel bits are unchanged by routing back (e.g. a temporary gate edit that allows `MLX_QMM_SPLITK_MIN_M`). Measure error against an f64 reference |

Never regenerate a fixture without that attribution. There is no capture mode. A
re-capture is a one-off script that refuses to touch `native` lines, in its own commit
that names the upstream commits and carries the accuracy table (example: `544b3a342`).

**4. Dev suites.** `cargo test -p mlx-core`, `cargo test -p mlx-paged-attn`, `vp test`.
Upstream numeric changes in paths no gate covers show up here. The last bump
moved: MX quantize scale rounding (`02adf7b21`, E8M0 now rounds up), `argmax` NaN rule
(`a124ac096`), qmv batch limits and the qmv fast-path K alignment (`e7838d5e3`,
`8056817bd`). Three more were checked and accepted:

- `b400c6ced`: the Metal NVFP4 `fp_quantize` picks each 16-value scale group by SIMD
  lane, not by grid x. Metal only. `mlx convert` runs every op on the CPU
  (`CpuConvertGuard::enter_cpu`, `crates/mlx-core/src/convert.rs:3692`; GGUF import at
  `crates/mlx-core/src/utils/gguf.rs:4540`), so convert output does not move:
  qwen3.5-0.8b with `--q-mode nvfp4 --q-recipe qwen3_5` gives the same
  `model.safetensors` from the old and new addon (sha256 `dcbf1db0…`). Published NVFP4
  checkpoints are unaffected.
- `56e026d8a`: affine and FP weights dequantize in float32 before the cast to the
  activation type, in the tile loaders of `qmm_t`, `qmm_n`, `gather_qmm` and their NAX
  versions. The vector kernels (`qmv`, `qvm`) already decode in float and do not move.
- `365bd0fba`: `Sigmoid` uses `precise::exp`. The prebuilt metallib is built with
  `-fno-fast-math`, so only a sigmoid inside an `mlx::core::compile` graph changes. The
  hot ones are `mlx_sigmoid_mul_compiled` (`crates/mlx-sys/src/common/mlx_fused_ops.cpp:64`:
  the Qwen3.5 attention gate and the GDN conv SiLU) and the compiled SwiGLU
  (`crates/mlx-sys/src/common/mlx_qwen35_common.h:23`: MoE `switch_glu` and the quantized
  `MLPVariant`).

The last two are covered together, not per commit, by the bump's teacher-forced NLL
check (old vs new addon, 3072 tokens, deterministic per binary): Qwen3.8-27B mxfp4
+0.06%, Qwen3.6-35B-A3B MoE mxfp4 −0.08%.

On the `225e9c6e6` / `84be893fe` bump (with hardened `#4802` INT8 NAX affine prefill
and `#4682` / `#4781` / `#4787` / `#4860` / `#4890` Metal quantized matmul routes),
teacher-forced NLL / logit checks measured:

- `qwen3.5-4b-nvfp4-mtp`: vs BF16 teacher KL `0.05119 -> 0.05081`, vs self-OLD KL `3.35e-3`, top-1 `97.46%`
- `qwen3.5-9B-unsloth`: vs self-OLD KL `1.47e-3`, top-1 `97.76%`

**5. Metallib.** `packages/core/metallib-select.ts` names kernels that a healthy
`mlx.metallib` from this pin must contain (`BASE_KERNEL_MARKERS`, `NAX_KERNEL_MARKERS`),
and the bridge kernels `paged_attn.metallib` must contain (`KQUANT_KERNEL_MARKERS`,
`KQUANT_NAX_KERNEL_MARKERS`, `BRIDGE_KERNEL_MARKERS`). An `mlx.metallib` without the
NAX-only families (`MLX_NAX_ONLY_MARKERS`) fails too: it is an `MLX_METAL_NO_NAX` build.
Update them when upstream renames or removes a kernel, then run
`vp test __test__/core/metallib-select.test.ts`. `yarn build:native` runs the same
check on the built file. The GEMM canaries in `crates/mlx-core/src/test_support.rs`
(`half_gemm_untrustworthy`, `f32_gemm_tf32_degraded`, `sorted_gather_mm_untrustworthy`)
print a line when they gate tests off. A canary that starts or stops firing means MLX's
GEMM accuracy on this machine changed.

**6. Prebuilt MLX.** Pushing a gitlink or tracked build-input change runs
`.github/workflows/mlx-prebuilt.yml` (on any branch of this repo) and publishes release
`mlx-prebuilt-<sha12>-<key8>`; paste the sha256 it prints into
`crates/mlx-sys/mlx-prebuilt.json` in the same PR (see below). Until then every build of
the PR compiles the checked-out fork source and reports why automatic prebuilt use was
refused. The workflow needs the submodule commit published on the fork (step 1).

**7. Benches.** Same machine, cooled, ABBA order, old addon vs new (including
`crates/mlx-core/tests/qwen35_paged_prefill_operator_bench.rs` for D=256 prefill).
The K-quant, mixed-affine and segmented SDPA kernels are prebuilt, so they add no
JIT compile to the first run after a bump.

## Prebuilt MLX

`crates/mlx-sys/build.rs` links MLX either from its own cmake build of the checked-out
fork (~10 min per cargo profile) or from a **prebuilt artifact** downloaded once per
machine. Only MLX itself is prebuilt: the bridge (`libmlx_ffi.a`), its preambles and
`paged_attn.metallib` stay source-built.

```
artifact (mlx-<triple>.tar.gz)        pin (crates/mlx-sys/mlx-prebuilt.json)
├── lib/libmlx.a                      repo          mlx-node/mlx-node
├── lib/libjaccl.a                    mlx_commit    <full sha of the submodule>
├── lib/mlx.metallib                  release_tag   mlx-prebuilt-<sha12>-<key8>
├── include/{mlx,metal_cpp,jaccl}     assets.<triple>.{file,sha256}
└── manifest.json                     ("" sha256 = never download, build from source)
```

`<key8>` is the first 8 hex of the **build key**: sha256 over the portable cmake defines
(`portable_cmake_defines` in build.rs: everything but tool paths and the SDK root),
`PREBUILT_BUILD_KEY_REVISION`, and every file under `crates/mlx-sys/cmake/`. Direct fork
changes are covered by the submodule commit. `build_support/` affects the source-built
bridge and remains a rebuild input, but does not shape the MLX artifact. A build-input
change without a submodule move therefore names a new release, and a pin left on the old
one is refused. Bump `PREBUILT_BUILD_KEY_REVISION` when artifact-shaping `build.rs` logic
changes.

Auto mode (default) uses the artifact only when all of these hold: target
`aarch64-apple-darwin` with Metal, the pin has a non-empty `sha256`, the submodule HEAD
equals `mlx_commit` and is clean, `release_tag` equals the tag this checkout derives
(commit + build key), the download succeeds, the digest matches (a mismatch panics; it is
never silently rebuilt), the artifact's `manifest.json` names the same commit, triple and
tag, and its `deployment_target` equals the build's. Otherwise it builds from source and
prints the reason as a `cargo:warning`. The cache is `$MLX_PREBUILT_CACHE_DIR`, else
`$CARGO_TARGET_DIR/mlx-prebuilt`, else `target/mlx-prebuilt`, unpacked at
`<cache>/<release_tag>/<triple>/` with a `.release-tag` marker; it is shared across cargo
profiles.

| env                            | effect                                                                                                                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MLX_PREBUILT=0`               | source build, no download                                                                                                                                                       |
| `MLX_PREBUILT_DIR=<dir>`       | use an unpacked artifact; macOS Metal requires a clean submodule and matching `mlx_commit`, `triple`, and `build_key` in `manifest.json`, plus `lib/libmlx.a` and `include/mlx` |
| `MLX_PREBUILT_EXPORT=<dir>`    | source build, then write the artifact set into `<dir>` (what the release workflow does)                                                                                         |
| `MLX_PREBUILT_PROBE=<file>`    | with `MLX_PREBUILT_EXPORT`: write `{mlx_commit, build_key, release_tag}` to `<file>` and stop before cmake (the workflow's pre-build gate)                                      |
| `MLX_PREBUILT_CACHE_DIR=<dir>` | cache root override                                                                                                                                                             |
| `GITHUB_TOKEN` / `GH_TOKEN`    | sent as `Authorization: Bearer` on the download (rate limits); anonymous retry if rejected                                                                                      |

MLX bakes `${MLX_METAL_PATH}/mlx.metallib` into `libmlx.a` as its last-resort load path
(`device.cpp`), and the same variable is where cmake writes and installs the metallib
from. An exported build sets it to `<OUT_DIR>/mlx-prebuilt/<release_tag>/kernels`, so
the string in a prebuilt `libmlx.a` names the producer's machine but ends in
`mlx-prebuilt/<release_tag>/kernels/mlx.metallib`. The bridge additionally bakes
`<OUT_DIR>/paged_attn.metallib` (`MLX_NODE_PAGED_ATTN_METALLIB`), which names the mlx-sys
build and is a last-resort runtime lookup, like MLX's. In prebuilt mode `build.rs` hard-links
(or copies) the prebuilt `mlx.metallib` into that `<OUT_DIR>/lib` next to
`paged_attn.metallib`, so `metallib-select.ts` ships `<OUT_DIR>/lib/mlx.metallib` in both
modes and never re-derives the cache location from the environment. In both modes
`build.rs` also copies `mlx.metallib` next to the cargo test binaries
(`target/<profile>/{,deps/}`): MLX loads a colocated metallib before the baked path, so
the copy must track the libmlx that was linked.

**Bump or build-input procedure.** Push the moved gitlink or a change to `build.rs` or
`cmake/`: `.github/workflows/mlx-prebuilt.yml` runs on
that push (any branch; `gh workflow run mlx-prebuilt.yml` also works once it is on main),
builds with `MLX_PREBUILT_EXPORT`, tars the export dir, publishes release
`mlx-prebuilt-<sha12>-<key8>` and prints the sha256 in the job summary. Then set
`mlx_commit`, `release_tag` and `assets.aarch64-apple-darwin.sha256` in
`crates/mlx-sys/mlx-prebuilt.json` in the same PR. Locally the same artifact comes from

```sh
MLX_PREBUILT=0 MLX_PREBUILT_EXPORT=/tmp/mlx-prebuilt-export cargo build --release -p mlx-sys
tar -C /tmp/mlx-prebuilt-export -czf mlx-aarch64-apple-darwin.tar.gz .
shasum -a 256 mlx-aarch64-apple-darwin.tar.gz
```
