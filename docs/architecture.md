# Architecture

For the model-extension boundary and composable media, paged-attention, and
speculative-decoding plan, see [inference-architecture.md](inference-architecture.md).

```
┌────────────────────────────────────────────────────────────┐
│  TypeScript layer — 12 top-level packages                  │
│  core, lm, trl, vlm, server, cli, agent, asr, privacy,     │
│  dashboard, desktop, internal-tools                        │
│  plus examples and the core/npm/darwin-arm64 distribution │
├────────────────────────────────────────────────────────────┤
│  Rust compute layer — 6 workspace crates                  │
│  mlx-core, mlx-sys, mlx-paged-attn, mlx-db, mlx-tts,      │
│  mlx-metal (narrow objc2-metal adapter)                    │
├────────────────────────────────────────────────────────────┤
│  C++ bridge → MLX FFI and compiled decode via mlx::compile │
├────────────────────────────────────────────────────────────┤
│  MLX → Metal / CUDA / Accelerate GPUs                      │
└────────────────────────────────────────────────────────────┘
```

## Accelerator operation dispatch

Model code dispatches at operation boundaries, not by growing model-specific
platform branches. `crates/mlx-core/src/accelerator.rs` owns the shared CUDA
availability predicate; each operation separately checks its shape, dtype, and
numeric contract before selecting its CUDA implementation. Metal continues
through its existing operation paths, including its existing execution-policy
decisions.

CUDA primitives in `mlx-sys` use `mlx_cuda_ops.h` for two shared responsibilities:
making non-contiguous inputs valid for the encoded operation and keeping their
copies alive, and loading NVRTC kernels under a source/entry/architecture cache
key. Kernel source and primitive-specific output contracts stay beside the
operation. Backend selection is automatic; adding an optimized operation does
not require a new environment variable.

For temporary accelerated weights, the projection owns the cache and defines
its lifetime: large multi-row work can retain a dense copy, small packed batches
and turn cleanup release it. This keeps memory policy visible at the same layer
that chooses the matmul implementation.

## Memory model: unified memory decides the cache hierarchy

MLX is built for Apple Silicon's unified memory — the CPU and the GPU address **one
physical pool**. There is no separate VRAM to spill out of. That single fact shapes
every caching decision in this repo, and it is why designs borrowed from vLLM have to
be re-derived rather than ported.

```
vLLM (discrete GPU)                 mlx-node (unified memory)

  GPU VRAM      scarce                unified pool   weights
     │  offload frees real bytes         │           paged KV pool
  host RAM      abundant                 │           sidecars / checkpoints
     │                                   │           ALL COMPETE FOR THE SAME BYTES
   disk         capacity               disk          the only tier below the pool

  two hops                            one hop
```

**A RAM tier would be a no-op.** vLLM's `CPUOffloadingManager` earns its keep because
moving KV from VRAM to host RAM frees a genuinely separate, scarce resource. Here the
destination _is_ the source. Disk is the only place a block can go that gives memory
back, so the cold tier
([paged-cache.md](paged-cache.md#ssd-cold-tier-hybrid-families-and-the-auxiliary-sidecar))
is a single hop, not the bottom of a ladder.

**Every in-memory retention limit is a tax on the model.** A checkpoint kept for reuse
takes bytes from the weights and the paged pool. This is why the sliding-window and
GDN checkpoint stores derive their limits from a byte budget
(`GEMMA4_SLIDING_CHECKPOINT_MEMORY_BUDGET_BYTES`,
`GEMMA4_SLIDING_LADDER_MEMORY_BUDGET_BYTES`, `GDN_PREFIX_CHECKPOINT_LIMIT`)
rather than from a tuned count — and why raising one is never free. The same pressure
runs the other way: oversizing the paged pool tanks long-context decode through
residency thrash, and pool bytes sit **outside** the MLX cache-limit budget, so the
pool is sized to the context, not to the machine.

**Durability and identity, not best-effort sharing.** vLLM's filesystem tier
(`vllm/v1/kv_offload/tiering/fs/`) is cross-process by design: filenames are stable
content-hash chains namespaced by a config-hash directory of model NAME + geometry +
dtype, and lookup is a stateless per-file existence probe (`manager.py`,
`file_mapper.py`) — no index exists, the filesystem _is_ the index, which is exactly
what makes it cross-process. What it does not have: no `fsync` and no payload
checksums (a right-sized corrupted file loads silently), no quota or eviction
(unbounded growth), no weight-byte fingerprint (it trusts the model NAME), and
version skew handled by namespace separation — old files simply become invisible —
rather than rejection. Our cold tier carries a real `fsync(2)`, SHA-256 payload
checksums, quota plus a free-space reserve, weight-byte fingerprints, and
version-skew rejection.

**Unified memory makes the disk hop cheap, and cheaper the bigger the model.** Staging
buffers are `StorageModeShared`, so a "readback" is a blit inside the same memory with
no PCIe crossing. Measured on M5 Max, `--release`, after the single-command-buffer
batching. The restore figure is the batched `restore_block` cost also cited in
[paged-cache.md](paged-cache.md); the prefill column is per-model TTFT divided by
blocks prefilled, taken from `mlx agent` turns on real weights, so treat it as the
right order of magnitude rather than a bench-grade constant:

| model         | prefill ms/block | restore ms/block | restore wins by |
| ------------- | ---------------- | ---------------- | --------------- |
| `qwen3` 0.6B  | 3.80             | 1.158            | 3.3×            |
| `qwen3_5_moe` | 11.10            | 1.158            | 9.6×            |
| `qwen3_5` 27B | 24.82            | 1.158            | 21.4×           |

Capture costs the inference thread 0.323 ms/block for the readback (the disk write
itself is off-thread, on the writer). A restored block saves `prefill - restore` =
2.64 / 9.94 / 23.66 ms, so **one restored block pays for capturing 8 / 31 / 73 blocks**.
Restoring from SSD already beats recomputing, and
the margin **grows** with model size — the opposite of the usual "disk is too slow"
intuition. So per-block cost is not the constraint and there is no transfer-vs-recompute
heuristic to tune. What limits payoff is reuse **depth**: how far back a chain can
anchor. That is the axis the checkpoint ladders exist to move.

The rule that falls out:

```
scarce  →  the one unified pool, and the per-turn tax on the inference thread
cheap   →  disk capacity, and per-block restore
```

Bound memory hard, bound disk by quota, and spend the per-turn write budget on depth.

## Package dependency chain

```
core ── native addon boundary
├── lm, asr, privacy
├── trl, vlm, server ── core + lm
├── agent ───────────── core + lm + server
├── cli ─────────────── agent + core + lm + privacy + server
├── dashboard ───────── agent + lm + genui (native-free catalog boundary; spawns mlx-agent for Chat / Work)
└── desktop ─────────── dashboard + genui + lm + server (process-isolated native)

genui ── its own small addon (no core, no Metal); the Control Panel loads it to draw `ui` fences
```

`internal-tools` is development tooling, not part of the runtime chain. The dashboard dependency remains a native-free catalog boundary; dependency edges are not permission to import native code into UI processes.

## Repository layout

```
mlx-node/
├── Cargo.toml                  workspace manifest (`crates/*`)
├── package.json                npm workspaces (12 top-level packages + examples + website), one yarn.lock
├── vite.config.ts              Vitest + Oxlint + Oxfmt config
├── tsconfig.json               TypeScript project references
├── tsconfig.packages.json      The packages that emit `dist`, built first
│
├── crates/
│   ├── mlx-sys/                MLX C/C++ FFI bridge — see ffi-cpp.md
│   │   └── mlx/                MLX submodule (our fork, 12 patches) — see mlx-fork.md
│   ├── mlx-core/               All NAPI exports: models, training, ops, vision
│   ├── mlx-core-tests/         mlx-core test suites built outside its lib (qwen4_exp)
│   ├── mlx-tokenizer/          Hugging Face `tokenizers` v1 plus byte offsets and literal encoding
│   ├── mlx-paged-attn/         PagedAttention + Metal shaders — see paged-cache.md
│   ├── mlx-db/                 SQLite training persistence
│   ├── mlx-genui/              Intelligent UI engine (`ui` fences → view trees), NAPI addon of @mlx-node/genui
│   ├── mlx-tts/                Tempo text-to-speech model
│   └── mlx-metal/              narrow objc2-metal adapter
│
├── packages/
│   ├── core/                   @mlx-node/core (native addon + .d.cts)
│   ├── lm/                     @mlx-node/lm
│   │   └── src/
│   │       ├── chat-session.ts   ChatSession<M> cross-model wrapper
│   │       ├── stream.ts         Session-aware models + callback→AsyncGenerator bridge
│   │       ├── profiling.ts      JS profiling API
│   │       ├── models/           loadModel, loadSession, configs
│   │       └── tools/            Tool definition types
│   ├── trl/                    @mlx-node/trl (trainers/, data/, utils/)
│   ├── vlm/                    @mlx-node/vlm (models/, pipeline/)
│   ├── server/                 @mlx-node/server
│   │   └── src/
│   │       ├── endpoints/        /v1/responses, /v1/messages
│   │       ├── session-registry.ts  SessionRegistry — owns ChatSession lifetimes
│   │       └── host/             @mlx-node/server/host — reusable inference-host
│   │                             bootstrap (discovery, single-resident swap,
│   │                             paged-config overrides, engine env policy).
│   │                             Subpath export so the plain HTTP handler does
│   │                             not pull in model loading. Used by `mlx serve`,
│   │                             `mlx launch claude`, and the desktop sidecar.
│   │                             `host/paths` is a further, dependency-free
│   │                             subpath (~/.mlx-node layout) for callers that
│   │                             must not dlopen the native addon.
│   ├── cli/                    @mlx-node/cli — see cli.md
│   ├── agent/                  @mlx-node/agent
│   ├── asr/                    @mlx-node/asr
│   ├── privacy/                @mlx-node/privacy
│   ├── dashboard/              @mlx-node/dashboard (native-free UI/catalog, Chat and Work host)
│   ├── genui/                  @mlx-node/genui (private; the Control Panel's Intelligent UI addon) — see intelligent-ui.md
│   ├── desktop/                @mlx-node/desktop (process-isolated native)
│   └── internal-tools/         development tooling
│
├── packages/core/npm/darwin-arm64/  platform distribution package
├── __test__/                   TypeScript tests
└── examples/                   lm.ts, vlm-inference.ts, paddle-ocr-pipeline.ts, tool-use-example.ts, grpo/, sft/
```

## Build flow

| Command               | Output                                                                                                                                                                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vp run build`        | `vp run build:native && vp run build:ts`                                                                                                                                                                                           |
| `vp run build:native` | macOS: `packages/core/index.cjs`, `mlx-core.darwin-arm64.node`, `mlx.metallib`, `paged_attn.metallib`. Linux/CUDA: `mlx-core.linux-arm64-gnu.node` (no metallibs). Then `packages/genui/index.cjs` and `mlx-genui.<platform>.node` |
| `vp run build:ts`     | `packages/*/dist/` via `tsc -b`: `tsconfig.packages.json`, then the root (project references)                                                                                                                                      |
| `vp run typecheck`    | TypeScript type-check only                                                                                                                                                                                                         |

`vp run build:native` is the **canonical native build** — runs the napi-rs pipeline through `packages/core/build.ts`, then `packages/genui/build.ts` (both executed via `oxnode`). Running `cargo build` directly does **not** produce the `.node` addon.

`crates/mlx-sys/build.rs` links upstream MLX from a prebuilt release artifact (`libmlx.a` + headers + `mlx.metallib`, pinned in `crates/mlx-sys/mlx-prebuilt.json`, downloaded once per machine into `target/mlx-prebuilt/`) when the submodule matches the pin, and otherwise cmake-builds the submodule (~10 min per profile). The bridge, its preambles and `paged_attn.metallib` are always built from source. Knobs and bump procedure: [mlx-fork.md](mlx-fork.md) "Prebuilt MLX".

## Adding a new native operation

1. Add FFI declaration in `crates/mlx-sys/src/lib.rs`.
2. Add C++ bridge function in the appropriate `crates/mlx-sys/src/mlx_*.cpp` file (see [ffi-cpp.md](ffi-cpp.md) for which file owns what).
3. Add a Rust wrapper in `crates/mlx-core/src/` with `#[napi]` exports.
4. Run `vp run build:native` to regenerate NAPI bindings and `packages/core/index.d.cts`.
5. Add tests using TypedArray helpers.

If you added a **new** `.cpp` file, run `rm -rf target/release/build/mlx-sys-*` once — the `cc` crate caches the source-file list across builds and won't pick up new files otherwise.

`mlx-core` also has a `build.rs` that drives `cc`, for vendored C compiled as a test oracle rather than as part of the bridge (`crates/mlx-core/vendor/ggml/`, see [ffi-cpp.md](ffi-cpp.md)). The same caching applies, so a new `.c` file there needs `rm -rf target/release/build/mlx-core-*`.

## Adding a TypeScript utility

1. Pick the package by responsibility: `lm` (inference), `trl` (training), `vlm` (vision), `server` (HTTP), `cli` (CLI).
2. Add to `packages/<pkg>/src/`, export from `packages/<pkg>/src/index.ts`.
3. Run `vp run build:ts && vp run typecheck`.
