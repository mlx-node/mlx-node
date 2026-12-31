---
name: mlx-live-e2e
description: >-
  Run live end-to-end multi-subagent inference tests against a local mlx-node
  worktree using mlx-agent with /perf-metrics on, then analyze per-turn
  prefill/decode throughput, KV cache hit rate, CPU<=>GPU wait stalls, and
  GPU computation bubbles, and iterate fixes until the workload is fast and clean.
  Use whenever the user asks to run a live E2E test, benchmark a model with
  mlx-agent, profile real multi-subagent inference with /perf-metrics, or debug
  live KV cache / prefill / decode / concurrency stalls.
---

# MLX Live E2E Testing & Optimization Loop

Run real concurrent multi-subagent sessions via `mlx-agent` against a local `mlx-node` build with `/perf-metrics` enabled, inspect every turn's traces and engine logs, fix root causes, and loop until the workload is well-optimized.

```text
  [1. Build worktree] -> [2. Start mlx serve + mlx-agent (/perf-metrics on)]
                                       |
                                       v
                  [3. Analyze traces + inference.log]
                   ├── Prefill & decode tok/s + TTFT/ITL
                   ├── KV cache hit rate & reuse_lost
                   ├── CPU<=>GPU stalls & GPU bubbles
                   └── Memory footprint, swap, errors
                                       |
                          issues or cliffs found?
                           /                  \
                         yes                   no
                         /                      \
     [4. Trace exact code -> fix ->         [Done: report
      unit/GPU test -> Codex review ->       before/after table]
      rebuild @mlx-node/core] ---(loop)--->
```

## Required Live E2E Prompt

Replace `[MODEL_NAME]` with the exact model ID being tested (for example, `Qwen4-35B-A3B-UD-Q6_K`, `Muse-Glimmer-1.5`, etc.):

```text
Deepresearch the [MODEL_NAME] inference control flow on this device, find if there are anything we can do to optimize it, like reduce CPU <=> GPU wait and GPU computation bubble during the concurrency inference.

No need to run live profiler, yourself are already in a live session!
```

[live_e2e.ts](./scripts/live_e2e.ts) generates this exact prompt automatically with `[MODEL_NAME]` substituted unless `--prompt-file` is passed.

## Step 1: Prepare the Worktree Build

Before testing local native changes, rebuild `@mlx-node/core` in the target repo/worktree (and revert any build-generated `packages/core/index.cjs` diff if dirty):

```sh
yarn workspace @mlx-node/core build && git checkout -- packages/core/index.cjs
```

### Windows ARM64 CUDA Local Build & Test

Initialize an ARM64 MSVC developer shell (`VsDevCmd.bat -arch=arm64 -host_arch=arm64`), then build and revert any generated binding diff:

```powershell
$env:MLX_PREBUILT = '0' # needed when local MSVC toolset differs from CI's prebuilt mlx.lib (avoids LNK2019)
$env:CMAKE_GENERATOR = 'Ninja'
$env:CUDA_PATH = '<path-to-cuda-13.4>'
$env:CUDNN_PATH = '<path-to-cudnn-9>'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
$env:Path = "$PWD\packages\core\npm\win32-arm64-msvc;$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\arm64;$env:CUDNN_PATH\bin\arm64;$env:Path"

node --import @oxc-node/core/register packages/core/build.ts --release
git checkout -- packages/core/index.cjs
```

- Run targeted Rust tests in release mode (`cargo test --release --target aarch64-pc-windows-msvc`) to reuse the cached `mlx-cmake` build instead of recompiling MLX in debug mode.
- Keep `packages/core/npm/win32-arm64-msvc` (for `openblas.dll`) plus the CUDA and cuDNN `bin` directories on `PATH` to avoid `0xc0000135` (`STATUS_DLL_NOT_FOUND`).
- Always compile and run the touched `crates/mlx-core-tests --test <family>` target before code review.

> **Important:** Never run bare `mlx` from `PATH` — it invokes the bundled `Portato.app` binary instead of your local worktree. [live_e2e.ts](./scripts/live_e2e.ts) launches `mlx serve` from `$WORKTREE/packages/cli/src/cli.ts` via `NODE_OPTIONS="--conditions=@mlx-node/source --import @oxc-node/core/register"`, and launches `mlx-agent` with `NODE_OPTIONS` removed.

## Step 2: Launch `mlx-agent` with `/perf-metrics` On

Use the single TypeScript runner & analyzer [live_e2e.ts](./scripts/live_e2e.ts) with `oxnode` (or `node --import @oxc-node/core/register` when `oxnode` is not on global `PATH`, such as on Windows):

```sh
oxnode .agents/skills/mlx-live-e2e/scripts/live_e2e.ts run \
  --model Qwen4-35B-A3B-UD-Q6_K \
  --worktree "$PWD" \
  --max-memory 31G \
  --max-subagents 4
```

Key flags:

- `--model <NAME>` (required): preloaded into `mlx serve`, passed to `mlx-agent -m`, and substituted for `[MODEL_NAME]` in the research prompt.
- `--worktree <PATH>`: `mlx-node` repo or worktree root (default: cwd).
- `--models-dir <PATH>`: local models directory (default: `~/models`).
- `--max-memory <SIZE>`: optional `--max-memory` cap for `mlx serve` (e.g. `31G`, `48G`, `auto`).
- `--max-subagents <N>`: concurrent subagent cap (default: `4`).
- `--fanout`: use an explicit `c=4` multi-subagent prompt when a model stays at `c=1..2` on the default prompt.
- `--timeout <SEC>`: hard wall-clock timeout in seconds (default: `900`).
- `--max-footprint-gb <GB>`: peak memory footprint abort ceiling (auto-scaled to ~85% of host RAM when omitted).
- `--out-dir <DIR>`: directory for logs, `bench_guard.json`, `agent.ndjson`, and `prompt.txt`.
- `--serve-arg <ARG>`: repeatable extra flags passed through to `mlx serve`.

How `/perf-metrics` is enabled headlessly for **both** the parent orchestrator and every spawned subagent:

- `live_e2e.ts` writes `<out-dir>/agent-home/config.toml` with:
  ```toml
  [models]
  extra_headers = { "x-mlx-perf-metrics" = "1" }
  ```
- `mlx serve` writes per-turn JSONL traces to `~/.mlx-node/metrics/traces/<YYYY-MM-DD>-<serve_pid>.jsonl` and engine logs to `<out-dir>/inference.log`.

## Step 3: Monitor & Diagnose Every Turn

`live_e2e.ts run` automatically runs the trace analysis at the end (even on timeout or non-zero exit). Re-run the analyzer or run an A/B comparison anytime on existing output folders:

```sh
oxnode .agents/skills/mlx-live-e2e/scripts/live_e2e.ts analyze <out-dir>
oxnode .agents/skills/mlx-live-e2e/scripts/live_e2e.ts compare <base_dir> <opt_dir>
```

`compare <base_dir> <opt_dir>` reports matched context-bucket A/B deltas, full-cycle phase sums, `decodeBatchesByWidth`, `contendedPrefillMs`, `poolGrow` counts/time, and global stall groupings.

Inspect all four optimization dimensions on **every turn** — never guess from averages alone:

### 4. Prefill & Decode Performance (Per-Turn)

- Check `pf_tps` (`prefillTokens / prefillMs`), `own` prefill tok/s (`prefillTokens / prefillOwnMs`), `dc_tps` (`decodeTps`), `ttftMs`, and `itlMs` (`p50`, `p95`, `max`, `stalls>500ms`) grouped by concurrency (`c=1, 2, 3, 4+`).
- Watch for:
  - Sudden `dc_tps` cliffs when `c` jumps `1 -> 2+` (broken multi-lane batching, disabled prefetch/lookahead, extra per-step syncs).
  - High `prefillMs` vs `prefillOwnMs` (`otherPrefill` or `decode` blocking TTFT in `ttftPartsMs`).
  - Long-context prefill slowdowns (chunking, scratch re-allocations, layer-grouped prefill fallback).

### 5. KV Cache Hit Rate & Prefix Bugs

- Check total & warm-turn hit rate (`cachedTokens / promptTokens`), `prefixMatchSource` (`warm_live`, `ram_state`, `ssd_state`, `cold_cache`, `none`), and `prefixReuseLostTokens`.
- Watch for:
  - Warm turns dropping to `0.0%` (`none`) or losing thousands of tokens (`reuse_lost > 1024`).
  - `prefixPublished == 0` across consecutive turns (publish deadlocks, budget too small for N concurrent subagents, missing aligned anchors, orphaned slabs).
  - Premature cache teardown/deactivation between waves or across subagent/orchestrator switches.
  - High `prefixRefusedRoom`, `prefixRefusedRegister`, `prefixDroppedKv`, `prefixDroppedMemory`, or `prefixPromptDiverged`.

### 6. CPU <=> GPU Stalls & GPU Computation Bubbles

- Check `profilePhases` (`fwd_ms` = host/graph-build `forward` vs `evl_ms` = GPU wait/sync `sample_eval`):
  - High `forward` relative to `sample_eval` indicates CPU-side bottleneck (host copies, table rebuilds, LRU churn, extra Metal device lookups, unbatched prep).
  - High `sample_eval` or `stalls>500ms > 0` indicates synchronous GPU drains, unhidden I/O waits, or serialization bubbles.
- Check `decodeGapCauses` (`prefillUnit`, `claimWait`, `ssdRead`, `poolRelease`, `replan`, `other`) and `ttftPartsMs` (`ownPrefill`, `claimWait`, `decode`, `otherPrefill`).
- Check engine counters (`routeReplays`, `hostTailLayers`, `fillMicros`, `prefillFillMicros`, `slotMisses`, `lateRows`, `treeCommitWaitMicros`) and `inference.log` (`gpu_syncs`, `pw_syncs`, `async_wait`, `ssd_reads`, `evictions`, `WARN`, `ERROR`).
  - Target: `~1 gpu_sync/step` during steady-state multi-lane decode, low `async_wait` relative to wall time, zero unexpected mid-step drains.

### 7. Other Optimizations & Quality Checks

- **Memory & swap**: Verify `peak_phys` stays bounded within budget, `swap_delta == 0 MiB`, and `min_memorystatus_level` stays healthy.
- **Speculative decoding / DFlash2 / MTP**: Check `treeSolo*` / `treeMulti*` acceptance ratios (`treeMultiAccepted / treeMultiNodes`), `treeCommitWaitMicros`, and auto-draft residency decisions.
- **Scheduler fairness & queueing**: Check `queueMs`, `waitMs`, `slotMs`, `slotReason`, and preemption/replay counts.
- **Output coherence**: Spot-check `<out-dir>/agent.ndjson` (and the subagents' own optimization findings) to confirm zero garbled tokens, zero errors, and coherent synthesis.

### CUDA / Windows (WDDM) Diagnostic Checklist

| #   | Symptom / Cliff                                                         | Root Cause                                                                                                             | Proven Fix                                                                                                                                                      |
| --- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | 1.2–4.5 s freezes inside decode with `poolGrow` spikes                  | Windows WDDM lazy VMM `D3DKMTMakeResident` stalls on large pool growths                                                | Headroom-scaled 256-block-aligned `initial_blocks` + Windows `<= 512 MiB` growth step cap                                                                       |
| 2   | Per-step H2D sync spikes on buffers `>= 16 KiB` or WDDM stall storms    | MLX CUDA `>= 16 KiB` H2D sync cliff (`from_int32`/`from_bfloat16`) and `host_buffer_cache_` `cudaFreeHost` WDDM stalls | Persistent pooled pinned-ring upload with GPU-side `cudaStreamWaitEvent` (never CPU `cudaEventSynchronize` or per-call `allocator::malloc` pinned host buffers) |
| 3   | Decode/prefill bubbles while disk prefix cache flushes                  | Unbounded `PrefixDisk::step_now` or mid-prefill `top_up` stalling active CUDA lanes                                    | Active `step_closed_bounded(32)`, deferred mid-prefill `top_up`, and `drain_seq_now` on preemption/eviction                                                     |
| 4   | ~21× random-read IOPS drop on SSD KV / expert reads on Windows          | NTFS `SharedCacheMap` contention + `FILE_FLAG_NO_BUFFERING` cliff                                                      | `ReOpenFile`-cloned per-worker `FILE_FLAG_RANDOM_ACCESS` handles + preemptive priority queue                                                                    |
| 5   | Multi-second first-hit stalls at long context or multi-lane spec decode | Cold NVRTC JIT missed by `seq_len <= 64` warmups                                                                       | Precompile long-ctx `splits > 1`, branching `has_tree`, and multi-lane `IS_VARLEN` kernels at load (`MLX_SKIP_WARMUP=1` bypasses both)                          |
| 6   | Speculative decode slower than AR or attention falling off Tensor Cores | Metal-only heuristics/gates leaking onto CUDA or `has_tree_` dropping TC attention onto scalar fallbacks               | Calibrate speculative tree cost models/bucketing for CUDA and verify TC attention kernels stay active when `has_tree_` is set                                   |

### Anti-Regression & Stopping Rules

- **Sum the full decode cycle**: always add `draft + dispatch + wave + accept + commit` (or `tree_verify + tree_commit`); never optimize one phase in isolation if it shifts work into an adjacent phase.
- **Match context buckets and batch widths**: always compare matched context buckets alongside `decodeBatchesByWidth` — a lower per-lane `decodeTps` can hide a +35% aggregate throughput jump when `b1` collapse turns into `b3`/`b4`.
- **Check the bandwidth roofline before Round 2**: compute `(active weight + KV bytes per wave) / device peak BW` (e.g. `273 GB/s` LPDDR5X on RTX Spark) to know how close the workload is to hardware ceiling before chasing diminishing returns.
- **Fix telemetry parity first**: ensure `prefixMatchSource` and CUDA `treeSolo*`/`treeMulti*`/`treePle*` counters are populated before tuning so live traces are never blind.

## Step 4: Fix & Loop Until Converged

For every bug or bottleneck surfaced by the trace:

1. Trace the exact control flow in source code (verify with logs and line numbers — do not guess).
2. Implement the fix cleanly and add targeted unit/GPU regression tests (run with `MTL_SHADER_VALIDATION=1` on Metal).
3. Run adversarial code review (`codex-companion.mjs adversarial-review`) and resolve real defects.
4. Rebuild `@mlx-node/core` (`yarn workspace @mlx-node/core build && git checkout -- packages/core/index.cjs`).
5. Re-run `live_e2e.ts run` (and test additional memory/concurrency tiers such as tight memory vs full RAM + draft) until:
   - `rc == 0`, `errors == 0`, `swap_delta == 0 MiB`.
   - Warm-turn KV cache hit rate is consistently high (`80–95%+` across concurrent subagents).
   - Prefill/decode tok/s, TTFT, ITL, and `gpu_syncs/step` show no remaining unexplained stalls or bubbles.
   - Compare before/after metrics in a concise table.
