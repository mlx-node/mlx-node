/**
 * Pure memory budget calculation for the Work agent and its tool subprocesses.
 *
 * Leaves headroom for macOS/OS wired memory, the Control Panel / Electron app,
 * and every alive local inference engine process so runaway tool subprocesses
 * are capped before they force the host into swap thrashing or kernel OOM.
 *
 * Zero OS side effects: callers pass `totalRamBytes` and the local `RuntimeLive`
 * snapshot so every branch is deterministic and unit-testable.
 */

import type { RuntimeLive, RuntimeProcessLive } from '../../live.js';

export const MIB = 1024 * 1024;
export const GIB = 1024 * MIB;

/** Floor for Work child memory budget on normal hosts (>= 4 GiB RAM). */
export const MIN_CHILD_BUDGET_BYTES = 2 * GIB;
/** Reserve for Electron / Control Panel / desktop UI processes. */
export const APP_RESERVE_BYTES = 2 * GIB;
/** Floor and ceiling for the OS + wired kernel memory reserve on >= 8 GiB hosts. */
export const OS_WIRED_MIN_BYTES = 4 * GIB;
export const OS_WIRED_MAX_BYTES = 10 * GIB;
export const OS_WIRED_FRACTION = 0.1;
/** Threshold below which OS and app reserves scale proportionally so budgets stay positive. */
const SMALL_HOST_RAM_BYTES = 8 * GIB;

/** Fraction of the child memory budget granted to Node's V8 old space (leaves room for native/C++ allocations). */
export const NODE_OLD_SPACE_FRACTION = 0.75;
/** Never set `--max-old-space-size` below 1024 MiB. */
export const MIN_NODE_OLD_SPACE_MB = 1024;
/**
 * Ceiling for static `NODE_OPTIONS=--max-old-space-size` (32 GiB) when no local
 * model is resident yet (`liveEngineBytes < COLD_START_ENGINE_THRESHOLD_BYTES`),
 * so `mlx-agent` spawned before model preload never bakes in an ~87 GiB V8 heap.
 */
export const COLD_START_MAX_OLD_SPACE_MB = 32 * 1024;
/** Minimum live local engine footprint before granting more than {@link COLD_START_MAX_OLD_SPACE_MB}. */
export const COLD_START_ENGINE_THRESHOLD_BYTES = 1 * GIB;

export interface AgentMemoryBudget {
  totalRamBytes: number;
  liveEngineBytes: number;
  appReserveBytes: number;
  osWiredReserveBytes: number;
  budgetBytes: number;
  nodeMaxOldSpaceMb: number;
}

function nonNegFinite(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0;
}

/**
 * OS + wired kernel reserve: `clamp(round(totalRam * 0.10), 4 GiB, 10 GiB)` on
 * hosts with at least 8 GiB RAM; scales safely (25% of RAM) on smaller hosts so
 * reserves never exceed host memory.
 */
export function osWiredReserveBytes(totalRamBytes: number): number {
  if (!Number.isFinite(totalRamBytes) || totalRamBytes <= 0) return 0;
  if (totalRamBytes < SMALL_HOST_RAM_BYTES) {
    return Math.min(OS_WIRED_MIN_BYTES, Math.round(totalRamBytes * 0.25));
  }
  return Math.min(OS_WIRED_MAX_BYTES, Math.max(OS_WIRED_MIN_BYTES, Math.round(totalRamBytes * OS_WIRED_FRACTION)));
}

/**
 * Effective physical host RAM held by one local inference engine process.
 * Prefers Darwin `ri_phys_footprint` (`mem.physFootprint`) when reported;
 * otherwise falls back to `max(rss, active + cache)` on macOS (unified Apple
 * Silicon memory) and `rss` only on non-Darwin hosts where `active + cache`
 * may reflect discrete GPU VRAM rather than host RAM.
 */
export function processEngineBytes(
  proc: Pick<RuntimeProcessLive, 'mem'>,
  platform: NodeJS.Platform = process.platform,
): number {
  const { mem } = proc;
  const footprint = nonNegFinite(mem.physFootprint);
  if (footprint > 0) return footprint;
  const rss = nonNegFinite(mem.rss);
  if (platform === 'darwin') {
    const metal = nonNegFinite(mem.active) + nonNegFinite(mem.cache);
    return Math.max(rss, metal);
  }
  return rss;
}

/**
 * Total host RAM held by all alive local inference engine processes (`running`
 * or `unresponsive` — both hold live RAM; `dead` processes are ignored).
 */
export function liveEngineBytes(
  localLive: RuntimeLive | null | undefined,
  platform: NodeJS.Platform = process.platform,
): number {
  if (localLive == null) return 0;
  let total = 0;
  for (const proc of localLive.processes) {
    if (proc.status === 'dead') continue;
    total += processEngineBytes(proc, platform);
  }
  return total;
}

/**
 * Recommended Node `--max-old-space-size` (in MiB) for a given byte budget.
 * Uses 75% of the budget so V8 old-space leaves headroom for ArrayBuffers, native
 * addons, and sibling processes, clamped to at least 1024 MiB.
 */
export function nodeMaxOldSpaceMb(budgetBytes: number): number {
  if (!Number.isFinite(budgetBytes) || budgetBytes <= 0) return MIN_NODE_OLD_SPACE_MB;
  return Math.max(MIN_NODE_OLD_SPACE_MB, Math.floor((budgetBytes * NODE_OLD_SPACE_FRACTION) / MIB));
}

/**
 * Computes the dynamic memory budget for the Work agent subtree given total
 * host RAM and the latest local inference `RuntimeLive` snapshot.
 *
 * `budgetBytes` always reflects the full dynamic host budget (uncapped when no
 * model is loaded, shrinking live once a model becomes resident). In contrast,
 * `nodeMaxOldSpaceMb` is baked statically into `NODE_OPTIONS` at agent spawn
 * time, so when no local model is resident yet (`liveEngineBytes < 1 GiB`) it
 * is capped at {@link COLD_START_MAX_OLD_SPACE_MB} (32 GiB).
 */
export function computeAgentMemoryBudget(input: {
  totalRamBytes: number;
  localLive?: RuntimeLive | null;
  platform?: NodeJS.Platform;
}): AgentMemoryBudget {
  const totalRamBytes =
    Number.isFinite(input.totalRamBytes) && input.totalRamBytes > 0
      ? Math.floor(input.totalRamBytes)
      : MIN_CHILD_BUDGET_BYTES;
  const engineBytes = liveEngineBytes(input.localLive, input.platform);
  const osWiredBytes = osWiredReserveBytes(totalRamBytes);
  const appReserveBytes =
    totalRamBytes < SMALL_HOST_RAM_BYTES
      ? Math.min(APP_RESERVE_BYTES, Math.round(totalRamBytes * 0.25))
      : APP_RESERVE_BYTES;
  const maxBudgetBytes = Math.max(0, totalRamBytes - appReserveBytes - osWiredBytes);
  const minBudgetBytes = Math.min(MIN_CHILD_BUDGET_BYTES, Math.max(0, Math.floor(totalRamBytes * 0.5)));
  const rawAvailable = totalRamBytes - engineBytes - appReserveBytes - osWiredBytes;
  const budgetBytes = Math.max(minBudgetBytes, Math.min(rawAvailable, maxBudgetBytes));
  const computedNodeMaxOldSpaceMb = nodeMaxOldSpaceMb(budgetBytes);
  const cappedNodeMaxOldSpaceMb =
    engineBytes < COLD_START_ENGINE_THRESHOLD_BYTES
      ? Math.min(computedNodeMaxOldSpaceMb, COLD_START_MAX_OLD_SPACE_MB)
      : computedNodeMaxOldSpaceMb;
  return {
    totalRamBytes,
    liveEngineBytes: engineBytes,
    appReserveBytes,
    osWiredReserveBytes: osWiredBytes,
    budgetBytes,
    nodeMaxOldSpaceMb: cappedNodeMaxOldSpaceMb,
  };
}
