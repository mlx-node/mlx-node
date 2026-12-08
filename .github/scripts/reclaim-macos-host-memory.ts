/// <reference types="node" />
/**
 * Bounded macOS VM memory reclaim helper for 7 GB `macos-26` CI runners.
 *
 * Why this exists:
 * `e2e qwen3_5-dense` runs `qwen3_5_concurrent_batched_parity`, which loads
 * `Qwen3.5-0.8B` bf16 (~1.64 GiB wired + ~0.50 GiB anon/comp delta) on a 7 GiB
 * VM while `MemoryGovernor`'s `HostRule` requires `host_spare >= 3.018 GiB`
 * (`2 GiB spare_reserve + 1 GiB HOST_MARGIN_BYTES + 18.6 MiB` GDN cell) before
 * admitting a second concurrent lane (`ClaimClass::Start`).
 *
 * Before `e2e-build` moved compilation off `model-test`, 45 min of `rustc`/`ld`
 * pushed ~1 GiB of cold macOS 26 background-daemon compressor pages out to swap.
 * Without an in-job Rust build, `vm.swapusage` stays at 0 MiB and `compressor`
 * holds ~1.15 GiB of RAM, leaving `host_headroom` at ~161 MiB (< 1,043 MiB).
 *
 * This script runs a short-lived child (`--worker`) that allocates
 * incompressible random buffers until macOS completes swapping out cold
 * compressor segments (stopping immediately on critical pressure or low
 * memorystatus level), then exits to release 100% of its buffers and verifies
 * `Pressure::Normal` before Stage 2 starts.
 *
 * Usage:
 *   node .github/scripts/reclaim-macos-host-memory.ts [--dry-run]
 */

import { execFileSync, spawnSync } from 'node:child_process';
import { randomFillSync } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;
const MAX_RUNNER_MEM_BYTES = 8 * GIB;
// Completed compressed swap-out volume (`vm_stat` `Swapouts` delta).
// XNU increments `swapouts` by the compressed bytes written to swap, so
// >= 900 MiB of completed swap-outs plus >= 768 MiB of swapfile usage frees
// ~800-1,000 MiB of physical compressor RAM directly into `host_spare`
// (clearing the ~881 MiB deficit seen on 7 GB `macos-26` runners) without
// exiting early on XNU's up-front swap-slot reservation.
const TARGET_SWAPOUTS_DELTA_MIB = 900;
const TARGET_SWAP_USED_DELTA_MIB = 768;
const TARGET_HOST_SPARE_MIB = 5300;
const FAST_CHUNK_MIB = 64;
const SLOW_CHUNK_MIB = 32;
const MAX_ALLOC_FRACTION = 0.78;
const WORKER_TIMEOUT_MS = 12_000;
const CAP_HOLD_MS = 3_000;
const SETTLE_TIMEOUT_MS = 10_000;
const MAX_PROBE_TIMEOUT_MS = 2_000;
const SNAPSHOT_RETRIES = 3;

const C_LOCALE_ENV: NodeJS.ProcessEnv = { ...process.env, LC_ALL: 'C' };

interface VmSnapshot {
  physicalBytes: number;
  pressureLevel: number;
  memorystatusLevel: number;
  swapTotalMib: number;
  swapUsedMib: number;
  pageSize: number;
  freePages: number;
  speculativePages: number;
  fileBackedPages: number;
  purgeablePages: number;
  anonymousPages: number;
  wiredPages: number;
  compressorPages: number;
  compressedPages: number;
  swapoutsPages: number;
}

function parseSwapFieldMib(value: string, field: 'total' | 'used'): number | null {
  const m = value.match(new RegExp(`${field}\\s*=\\s*(\\d+(?:\\.\\d+)?)([KMGTP])`, 'i'));
  if (!m) {
    return null;
  }
  const num = Number.parseFloat(m[1]);
  const unit = m[2].toUpperCase();
  if (!Number.isFinite(num) || num < 0) {
    return null;
  }
  switch (unit) {
    case 'K':
      return num / 1024;
    case 'M':
      return num;
    case 'G':
      return num * 1024;
    case 'T':
      return num * 1024 * 1024;
    case 'P':
      return num * 1024 * 1024 * 1024;
    default:
      return null;
  }
}

function parseSwapUsage(line: string): { totalMib: number; usedMib: number } | null {
  const totalMib = parseSwapFieldMib(line, 'total');
  const usedMib = parseSwapFieldMib(line, 'used');
  // Reject unparseable lines and transient XNU `used > total` unsigned wraps
  // caused by unlocked total/free reads while a swapfile is growing.
  if (totalMib === null || usedMib === null || usedMib > totalMib) {
    return null;
  }
  return { totalMib, usedMib };
}

function parseVmStatCount(text: string, label: string): number {
  const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = text.match(new RegExp(`^${escaped}:\\s+(\\d+)\\.?$`, 'm'));
  return m ? Number.parseInt(m[1], 10) : 0;
}

function sleepMs(ms: number): void {
  if (ms <= 0) {
    return;
  }
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, Math.ceil(ms));
}

function probeTimeoutMs(deadlineMs: number): number | null {
  const remaining = deadlineMs - performance.now();
  if (remaining <= 0) {
    return null;
  }
  return Math.max(100, Math.min(MAX_PROBE_TIMEOUT_MS, Math.ceil(remaining)));
}

function readPressureLevel(deadlineMs: number): number | null {
  const timeout = probeTimeoutMs(deadlineMs);
  if (timeout === null) {
    return null;
  }
  try {
    const out = execFileSync('sysctl', ['-n', 'kern.memorystatus_vm_pressure_level'], {
      encoding: 'utf8',
      env: C_LOCALE_ENV,
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout,
    });
    if (performance.now() > deadlineMs) {
      return null;
    }
    const level = Number.parseInt(out.trim(), 10);
    return Number.isFinite(level) ? level : null;
  } catch {
    return null;
  }
}

function readVmSnapshotOnce(deadlineMs: number): VmSnapshot | null {
  const sysctlTimeout = probeTimeoutMs(deadlineMs);
  if (sysctlTimeout === null) {
    return null;
  }
  try {
    const sysctlOut = execFileSync(
      'sysctl',
      ['-n', 'hw.memsize', 'kern.memorystatus_vm_pressure_level', 'kern.memorystatus_level', 'vm.swapusage'],
      { encoding: 'utf8', env: C_LOCALE_ENV, stdio: ['ignore', 'pipe', 'ignore'], timeout: sysctlTimeout },
    );
    const lines = sysctlOut.trim().split('\n');
    if (lines.length < 4) {
      return null;
    }
    const physicalBytes = Number.parseInt(lines[0].trim(), 10);
    const pressureLevel = Number.parseInt(lines[1].trim(), 10);
    const memorystatusLevel = Number.parseInt(lines[2].trim(), 10);
    if (
      !Number.isFinite(physicalBytes) ||
      physicalBytes <= 0 ||
      !Number.isFinite(pressureLevel) ||
      !Number.isFinite(memorystatusLevel)
    ) {
      return null;
    }
    const swap = parseSwapUsage(lines[3].trim());
    if (!swap) {
      return null;
    }

    const vmStatTimeout = probeTimeoutMs(deadlineMs);
    if (vmStatTimeout === null) {
      return null;
    }
    const vmStatOut = execFileSync('vm_stat', [], {
      encoding: 'utf8',
      env: C_LOCALE_ENV,
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: vmStatTimeout,
    });
    if (performance.now() > deadlineMs) {
      return null;
    }
    const pageMatch = vmStatOut.match(/page size of (\d+) bytes/i);
    const pageSize = pageMatch ? Number.parseInt(pageMatch[1], 10) : 16_384;
    if (!Number.isFinite(pageSize) || pageSize <= 0) {
      return null;
    }

    return {
      physicalBytes,
      pressureLevel,
      memorystatusLevel,
      swapTotalMib: swap.totalMib,
      swapUsedMib: swap.usedMib,
      pageSize,
      freePages: parseVmStatCount(vmStatOut, 'Pages free'),
      speculativePages: parseVmStatCount(vmStatOut, 'Pages speculative'),
      fileBackedPages: parseVmStatCount(vmStatOut, 'File-backed pages'),
      purgeablePages: parseVmStatCount(vmStatOut, 'Pages purgeable'),
      anonymousPages: parseVmStatCount(vmStatOut, 'Anonymous pages'),
      wiredPages: parseVmStatCount(vmStatOut, 'Pages wired down'),
      compressorPages: parseVmStatCount(vmStatOut, 'Pages occupied by compressor'),
      compressedPages: parseVmStatCount(vmStatOut, 'Pages stored in compressor'),
      swapoutsPages: parseVmStatCount(vmStatOut, 'Swapouts'),
    };
  } catch {
    return null;
  }
}

function readVmSnapshot(deadlineMs = performance.now() + 3_000): VmSnapshot | null {
  for (let attempt = 0; attempt < SNAPSHOT_RETRIES; attempt++) {
    if (performance.now() >= deadlineMs) {
      return null;
    }
    const snap = readVmSnapshotOnce(deadlineMs);
    if (snap) {
      return snap;
    }
    if (attempt + 1 < SNAPSHOT_RETRIES) {
      sleepMs(Math.min(25, deadlineMs - performance.now()));
    }
  }
  return null;
}

/**
 * Mirrors `crates/mlx-core/src/engine/governor/host.rs::estimate_host_memory`.
 * Note: `vm_stat`'s `Pages free` excludes `Pages speculative`, whereas Mach's
 * `host_statistics64.free_count` includes `speculative_count` and subtracts it
 * back out — so `base` is `freePages + fileBackedPages + purgeablePages`.
 */
function estimateHostSpareMib(snap: VmSnapshot): number {
  const base = snap.freePages + snap.fileBackedPages + snap.purgeablePages;
  let credit = 0;
  if (snap.pressureLevel !== 4) {
    if (snap.compressorPages === 0 || Math.floor(snap.compressedPages / 2) >= snap.compressorPages) {
      credit = Math.floor(snap.anonymousPages / 2);
    } else if (snap.compressedPages > snap.compressorPages) {
      const kept = Math.floor((snap.anonymousPages * snap.compressorPages) / snap.compressedPages);
      credit = Math.max(0, snap.anonymousPages - kept);
    }
  }
  return ((base + Math.floor(credit / 2)) * snap.pageSize) / MIB;
}

function formatSnapshot(tag: string, snap: VmSnapshot): string {
  const toMib = (pages: number) => ((pages * snap.pageSize) / MIB).toFixed(1);
  return (
    `[reclaim] ${tag}: pressure=${snap.pressureLevel} level=${snap.memorystatusLevel}% ` +
    `swap=${snap.swapUsedMib.toFixed(1)}/${snap.swapTotalMib.toFixed(1)}MiB ` +
    `swapouts=${toMib(snap.swapoutsPages)}MiB ` +
    `wired=${toMib(snap.wiredPages)}MiB comp=${toMib(snap.compressorPages)}MiB ` +
    `(uncomp=${toMib(snap.compressedPages)}MiB) anon=${toMib(snap.anonymousPages)}MiB ` +
    `file=${toMib(snap.fileBackedPages)}MiB free=${toMib(snap.freePages)}MiB ` +
    `est_spare=${estimateHostSpareMib(snap).toFixed(1)}MiB`
  );
}

function runWorker(baselineSwapMib: number, baselineSwapoutsPages: number, maxAllocMib: number): void {
  const buffers: Buffer[] = [];
  let allocatedMib = 0;
  const deadline = performance.now() + WORKER_TIMEOUT_MS;
  let capReachedAt: number | null = null;

  while (performance.now() < deadline) {
    const snap = readVmSnapshot(deadline);
    if (!snap) {
      console.log(`[reclaim:worker] stopping: invalid/unavailable VM snapshot at alloc=${allocatedMib} MiB`);
      break;
    }
    const swapDeltaMib = snap.swapUsedMib - baselineSwapMib;
    const swapoutsDeltaMib = ((snap.swapoutsPages - baselineSwapoutsPages) * snap.pageSize) / MIB;
    const compMib = (snap.compressorPages * snap.pageSize) / MIB;
    if (swapoutsDeltaMib >= TARGET_SWAPOUTS_DELTA_MIB && swapDeltaMib >= TARGET_SWAP_USED_DELTA_MIB) {
      console.log(
        `[reclaim:worker] reached swap-out target (swapouts=+${swapoutsDeltaMib.toFixed(1)} MiB swap_used=+${swapDeltaMib.toFixed(1)} MiB) at alloc=${allocatedMib} MiB`,
      );
      break;
    }
    if (snap.pressureLevel >= 4 || snap.memorystatusLevel <= 12) {
      console.log(
        `[reclaim:worker] stopping at safety guard (pressure=${snap.pressureLevel} level=${snap.memorystatusLevel}% swapouts=+${swapoutsDeltaMib.toFixed(1)} MiB swap_used=+${swapDeltaMib.toFixed(1)} MiB comp=${compMib.toFixed(1)} MiB alloc=${allocatedMib} MiB)`,
      );
      break;
    }

    const underPressure = snap.pressureLevel >= 2 || snap.memorystatusLevel <= 35;
    if (allocatedMib < maxAllocMib) {
      const stepMib = Math.min(underPressure ? SLOW_CHUNK_MIB : FAST_CHUNK_MIB, maxAllocMib - allocatedMib);
      try {
        const buf = Buffer.allocUnsafe(stepMib * MIB);
        randomFillSync(buf);
        buffers.push(buf);
        allocatedMib += stepMib;
      } catch (err) {
        console.log(`[reclaim:worker] alloc stopped at ${allocatedMib} MiB: ${(err as Error).message}`);
        break;
      }
      if (underPressure) {
        // Brief yield without rescanning older buffers (which could fault back
        // already-paged worker pages) so XNU's swapout thread can drain cold OS
        // compressor segments while we recheck pressure between small chunks.
        sleepMs(Math.min(150, deadline - performance.now()));
      }
    } else {
      capReachedAt ??= performance.now();
      sleepMs(Math.min(200, deadline - performance.now()));
      if (performance.now() - capReachedAt >= CAP_HOLD_MS) {
        console.log(
          `[reclaim:worker] cap hold complete (alloc=${allocatedMib} MiB swapouts=+${swapoutsDeltaMib.toFixed(1)} MiB swap_used=+${swapDeltaMib.toFixed(1)} MiB comp=${compMib.toFixed(1)} MiB)`,
        );
        break;
      }
    }
  }

  // Keep `buffers` live until loop exit so V8 cannot drop them mid-reclaim.
  if (buffers.length === -1) {
    console.log(buffers.length);
  }
}

function main(): void {
  if (process.platform !== 'darwin') {
    console.log(`[reclaim] skipping on non-macOS platform (${process.platform})`);
    return;
  }

  const args = process.argv.slice(2);
  if (args.includes('--worker')) {
    const baseSwapIdx = args.indexOf('--baseline-swap');
    const baseSwapoutsIdx = args.indexOf('--baseline-swapouts');
    const maxIdx = args.indexOf('--max-mib');
    const baselineSwap = baseSwapIdx >= 0 ? Number.parseFloat(args[baseSwapIdx + 1] ?? '0') : 0;
    const baselineSwapouts = baseSwapoutsIdx >= 0 ? Number.parseInt(args[baseSwapoutsIdx + 1] ?? '0', 10) : 0;
    const maxMib = maxIdx >= 0 ? Number.parseInt(args[maxIdx + 1] ?? '4096', 10) : 4096;
    runWorker(
      Number.isFinite(baselineSwap) ? baselineSwap : 0,
      Number.isFinite(baselineSwapouts) ? baselineSwapouts : 0,
      Number.isFinite(maxMib) ? maxMib : 4096,
    );
    return;
  }

  const dryRun = args.includes('--dry-run');
  const before = readVmSnapshot();
  if (!before) {
    console.log('[reclaim] unable to read macOS VM snapshot; skipping');
    return;
  }
  console.log(formatSnapshot('before', before));

  if (before.physicalBytes > MAX_RUNNER_MEM_BYTES) {
    console.log(
      `[reclaim] skipping: host has ${(before.physicalBytes / GIB).toFixed(1)} GiB (> ${MAX_RUNNER_MEM_BYTES / GIB} GiB small-runner threshold)`,
    );
    return;
  }

  const beforeSpare = estimateHostSpareMib(before);
  if (beforeSpare >= TARGET_HOST_SPARE_MIB && before.pressureLevel === 1) {
    console.log(`[reclaim] skipping: est_spare ${beforeSpare.toFixed(1)} MiB >= ${TARGET_HOST_SPARE_MIB} MiB`);
    return;
  }
  if (dryRun) {
    console.log('[reclaim] --dry-run set; skipping worker');
    return;
  }

  const scriptPath = fileURLToPath(import.meta.url);
  const maxAllocMib = Math.floor((before.physicalBytes * MAX_ALLOC_FRACTION) / MIB);
  const res = spawnSync(
    process.execPath,
    [
      scriptPath,
      '--worker',
      '--baseline-swap',
      before.swapUsedMib.toFixed(1),
      '--baseline-swapouts',
      String(before.swapoutsPages),
      '--max-mib',
      String(maxAllocMib),
    ],
    { stdio: 'inherit', timeout: WORKER_TIMEOUT_MS + 5_000 },
  );
  if (res.error) {
    console.error(`::error::[reclaim] failed to spawn worker: ${res.error.message}`);
    process.exit(1);
  }
  if (res.signal) {
    console.log(`[reclaim] worker exited via signal ${res.signal} (expected if jetsam intervened)`);
  } else if (res.status && res.status !== 0) {
    console.log(`[reclaim] worker exited with status ${res.status}`);
  }

  // Poll pressure independently of `vm.swapusage`/`vm_stat` so transient swap
  // wraps cannot mask a confirmed `Pressure::Normal` recovery; if a fresh
  // diagnostic snapshot observes non-normal pressure, keep waiting within the
  // same settle deadline.
  const settleDeadline = performance.now() + SETTLE_TIMEOUT_MS;
  let lastPressure: number | null = null;
  let after: VmSnapshot | null = null;
  let recovered = false;
  while (performance.now() < settleDeadline) {
    const level = readPressureLevel(settleDeadline);
    if (level !== null) {
      lastPressure = level;
      if (level === 1) {
        const snap = readVmSnapshot(settleDeadline);
        if (snap) {
          after = snap;
          lastPressure = snap.pressureLevel;
          if (snap.pressureLevel !== 1) {
            sleepMs(Math.min(200, settleDeadline - performance.now()));
            continue;
          }
        }
        recovered = true;
        break;
      }
    }
    sleepMs(Math.min(200, settleDeadline - performance.now()));
  }

  if (!after) {
    after = readVmSnapshot(performance.now() + 2_000);
  }
  if (after) {
    const compDeltaMib = ((after.compressorPages - before.compressorPages) * after.pageSize) / MIB;
    const spareDeltaMib = estimateHostSpareMib(after) - beforeSpare;
    console.log(
      `${formatSnapshot('after', after)} (comp_delta=${compDeltaMib >= 0 ? '+' : ''}${compDeltaMib.toFixed(1)}MiB spare_delta=${spareDeltaMib >= 0 ? '+' : ''}${spareDeltaMib.toFixed(1)}MiB)`,
    );
  } else {
    console.log('[reclaim] diagnostic post-reclaim VM snapshot unavailable');
  }

  if (!recovered) {
    console.error(
      `::error::[reclaim] host did not return to normal memory pressure within ${SETTLE_TIMEOUT_MS}ms (last_pressure=${lastPressure ?? 'unavailable'})`,
    );
    process.exit(1);
  }
}

main();
