/**
 * Subprocess memory watchdog for the Work agent (`mlx-agent`) and the tool
 * commands / MCP servers it spawns.
 *
 * Watches the Work agent's process subtree via async `ps`, combines live local
 * engine telemetry with an on-demand macOS `sysctl` pressure/swap probe, and
 * terminates only the heaviest runaway direct-child subtree first so `mlx-agent`
 * and the user's Work conversation stay alive. Falls back to stopping `mlx-agent`
 * itself only when `mlx-agent` leaks above budget with no large child subtree.
 *
 * `stop()` halts future polling while letting any already-scheduled identity-
 * checked descendant SIGKILL escalations finish (unref'd so they never hold
 * Node exit open); `dispose()` also cancels pending escalations. Every OS probe
 * and signal primitive is injectable for deterministic unit tests.
 */

import { execFile } from 'node:child_process';
import { totalmem } from 'node:os';
import { promisify } from 'node:util';

import type { RuntimeGovernorPressure, RuntimeLive, RuntimeProcessLive } from '../../live.js';
import { computeAgentMemoryBudget, GIB, MIB } from './memory-limit.js';

const execFileAsync = promisify(execFile);

export const ACTIVE_POLL_MS = 750;
export const ELEVATED_POLL_MS = 500;
export const IDLE_POLL_MS = 5_000;
export const GRACE_KILL_MS = 1_000;
export const VICTIM_COOLDOWN_MS = 3_000;
export const MIN_TOOL_SUBTREE_BYTES = 256 * MIB;
export const PRESSURE_SUBTREE_MIN_BYTES = 2 * GIB;
export const SWAP_SPIKE_BYTES = 4 * GIB;
export const SWAP_WINDOW_MS = 60_000;
export const HEARTBEAT_MAX_AGE_MS = 10_000;
export const HARD_IMMEDIATE_RATIO = 1.15;
export const HARD_BREACH_CONSECUTIVE = 2;
export const ELEVATED_RATIO = 0.5;
export const LIVE_READ_TIMEOUT_MS = 1_000;

const PS_TIMEOUT_MS = 2_000;
const PS_MAX_BUFFER_BYTES = 8 * 1024 * 1024;
const SYSCTL_TIMEOUT_MS = 1_000;

export type HostPressure = RuntimeGovernorPressure;

export interface ProcessInfo {
  pid: number;
  ppid: number;
  pgid: number;
  rssBytes: number;
  /** Immutable process start timestamp from `ps` `lstart` (omitted when absent). */
  startTime?: string;
}

export interface ProcessMember {
  pid: number;
  pgid: number;
  /** Immutable process start timestamp from `ps` `lstart` (omitted when absent). */
  startTime?: string;
}

export interface ChildSubtree {
  rootPid: number;
  rootPgid: number;
  pids: number[];
  pgids: number[];
  members: ProcessMember[];
  rssBytes: number;
}

export interface ProcessTreeSample {
  rootPid: number;
  rootPgid: number;
  rootRssBytes: number;
  /** Immutable start timestamp of `rootPid` from `ps` `lstart` (omitted when absent). */
  rootStartTime?: string;
  totalBytes: number;
  selfPgid: number | null;
  /** Direct-child subtrees of `rootPid`, sorted descending by `rssBytes`. */
  childSubtrees: ChildSubtree[];
  /** Full `ps` process table snapshot used to verify PGID exclusivity and identity. */
  allProcs: readonly ProcessInfo[];
}

export interface HostPressureSample {
  pressure: HostPressure | null;
  swapUsedBytes: number | null;
}

export type MemoryGuardKillReason = 'hard-budget' | 'host-pressure' | 'swap-spike' | 'agent-budget';

export interface MemoryGuardKillEvent {
  reason: MemoryGuardKillReason;
  target: 'child-subtree' | 'agent';
  victimRootPid: number;
  victimPids: number[];
  victimPgids: number[];
  victimBytes: number;
  totalSubtreeBytes: number;
  budgetBytes: number;
  pressure: HostPressure;
  swapUsedBytes: number | null;
  swapSpikeBytes: number;
}

export interface AgentMemoryGuardOptions {
  rootPid: number;
  readLocalLive?: () => Promise<RuntimeLive | null>;
  totalMemoryBytes?: () => number;
  /** Sample the full process table (used for tree building and pre-SIGTERM/SIGKILL identity re-verification). */
  sampleAllProcs?: () => Promise<readonly ProcessInfo[] | null>;
  sampleTree?: (rootPid: number) => Promise<ProcessTreeSample | null>;
  samplePressure?: () => Promise<HostPressureSample | null>;
  /** Override host platform (defaults to `process.platform`). */
  platform?: NodeJS.Platform;
  /** Override Control Panel's PID for safety exclusion (defaults to `process.pid`). */
  selfPid?: number;
  /** Override Control Panel's PGID for safety exclusion (auto-detected from `ps` when absent). */
  myPgid?: number;
  signalPid?: (pid: number, signal: NodeJS.Signals) => void;
  signalGroup?: (pgid: number, signal: NodeJS.Signals) => void;
  isPidAlive?: (pid: number) => boolean;
  isGroupAlive?: (pgid: number) => boolean;
  now?: () => number;
  activePollMs?: number;
  elevatedPollMs?: number;
  idlePollMs?: number;
  graceKillMs?: number;
  victimCooldownMs?: number;
  liveReadTimeoutMs?: number;
  swapWindowMs?: number;
  heartbeatMaxAgeMs?: number;
  onKill?: (event: MemoryGuardKillEvent) => void;
  onAgentLimitExceeded?: (event: MemoryGuardKillEvent) => void;
}

const DIGITS = /^\d+$/;
const PS_LINE_RE = /^(\d+)\s+(\d+)\s+(\d+)\s+(\d+)(?:\s+(.+))?$/;

/**
 * Parses `ps -axo pid=,ppid=,pgid=,rss=,lstart=` output (macOS and Linux).
 * `rss` is reported in KiB and converted to bytes; `lstart` is captured as the
 * normalized trailing string when present; malformed lines are skipped.
 */
export function parsePsOutput(stdout: string): ProcessInfo[] {
  const out: ProcessInfo[] = [];
  for (const rawLine of stdout.split('\n')) {
    const line = rawLine.trim();
    if (line.length === 0) continue;
    const match = PS_LINE_RE.exec(line);
    if (match === null) continue;
    const pid = Number(match[1]);
    const ppid = Number(match[2]);
    const pgid = Number(match[3]);
    const rssKb = Number(match[4]);
    if (
      !Number.isSafeInteger(pid) ||
      pid <= 0 ||
      !Number.isSafeInteger(ppid) ||
      ppid < 0 ||
      !Number.isSafeInteger(pgid) ||
      pgid < 0 ||
      !Number.isFinite(rssKb) ||
      rssKb < 0
    ) {
      continue;
    }
    const rawStart = match[5]?.replace(/\s+/g, ' ').trim();
    if (rawStart !== undefined && rawStart.length > 0) {
      out.push({ pid, ppid, pgid, rssBytes: rssKb * 1024, startTime: rawStart });
    } else {
      out.push({ pid, ppid, pgid, rssBytes: rssKb * 1024 });
    }
  }
  return out;
}

/**
 * Builds the `rootPid` process subtree partitioned by direct children of `rootPid`.
 * Returns `null` if `rootPid` is not present in `processes`.
 */
export function buildProcessTreeSample(
  processes: readonly ProcessInfo[],
  rootPid: number,
  selfPid: number = process.pid,
): ProcessTreeSample | null {
  const byPid = new Map<number, ProcessInfo>();
  const childrenByPpid = new Map<number, ProcessInfo[]>();
  for (const proc of processes) {
    byPid.set(proc.pid, proc);
    let children = childrenByPpid.get(proc.ppid);
    if (children === undefined) {
      children = [];
      childrenByPpid.set(proc.ppid, children);
    }
    children.push(proc);
  }
  const root = byPid.get(rootPid);
  if (root === undefined) return null;

  const selfPgid = byPid.get(selfPid)?.pgid ?? null;
  const visited = new Set<number>([rootPid]);
  if (selfPid > 0) visited.add(selfPid);

  const directChildren = childrenByPpid.get(rootPid) ?? [];
  const childSubtrees: ChildSubtree[] = [];
  let descendantsBytes = 0;

  for (const child of directChildren) {
    if (child.pid <= 1 || visited.has(child.pid)) continue;
    visited.add(child.pid);
    const pids: number[] = [];
    const pgidSet = new Set<number>();
    const members: ProcessMember[] = [];
    let rssBytes = 0;
    const queue: ProcessInfo[] = [child];
    while (queue.length > 0) {
      const current = queue.shift()!;
      pids.push(current.pid);
      if (current.pgid > 0) pgidSet.add(current.pgid);
      members.push(
        current.startTime !== undefined && current.startTime.length > 0
          ? { pid: current.pid, pgid: current.pgid, startTime: current.startTime }
          : { pid: current.pid, pgid: current.pgid },
      );
      rssBytes += current.rssBytes;
      const kids = childrenByPpid.get(current.pid);
      if (kids === undefined) continue;
      for (const kid of kids) {
        if (kid.pid <= 1 || visited.has(kid.pid)) continue;
        visited.add(kid.pid);
        queue.push(kid);
      }
    }
    descendantsBytes += rssBytes;
    childSubtrees.push({
      rootPid: child.pid,
      rootPgid: child.pgid,
      pids,
      pgids: Array.from(pgidSet),
      members,
      rssBytes,
    });
  }

  childSubtrees.sort((a, b) => b.rssBytes - a.rssBytes || a.rootPid - b.rootPid);

  return {
    rootPid: root.pid,
    rootPgid: root.pgid,
    rootRssBytes: root.rssBytes,
    ...(root.startTime !== undefined && root.startTime.length > 0 ? { rootStartTime: root.startTime } : {}),
    totalBytes: root.rssBytes + descendantsBytes,
    selfPgid,
    childSubtrees,
    allProcs: [...processes],
  };
}

/**
 * Samples the full host process table via async `ps` on macOS/Linux, including
 * immutable `lstart` timestamps for PID-reuse verification.
 * Returns `null` on Windows or when `ps` fails/times out.
 */
export async function sampleAllProcesses(platform: NodeJS.Platform = process.platform): Promise<ProcessInfo[] | null> {
  if (platform !== 'darwin' && platform !== 'linux') return null;
  try {
    const { stdout } = await execFileAsync('ps', ['-axo', 'pid=,ppid=,pgid=,rss=,lstart='], {
      timeout: PS_TIMEOUT_MS,
      maxBuffer: PS_MAX_BUFFER_BYTES,
      encoding: 'utf8',
    });
    return parsePsOutput(stdout);
  } catch {
    return null;
  }
}

/**
 * Samples the process tree rooted at `rootPid` via async `ps` on macOS/Linux.
 * Returns `null` on Windows or when `ps` fails/times out.
 */
export async function sampleProcessTree(
  rootPid: number,
  platform: NodeJS.Platform = process.platform,
  selfPid: number = process.pid,
): Promise<ProcessTreeSample | null> {
  if (!Number.isInteger(rootPid) || rootPid <= 1) return null;
  const procs = await sampleAllProcesses(platform);
  if (procs === null) return null;
  return buildProcessTreeSample(procs, rootPid, selfPid);
}

const SWAP_USED_RE = /\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMG])?/i;

function swapUnitMultiplier(unit: string | undefined): number {
  switch (unit?.toUpperCase()) {
    case 'G':
      return GIB;
    case 'M':
      return MIB;
    case 'K':
      return 1024;
    default:
      return 1;
  }
}

/**
 * Parses `sysctl -n kern.memorystatus_vm_pressure_level vm.swapusage` output on macOS.
 * Pressure levels follow Darwin's `NOTE_MEMORYSTATUS_PRESSURE_*`: 1=normal, 2=warning, >=4=critical.
 */
export function parseDarwinSysctl(stdout: string): HostPressureSample {
  let pressure: HostPressure | null = null;
  let swapUsedBytes: number | null = null;

  for (const rawLine of stdout.split('\n')) {
    const line = rawLine.trim();
    if (line.length === 0) continue;
    if (pressure === null && DIGITS.test(line)) {
      const level = Number(line);
      if (Number.isInteger(level) && level >= 0) {
        pressure = level >= 4 ? 'critical' : level >= 2 ? 'warning' : 'normal';
        continue;
      }
    }
    if (swapUsedBytes === null) {
      const match = SWAP_USED_RE.exec(line);
      if (match !== null) {
        const amount = Number(match[1]);
        if (Number.isFinite(amount) && amount >= 0) {
          swapUsedBytes = Math.round(amount * swapUnitMultiplier(match[2]));
        }
      }
    }
  }

  return { pressure, swapUsedBytes };
}

/**
 * Samples Darwin kernel VM pressure level and swap usage via async `sysctl`.
 * Returns `null` off macOS or if `sysctl` fails/times out.
 */
export async function sampleDarwinHostPressure(
  platform: NodeJS.Platform = process.platform,
): Promise<HostPressureSample | null> {
  if (platform !== 'darwin') return null;
  try {
    const { stdout } = await execFileAsync('sysctl', ['-n', 'kern.memorystatus_vm_pressure_level', 'vm.swapusage'], {
      timeout: SYSCTL_TIMEOUT_MS,
      encoding: 'utf8',
    });
    return parseDarwinSysctl(stdout);
  } catch {
    return null;
  }
}

/**
 * Reads local `RuntimeLive` best-effort with a short timeout so a missing or
 * stalled heartbeat never delays agent startup or watchdog ticks.
 */
export async function readLocalLiveWithTimeout(
  readLocalLive: (() => Promise<RuntimeLive | null>) | undefined,
  timeoutMs: number = LIVE_READ_TIMEOUT_MS,
): Promise<RuntimeLive | null> {
  if (readLocalLive === undefined) return null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const deadline = new Promise<null>((resolve) => {
    timer = setTimeout(() => resolve(null), timeoutMs);
    timer.unref?.();
  });
  try {
    return await Promise.race([readLocalLive().catch(() => null), deadline]);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

const PRESSURE_RANK: Readonly<Record<HostPressure, number>> = {
  normal: 0,
  warning: 1,
  critical: 2,
};

function maxPressure(a: HostPressure, b: HostPressure | null): HostPressure {
  if (b === null) return a;
  return PRESSURE_RANK[b] > PRESSURE_RANK[a] ? b : a;
}

interface SeenHeartbeat {
  ts: number;
  startedAt: number;
  firstSeenMonoMs: number;
  invalidated?: boolean;
}

interface KnownEngine {
  startTime: string;
  startedAt: number;
  ts: number;
}

/**
 * Returns true when a local engine heartbeat is a fresh `'running'` sample with
 * finite timestamp and non-negative age within `maxAgeMs`.
 */
export function isFreshHeartbeat(proc: RuntimeProcessLive, maxAgeMs: number = HEARTBEAT_MAX_AGE_MS): boolean {
  return (
    proc.status === 'running' &&
    Number.isFinite(proc.ageMs) &&
    proc.ageMs >= 0 &&
    proc.ageMs <= maxAgeMs &&
    Number.isFinite(proc.ts)
  );
}

function updateSeenHeartbeats(
  localLive: RuntimeLive | null,
  liveReadAtMs: number,
  seenHeartbeats: Map<number, SeenHeartbeat>,
): void {
  if (localLive === null) return;
  const presentPids = new Set<number>();
  for (const proc of localLive.processes) {
    presentPids.add(proc.pid);
    const seen = seenHeartbeats.get(proc.pid);
    if (seen === undefined || !Object.is(seen.ts, proc.ts) || !Object.is(seen.startedAt, proc.startedAt)) {
      seenHeartbeats.set(proc.pid, { ts: proc.ts, startedAt: proc.startedAt, firstSeenMonoMs: liveReadAtMs });
    }
  }
  for (const pid of seenHeartbeats.keys()) {
    if (!presentPids.has(pid)) seenHeartbeats.delete(pid);
  }
}

function isFreshMonotonicHeartbeat(
  proc: RuntimeProcessLive,
  nowMs: number,
  maxAgeMs: number,
  seenHeartbeats: ReadonlyMap<number, SeenHeartbeat>,
): boolean {
  if (!isFreshHeartbeat(proc, maxAgeMs)) return false;
  const seen = seenHeartbeats.get(proc.pid);
  return seen !== undefined && !seen.invalidated && nowMs - seen.firstSeenMonoMs <= maxAgeMs;
}

function makeSyntheticEngineProcess(pid: number, rssBytes: number, nowMs: number): RuntimeProcessLive {
  return {
    pid,
    startedAt: 0,
    ts: nowMs,
    intervalMs: 1_000,
    host: 'serve',
    version: '',
    port: 0,
    formFactor: null,
    persistPagedCache: null,
    coldCapture: null,
    health: 'degraded',
    mem: {
      active: 0,
      peak: 0,
      cache: 0,
      wiredLimit: 0,
      rss: rssBytes,
    },
    governor: null,
    work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
    rates: { windowMs: 10_000, outputTps: null, prefillTps: null },
    loading: [],
    counters: { ok: 0, error: 0, cancelled: 0, outputTokens: 0, loads: 0, rejected: 0 },
    models: [],
    turns: [],
    status: 'running',
    ageMs: 0,
  };
}

function readLocalLivePressureAndSwap(
  localLive: RuntimeLive | null,
  liveReadAtMs: number,
  nowMs: number,
  maxAgeMs: number,
  seenHeartbeats: ReadonlyMap<number, SeenHeartbeat>,
): {
  pressure: HostPressure | null;
  swapUsedBytes: number | null;
  swapObservedAtMs: number | null;
} {
  let pressure: HostPressure | null = null;
  let pressureTs = Number.NEGATIVE_INFINITY;
  let swapUsedBytes: number | null = null;
  let swapTs = Number.NEGATIVE_INFINITY;
  let swapObservedAtMs: number | null = null;
  if (localLive === null) return { pressure, swapUsedBytes, swapObservedAtMs };

  for (const proc of localLive.processes) {
    if (!isFreshMonotonicHeartbeat(proc, nowMs, maxAgeMs, seenHeartbeats)) continue;
    if (proc.governor !== null) {
      if (proc.ts > pressureTs) {
        pressureTs = proc.ts;
        pressure = proc.governor.hostPressure;
      } else if (proc.ts === pressureTs) {
        pressure = maxPressure(pressure ?? 'normal', proc.governor.hostPressure);
      }
    }
    const swap = proc.mem.swapUsed;
    if (typeof swap === 'number' && Number.isFinite(swap) && swap >= 0) {
      const observedAtMs = liveReadAtMs - proc.ageMs;
      if (
        swapObservedAtMs === null ||
        observedAtMs > swapObservedAtMs ||
        (observedAtMs === swapObservedAtMs &&
          (proc.ts > swapTs || (proc.ts === swapTs && (swapUsedBytes === null || swap > swapUsedBytes))))
      ) {
        swapTs = proc.ts;
        swapUsedBytes = swap;
        swapObservedAtMs = observedAtMs;
      }
    }
  }

  return { pressure, swapUsedBytes, swapObservedAtMs };
}

function defaultSignalPid(pid: number, signal: NodeJS.Signals): void {
  if (!Number.isInteger(pid) || pid <= 1) return;
  try {
    process.kill(pid, signal);
  } catch {
    // Already exited or not permitted.
  }
}

function defaultSignalGroup(pgid: number, signal: NodeJS.Signals): void {
  if (!Number.isInteger(pgid) || pgid <= 1) return;
  try {
    process.kill(-pgid, signal);
  } catch {
    // Already exited or not permitted.
  }
}

function defaultIsPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

function defaultIsGroupAlive(pgid: number): boolean {
  if (!Number.isInteger(pgid) || pgid <= 1) return false;
  try {
    process.kill(-pgid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}

interface SignalSnapshot {
  /** All valid non-protected victim members to verify again before signaling. */
  victims: ProcessMember[];
  safePids: number[];
  safePgids: number[];
  directPids: number[];
  groupMembers: ProcessMember[];
}

function buildSignalSnapshot(
  members: readonly ProcessMember[],
  allProcs: readonly ProcessInfo[],
  protectedPids: ReadonlySet<number>,
  protectedPgids: ReadonlySet<number>,
): SignalSnapshot {
  const victimByPid = new Map<number, ProcessMember>();
  for (const member of members) {
    if (!Number.isInteger(member.pid) || member.pid <= 1 || protectedPids.has(member.pid)) continue;
    if (!victimByPid.has(member.pid)) {
      victimByPid.set(
        member.pid,
        member.startTime !== undefined && member.startTime.length > 0
          ? { pid: member.pid, pgid: member.pgid, startTime: member.startTime }
          : { pid: member.pid, pgid: member.pgid },
      );
    }
  }

  // Build PGID -> member PIDs from EVERY process in the snapshot (not just rootPid's subtree).
  const pgidMembers = new Map<number, Set<number>>();
  for (const proc of allProcs) {
    if (!Number.isInteger(proc.pgid) || proc.pgid <= 1) continue;
    let set = pgidMembers.get(proc.pgid);
    if (set === undefined) {
      set = new Set<number>();
      pgidMembers.set(proc.pgid, set);
    }
    set.add(proc.pid);
  }

  const exclusivePgids = new Set<number>();
  for (const [pgid, memberPids] of pgidMembers) {
    if (protectedPgids.has(pgid) || memberPids.size === 0) continue;
    let allVictims = true;
    for (const pid of memberPids) {
      if (!victimByPid.has(pid)) {
        allVictims = false;
        break;
      }
    }
    if (allVictims) exclusivePgids.add(pgid);
  }

  const safePgidSet = new Set<number>();
  const directPidSet = new Set<number>();
  const groupMembers: ProcessMember[] = [];

  for (const victim of victimByPid.values()) {
    if (Number.isInteger(victim.pgid) && victim.pgid > 1 && exclusivePgids.has(victim.pgid)) {
      safePgidSet.add(victim.pgid);
      groupMembers.push(victim);
    } else {
      directPidSet.add(victim.pid);
    }
  }

  return {
    victims: Array.from(victimByPid.values()),
    safePids: Array.from(victimByPid.keys()),
    safePgids: Array.from(safePgidSet),
    directPids: Array.from(directPidSet),
    groupMembers,
  };
}

function isDescendantOf(pid: number, ancestorPid: number, byPid: ReadonlyMap<number, ProcessInfo>): boolean {
  let cur = byPid.get(pid);
  const seen = new Set<number>();
  while (cur !== undefined && !seen.has(cur.pid)) {
    seen.add(cur.pid);
    if (cur.ppid === ancestorPid) return true;
    if (cur.ppid <= 1) return false;
    cur = byPid.get(cur.ppid);
  }
  return false;
}

function isMatchingSurvivor(
  original: ProcessMember,
  live: ProcessInfo,
  freshByPid: ReadonlyMap<number, ProcessInfo>,
  rootPid: number,
): boolean {
  const origStart = original.startTime;
  const liveStart = live.startTime;
  if (origStart !== undefined && origStart.length > 0) {
    return liveStart === origStart;
  }
  // Fallback only when tests omit `startTime` (real `ps` always reports `lstart`).
  if (liveStart !== undefined && liveStart.length > 0) return false;
  if (live.pgid !== original.pgid) return false;
  if (freshByPid.has(rootPid)) {
    return live.ppid === 1 || isDescendantOf(live.pid, rootPid, freshByPid);
  }
  return true;
}

function isMatchingRoot(
  root: { pid: number; pgid: number; startTime?: string },
  live: ProcessInfo | undefined,
): live is ProcessInfo {
  if (live === undefined || live.pid !== root.pid) return false;
  const origStart = root.startTime;
  const liveStart = live.startTime;
  if (origStart !== undefined && origStart.length > 0) {
    return liveStart === origStart;
  }
  // Fallback only when tests omit `startTime` (real `ps` always reports `lstart`).
  if (liveStart !== undefined && liveStart.length > 0) return false;
  return live.pgid === root.pgid;
}

interface SwapWindowSample {
  atMs: number;
  swapBytes: number;
}

export class AgentMemoryGuard {
  private readonly rootPid: number;
  private readonly selfPid: number;
  private readonly configuredMyPgid: number | undefined;
  private readonly platform: NodeJS.Platform;
  private readonly readLocalLive: (() => Promise<RuntimeLive | null>) | undefined;
  private readonly totalMemoryBytes: () => number;
  private readonly sampleAllProcs: () => Promise<readonly ProcessInfo[] | null>;
  private readonly sampleTree: (rootPid: number) => Promise<ProcessTreeSample | null>;
  private readonly samplePressure: () => Promise<HostPressureSample | null>;
  private readonly signalPid: (pid: number, signal: NodeJS.Signals) => void;
  private readonly signalGroup: (pgid: number, signal: NodeJS.Signals) => void;
  private readonly isPidAlive: (pid: number) => boolean;
  private readonly isGroupAlive: (pgid: number) => boolean;
  private readonly now: () => number;
  private readonly activePollMs: number;
  private readonly elevatedPollMs: number;
  private readonly idlePollMs: number;
  private readonly graceKillMs: number;
  private readonly victimCooldownMs: number;
  private readonly liveReadTimeoutMs: number;
  private readonly swapWindowMs: number;
  private readonly heartbeatMaxAgeMs: number;
  private readonly onKill: ((event: MemoryGuardKillEvent) => void) | undefined;
  private readonly onAgentLimitExceeded: ((event: MemoryGuardKillEvent) => void) | undefined;

  private started = false;
  private pollingStopped = false;
  private disposed = false;
  private active = false;
  private elevated = false;
  private agentLimitTriggered = false;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private inFlight: Promise<void> | null = null;
  private consecutiveHardBreaches = 0;
  private consecutiveAgentBreaches = 0;
  private readonly swapWindow: SwapWindowSample[] = [];
  private lastAcceptedSwapObservedAtMs = Number.NEGATIVE_INFINITY;
  private readonly victimCooldownUntil = new Map<number, number>();
  private readonly seenHeartbeats = new Map<number, SeenHeartbeat>();
  private readonly knownEngines = new Map<number, KnownEngine>();
  private readonly escalationTimers = new Set<ReturnType<typeof setTimeout>>();

  constructor(options: AgentMemoryGuardOptions) {
    this.rootPid = options.rootPid;
    this.selfPid = options.selfPid ?? process.pid;
    this.configuredMyPgid = options.myPgid;
    this.platform = options.platform ?? process.platform;
    this.readLocalLive = options.readLocalLive;
    this.totalMemoryBytes = options.totalMemoryBytes ?? totalmem;
    if (options.sampleAllProcs !== undefined) {
      this.sampleAllProcs = options.sampleAllProcs;
      this.sampleTree =
        options.sampleTree ??
        (async (pid) => {
          const procs = await options.sampleAllProcs!();
          return procs === null ? null : buildProcessTreeSample(procs, pid, this.selfPid);
        });
    } else if (options.sampleTree !== undefined) {
      this.sampleTree = options.sampleTree;
      this.sampleAllProcs = async () => {
        const tree = await options.sampleTree!(this.rootPid);
        return tree?.allProcs ?? null;
      };
    } else {
      this.sampleAllProcs = () => sampleAllProcesses(this.platform);
      this.sampleTree = async (pid) => {
        const procs = await this.sampleAllProcs();
        return procs === null ? null : buildProcessTreeSample(procs, pid, this.selfPid);
      };
    }
    this.samplePressure = options.samplePressure ?? (() => sampleDarwinHostPressure(this.platform));
    this.signalPid = options.signalPid ?? defaultSignalPid;
    this.signalGroup = options.signalGroup ?? defaultSignalGroup;
    this.isPidAlive = options.isPidAlive ?? defaultIsPidAlive;
    this.isGroupAlive = options.isGroupAlive ?? defaultIsGroupAlive;
    this.now = options.now ?? (() => performance.now());
    this.activePollMs = options.activePollMs ?? ACTIVE_POLL_MS;
    this.elevatedPollMs = options.elevatedPollMs ?? ELEVATED_POLL_MS;
    this.idlePollMs = options.idlePollMs ?? IDLE_POLL_MS;
    this.graceKillMs = options.graceKillMs ?? GRACE_KILL_MS;
    this.victimCooldownMs = options.victimCooldownMs ?? VICTIM_COOLDOWN_MS;
    this.liveReadTimeoutMs = options.liveReadTimeoutMs ?? LIVE_READ_TIMEOUT_MS;
    this.swapWindowMs = options.swapWindowMs ?? SWAP_WINDOW_MS;
    this.heartbeatMaxAgeMs = options.heartbeatMaxAgeMs ?? HEARTBEAT_MAX_AGE_MS;
    this.onKill = options.onKill;
    this.onAgentLimitExceeded = options.onAgentLimitExceeded;
  }

  start(): void {
    if (this.pollingStopped || this.started) return;
    if (!Number.isInteger(this.rootPid) || this.rootPid <= 1) return;
    this.started = true;
    this.scheduleNext(this.currentDelayMs());
  }

  /** Updates whether Work currently has active turns, tasks, workflows, or hooks. */
  setActive(active: boolean): void {
    const changed = this.active !== active;
    this.active = active;
    if (!changed || !this.started || this.pollingStopped || this.agentLimitTriggered || this.inFlight !== null) return;
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
      this.scheduleNext(this.currentDelayMs());
    }
  }

  /**
   * Stops future polling immediately while keeping any already-scheduled
   * identity-verified descendant SIGKILL escalations alive (unref'd so they
   * never block process exit). Pass `{ cancelEscalations: true }` or call
   * `dispose()` to also cancel pending escalations.
   */
  stop(options?: { cancelEscalations?: boolean }): void {
    this.pollingStopped = true;
    this.started = false;
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
    this.victimCooldownUntil.clear();
    this.seenHeartbeats.clear();
    this.knownEngines.clear();
    this.swapWindow.length = 0;
    this.lastAcceptedSwapObservedAtMs = Number.NEGATIVE_INFINITY;
    if (options?.cancelEscalations) {
      this.disposed = true;
      for (const timer of this.escalationTimers) clearTimeout(timer);
      this.escalationTimers.clear();
    }
  }

  /** Stops polling and cancels every pending SIGKILL escalation timer. */
  dispose(): void {
    this.stop({ cancelEscalations: true });
  }

  /** Runs a single poll cycle (single-flight locked); useful for deterministic tests. */
  tick(): Promise<void> {
    if (this.pollingStopped || this.agentLimitTriggered) return Promise.resolve();
    if (this.inFlight !== null) return this.inFlight;
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
    const run = this.poll().finally(() => {
      if (this.inFlight === run) this.inFlight = null;
      if (this.started && !this.pollingStopped && !this.agentLimitTriggered) {
        this.scheduleNext(this.currentDelayMs());
      }
    });
    this.inFlight = run;
    return run;
  }

  private currentDelayMs(): number {
    if (!this.active) return this.idlePollMs;
    return this.elevated ? this.elevatedPollMs : this.activePollMs;
  }

  private scheduleNext(delayMs: number): void {
    if (
      this.pollingStopped ||
      !this.started ||
      this.agentLimitTriggered ||
      this.pollTimer !== null ||
      this.inFlight !== null
    ) {
      return;
    }
    this.pollTimer = setTimeout(() => {
      this.pollTimer = null;
      void this.tick();
    }, delayMs);
    this.pollTimer.unref?.();
  }

  private recordSwapSample(
    nowMs: number,
    swapUsedBytes: number | null,
    observedAtMs: number | null = nowMs,
  ): { swapSpikeBytes: number; acceptedSwapUsedBytes: number | null } {
    const effectiveNowMs = Math.max(nowMs, this.lastAcceptedSwapObservedAtMs);
    const cutoffMs = effectiveNowMs - this.swapWindowMs;
    while (this.swapWindow.length > 0 && this.swapWindow[0]!.atMs < cutoffMs) {
      this.swapWindow.shift();
    }
    if (swapUsedBytes === null || observedAtMs === null) {
      return { swapSpikeBytes: 0, acceptedSwapUsedBytes: null };
    }
    // Reject readings strictly older than the latest accepted sample or consumed spike baseline.
    if (observedAtMs < this.lastAcceptedSwapObservedAtMs || observedAtMs < cutoffMs) {
      return { swapSpikeBytes: 0, acceptedSwapUsedBytes: null };
    }
    this.lastAcceptedSwapObservedAtMs = Math.max(this.lastAcceptedSwapObservedAtMs, observedAtMs);
    while (this.swapWindow.length > 0 && this.swapWindow[this.swapWindow.length - 1]!.swapBytes >= swapUsedBytes) {
      this.swapWindow.pop();
    }
    this.swapWindow.push({ atMs: observedAtMs, swapBytes: swapUsedBytes });
    const minSwapBytes = this.swapWindow[0]!.swapBytes;
    return {
      swapSpikeBytes: Math.max(0, swapUsedBytes - minSwapBytes),
      acceptedSwapUsedBytes: swapUsedBytes,
    };
  }

  private consumeSwapSpike(nowMs: number, swapUsedBytes: number | null): void {
    this.swapWindow.length = 0;
    const anchorMs = Math.max(this.lastAcceptedSwapObservedAtMs, nowMs);
    this.lastAcceptedSwapObservedAtMs = anchorMs;
    if (swapUsedBytes !== null) {
      this.swapWindow.push({ atMs: anchorMs, swapBytes: swapUsedBytes });
    }
  }

  private async poll(): Promise<void> {
    try {
      const tree = await this.sampleTree(this.rootPid);
      if (this.pollingStopped || this.agentLimitTriggered) return;
      if (tree === null) {
        this.consecutiveHardBreaches = 0;
        this.consecutiveAgentBreaches = 0;
        this.elevated = false;
        return;
      }

      const liveReadStartedAtMs = this.now();
      const localLive = await readLocalLiveWithTimeout(this.readLocalLive, this.liveReadTimeoutMs);
      if (this.pollingStopped || this.agentLimitTriggered) return;

      const budgetNowMs = this.now();
      updateSeenHeartbeats(localLive, liveReadStartedAtMs, this.seenHeartbeats);
      const budgetLocalLive = this.filterBudgetLocalLive(localLive, tree, budgetNowMs);

      const budget = computeAgentMemoryBudget({
        totalRamBytes: this.totalMemoryBytes(),
        localLive: budgetLocalLive,
        platform: this.platform,
      });

      const heaviestAny = tree.childSubtrees[0] ?? null;
      const shouldProbeHost =
        (heaviestAny !== null && heaviestAny.rssBytes >= PRESSURE_SUBTREE_MIN_BYTES) ||
        tree.totalBytes >= budget.budgetBytes * ELEVATED_RATIO;

      let probedHost: HostPressureSample | null = null;
      if (shouldProbeHost) {
        probedHost = await this.samplePressure().catch(() => null);
        if (this.pollingStopped || this.agentLimitTriggered) return;
      }

      const nowMs = this.now();
      const liveHost = readLocalLivePressureAndSwap(
        localLive,
        liveReadStartedAtMs,
        nowMs,
        this.heartbeatMaxAgeMs,
        this.seenHeartbeats,
      );
      // Prefer a fresh live host probe over heartbeat telemetry; only fall back to fresh localLive heartbeats.
      const pressure: HostPressure = probedHost?.pressure ?? liveHost.pressure ?? 'normal';
      const hasProbedSwap = probedHost?.swapUsedBytes !== undefined && probedHost.swapUsedBytes !== null;
      const candidateSwapUsedBytes = hasProbedSwap ? probedHost!.swapUsedBytes : liveHost.swapUsedBytes;
      const swapObservedAtMs = hasProbedSwap ? nowMs : liveHost.swapObservedAtMs;

      const { swapSpikeBytes, acceptedSwapUsedBytes: swapUsedBytes } = this.recordSwapSample(
        nowMs,
        candidateSwapUsedBytes,
        swapObservedAtMs,
      );

      const presentChildRoots = new Set(tree.childSubtrees.map((sub) => sub.rootPid));
      for (const [pid, untilMs] of this.victimCooldownUntil) {
        if (untilMs <= nowMs || !presentChildRoots.has(pid)) {
          this.victimCooldownUntil.delete(pid);
        }
      }

      let coolingDownBytes = 0;
      const activeChildren: ChildSubtree[] = [];
      for (const sub of tree.childSubtrees) {
        const untilMs = this.victimCooldownUntil.get(sub.rootPid);
        if (untilMs !== undefined && untilMs > nowMs) {
          coolingDownBytes += sub.rssBytes;
        } else {
          activeChildren.push(sub);
        }
      }

      const effectiveTotalBytes = Math.max(0, tree.totalBytes - coolingDownBytes);
      const heaviestChild = activeChildren[0] ?? null;

      // Trigger A: Hard budget breach.
      let acted = false;
      if (effectiveTotalBytes > budget.budgetBytes) {
        this.consecutiveHardBreaches += 1;
        const rootOverBudget = tree.rootRssBytes > budget.budgetBytes;
        this.consecutiveAgentBreaches = rootOverBudget ? this.consecutiveAgentBreaches + 1 : 0;
        const immediate = effectiveTotalBytes > budget.budgetBytes * HARD_IMMEDIATE_RATIO;
        const canReclaimChild =
          heaviestChild !== null &&
          heaviestChild.rssBytes > 0 &&
          (!rootOverBudget || heaviestChild.rssBytes >= MIN_TOOL_SUBTREE_BYTES);

        if (canReclaimChild) {
          if (immediate || this.consecutiveHardBreaches >= HARD_BREACH_CONSECUTIVE) {
            acted = await this.terminateChildSubtree(tree, {
              reason: 'hard-budget',
              localLive,
              pressure,
              swapUsedBytes,
              swapSpikeBytes,
              nowMs,
              requireImmediate: this.consecutiveHardBreaches < HARD_BREACH_CONSECUTIVE,
            });
            if (acted) {
              this.consecutiveHardBreaches = 0;
              this.consecutiveAgentBreaches = 0;
              if (!this.pollingStopped && !this.agentLimitTriggered && swapSpikeBytes >= SWAP_SPIKE_BYTES) {
                this.consumeSwapSpike(nowMs, swapUsedBytes);
              }
            }
          }
        } else if (rootOverBudget && this.consecutiveAgentBreaches >= HARD_BREACH_CONSECUTIVE) {
          // Fallback: mlx-agent itself is leaking above budget with no large child subtree.
          acted = await this.terminateAgentFallback(tree, {
            localLive,
            pressure,
            swapUsedBytes,
            swapSpikeBytes,
            nowMs,
          });
        }
      } else {
        this.consecutiveHardBreaches = 0;
        this.consecutiveAgentBreaches = 0;
      }

      // Trigger B: Pressure tripwire (critical kernel pressure or rapid swap spike with a >= 2 GiB child).
      if (
        !acted &&
        !this.pollingStopped &&
        !this.agentLimitTriggered &&
        heaviestChild !== null &&
        heaviestChild.rssBytes >= PRESSURE_SUBTREE_MIN_BYTES &&
        (pressure === 'critical' || swapSpikeBytes >= SWAP_SPIKE_BYTES)
      ) {
        const reason = pressure === 'critical' ? 'host-pressure' : 'swap-spike';
        const killed = await this.terminateChildSubtree(tree, {
          reason,
          localLive,
          pressure,
          swapUsedBytes,
          swapSpikeBytes,
          nowMs,
        });
        if (killed && !this.pollingStopped && (reason === 'swap-spike' || swapSpikeBytes >= SWAP_SPIKE_BYTES)) {
          this.consumeSwapSpike(nowMs, swapUsedBytes);
        }
      }

      this.elevated =
        tree.totalBytes >= budget.budgetBytes * ELEVATED_RATIO ||
        pressure !== 'normal' ||
        swapSpikeBytes >= SWAP_SPIKE_BYTES / 2 ||
        this.consecutiveHardBreaches > 0 ||
        this.consecutiveAgentBreaches > 0;
    } catch {
      // Watchdog failures must never crash the Control Panel.
    }
  }

  private externalLivePids(tree: ProcessTreeSample): Set<number> {
    const excludedPids = new Set<number>([0, 1, this.selfPid, tree.rootPid]);
    for (const sub of tree.childSubtrees) {
      for (const pid of sub.pids) excludedPids.add(pid);
    }
    const pids = new Set<number>();
    for (const info of tree.allProcs) {
      if (Number.isInteger(info.pid) && info.pid > 1 && !excludedPids.has(info.pid)) {
        pids.add(info.pid);
      }
    }
    return pids;
  }

  /**
   * Filters `localLive` for dynamic budget calculation and maintains verified
   * `(pid, startTime)` identity tracking for local engines:
   * - Keeps fresh running heartbeats as-is (preserving `physFootprint` / unified-memory
   *   accounting) and records their verified `(pid, startTime)` in `knownEngines`.
   * - Drops engines that exited or whose PID was recycled since they were last seen alive.
   * - For non-fresh heartbeats (including `status === 'dead'` past 300s) whose PID is still
   *   alive in `tree.allProcs` outside Work's subtree and either matches `knownEngines` or was
   *   non-dead in `localLive`, substitutes live OS-measured `rssBytes`.
   * - Even after heartbeat cleanup removes a wedged engine from `localLive.processes`, keeps
   *   synthesizing its live OS `rssBytes` while `(pid, startTime)` stays alive in `knownEngines`.
   */
  private filterBudgetLocalLive(
    localLive: RuntimeLive | null,
    tree: ProcessTreeSample,
    nowMs: number,
    options?: {
      reusedLocalLive?: boolean;
      earlierScanAlivePids?: ReadonlySet<number>;
    },
  ): RuntimeLive | null {
    const excludedPids = new Set<number>([0, 1, this.selfPid, tree.rootPid]);
    for (const sub of tree.childSubtrees) {
      for (const pid of sub.pids) excludedPids.add(pid);
    }

    const liveProcByPid = new Map<number, ProcessInfo>();
    for (const info of tree.allProcs) {
      if (Number.isInteger(info.pid) && info.pid > 1 && !excludedPids.has(info.pid)) {
        liveProcByPid.set(info.pid, info);
      }
    }

    const prevKnownEngines = new Map(this.knownEngines);
    for (const [pid, known] of this.knownEngines) {
      const liveProc = liveProcByPid.get(pid);
      if (liveProc === undefined || liveProc.startTime !== known.startTime) {
        this.knownEngines.delete(pid);
      }
    }

    const reusedLocalLive = options?.reusedLocalLive ?? false;
    const earlierScanAlivePids = options?.earlierScanAlivePids;
    const processes: RuntimeProcessLive[] = [];
    const accountedPids = new Set<number>();

    if (localLive !== null) {
      for (const proc of localLive.processes) {
        if (!Number.isInteger(proc.pid) || proc.pid <= 1 || excludedPids.has(proc.pid)) continue;
        if (accountedPids.has(proc.pid)) continue;

        const liveProc = liveProcByPid.get(proc.pid);
        const prevKnown = prevKnownEngines.get(proc.pid);
        const seen = this.seenHeartbeats.get(proc.pid);

        if (isFreshMonotonicHeartbeat(proc, nowMs, this.heartbeatMaxAgeMs, this.seenHeartbeats)) {
          if (liveProc !== undefined) {
            if (
              prevKnown !== undefined &&
              liveProc.startTime !== prevKnown.startTime &&
              (reusedLocalLive || (Object.is(proc.startedAt, prevKnown.startedAt) && Object.is(proc.ts, prevKnown.ts)))
            ) {
              if (seen !== undefined) seen.invalidated = true;
              continue;
            }
            if (liveProc.startTime !== undefined && liveProc.startTime.length > 0) {
              this.knownEngines.set(proc.pid, {
                startTime: liveProc.startTime,
                startedAt: proc.startedAt,
                ts: proc.ts,
              });
            }
            accountedPids.add(proc.pid);
            processes.push(proc);
            continue;
          }

          if (prevKnown !== undefined || earlierScanAlivePids?.has(proc.pid)) {
            if (seen !== undefined) seen.invalidated = true;
            continue;
          }
          accountedPids.add(proc.pid);
          processes.push(proc);
          continue;
        }

        if (liveProc === undefined) continue;
        const verifiedKnown = this.knownEngines.has(proc.pid);
        if (!verifiedKnown) {
          if (seen?.invalidated) continue;
          if (proc.status === 'dead') continue;
          if (prevKnown !== undefined && liveProc.startTime !== prevKnown.startTime) {
            if (seen !== undefined) seen.invalidated = true;
            continue;
          }
        }
        accountedPids.add(proc.pid);
        processes.push({
          ...proc,
          status: 'running',
          mem: {
            ...proc.mem,
            rss: liveProc.rssBytes,
            active: 0,
            cache: 0,
            physFootprint: undefined,
          },
        });
      }
    }

    for (const [pid] of this.knownEngines) {
      if (accountedPids.has(pid)) continue;
      const liveProc = liveProcByPid.get(pid);
      if (liveProc === undefined) continue;
      accountedPids.add(pid);
      processes.push(makeSyntheticEngineProcess(pid, liveProc.rssBytes, nowMs));
    }

    if (localLive === null) {
      if (processes.length === 0) return null;
      return {
        now: nowMs,
        status: 'running',
        supervisor: null,
        processes,
      };
    }

    return { ...localLive, processes };
  }

  private computeFreshBudgetBytes(
    localLive: RuntimeLive | null,
    earlierTree: ProcessTreeSample,
    freshTree: ProcessTreeSample,
    nowMs: number,
  ): number {
    const freshLocalLive = this.filterBudgetLocalLive(localLive, freshTree, nowMs, {
      reusedLocalLive: true,
      earlierScanAlivePids: this.externalLivePids(earlierTree),
    });
    return computeAgentMemoryBudget({
      totalRamBytes: this.totalMemoryBytes(),
      localLive: freshLocalLive,
      platform: this.platform,
    }).budgetBytes;
  }

  private protectedSets(tree: ProcessTreeSample): {
    protectedPids: Set<number>;
    protectedPgids: Set<number>;
  } {
    const protectedPids = new Set<number>([0, 1, this.selfPid, this.rootPid]);
    const protectedPgids = new Set<number>([0, 1]);
    if (tree.rootPgid > 1) protectedPgids.add(tree.rootPgid);
    if (tree.selfPgid !== null && tree.selfPgid > 1) protectedPgids.add(tree.selfPgid);
    if (this.configuredMyPgid !== undefined && this.configuredMyPgid > 1) {
      protectedPgids.add(this.configuredMyPgid);
    }
    return { protectedPids, protectedPgids };
  }

  private effectiveSubtreeTotalBytes(tree: ProcessTreeSample, nowMs: number): number {
    let coolingDownBytes = 0;
    for (const sub of tree.childSubtrees) {
      const untilMs = this.victimCooldownUntil.get(sub.rootPid);
      if (untilMs !== undefined && untilMs > nowMs) {
        coolingDownBytes += sub.rssBytes;
      }
    }
    return Math.max(0, tree.totalBytes - coolingDownBytes);
  }

  private async sampleFreshProcs(shouldAbort: () => boolean): Promise<{
    freshProcs: readonly ProcessInfo[];
    freshByPid: Map<number, ProcessInfo>;
  } | null> {
    if (shouldAbort()) return null;
    let freshProcs: readonly ProcessInfo[] | null;
    try {
      freshProcs = await this.sampleAllProcs();
    } catch {
      return null;
    }
    if (shouldAbort() || freshProcs === null) return null;
    const freshByPid = new Map<number, ProcessInfo>();
    for (const proc of freshProcs) freshByPid.set(proc.pid, proc);
    return { freshProcs, freshByPid };
  }

  private verifyVictimsInProcs(
    victims: readonly ProcessMember[],
    freshProcs: readonly ProcessInfo[],
    freshByPid: ReadonlyMap<number, ProcessInfo>,
    protectedPids: ReadonlySet<number>,
    protectedPgids: ReadonlySet<number>,
  ): {
    plan: SignalSnapshot;
    protectedPgids: Set<number>;
    freshVictimRssBytes: number;
  } | null {
    const freshProtectedPgids = new Set<number>(protectedPgids);
    const freshSelf = freshByPid.get(this.selfPid);
    if (freshSelf !== undefined && freshSelf.pgid > 1) freshProtectedPgids.add(freshSelf.pgid);
    const freshRoot = freshByPid.get(this.rootPid);
    if (freshRoot !== undefined && freshRoot.pgid > 1) freshProtectedPgids.add(freshRoot.pgid);

    const verifiedSurvivors: ProcessMember[] = [];
    for (const victim of victims) {
      if (!Number.isInteger(victim.pid) || victim.pid <= 1 || protectedPids.has(victim.pid)) continue;
      const live = freshByPid.get(victim.pid);
      if (live === undefined) continue;
      if (!isMatchingSurvivor(victim, live, freshByPid, this.rootPid)) continue;
      verifiedSurvivors.push(
        live.startTime !== undefined && live.startTime.length > 0
          ? { pid: live.pid, pgid: live.pgid, startTime: live.startTime }
          : { pid: live.pid, pgid: live.pgid },
      );
    }
    if (verifiedSurvivors.length === 0) return null;

    const plan = buildSignalSnapshot(verifiedSurvivors, freshProcs, protectedPids, freshProtectedPgids);
    if (plan.safePgids.length === 0 && plan.directPids.length === 0) return null;

    let freshVictimRssBytes = 0;
    for (const pid of plan.safePids) {
      freshVictimRssBytes += freshByPid.get(pid)?.rssBytes ?? 0;
    }
    return { plan, protectedPgids: freshProtectedPgids, freshVictimRssBytes };
  }

  private signalAndEscalate(
    snapshot: SignalSnapshot,
    protectedPids: ReadonlySet<number>,
    protectedPgids: ReadonlySet<number>,
  ): void {
    if (this.disposed || (snapshot.safePgids.length === 0 && snapshot.directPids.length === 0)) return;

    for (const pgid of snapshot.safePgids) this.signalGroup(pgid, 'SIGTERM');
    for (const pid of snapshot.directPids) this.signalPid(pid, 'SIGTERM');

    if (this.disposed) return;
    const timer = setTimeout(() => {
      this.escalationTimers.delete(timer);
      void this.escalateSigkill(snapshot, protectedPids, protectedPgids);
    }, this.graceKillMs);
    timer.unref?.();
    this.escalationTimers.add(timer);
  }

  private async escalateSigkill(
    snapshot: SignalSnapshot,
    protectedPids: ReadonlySet<number>,
    protectedPgids: ReadonlySet<number>,
  ): Promise<void> {
    if (this.disposed || snapshot.victims.length === 0) return;
    const sampled = await this.sampleFreshProcs(() => this.disposed);
    if (sampled === null) return;
    const verified = this.verifyVictimsInProcs(
      snapshot.victims,
      sampled.freshProcs,
      sampled.freshByPid,
      protectedPids,
      protectedPgids,
    );
    if (verified === null) return;

    const freshPlan = verified.plan;
    const signaledGroups = new Set<number>();
    for (const pgid of freshPlan.safePgids) {
      if (this.isGroupAlive(pgid)) {
        signaledGroups.add(pgid);
        this.signalGroup(pgid, 'SIGKILL');
      }
    }
    for (const pid of freshPlan.directPids) {
      if (this.isPidAlive(pid)) this.signalPid(pid, 'SIGKILL');
    }
    for (const member of freshPlan.groupMembers) {
      if (!signaledGroups.has(member.pgid) && this.isPidAlive(member.pid)) {
        this.signalPid(member.pid, 'SIGKILL');
      }
    }
  }

  private pickFreshChildVictim(
    freshTree: ProcessTreeSample,
    freshProcs: readonly ProcessInfo[],
    freshByPid: ReadonlyMap<number, ProcessInfo>,
    protectedPids: ReadonlySet<number>,
    protectedPgids: ReadonlySet<number>,
    nowMs: number,
    minBytes: number,
  ): {
    candidate: ChildSubtree;
    verified: {
      plan: SignalSnapshot;
      protectedPgids: Set<number>;
      freshVictimRssBytes: number;
    };
  } | null {
    for (const candidate of freshTree.childSubtrees) {
      if (candidate.rssBytes < minBytes) break;
      if (candidate.members.length === 0) continue;
      const untilMs = this.victimCooldownUntil.get(candidate.rootPid);
      if (untilMs !== undefined && untilMs > nowMs) continue;
      const verified = this.verifyVictimsInProcs(
        candidate.members,
        freshProcs,
        freshByPid,
        protectedPids,
        protectedPgids,
      );
      if (verified === null || verified.freshVictimRssBytes < minBytes) continue;
      return { candidate, verified };
    }
    return null;
  }

  private commitChildSubtreeKill(
    victimRootPid: number,
    verified: {
      plan: SignalSnapshot;
      protectedPgids: Set<number>;
      freshVictimRssBytes: number;
    },
    protectedPids: ReadonlySet<number>,
    freshTree: ProcessTreeSample,
    ctx: {
      reason: 'hard-budget' | 'host-pressure' | 'swap-spike';
      budgetBytes: number;
      pressure: HostPressure;
      swapUsedBytes: number | null;
      swapSpikeBytes: number;
      nowMs: number;
    },
  ): void {
    this.victimCooldownUntil.set(victimRootPid, ctx.nowMs + this.victimCooldownMs);
    this.signalAndEscalate(verified.plan, protectedPids, verified.protectedPgids);
    this.onKill?.({
      reason: ctx.reason,
      target: 'child-subtree',
      victimRootPid,
      victimPids: verified.plan.safePids,
      victimPgids: verified.plan.safePgids,
      victimBytes: verified.freshVictimRssBytes,
      totalSubtreeBytes: freshTree.totalBytes,
      budgetBytes: ctx.budgetBytes,
      pressure: ctx.pressure,
      swapUsedBytes: ctx.swapUsedBytes,
      swapSpikeBytes: ctx.swapSpikeBytes,
    });
  }

  private async terminateChildSubtree(
    tree: ProcessTreeSample,
    ctx: {
      reason: 'hard-budget' | 'host-pressure' | 'swap-spike';
      localLive: RuntimeLive | null;
      pressure: HostPressure;
      swapUsedBytes: number | null;
      swapSpikeBytes: number;
      nowMs: number;
      requireImmediate?: boolean;
    },
  ): Promise<boolean> {
    const isAborted = () => this.pollingStopped || this.disposed || this.agentLimitTriggered;
    if (isAborted()) return false;

    if (ctx.reason === 'host-pressure') {
      const freshPressure = await this.samplePressure().catch(() => null);
      if (isAborted()) return false;
      if (freshPressure !== null && freshPressure.pressure !== null && freshPressure.pressure !== 'critical') {
        return false;
      }
    }

    const sampled = await this.sampleFreshProcs(isAborted);
    if (sampled === null) return false;

    const { freshProcs, freshByPid } = sampled;
    const rootIdentity = {
      pid: tree.rootPid,
      pgid: tree.rootPgid,
      startTime: tree.rootStartTime ?? tree.allProcs.find((p) => p.pid === tree.rootPid)?.startTime,
    };
    const freshRoot = freshByPid.get(this.rootPid);
    const rootMatched = isMatchingRoot(rootIdentity, freshRoot);
    const freshTree = rootMatched ? buildProcessTreeSample(freshProcs, this.rootPid, this.selfPid) : null;
    if (freshTree === null) {
      if (ctx.reason === 'hard-budget') {
        this.consecutiveHardBreaches = 0;
        this.consecutiveAgentBreaches = 0;
      }
      return false;
    }

    const freshBudgetBytes = this.computeFreshBudgetBytes(ctx.localLive, tree, freshTree, this.now());

    // Recompute the triggering condition and re-select the heaviest eligible child on the fresh scan before SIGTERM.
    let minBytes: number;
    if (ctx.reason === 'hard-budget') {
      const freshEffectiveTotalBytes = this.effectiveSubtreeTotalBytes(freshTree, ctx.nowMs);
      if (freshEffectiveTotalBytes <= freshBudgetBytes) {
        this.consecutiveHardBreaches = 0;
        this.consecutiveAgentBreaches = 0;
        return false;
      }
      if (freshTree.rootRssBytes <= freshBudgetBytes) {
        this.consecutiveAgentBreaches = 0;
      }
      if (ctx.requireImmediate && freshEffectiveTotalBytes <= freshBudgetBytes * HARD_IMMEDIATE_RATIO) {
        return false;
      }
      minBytes = freshTree.rootRssBytes > freshBudgetBytes ? MIN_TOOL_SUBTREE_BYTES : 1;
    } else {
      minBytes = PRESSURE_SUBTREE_MIN_BYTES;
    }

    const { protectedPids, protectedPgids } = this.protectedSets(freshTree);
    const picked = this.pickFreshChildVictim(
      freshTree,
      freshProcs,
      freshByPid,
      protectedPids,
      protectedPgids,
      ctx.nowMs,
      minBytes,
    );
    if (picked === null) {
      if (
        ctx.reason === 'hard-budget' &&
        freshTree.rootRssBytes > freshBudgetBytes &&
        this.consecutiveAgentBreaches >= HARD_BREACH_CONSECUTIVE
      ) {
        return this.commitAgentFallback(tree, freshTree, freshProcs, freshByPid, protectedPids, protectedPgids, {
          budgetBytes: freshBudgetBytes,
          pressure: ctx.pressure,
          swapUsedBytes: ctx.swapUsedBytes,
          swapSpikeBytes: ctx.swapSpikeBytes,
        });
      }
      return false;
    }

    this.commitChildSubtreeKill(picked.candidate.rootPid, picked.verified, protectedPids, freshTree, {
      reason: ctx.reason,
      budgetBytes: freshBudgetBytes,
      pressure: ctx.pressure,
      swapUsedBytes: ctx.swapUsedBytes,
      swapSpikeBytes: ctx.swapSpikeBytes,
      nowMs: ctx.nowMs,
    });
    return true;
  }

  private commitAgentFallback(
    tree: ProcessTreeSample,
    freshTree: ProcessTreeSample,
    freshProcs: readonly ProcessInfo[],
    freshByPid: ReadonlyMap<number, ProcessInfo>,
    protectedPids: ReadonlySet<number>,
    protectedPgids: ReadonlySet<number>,
    ctx: {
      budgetBytes: number;
      pressure: HostPressure;
      swapUsedBytes: number | null;
      swapSpikeBytes: number;
    },
  ): boolean {
    if (this.pollingStopped || this.disposed || this.agentLimitTriggered) return false;

    // Build descendant cleanup from the fresh tree so newly spawned children are also signaled,
    // while retaining any still-matching survivors from the earlier snapshot (e.g. reparented to PID 1).
    const allMembersByPid = new Map<number, ProcessMember>();
    for (const sub of freshTree.childSubtrees) {
      for (const member of sub.members) allMembersByPid.set(member.pid, member);
    }
    for (const sub of tree.childSubtrees) {
      for (const member of sub.members) {
        if (!allMembersByPid.has(member.pid)) allMembersByPid.set(member.pid, member);
      }
    }
    const allMembers = Array.from(allMembersByPid.values());
    const verified =
      allMembers.length > 0
        ? this.verifyVictimsInProcs(allMembers, freshProcs, freshByPid, protectedPids, protectedPgids)
        : null;
    if (this.pollingStopped || this.disposed || this.agentLimitTriggered) return false;

    this.agentLimitTriggered = true;
    this.consecutiveHardBreaches = 0;
    this.consecutiveAgentBreaches = 0;
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
    if (verified !== null) {
      this.signalAndEscalate(verified.plan, protectedPids, verified.protectedPgids);
    }
    const freshTotalBytes = freshTree.totalBytes;
    const event: MemoryGuardKillEvent = {
      reason: 'agent-budget',
      target: 'agent',
      victimRootPid: this.rootPid,
      victimPids: verified?.plan.safePids ?? [],
      victimPgids: verified?.plan.safePgids ?? [],
      victimBytes: freshTotalBytes,
      totalSubtreeBytes: freshTotalBytes,
      budgetBytes: ctx.budgetBytes,
      pressure: ctx.pressure,
      swapUsedBytes: ctx.swapUsedBytes,
      swapSpikeBytes: ctx.swapSpikeBytes,
    };
    this.onKill?.(event);
    this.onAgentLimitExceeded?.(event);
    return true;
  }

  private async terminateAgentFallback(
    tree: ProcessTreeSample,
    ctx: {
      localLive: RuntimeLive | null;
      pressure: HostPressure;
      swapUsedBytes: number | null;
      swapSpikeBytes: number;
      nowMs: number;
    },
  ): Promise<boolean> {
    const isAborted = () => this.pollingStopped || this.disposed || this.agentLimitTriggered;
    const sampled = await this.sampleFreshProcs(isAborted);
    if (sampled === null) return false;

    const { freshProcs, freshByPid } = sampled;
    const rootIdentity = {
      pid: tree.rootPid,
      pgid: tree.rootPgid,
      startTime: tree.rootStartTime ?? tree.allProcs.find((p) => p.pid === tree.rootPid)?.startTime,
    };
    const freshRoot = freshByPid.get(this.rootPid);
    if (!isMatchingRoot(rootIdentity, freshRoot)) {
      this.consecutiveHardBreaches = 0;
      this.consecutiveAgentBreaches = 0;
      return false;
    }

    const freshTree = buildProcessTreeSample(freshProcs, this.rootPid, this.selfPid);
    if (freshTree === null) {
      this.consecutiveHardBreaches = 0;
      this.consecutiveAgentBreaches = 0;
      return false;
    }

    const freshBudgetBytes = this.computeFreshBudgetBytes(ctx.localLive, tree, freshTree, this.now());
    if (freshRoot.rssBytes <= freshBudgetBytes) {
      this.consecutiveAgentBreaches = 0;
      if (this.effectiveSubtreeTotalBytes(freshTree, ctx.nowMs) <= freshBudgetBytes) {
        this.consecutiveHardBreaches = 0;
      }
      return false;
    }

    const { protectedPids, protectedPgids } = this.protectedSets(freshTree);

    // If the fresh scan reveals an eligible large child (>= 256 MiB, not in cooldown),
    // reclaim that child subtree instead of shutting down mlx-agent.
    const pickedChild = this.pickFreshChildVictim(
      freshTree,
      freshProcs,
      freshByPid,
      protectedPids,
      protectedPgids,
      ctx.nowMs,
      MIN_TOOL_SUBTREE_BYTES,
    );
    if (pickedChild !== null) {
      if (isAborted()) return false;
      this.consecutiveHardBreaches = 0;
      this.consecutiveAgentBreaches = 0;
      if (!this.pollingStopped && ctx.swapSpikeBytes >= SWAP_SPIKE_BYTES) {
        this.consumeSwapSpike(ctx.nowMs, ctx.swapUsedBytes);
      }
      this.commitChildSubtreeKill(pickedChild.candidate.rootPid, pickedChild.verified, protectedPids, freshTree, {
        reason: 'hard-budget',
        budgetBytes: freshBudgetBytes,
        pressure: ctx.pressure,
        swapUsedBytes: ctx.swapUsedBytes,
        swapSpikeBytes: ctx.swapSpikeBytes,
        nowMs: ctx.nowMs,
      });
      return true;
    }

    return this.commitAgentFallback(tree, freshTree, freshProcs, freshByPid, protectedPids, protectedPgids, {
      budgetBytes: freshBudgetBytes,
      pressure: ctx.pressure,
      swapUsedBytes: ctx.swapUsedBytes,
      swapSpikeBytes: ctx.swapSpikeBytes,
    });
  }
}
