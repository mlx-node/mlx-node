import { totalmem } from 'node:os';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ACTIVE_POLL_MS,
  AgentMemoryGuard,
  buildProcessTreeSample,
  ELEVATED_POLL_MS,
  GRACE_KILL_MS,
  HEARTBEAT_MAX_AGE_MS,
  IDLE_POLL_MS,
  parseDarwinSysctl,
  parsePsOutput,
  SWAP_WINDOW_MS,
  type AgentMemoryGuardOptions,
  type HostPressureSample,
  type MemoryGuardKillEvent,
  type ProcessInfo,
  type ProcessTreeSample,
} from '../src/chat/agent/memory-guard.js';
import {
  APP_RESERVE_BYTES,
  COLD_START_ENGINE_THRESHOLD_BYTES,
  COLD_START_MAX_OLD_SPACE_MB,
  computeAgentMemoryBudget,
  GIB,
  liveEngineBytes,
  MIB,
  MIN_CHILD_BUDGET_BYTES,
  MIN_NODE_OLD_SPACE_MB,
  nodeMaxOldSpaceMb,
  OS_WIRED_MAX_BYTES,
  OS_WIRED_MIN_BYTES,
  osWiredReserveBytes,
} from '../src/chat/agent/memory-limit.js';
import type { RuntimeLive, RuntimeLiveGovernor, RuntimeProcessLive } from '../src/live.js';
import { fakeHost } from './helpers/chat-fake.js';

function makeProc(
  overrides: Omit<Partial<RuntimeProcessLive>, 'mem'> & {
    mem?: Partial<RuntimeProcessLive['mem']>;
  } = {},
): RuntimeProcessLive {
  const { mem, ...rest } = overrides;
  return {
    pid: 9001,
    startedAt: 1_000,
    ts: 2_000,
    intervalMs: 1_000,
    host: 'desktop',
    version: '0.0.32',
    port: 8765,
    formFactor: 'laptop',
    persistPagedCache: true,
    coldCapture: null,
    health: 'ok',
    mem: {
      active: 0,
      peak: 0,
      cache: 0,
      wiredLimit: 0,
      rss: 0,
      ...mem,
    },
    governor: null,
    work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
    rates: { windowMs: 10_000, outputTps: null, prefillTps: null },
    loading: [],
    counters: { ok: 0, error: 0, cancelled: 0, outputTokens: 0, loads: 0, rejected: 0 },
    models: [],
    turns: [],
    status: 'running',
    ageMs: 100,
    ...rest,
  };
}

function makeLive(processes: RuntimeProcessLive[]): RuntimeLive {
  return {
    now: 2_100,
    status: processes.some((p) => p.status === 'running') ? 'running' : 'stopped',
    supervisor: null,
    processes,
  };
}

function makeGovernor(overrides: Partial<RuntimeLiveGovernor> = {}): RuntimeLiveGovernor {
  return {
    pressure: 'normal',
    hostPressure: 'normal',
    growthAllowed: true,
    hostSpareBytes: 10 * GIB,
    hostSpareReserveBytes: 4 * GIB,
    hostHeadroomBytes: 6 * GIB,
    publicationsRefused: 0,
    diskStatePublications: 0,
    deniedReservations: 0,
    metalOutOfMemory: 0,
    ...overrides,
  };
}

function treeOf(processes: ProcessInfo[], rootPid = 100, selfPid = 10): ProcessTreeSample {
  const tree = buildProcessTreeSample(processes, rootPid, selfPid);
  if (tree === null) throw new Error('expected non-null ProcessTreeSample');
  return tree;
}

afterEach(() => {
  vi.useRealTimers();
});

describe('computeAgentMemoryBudget', () => {
  it('computes budgets across 32 GiB, 64 GiB, and 128 GiB hosts for unloaded and loaded engines', () => {
    // 32 GiB: osWired clamps to 4 GiB floor, appReserve = 2 GiB -> 26 GiB ceiling.
    expect(osWiredReserveBytes(32 * GIB)).toBe(OS_WIRED_MIN_BYTES);
    const unloaded32 = computeAgentMemoryBudget({ totalRamBytes: 32 * GIB, localLive: null });
    expect(unloaded32).toEqual({
      totalRamBytes: 32 * GIB,
      liveEngineBytes: 0,
      appReserveBytes: APP_RESERVE_BYTES,
      osWiredReserveBytes: 4 * GIB,
      budgetBytes: 26 * GIB,
      nodeMaxOldSpaceMb: Math.floor((26 * GIB * 0.75) / MIB),
    });

    const loaded32 = computeAgentMemoryBudget({
      totalRamBytes: 32 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 20 * GIB, rss: 18 * GIB } })]),
    });
    expect(loaded32.liveEngineBytes).toBe(20 * GIB);
    expect(loaded32.budgetBytes).toBe(6 * GIB);
    expect(loaded32.nodeMaxOldSpaceMb).toBe(Math.floor((6 * GIB * 0.75) / MIB));

    // Heavy load pushes rawAvailable below floor -> clamps to MIN_CHILD_BUDGET_BYTES (2 GiB).
    const heavy32 = computeAgentMemoryBudget({
      totalRamBytes: 32 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 28 * GIB } })]),
    });
    expect(heavy32.budgetBytes).toBe(MIN_CHILD_BUDGET_BYTES);
    expect(heavy32.nodeMaxOldSpaceMb).toBe(1536);

    // 64 GiB: osWired = round(6.4 GiB), appReserve = 2 GiB -> 55.6 GiB ceiling.
    const wired64 = Math.round(64 * GIB * 0.1);
    expect(osWiredReserveBytes(64 * GIB)).toBe(wired64);
    const unloaded64 = computeAgentMemoryBudget({ totalRamBytes: 64 * GIB, localLive: null });
    expect(unloaded64.budgetBytes).toBe(64 * GIB - APP_RESERVE_BYTES - wired64);
    expect(unloaded64.nodeMaxOldSpaceMb).toBe(COLD_START_MAX_OLD_SPACE_MB);
    const loaded64 = computeAgentMemoryBudget({
      totalRamBytes: 64 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 40 * GIB } })]),
    });
    expect(loaded64.budgetBytes).toBe(64 * GIB - 40 * GIB - APP_RESERVE_BYTES - wired64);
    expect(loaded64.nodeMaxOldSpaceMb).toBe(Math.floor((loaded64.budgetBytes * 0.75) / MIB));

    // 128 GiB: osWired clamps to 10 GiB ceiling, appReserve = 2 GiB -> 116 GiB ceiling.
    // Unloaded live guard budget stays uncapped (116 GiB), while cold-start NODE_OPTIONS caps at 32 GiB.
    expect(osWiredReserveBytes(128 * GIB)).toBe(OS_WIRED_MAX_BYTES);
    const unloaded128 = computeAgentMemoryBudget({ totalRamBytes: 128 * GIB, localLive: null });
    expect(unloaded128.budgetBytes).toBe(116 * GIB);
    expect(unloaded128.nodeMaxOldSpaceMb).toBe(COLD_START_MAX_OLD_SPACE_MB);

    const loaded128 = computeAgentMemoryBudget({
      totalRamBytes: 128 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 60 * GIB } })]),
    });
    expect(loaded128.budgetBytes).toBe(56 * GIB);
    expect(loaded128.nodeMaxOldSpaceMb).toBe(Math.floor((56 * GIB * 0.75) / MIB));
  });

  it('caps cold-start unloaded nodeMaxOldSpaceMb at 32 GiB without capping dynamic budgetBytes', () => {
    expect(COLD_START_MAX_OLD_SPACE_MB).toBe(32 * 1024);
    expect(COLD_START_ENGINE_THRESHOLD_BYTES).toBe(1 * GIB);

    // 128 GiB with no running engine (liveEngineBytes = 0): budgetBytes stays 116 GiB, NODE_OPTIONS caps at 32768 MiB.
    const noEngine128 = computeAgentMemoryBudget({ totalRamBytes: 128 * GIB, localLive: null });
    expect(noEngine128.liveEngineBytes).toBe(0);
    expect(noEngine128.budgetBytes).toBe(116 * GIB);
    expect(noEngine128.nodeMaxOldSpaceMb).toBe(32_768);

    // 128 GiB with idle pre-load engine (< 1 GiB resident, e.g. 157 MiB before model load): still cold-start capped.
    const idleEngine128 = computeAgentMemoryBudget({
      totalRamBytes: 128 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 157 * MIB } })]),
    });
    expect(idleEngine128.liveEngineBytes).toBe(157 * MIB);
    expect(idleEngine128.budgetBytes).toBe(116 * GIB - 157 * MIB);
    expect(idleEngine128.nodeMaxOldSpaceMb).toBe(32_768);

    // Boundary: 1 GiB - 1 is capped, 1 GiB is treated as resident and uncapped.
    const justBelow = computeAgentMemoryBudget({
      totalRamBytes: 128 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 1 * GIB - 1 } })]),
    });
    expect(justBelow.nodeMaxOldSpaceMb).toBe(32_768);
    const atThreshold = computeAgentMemoryBudget({
      totalRamBytes: 128 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 1 * GIB } })]),
    });
    expect(atThreshold.budgetBytes).toBe(115 * GIB);
    expect(atThreshold.nodeMaxOldSpaceMb).toBe(Math.floor((115 * GIB * 0.75) / MIB));

    // 128 GiB with 60 GiB loaded engine: 128 - 60 - 10 (wired) - 2 (app) = 56 GiB -> 75% = 43008 MiB (uncapped).
    const loaded60 = computeAgentMemoryBudget({
      totalRamBytes: 128 * GIB,
      localLive: makeLive([makeProc({ mem: { physFootprint: 60 * GIB } })]),
    });
    expect(loaded60.budgetBytes).toBe(56 * GIB);
    expect(loaded60.nodeMaxOldSpaceMb).toBe(43_008);

    // 32 GiB unloaded: 75% of 26 GiB = 19968 MiB (< 32768), unchanged.
    const unloaded32 = computeAgentMemoryBudget({ totalRamBytes: 32 * GIB, localLive: null });
    expect(unloaded32.budgetBytes).toBe(26 * GIB);
    expect(unloaded32.nodeMaxOldSpaceMb).toBe(19_968);
    expect(unloaded32.nodeMaxOldSpaceMb).toBeLessThan(COLD_START_MAX_OLD_SPACE_MB);
  });

  it('falls back to max(rss, active + cache) on darwin without physFootprint and ignores dead processes', () => {
    const live = makeLive([
      // Older engine without physFootprint where Metal active + cache > rss.
      makeProc({ pid: 1, status: 'running', mem: { active: 14 * GIB, cache: 4 * GIB, rss: 6 * GIB } }),
      // Unresponsive engine is still alive and holding RAM (uses rss when rss > active + cache).
      makeProc({ pid: 2, status: 'unresponsive', mem: { active: 2 * GIB, cache: 1 * GIB, rss: 5 * GIB } }),
      // Dead engine is excluded even with large physFootprint.
      makeProc({ pid: 3, status: 'dead', mem: { physFootprint: 50 * GIB, rss: 50 * GIB } }),
    ]);
    expect(liveEngineBytes(live, 'darwin')).toBe(18 * GIB + 5 * GIB);
    expect(liveEngineBytes(live, 'linux')).toBe(6 * GIB + 5 * GIB);
  });

  it('uses rss only (not discrete GPU active/cache VRAM) on non-darwin hosts without physFootprint', () => {
    const discreteGpuLive = makeLive([makeProc({ mem: { rss: 1 * GIB, active: 24 * GIB, cache: 0 } })]);

    // 32 GiB Linux host: 4 GiB OS + 2 GiB app + 1 GiB engine RSS -> 25 GiB budget (NOT 2 GiB!).
    const linuxBudget = computeAgentMemoryBudget({
      totalRamBytes: 32 * GIB,
      localLive: discreteGpuLive,
      platform: 'linux',
    });
    expect(linuxBudget.liveEngineBytes).toBe(1 * GIB);
    expect(linuxBudget.budgetBytes).toBe(25 * GIB);
    expect(linuxBudget.nodeMaxOldSpaceMb).toBe(Math.floor((25 * GIB * 0.75) / MIB));

    // Windows behaves identically for discrete GPU VRAM.
    const winBudget = computeAgentMemoryBudget({
      totalRamBytes: 32 * GIB,
      localLive: discreteGpuLive,
      platform: 'win32',
    });
    expect(winBudget.liveEngineBytes).toBe(1 * GIB);
    expect(winBudget.budgetBytes).toBe(25 * GIB);

    // Darwin unified memory still accounts for active + cache when physFootprint is absent.
    const darwinBudget = computeAgentMemoryBudget({
      totalRamBytes: 32 * GIB,
      localLive: discreteGpuLive,
      platform: 'darwin',
    });
    expect(darwinBudget.liveEngineBytes).toBe(24 * GIB);
    expect(darwinBudget.budgetBytes).toBe(MIN_CHILD_BUDGET_BYTES);
  });

  it('scales safely on tiny hosts (< 8 GiB and <= 2 GiB) without negative budgets', () => {
    const host4g = computeAgentMemoryBudget({ totalRamBytes: 4 * GIB, localLive: null });
    expect(host4g.osWiredReserveBytes).toBe(1 * GIB);
    expect(host4g.appReserveBytes).toBe(1 * GIB);
    expect(host4g.budgetBytes).toBe(2 * GIB);
    expect(host4g.nodeMaxOldSpaceMb).toBe(1536);

    const host2g = computeAgentMemoryBudget({ totalRamBytes: 2 * GIB, localLive: null });
    expect(host2g.budgetBytes).toBe(1 * GIB);
    expect(host2g.nodeMaxOldSpaceMb).toBe(MIN_NODE_OLD_SPACE_MB);

    const host1g = computeAgentMemoryBudget({ totalRamBytes: 1 * GIB, localLive: null });
    expect(host1g.budgetBytes).toBe(512 * MIB);
    expect(host1g.nodeMaxOldSpaceMb).toBe(MIN_NODE_OLD_SPACE_MB);
    expect(nodeMaxOldSpaceMb(0)).toBe(MIN_NODE_OLD_SPACE_MB);
  });
});

describe('ps and sysctl parsers', () => {
  it('parses ps output into process records and partitions direct-child subtrees sorted by RSS', () => {
    const stdout = [
      '  PID  PPID  PGID    RSS',
      '    1     0     1  10240',
      '   10     1    10  51200',
      '  100    10    10  40960',
      '  200   100   200  10240',
      '  201   200   200 2097152',
      '  202   201   202 1048576',
      '  300   100   300  65536',
      '  bad   line  here  123',
      '',
    ].join('\n');
    const parsed = parsePsOutput(stdout);
    expect(parsed).toHaveLength(7);

    const tree = buildProcessTreeSample(parsed, 100, 10);
    expect(tree).not.toBeNull();
    expect(tree!.rootPid).toBe(100);
    expect(tree!.rootPgid).toBe(10);
    expect(tree!.selfPgid).toBe(10);
    expect(tree!.rootRssBytes).toBe(40960 * 1024);
    expect(tree!.childSubtrees.map((s) => s.rootPid)).toEqual([200, 300]);
    expect(tree!.childSubtrees[0]).toEqual({
      rootPid: 200,
      rootPgid: 200,
      pids: [200, 201, 202],
      pgids: [200, 202],
      members: [
        { pid: 200, pgid: 200 },
        { pid: 201, pgid: 200 },
        { pid: 202, pgid: 202 },
      ],
      rssBytes: (10240 + 2097152 + 1048576) * 1024,
    });
    expect(tree!.totalBytes).toBe((40960 + 10240 + 2097152 + 1048576 + 65536) * 1024);
    expect(tree!.allProcs).toHaveLength(7);
  });

  it('parses ps -axo pid=,ppid=,pgid=,rss=,lstart= output including multi-token startTime', () => {
    const stdout = [
      '    1     0     1  37888 Thu Dec  3 10:24:36 2026    ',
      '   10     1    10  51200 Thu Dec 10 10:45:50 2026',
      '  100    10    10  40960 Thu Dec 10 11:00:01 2026',
      '  200   100   200 102400 Thu Dec 10 11:45:01 2026',
      '  999     1   200  16384 Thu Dec 10 09:00:00 2026',
      '  bad   line  here  123  Thu Dec 10 11:45:01 2026',
      '',
    ].join('\n');
    const parsed = parsePsOutput(stdout);
    expect(parsed).toEqual([
      { pid: 1, ppid: 0, pgid: 1, rssBytes: 37888 * 1024, startTime: 'Thu Dec 3 10:24:36 2026' },
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 51200 * 1024, startTime: 'Thu Dec 10 10:45:50 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 40960 * 1024, startTime: 'Thu Dec 10 11:00:01 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 102400 * 1024, startTime: 'Thu Dec 10 11:45:01 2026' },
      { pid: 999, ppid: 1, pgid: 200, rssBytes: 16384 * 1024, startTime: 'Thu Dec 10 09:00:00 2026' },
    ]);
    const tree = buildProcessTreeSample(parsed, 100, 10);
    expect(tree).not.toBeNull();
    expect(tree!.childSubtrees[0]?.members).toEqual([{ pid: 200, pgid: 200, startTime: 'Thu Dec 10 11:45:01 2026' }]);
    expect(tree!.allProcs).toHaveLength(5);
  });

  it('handles missing rootPid and cyclic ppid safely without looping', () => {
    const procs: ProcessInfo[] = [
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 10 * MIB },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 20 * MIB },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 30 * MIB },
      { pid: 200, ppid: 201, pgid: 200, rssBytes: 20 * MIB },
    ];
    expect(buildProcessTreeSample(procs, 999, 10)).toBeNull();
    const tree = buildProcessTreeSample(procs, 100, 10);
    expect(tree?.childSubtrees[0]?.pids).toEqual([200, 201]);
  });

  it('parses macOS sysctl VM pressure levels and swap usage across units', () => {
    expect(parseDarwinSysctl('1\ntotal = 0.00M  used = 0.00M  free = 0.00M  (encrypted)\n')).toEqual({
      pressure: 'normal',
      swapUsedBytes: 0,
    });
    expect(parseDarwinSysctl('2\ntotal = 8192.00M  used = 5120.50M  free = 3071.50M  (encrypted)\n')).toEqual({
      pressure: 'warning',
      swapUsedBytes: Math.round(5120.5 * MIB),
    });
    expect(parseDarwinSysctl('4\ntotal = 16.00G  used = 12.25G  free = 3.75G  (encrypted)\n')).toEqual({
      pressure: 'critical',
      swapUsedBytes: Math.round(12.25 * GIB),
    });
    expect(parseDarwinSysctl('8\ntotal = 2048.00K  used = 512.00K  free = 1536.00K\n')).toEqual({
      pressure: 'critical',
      swapUsedBytes: 512 * 1024,
    });
    expect(parseDarwinSysctl('not-a-number\ngarbage\n')).toEqual({
      pressure: null,
      swapUsedBytes: null,
    });
  });
});

describe('AgentMemoryGuard', () => {
  function setupGuard(
    overrides: Partial<AgentMemoryGuardOptions> & {
      totalRamBytes?: number;
      tree?: () => ProcessTreeSample | null;
      pressure?: () => HostPressureSample | null;
      live?: () => RuntimeLive | null;
    } = {},
  ) {
    const pidSignals: Array<{ pid: number; signal: NodeJS.Signals }> = [];
    const groupSignals: Array<{ pgid: number; signal: NodeJS.Signals }> = [];
    const kills: MemoryGuardKillEvent[] = [];
    const agentExceeded: MemoryGuardKillEvent[] = [];
    let currentTime = 100_000;
    const alivePids = new Set<number>();
    const aliveGroups = new Set<number>();

    const { totalRamBytes = 32 * GIB, tree, pressure, live, ...rest } = overrides;
    const samplePressureSpy = vi.fn(async () => pressure?.() ?? null);
    const guard = new AgentMemoryGuard({
      rootPid: 100,
      selfPid: 10,
      totalMemoryBytes: () => totalRamBytes,
      readLocalLive: async () => live?.() ?? null,
      ...(rest.sampleAllProcs === undefined ? { sampleTree: async () => tree?.() ?? null } : {}),
      samplePressure: samplePressureSpy,
      signalPid: (pid, signal) => pidSignals.push({ pid, signal }),
      signalGroup: (pgid, signal) => groupSignals.push({ pgid, signal }),
      isPidAlive: (pid) => alivePids.has(pid),
      isGroupAlive: (pgid) => aliveGroups.has(pgid),
      now: () => currentTime,
      onKill: (event) => kills.push(event),
      onAgentLimitExceeded: (event) => agentExceeded.push(event),
      ...rest,
    });
    return {
      guard,
      pidSignals,
      groupSignals,
      kills,
      agentExceeded,
      samplePressureSpy,
      alivePids,
      aliveGroups,
      advanceTime: (ms: number) => {
        currentTime += ms;
      },
    };
  }

  it('Trigger A: mild hard breach requires 2 consecutive ticks, while >1.15x kills immediately and preserves mlx-agent + sibling tools', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 18 GiB engine -> 8 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 18 * GIB } })]);
    let currentTree: ProcessTreeSample = treeOf([
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
      // Heaviest runaway tool subtree (8.5 GiB -> total 8.7 GiB = 1.0875x budget: mild breach).
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 500 * MIB },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 8 * GIB },
      // Innocent sibling MCP server (100 MiB).
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 100 * MIB },
    ]);

    const h = setupGuard({ live: () => live, tree: () => currentTree });
    h.aliveGroups.add(200);

    // Tick 1 (1.0875x): no kill yet.
    await h.guard.tick();
    expect(h.groupSignals).toEqual([]);
    expect(h.kills).toHaveLength(0);

    // Dip below budget resets the consecutive counter.
    currentTree = treeOf([
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 1 * GIB },
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 100 * MIB },
    ]);
    await h.guard.tick();
    expect(h.groupSignals).toEqual([]);

    // 2 consecutive mild breach ticks -> kills ONLY child subtree 200, NOT 300 and NOT mlx-agent (100).
    currentTree = treeOf([
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 500 * MIB },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 8 * GIB },
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 100 * MIB },
    ]);
    await h.guard.tick();
    expect(h.groupSignals).toEqual([]);
    await h.guard.tick();
    expect(h.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(h.pidSignals).toEqual([]);
    expect(h.agentExceeded).toEqual([]);
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      victimPids: [200, 201],
      victimPgids: [200],
    });

    // While victim 200 is in cooldown, a follow-up tick does NOT spam signals or touch sibling 300.
    await h.guard.tick();
    expect(h.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);

    // After GRACE_KILL_MS, still-alive group 200 receives SIGKILL.
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(h.groupSignals).toEqual([
      { pgid: 200, signal: 'SIGTERM' },
      { pgid: 200, signal: 'SIGKILL' },
    ]);

    // Severe breach (>1.15x = >9.2 GiB) kills a new runaway child IMMEDIATELY on tick 1.
    const hImmediate = setupGuard({
      live: () => live,
      tree: () =>
        treeOf([
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
          { pid: 400, ppid: 100, pgid: 400, rssBytes: 10 * GIB },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 100 * MIB },
        ]),
    });
    await hImmediate.guard.tick();
    expect(hImmediate.groupSignals).toEqual([{ pgid: 400, signal: 'SIGTERM' }]);
    expect(hImmediate.agentExceeded).toEqual([]);
    h.guard.stop();
    hImmediate.guard.stop();
  });

  it('Trigger B: kills heaviest >= 2 GiB child on critical Darwin sysctl pressure (even with governor=null) and on >= 4 GiB swap spike', async () => {
    vi.useFakeTimers();
    // 128 GiB host, no governor (e.g. Qwen4-35B), 116 GiB budget -> far below hard budget.
    let currentPressure: HostPressureSample = { pressure: 'normal', swapUsedBytes: 2 * GIB };
    let childBytes = 1 * GIB;
    const makeTree = () =>
      treeOf([
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
        { pid: 500, ppid: 100, pgid: 500, rssBytes: childBytes },
      ]);

    const h = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      tree: makeTree,
      pressure: () => currentPressure,
    });

    // Small child (< 2 GiB and < 50% budget): sysctl probe is skipped.
    await h.guard.tick();
    expect(h.samplePressureSpy).toHaveBeenCalledTimes(0);

    // Child reaches 2 GiB while pressure is normal: sysctl runs and records baseline swap = 2 GiB.
    childBytes = 2 * GIB;
    await h.guard.tick();
    expect(h.samplePressureSpy).toHaveBeenCalledTimes(1);
    expect(h.kills).toHaveLength(0);

    // Rolling minimum lowers baseline to 1 GiB while pressure stays normal.
    currentPressure = { pressure: 'normal', swapUsedBytes: 1 * GIB };
    await h.guard.tick();
    expect(h.kills).toHaveLength(0);

    // Swap spikes by 4 GiB (1 GiB -> 5 GiB) while pressure is only 'warning' -> Trigger B fires swap-spike.
    currentPressure = { pressure: 'warning', swapUsedBytes: 5 * GIB };
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'swap-spike',
      target: 'child-subtree',
      victimRootPid: 500,
      swapSpikeBytes: 4 * GIB,
    });
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);
    expect(h.agentExceeded).toEqual([]);

    // Critical pressure from sysctl fires immediately when a >= 2 GiB child exists, even with 0 swap.
    const hCrit = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => makeLive([makeProc({ governor: null, mem: { physFootprint: 35 * GIB } })]),
      tree: () =>
        treeOf([
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
          { pid: 600, ppid: 100, pgid: 600, rssBytes: 3 * GIB },
        ]),
      pressure: () => ({ pressure: 'critical', swapUsedBytes: 0 }),
    });
    await hCrit.guard.tick();
    expect(hCrit.kills).toHaveLength(1);
    expect(hCrit.kills[0]?.reason).toBe('host-pressure');
    expect(hCrit.groupSignals).toEqual([{ pgid: 600, signal: 'SIGTERM' }]);
    expect(hCrit.agentExceeded).toEqual([]);

    // Critical pressure from localLive governor alone (without sysctl, e.g. Linux) also fires Trigger B.
    const hGov = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => makeLive([makeProc({ governor: makeGovernor({ hostPressure: 'critical' }) })]),
      tree: () =>
        treeOf([
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
          { pid: 700, ppid: 100, pgid: 700, rssBytes: 2 * GIB },
        ]),
      pressure: () => null,
    });
    await hGov.guard.tick();
    expect(hGov.kills).toHaveLength(1);
    expect(hGov.kills[0]?.reason).toBe('host-pressure');

    h.guard.stop();
    hCrit.guard.stop();
    hGov.guard.stop();
  });

  it('never signals myPgid/rootPgid as a process group and snapshots setsid() grandchildren before signaling', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    const tree = treeOf([
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
      // Direct child shares myPgid/rootPgid (10) -> must ONLY get individual killPid, NEVER killGroup(10)!
      { pid: 200, ppid: 100, pgid: 10, rssBytes: 1 * GIB },
      // Grandchild called setsid() into pgid 201 -> gets killGroup(201)!
      { pid: 201, ppid: 200, pgid: 201, rssBytes: 3 * GIB },
    ]);

    const h = setupGuard({
      live: () => live,
      tree: () => tree,
      myPgid: 10,
    });
    h.alivePids.add(200);
    h.aliveGroups.add(201);

    await h.guard.tick();
    expect(h.groupSignals).toEqual([{ pgid: 201, signal: 'SIGTERM' }]);
    expect(h.pidSignals).toEqual([{ pid: 200, signal: 'SIGTERM' }]);
    expect(h.groupSignals.some((s) => s.pgid === 10)).toBe(false);
    expect(h.pidSignals.some((s) => s.pid === 10 || s.pid === 100)).toBe(false);

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(h.groupSignals).toEqual([
      { pgid: 201, signal: 'SIGTERM' },
      { pgid: 201, signal: 'SIGKILL' },
    ]);
    expect(h.pidSignals).toEqual([
      { pid: 200, signal: 'SIGTERM' },
      { pid: 200, signal: 'SIGKILL' },
    ]);
    h.guard.stop();
  });

  it('falls back to killing descendants + invoking onAgentLimitExceeded when mlx-agent itself leaks above budget for 2 ticks', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    const tree = treeOf([
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
      // mlx-agent itself leaked 4 GiB (> 1.15x budget), with only a tiny 50 MiB MCP child (< 256 MiB).
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB },
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 50 * MIB },
    ]);

    const h = setupGuard({ live: () => live, tree: () => tree });

    // Tick 1: does NOT immediately tear down mlx-agent on a single sample.
    await h.guard.tick();
    expect(h.agentExceeded).toHaveLength(0);
    expect(h.groupSignals).toEqual([]);

    // Tick 2: 2 consecutive ticks over budget -> snapshots/kills descendants and invokes onAgentLimitExceeded.
    await h.guard.tick();
    expect(h.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);
    expect(h.agentExceeded).toHaveLength(1);
    expect(h.agentExceeded[0]).toMatchObject({
      reason: 'agent-budget',
      target: 'agent',
      victimRootPid: 100,
      victimPids: [300],
      victimPgids: [300],
    });

    // Subsequent ticks after trigger are no-ops.
    await h.guard.tick();
    expect(h.agentExceeded).toHaveLength(1);
    h.guard.stop();
  });

  it('stop() stops polling while preserving in-flight SIGKILL escalations, whereas dispose() cancels them', async () => {
    vi.useFakeTimers();
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    const baseProcs: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 5 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
    ];

    // dispose() cancels pending SIGKILL escalation before GRACE_KILL_MS elapses.
    const hDispose = setupGuard({ live: () => live, sampleAllProcs: async () => baseProcs });
    hDispose.aliveGroups.add(200);
    await hDispose.guard.tick();
    expect(hDispose.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    hDispose.guard.dispose();
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 5);
    expect(hDispose.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);

    // An in-flight async sampleTree that resolves AFTER stop() must never start a new kill.
    let resolveTree: ((sample: ProcessTreeSample | null) => void) | null = null;
    const hRace = setupGuard({
      live: () => live,
      sampleTree: () =>
        new Promise<ProcessTreeSample | null>((resolve) => {
          resolveTree = resolve;
        }),
    });
    const inFlight = hRace.guard.tick();
    hRace.guard.stop();
    resolveTree!(treeOf(baseProcs));
    await inFlight;
    expect(hRace.groupSignals).toEqual([]);
    expect(hRace.kills).toEqual([]);
  });

  it('never calls signalGroup when a victim PGID is shared with a sibling tool or external process', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    // Case 1: Victim subtree (200, 201) shares PGID 200 with innocent sibling tool (300).
    const sharedWithSibling: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 1 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 3 * GIB, startTime: 'Thu Dec 10 10:02:01 2026' },
      { pid: 300, ppid: 100, pgid: 200, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:30 2026' },
    ];
    const hSibling = setupGuard({ live: () => live, sampleAllProcs: async () => sharedWithSibling });
    hSibling.alivePids.add(200);
    hSibling.alivePids.add(201);
    hSibling.aliveGroups.add(200);

    await hSibling.guard.tick();
    expect(hSibling.groupSignals).toEqual([]);
    expect(hSibling.pidSignals).toEqual([
      { pid: 200, signal: 'SIGTERM' },
      { pid: 201, signal: 'SIGTERM' },
    ]);
    expect(hSibling.kills[0]?.victimPgids).toEqual([]);
    expect(hSibling.kills[0]?.victimPids).toEqual([200, 201]);

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hSibling.groupSignals).toEqual([]);
    expect(hSibling.pidSignals).toEqual([
      { pid: 200, signal: 'SIGTERM' },
      { pid: 201, signal: 'SIGTERM' },
      { pid: 200, signal: 'SIGKILL' },
      { pid: 201, signal: 'SIGKILL' },
    ]);
    expect(hSibling.pidSignals.some((s) => s.pid === 300)).toBe(false);
    hSibling.guard.dispose();

    // Case 2: Victim subtree (200) shares PGID 500 with an external process (999) outside the Work tree.
    const sharedWithExternal: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 500, rssBytes: 4 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
      { pid: 999, ppid: 1, pgid: 500, rssBytes: 50 * MIB, startTime: 'Thu Dec 10 09:00:00 2026' },
    ];
    const hExternal = setupGuard({ live: () => live, sampleAllProcs: async () => sharedWithExternal });
    hExternal.alivePids.add(200);
    hExternal.aliveGroups.add(500);

    await hExternal.guard.tick();
    expect(hExternal.groupSignals).toEqual([]);
    expect(hExternal.pidSignals).toEqual([{ pid: 200, signal: 'SIGTERM' }]);

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hExternal.groupSignals).toEqual([]);
    expect(hExternal.pidSignals).toEqual([
      { pid: 200, signal: 'SIGTERM' },
      { pid: 200, signal: 'SIGKILL' },
    ]);
    expect(hExternal.pidSignals.some((s) => s.pid === 999)).toBe(false);
    hExternal.guard.dispose();
  });

  it('re-verifies (pid, startTime) and PGID exclusivity before SIGKILL to prevent killing recycled PIDs/PGIDs', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    // Case 1: Victim 200 exits after SIGTERM and PID 200 is recycled with a different startTime.
    let procs: ProcessInfo[] | null = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 4 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
    ];
    const hRecycled = setupGuard({ live: () => live, sampleAllProcs: async () => procs });
    hRecycled.alivePids.add(200);
    hRecycled.aliveGroups.add(200);

    await hRecycled.guard.tick();
    expect(hRecycled.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);

    // During the 1000ms grace period, PID 200 is recycled by an unrelated process with a newer startTime.
    procs = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 1, pgid: 200, rssBytes: 50 * MIB, startTime: 'Thu Dec 10 10:02:05 2026' },
    ];
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hRecycled.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(hRecycled.pidSignals).toEqual([]);
    hRecycled.guard.dispose();

    // Case 2: Victim 200 survives with matching startTime, but a foreign process 999 joins PGID 200
    // (and recycled PID 201 has a new startTime) -> must NOT signalGroup(200), ONLY signalPid(200).
    let procsForeign: ProcessInfo[] | null = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 2 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 2 * GIB, startTime: 'Thu Dec 10 10:02:01 2026' },
    ];
    const hForeign = setupGuard({ live: () => live, sampleAllProcs: async () => procsForeign });
    hForeign.alivePids.add(200);
    hForeign.alivePids.add(201);
    hForeign.aliveGroups.add(200);

    await hForeign.guard.tick();
    expect(hForeign.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);

    procsForeign = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 2 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
      // Recycled PID 201 with new startTime + unrelated foreign process 999 in PGID 200.
      { pid: 201, ppid: 1, pgid: 200, rssBytes: 10 * MIB, startTime: 'Thu Dec 10 10:02:05 2026' },
      { pid: 999, ppid: 1, pgid: 200, rssBytes: 20 * MIB, startTime: 'Thu Dec 10 10:02:06 2026' },
    ];
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hForeign.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(hForeign.pidSignals).toEqual([{ pid: 200, signal: 'SIGKILL' }]);
    hForeign.guard.dispose();

    // Case 3: Re-sampling fails (returns null) -> fails safe with zero SIGKILLs.
    let procsFail: ProcessInfo[] | null = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 4 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
    ];
    const hFail = setupGuard({ live: () => live, sampleAllProcs: async () => procsFail });
    hFail.alivePids.add(200);
    hFail.aliveGroups.add(200);
    await hFail.guard.tick();
    expect(hFail.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    procsFail = null;
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hFail.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(hFail.pidSignals).toEqual([]);
    hFail.guard.dispose();
  });

  it('delivers identity-verified SIGKILL to surviving descendants even when mlx-agent exits and calls stop() during grace period', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    let procs: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      // mlx-agent itself leaks 4 GiB with a SIGTERM-ignoring descendant 300.
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 50 * MIB, startTime: 'Thu Dec 10 10:01:10 2026' },
    ];

    const sampleAllSpy = vi.fn(async () => procs);
    const h = setupGuard({
      live: () => live,
      sampleAllProcs: sampleAllSpy,
      onAgentLimitExceeded: () => {
        // Simulate killForMemoryLimit() + immediate mlx-agent onExit() calling guard.stop().
        h.guard.stop();
        procs = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
          // mlx-agent (pid 100) has exited; descendant 300 survived SIGTERM and was reparented to PID 1.
          { pid: 300, ppid: 1, pgid: 300, rssBytes: 50 * MIB, startTime: 'Thu Dec 10 10:01:10 2026' },
        ];
      },
    });
    h.alivePids.add(300);
    h.aliveGroups.add(300);

    h.guard.start();
    await h.guard.tick();
    expect(h.groupSignals).toEqual([]);
    await h.guard.tick();
    expect(h.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);

    const samplesBeforeGrace = sampleAllSpy.mock.calls.length;
    // Advance past GRACE_KILL_MS: surviving descendant 300 STILL receives identity-verified SIGKILL.
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(h.groupSignals).toEqual([
      { pgid: 300, signal: 'SIGTERM' },
      { pgid: 300, signal: 'SIGKILL' },
    ]);
    // One re-sample for SIGKILL verification, and zero further polling ticks afterwards.
    expect(sampleAllSpy).toHaveBeenCalledTimes(samplesBeforeGrace + 1);
    await vi.advanceTimersByTimeAsync(IDLE_POLL_MS * 3);
    expect(sampleAllSpy).toHaveBeenCalledTimes(samplesBeforeGrace + 1);
    h.guard.dispose();
  });

  it('prefers fresh live host pressure over heartbeat telemetry and ignores stale/unresponsive heartbeats', async () => {
    vi.useFakeTimers();
    const healthyChildTree = () =>
      treeOf([
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
        { pid: 500, ppid: 100, pgid: 500, rssBytes: 2 * GIB },
      ]);

    // Case 1: Fresh live sysctl says 'normal' -> overrides critical heartbeat (even fresh heartbeat!).
    const hFreshProbe = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () =>
        makeLive([
          makeProc({
            status: 'running',
            ageMs: 100,
            governor: makeGovernor({ hostPressure: 'critical' }),
          }),
        ]),
      tree: healthyChildTree,
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });
    await hFreshProbe.guard.tick();
    expect(hFreshProbe.kills).toEqual([]);
    expect(hFreshProbe.groupSignals).toEqual([]);
    hFreshProbe.guard.dispose();

    // Case 2: No sysctl probe (e.g. Linux), but heartbeat is stale (ageMs > HEARTBEAT_MAX_AGE_MS) -> ignored!
    const hStaleAge = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () =>
        makeLive([
          makeProc({
            status: 'running',
            ageMs: HEARTBEAT_MAX_AGE_MS + 1,
            governor: makeGovernor({ hostPressure: 'critical' }),
            mem: { swapUsed: 10 * GIB },
          }),
        ]),
      tree: healthyChildTree,
      pressure: () => null,
    });
    await hStaleAge.guard.tick();
    expect(hStaleAge.kills).toEqual([]);
    hStaleAge.guard.dispose();

    // Case 3: No sysctl probe, heartbeat status is 'unresponsive' -> ignored!
    const hUnresponsive = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () =>
        makeLive([
          makeProc({
            status: 'unresponsive',
            ageMs: 4_000,
            governor: makeGovernor({ hostPressure: 'critical' }),
            mem: { swapUsed: 10 * GIB },
          }),
        ]),
      tree: healthyChildTree,
      pressure: () => null,
    });
    await hUnresponsive.guard.tick();
    expect(hUnresponsive.kills).toEqual([]);
    hUnresponsive.guard.dispose();
  });

  it('uses a bounded 60s swap window so gradual swap growth does not kill healthy tools while a rapid +4 GiB spike does', async () => {
    vi.useFakeTimers();
    let swapUsedBytes = 1 * GIB;
    const h = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      tree: () =>
        treeOf([
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
          { pid: 500, ppid: 100, pgid: 500, rssBytes: 3 * GIB },
        ]),
      pressure: () => ({ pressure: 'normal', swapUsedBytes }),
    });

    // Gradual +5 GiB host swap growth spread across 100s (+1 GiB every 20s, always <= 3 GiB per 60s window).
    for (let step = 0; step < 6; step += 1) {
      swapUsedBytes = (1 + step) * GIB;
      await h.guard.tick();
      expect(h.kills).toEqual([]);
      h.advanceTime(20_000);
    }

    // Advance past SWAP_WINDOW_MS so the baseline settles at 6 GiB, then spike +4 GiB within 30s.
    h.advanceTime(SWAP_WINDOW_MS);
    swapUsedBytes = 6 * GIB;
    await h.guard.tick();
    expect(h.kills).toEqual([]);

    h.advanceTime(30_000);
    swapUsedBytes = 10 * GIB;
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'swap-spike',
      target: 'child-subtree',
      victimRootPid: 500,
      swapSpikeBytes: 4 * GIB,
    });
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);
    h.guard.dispose();
  });

  it('adapts polling cadence between idle (5000ms), active (750ms), and elevated (500ms)', async () => {
    vi.useFakeTimers();
    // 32 GiB host, 18 GiB engine -> 8 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 18 * GIB } })]);
    let childBytes = 500 * MIB;
    const sampleTreeSpy = vi.fn(async () =>
      treeOf([
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB },
        { pid: 200, ppid: 100, pgid: 200, rssBytes: childBytes },
      ]),
    );
    const h = setupGuard({
      live: () => live,
      sampleTree: sampleTreeSpy,
    });

    h.guard.start();
    // Idle: no poll before 5000ms.
    await vi.advanceTimersByTimeAsync(IDLE_POLL_MS - 1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(0);
    await vi.advanceTimersByTimeAsync(1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(1);

    // Active (below 50% budget): reschedules to 750ms.
    h.guard.setActive(true);
    await vi.advanceTimersByTimeAsync(ACTIVE_POLL_MS - 1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(2);

    // Above 50% budget (5 GiB / 8 GiB): next poll tightens to 500ms.
    childBytes = 5 * GIB;
    await vi.advanceTimersByTimeAsync(ACTIVE_POLL_MS);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(3);
    await vi.advanceTimersByTimeAsync(ELEVATED_POLL_MS - 1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(3);
    await vi.advanceTimersByTimeAsync(1);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(4);

    h.guard.stop();
    await vi.advanceTimersByTimeAsync(IDLE_POLL_MS * 3);
    expect(sampleTreeSpy).toHaveBeenCalledTimes(4);
  });

  it('re-samples live processes and PGID exclusivity right before SIGTERM after async probes', async () => {
    vi.useFakeTimers();
    // 128 GiB host -> Trigger B runs async samplePressure() before SIGTERM.
    let procs: ProcessInfo[] | null = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      // Initially PGID 200 exclusively contains victim subtree [200, 201].
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 2 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
      { pid: 201, ppid: 200, pgid: 200, rssBytes: 1 * GIB, startTime: 'Thu Dec 10 10:02:01 2026' },
    ];

    // Case 1: During async samplePressure(), foreign PID 999 joins PGID 200 and PID 201 is recycled
    // while surviving victim PID 200 still holds >= 2 GiB.
    const hForeignJoin = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => procs,
      samplePressure: async () => {
        procs = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: 2 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
          // PID 201 was recycled with a new startTime, and unrelated process 999 joined PGID 200.
          { pid: 201, ppid: 1, pgid: 200, rssBytes: 20 * MIB, startTime: 'Thu Dec 10 10:02:09 2026' },
          { pid: 999, ppid: 1, pgid: 200, rssBytes: 50 * MIB, startTime: 'Thu Dec 10 10:02:08 2026' },
        ];
        return { pressure: 'critical', swapUsedBytes: 0 };
      },
    });
    hForeignJoin.alivePids.add(200);
    hForeignJoin.alivePids.add(201);
    hForeignJoin.alivePids.add(999);
    hForeignJoin.aliveGroups.add(200);

    await hForeignJoin.guard.tick();
    expect(hForeignJoin.groupSignals).toEqual([]);
    expect(hForeignJoin.pidSignals).toEqual([{ pid: 200, signal: 'SIGTERM' }]);
    expect(hForeignJoin.kills).toHaveLength(1);
    expect(hForeignJoin.kills[0]).toMatchObject({
      reason: 'host-pressure',
      victimRootPid: 200,
      victimPids: [200],
      victimPgids: [],
    });

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hForeignJoin.groupSignals).toEqual([]);
    expect(hForeignJoin.pidSignals).toEqual([
      { pid: 200, signal: 'SIGTERM' },
      { pid: 200, signal: 'SIGKILL' },
    ]);
    hForeignJoin.guard.dispose();

    // Case 2: All victims exit during async samplePressure() -> zero signals, no SIGKILL timer.
    let exitedProcs: ProcessInfo[] | null = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
    ];
    const hExited = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => exitedProcs,
      samplePressure: async () => {
        exitedProcs = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
        ];
        return { pressure: 'critical', swapUsedBytes: 0 };
      },
    });
    hExited.alivePids.add(200);
    hExited.aliveGroups.add(200);

    await hExited.guard.tick();
    expect(hExited.groupSignals).toEqual([]);
    expect(hExited.pidSignals).toEqual([]);
    expect(hExited.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hExited.groupSignals).toEqual([]);
    expect(hExited.pidSignals).toEqual([]);
    hExited.guard.dispose();

    // Case 3: Pre-SIGTERM re-sample fails (returns null or throws) -> fail safe, zero signals and no SIGKILL.
    let failCall = 0;
    const hResampleFail = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => {
        failCall += 1;
        if (failCall === 1) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
            { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
          ];
        }
        return null;
      },
      samplePressure: async () => ({ pressure: 'critical', swapUsedBytes: 0 }),
    });
    hResampleFail.aliveGroups.add(200);

    await hResampleFail.guard.tick();
    expect(hResampleFail.groupSignals).toEqual([]);
    expect(hResampleFail.pidSignals).toEqual([]);
    expect(hResampleFail.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hResampleFail.groupSignals).toEqual([]);
    expect(hResampleFail.pidSignals).toEqual([]);
    hResampleFail.guard.dispose();

    // Case 4: Pre-SIGTERM re-sample throws -> fail safe, zero signals and no SIGKILL.
    let throwCall = 0;
    const hResampleThrow = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => {
        throwCall += 1;
        if (throwCall === 1) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:00:00 2026' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'Thu Dec 10 10:01:00 2026' },
            { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'Thu Dec 10 10:02:00 2026' },
          ];
        }
        throw new Error('ps failed');
      },
      samplePressure: async () => ({ pressure: 'critical', swapUsedBytes: 0 }),
    });
    hResampleThrow.aliveGroups.add(200);

    await hResampleThrow.guard.tick();
    expect(hResampleThrow.groupSignals).toEqual([]);
    expect(hResampleThrow.pidSignals).toEqual([]);
    expect(hResampleThrow.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hResampleThrow.groupSignals).toEqual([]);
    expect(hResampleThrow.pidSignals).toEqual([]);
    hResampleThrow.guard.dispose();
  });

  it('consumes a swap spike after killing one victim so flat swap does not kill healthy siblings, while a fresh +4 GiB rise or critical pressure still acts', async () => {
    vi.useFakeTimers();
    // 128 GiB host (116 GiB budget): two healthy >= 2 GiB tools well below budget under normal pressure.
    let currentPressure: HostPressureSample = { pressure: 'normal', swapUsedBytes: 1 * GIB };
    let activeTools: ProcessInfo[] = [
      { pid: 500, ppid: 100, pgid: 500, rssBytes: 3.2 * GIB, startTime: 'T500' },
      { pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' },
    ];
    const h = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        ...activeTools,
      ],
      pressure: () => currentPressure,
    });

    // Baseline sample: swap = 1 GiB.
    await h.guard.tick();
    expect(h.kills).toEqual([]);

    // Poll 1: +4.5 GiB swap jump under normal pressure -> kills heavier tool (500) via swap-spike.
    h.advanceTime(5_000);
    currentPressure = { pressure: 'normal', swapUsedBytes: 5.5 * GIB };
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'swap-spike',
      target: 'child-subtree',
      victimRootPid: 500,
      swapSpikeBytes: 4.5 * GIB,
    });
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Poll 2: identical flat swap (5.5 GiB) -> second healthy tool (600) is NOT killed!
    h.advanceTime(1_000);
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Even after victim 500 exits, flat swap (5.5 GiB) still does NOT kill tool 600.
    activeTools = [{ pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' }];
    h.advanceTime(1_000);
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Poll 3: a fresh +4.5 GiB swap jump above 5.5 GiB (to 10 GiB) -> kills tool 600!
    h.advanceTime(5_000);
    currentPressure = { pressure: 'normal', swapUsedBytes: 10 * GIB };
    await h.guard.tick();
    expect(h.kills).toHaveLength(2);
    expect(h.kills[1]).toMatchObject({
      reason: 'swap-spike',
      target: 'child-subtree',
      victimRootPid: 600,
      swapSpikeBytes: 4.5 * GIB,
    });
    expect(h.groupSignals).toEqual([
      { pgid: 500, signal: 'SIGTERM' },
      { pgid: 600, signal: 'SIGTERM' },
    ]);

    // Independent critical pressure still acts immediately even with flat swap (0 spike).
    activeTools = [{ pid: 700, ppid: 100, pgid: 700, rssBytes: 2.5 * GIB, startTime: 'T700' }];
    h.advanceTime(1_000);
    currentPressure = { pressure: 'critical', swapUsedBytes: 10 * GIB };
    await h.guard.tick();
    expect(h.kills).toHaveLength(3);
    expect(h.kills[2]).toMatchObject({
      reason: 'host-pressure',
      target: 'child-subtree',
      victimRootPid: 700,
      swapSpikeBytes: 0,
    });
    expect(h.groupSignals).toEqual([
      { pgid: 500, signal: 'SIGTERM' },
      { pgid: 600, signal: 'SIGTERM' },
      { pgid: 700, signal: 'SIGTERM' },
    ]);
    h.guard.dispose();
  });

  it('kills small (< 256 MiB) child subtrees instead of shutting down a healthy mlx-agent, while still triggering agent fallback when root RSS exceeds budget for 2 ticks', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 24 GiB engine -> 2 GiB (2048 MiB) budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    // 128 MiB mlx-agent + nine small (< 256 MiB) children totaling 2303 MiB (~2.25 GiB > 2 GiB).
    let rootRssBytes = 128 * MIB;
    let children: ProcessInfo[] = [
      { pid: 201, ppid: 100, pgid: 201, rssBytes: 240 * MIB, startTime: 'T201' },
      { pid: 202, ppid: 100, pgid: 202, rssBytes: 240 * MIB, startTime: 'T202' },
      { pid: 203, ppid: 100, pgid: 203, rssBytes: 240 * MIB, startTime: 'T203' },
      { pid: 204, ppid: 100, pgid: 204, rssBytes: 240 * MIB, startTime: 'T204' },
      { pid: 205, ppid: 100, pgid: 205, rssBytes: 240 * MIB, startTime: 'T205' },
      { pid: 206, ppid: 100, pgid: 206, rssBytes: 240 * MIB, startTime: 'T206' },
      { pid: 207, ppid: 100, pgid: 207, rssBytes: 240 * MIB, startTime: 'T207' },
      { pid: 208, ppid: 100, pgid: 208, rssBytes: 245 * MIB, startTime: 'T208' },
      { pid: 209, ppid: 100, pgid: 209, rssBytes: 250 * MIB, startTime: 'T209' },
    ];
    const h = setupGuard({
      live: () => live,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: rootRssBytes, startTime: 'T100' },
        ...children,
      ],
    });

    // Tick 1: mild aggregate breach (2303 MiB <= 2355.2 MiB) -> waits for 2nd tick.
    await h.guard.tick();
    expect(h.kills).toEqual([]);
    expect(h.agentExceeded).toEqual([]);

    // Tick 2: kills heaviest small child (209, 250 MiB < 256 MiB), NOT mlx-agent.
    await h.guard.tick();
    expect(h.agentExceeded).toEqual([]);
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 209,
    });
    expect(h.groupSignals).toEqual([{ pgid: 209, signal: 'SIGTERM' }]);

    // Ticks 3-4: effective total is still 2053 MiB > 2048 MiB -> kills 2nd heaviest small child (208, 245 MiB).
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    await h.guard.tick();
    expect(h.agentExceeded).toEqual([]);
    expect(h.kills).toHaveLength(2);
    expect(h.kills[1]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 208,
    });
    expect(h.groupSignals).toEqual([
      { pgid: 209, signal: 'SIGTERM' },
      { pgid: 208, signal: 'SIGTERM' },
    ]);

    // Ticks 5-6: effective total is 1808 MiB <= 2048 MiB while 208/209 cool down -> no further kills and never shuts down mlx-agent.
    await h.guard.tick();
    await h.guard.tick();
    expect(h.kills).toHaveLength(2);
    expect(h.agentExceeded).toEqual([]);

    // Now mlx-agent itself leaks above budget (2.5 GiB > 2 GiB) with no large children:
    // must require 2 consecutive root-over-budget ticks and then trigger onAgentLimitExceeded.
    children = [];
    rootRssBytes = 2.5 * GIB;
    await h.guard.tick();
    expect(h.agentExceeded).toEqual([]);
    await h.guard.tick();
    expect(h.agentExceeded).toHaveLength(1);
    expect(h.agentExceeded[0]).toMatchObject({
      reason: 'agent-budget',
      target: 'agent',
      victimRootPid: 100,
    });
    h.guard.dispose();
  });

  it('abandons SIGTERM when a child drops from 3 GiB to 50 MiB before the pre-SIGTERM fresh scan across budget, pressure, and swap triggers', async () => {
    vi.useFakeTimers();

    // Case 1: Trigger A (hard-budget) recovers below 2 GiB budget before SIGTERM.
    const live2gBudget = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    let budgetScan = 0;
    const hBudget = setupGuard({
      live: () => live2gBudget,
      sampleAllProcs: async () => {
        budgetScan += 1;
        // Scan 1 (initial poll): child 200 is 3 GiB (> 1.15x 2 GiB budget -> immediate kill path).
        // Scan 2 (pre-SIGTERM fresh check): child 200 dropped to 50 MiB -> total 150 MiB <= 2 GiB.
        // Scan 3 (next poll): mild breach 2.1 GiB (<= 1.15x 2 GiB) -> must NOT kill on 1 tick because breach counter reset.
        const childRss = budgetScan === 1 ? 3 * GIB : budgetScan === 2 ? 50 * MIB : 2.1 * GIB;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: childRss, startTime: 'T200' },
        ];
      },
    });
    hBudget.aliveGroups.add(200);

    await hBudget.guard.tick();
    expect(budgetScan).toBe(2);
    expect(hBudget.groupSignals).toEqual([]);
    expect(hBudget.pidSignals).toEqual([]);
    expect(hBudget.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hBudget.groupSignals).toEqual([]);
    expect(hBudget.pidSignals).toEqual([]);
    // Verify breach counter was reset when budget cleared: a single mild breach tick does not fire.
    await hBudget.guard.tick();
    expect(budgetScan).toBe(3);
    expect(hBudget.groupSignals).toEqual([]);
    expect(hBudget.kills).toEqual([]);
    hBudget.guard.dispose();

    // Case 2: Trigger B (host-pressure) — child drops from 3 GiB to 50 MiB during async samplePressure().
    let pressureProcs: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' },
    ];
    const hPressure = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => pressureProcs,
      samplePressure: async () => {
        pressureProcs = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: 50 * MIB, startTime: 'T200' },
        ];
        return { pressure: 'critical', swapUsedBytes: 0 };
      },
    });
    hPressure.aliveGroups.add(200);

    await hPressure.guard.tick();
    expect(hPressure.groupSignals).toEqual([]);
    expect(hPressure.pidSignals).toEqual([]);
    expect(hPressure.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hPressure.groupSignals).toEqual([]);
    expect(hPressure.pidSignals).toEqual([]);
    hPressure.guard.dispose();

    // Case 3: Trigger B (swap-spike) — child drops from 3 GiB to 50 MiB before SIGTERM -> no kill and swap spike not consumed.
    let swapProcs: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' },
    ];
    let swapStep = 0;
    const hSwap = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => swapProcs,
      samplePressure: async () => {
        swapStep += 1;
        if (swapStep === 1) return { pressure: 'normal', swapUsedBytes: 1 * GIB };
        if (swapStep === 2) {
          // Child drops to 50 MiB right before pre-SIGTERM verification.
          swapProcs = [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
            { pid: 200, ppid: 100, pgid: 200, rssBytes: 50 * MIB, startTime: 'T200' },
          ];
          return { pressure: 'normal', swapUsedBytes: 6 * GIB };
        }
        return { pressure: 'normal', swapUsedBytes: 6 * GIB };
      },
    });
    hSwap.aliveGroups.add(200);

    await hSwap.guard.tick();
    hSwap.advanceTime(5_000);
    await hSwap.guard.tick();
    expect(hSwap.groupSignals).toEqual([]);
    expect(hSwap.pidSignals).toEqual([]);
    expect(hSwap.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hSwap.groupSignals).toEqual([]);
    expect(hSwap.pidSignals).toEqual([]);

    // Because the swap spike was NOT consumed when SIGTERM was abandoned, a still-heavy child on the next tick still sees it.
    swapProcs = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' },
    ];
    hSwap.advanceTime(1_000);
    await hSwap.guard.tick();
    expect(hSwap.kills).toHaveLength(1);
    expect(hSwap.kills[0]?.reason).toBe('swap-spike');
    expect(hSwap.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    hSwap.guard.dispose();
  });

  it('abandons agent fallback on fresh scan when root recovers below budget, is recycled, or fresh scan returns null (with or without children)', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    // Case 1: Zero children — root is 4 GiB on ticks 1 & 2, then drops to 100 MiB on pre-fallback fresh scan.
    let noChildCall = 0;
    const hNoChildRecover = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        noChildCall += 1;
        // Call 1 (tick 1), call 2 (tick 2 initial) -> 4 GiB; call 3 (tick 2 pre-fallback fresh scan) -> 100 MiB.
        const rootRss = noChildCall === 3 ? 100 * MIB : 4 * GIB;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: rootRss, startTime: 'T100' },
        ];
      },
    });
    await hNoChildRecover.guard.tick();
    await hNoChildRecover.guard.tick();
    expect(noChildCall).toBe(3);
    expect(hNoChildRecover.agentExceeded).toEqual([]);
    expect(hNoChildRecover.kills).toEqual([]);
    expect(hNoChildRecover.groupSignals).toEqual([]);
    expect(hNoChildRecover.pidSignals).toEqual([]);
    // Because consecutiveAgentBreaches was reset on recovery, 1 more 4 GiB tick still does not fire fallback.
    await hNoChildRecover.guard.tick();
    expect(hNoChildRecover.agentExceeded).toEqual([]);
    // A 2nd consecutive fresh 4 GiB tick (with fresh scan still 4 GiB) now fires fallback.
    await hNoChildRecover.guard.tick();
    expect(hNoChildRecover.agentExceeded).toHaveLength(1);
    hNoChildRecover.guard.dispose();

    // Case 2: With children — root recovers to 100 MiB on pre-fallback fresh scan -> no child signals, no onAgentLimitExceeded.
    let withChildCall = 0;
    const hWithChildRecover = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        withChildCall += 1;
        const rootRss = withChildCall === 3 ? 100 * MIB : 4 * GIB;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: rootRss, startTime: 'T100' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 50 * MIB, startTime: 'T300' },
        ];
      },
    });
    hWithChildRecover.aliveGroups.add(300);
    await hWithChildRecover.guard.tick();
    await hWithChildRecover.guard.tick();
    expect(withChildCall).toBe(3);
    expect(hWithChildRecover.agentExceeded).toEqual([]);
    expect(hWithChildRecover.kills).toEqual([]);
    expect(hWithChildRecover.groupSignals).toEqual([]);
    expect(hWithChildRecover.pidSignals).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hWithChildRecover.groupSignals).toEqual([]);
    hWithChildRecover.guard.dispose();

    // Case 3: Zero children — pre-fallback fresh scan returns null -> fail safe, no onAgentLimitExceeded.
    let nullScanCall = 0;
    const hNullFresh = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        nullScanCall += 1;
        if (nullScanCall === 3) return null;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'T100' },
        ];
      },
    });
    await hNullFresh.guard.tick();
    await hNullFresh.guard.tick();
    expect(nullScanCall).toBe(3);
    expect(hNullFresh.agentExceeded).toEqual([]);
    expect(hNullFresh.kills).toEqual([]);
    expect(hNullFresh.groupSignals).toEqual([]);
    expect(hNullFresh.pidSignals).toEqual([]);
    hNullFresh.guard.dispose();

    // Case 4: Root PID recycled with a different startTime on fresh scan -> fail safe, no onAgentLimitExceeded.
    let recycledRootCall = 0;
    const hRecycledRoot = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        recycledRootCall += 1;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          {
            pid: 100,
            ppid: 10,
            pgid: 10,
            rssBytes: 4 * GIB,
            startTime: recycledRootCall === 3 ? 'T100_RECYCLED' : 'T100',
          },
        ];
      },
    });
    await hRecycledRoot.guard.tick();
    await hRecycledRoot.guard.tick();
    expect(recycledRootCall).toBe(3);
    expect(hRecycledRoot.agentExceeded).toEqual([]);
    expect(hRecycledRoot.kills).toEqual([]);
    hRecycledRoot.guard.dispose();
  });

  it('rejects older heartbeat swap readings during a missed direct probe so a consumed swap spike is never rearmed', async () => {
    vi.useFakeTimers();
    // 128 GiB host (116 GiB budget): two >= 2 GiB tools well below budget.
    let currentLive: RuntimeLive | null = null;
    let activeTools: ProcessInfo[] = [
      { pid: 500, ppid: 100, pgid: 500, rssBytes: 3.2 * GIB, startTime: 'T500' },
      { pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' },
    ];
    let directProbe: () => HostPressureSample | null = () => ({ pressure: 'normal', swapUsedBytes: 1 * GIB });
    const h = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => currentLive,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        ...activeTools,
      ],
      samplePressure: async () => directProbe(),
    });

    // Poll 1 (t=100_000): direct probe sees 1 GiB baseline.
    await h.guard.tick();
    expect(h.kills).toEqual([]);

    // Poll 2 (t=105_000): direct probe jumps to 6 GiB -> kills tool 1 (500) and consumes 6 GiB baseline at t=105_000.
    h.advanceTime(5_000);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'swap-spike',
      victimRootPid: 500,
      swapSpikeBytes: 5 * GIB,
    });
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Tool 1 (500) exits after SIGTERM; healthy tool 2 (600) remains.
    activeTools = [{ pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' }];

    // Poll 3 (t=105_750): direct probe times out (advances clock 1000ms and returns null) while local heartbeat
    // still holds an older 1 GiB reading observed at t=103_000 (ageMs=2_750 < 10s, so still "fresh" as a heartbeat,
    // yet older than the 105_000 consumed baseline) -> MUST be rejected!
    h.advanceTime(750);
    currentLive = makeLive([
      makeProc({
        ts: 103_000,
        ageMs: 2_750,
        mem: { swapUsed: 1 * GIB },
      }),
    ]);
    directProbe = () => {
      h.advanceTime(1_000);
      return null;
    };
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);

    // Poll 4 (t=107_500): direct probe recovers and still reads flat 6 GiB -> MUST NOT kill tool 2 (600)!
    h.advanceTime(750);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Poll 5 (t=108_500): a genuinely NEWER heartbeat (observed at t=108_250 > 107_500) reports swap fell to 1 GiB.
    h.advanceTime(1_000);
    currentLive = makeLive([
      makeProc({
        ts: 108_250,
        ageMs: 250,
        mem: { swapUsed: 1 * GIB },
      }),
    ]);
    directProbe = () => null;
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);

    // Poll 6 (t=109_500): direct probe jumps back up +5 GiB to 6 GiB -> genuine new spike kills tool 2 (600).
    h.advanceTime(1_000);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(2);
    expect(h.kills[1]).toMatchObject({
      reason: 'swap-spike',
      victimRootPid: 600,
      swapSpikeBytes: 5 * GIB,
    });
    expect(h.groupSignals).toEqual([
      { pgid: 500, signal: 'SIGTERM' },
      { pgid: 600, signal: 'SIGTERM' },
    ]);
    h.guard.dispose();
  });

  it('reclaims a new >= 256 MiB child found during agent fallback final scan, and cleans up newly spawned tiny children when falling back', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    // Case 1: Pre-fallback fresh scan discovers a new 3 GiB child subtree (200 -> 201).
    // Must kill child 200 subtree instead of shutting down mlx-agent, and still escalate SIGKILL.
    let largeChildScan = 0;
    let largeChildAlive = true;
    const hLargeChild = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        largeChildScan += 1;
        // Scans 1 & 2 (ticks 1 & 2 initial): root is 4 GiB with no children.
        // Scan 3+ (tick 2 pre-fallback fresh scan + SIGKILL verification): new 3 GiB child subtree present.
        if (largeChildScan <= 2 || !largeChildAlive) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'T100' },
          ];
        }
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: 1 * GIB, startTime: 'T200' },
          { pid: 201, ppid: 200, pgid: 200, rssBytes: 2 * GIB, startTime: 'T201' },
        ];
      },
    });
    hLargeChild.aliveGroups.add(200);

    await hLargeChild.guard.tick();
    expect(hLargeChild.agentExceeded).toEqual([]);
    expect(hLargeChild.kills).toEqual([]);

    await hLargeChild.guard.tick();
    expect(largeChildScan).toBe(3);
    expect(hLargeChild.agentExceeded).toEqual([]);
    expect(hLargeChild.kills).toHaveLength(1);
    expect(hLargeChild.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      victimPids: [200, 201],
      victimPgids: [200],
      victimBytes: 3 * GIB,
    });
    expect(hLargeChild.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(hLargeChild.pidSignals).toEqual([]);

    // Grace escalation delivers SIGKILL to child 200 while mlx-agent stays alive.
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hLargeChild.groupSignals).toEqual([
      { pgid: 200, signal: 'SIGTERM' },
      { pgid: 200, signal: 'SIGKILL' },
    ]);
    expect(hLargeChild.agentExceeded).toEqual([]);

    // Because killing child 200 reset breach counters and kept the guard active,
    // once 200 exits it takes 2 fresh root-over-budget ticks to trigger agent fallback.
    largeChildAlive = false;
    await hLargeChild.guard.tick();
    expect(hLargeChild.agentExceeded).toEqual([]);
    await hLargeChild.guard.tick();
    expect(hLargeChild.agentExceeded).toHaveLength(1);
    hLargeChild.guard.dispose();

    // Case 2: Pre-fallback fresh scan discovers only a tiny 50 MiB child (< 256 MiB) while root stays over budget.
    // Must shut down mlx-agent AND signal/escalate that newly spawned 50 MiB child from the fresh tree.
    let tinyChildScan = 0;
    const hTinyChild = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        tinyChildScan += 1;
        if (tinyChildScan <= 2) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'T100' },
          ];
        }
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 4 * GIB, startTime: 'T100' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 50 * MIB, startTime: 'T300' },
        ];
      },
    });
    hTinyChild.aliveGroups.add(300);

    await hTinyChild.guard.tick();
    expect(hTinyChild.agentExceeded).toEqual([]);
    await hTinyChild.guard.tick();
    expect(tinyChildScan).toBe(3);
    expect(hTinyChild.agentExceeded).toHaveLength(1);
    expect(hTinyChild.agentExceeded[0]).toMatchObject({
      reason: 'agent-budget',
      target: 'agent',
      victimRootPid: 100,
      victimPids: [300],
      victimPgids: [300],
    });
    expect(hTinyChild.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hTinyChild.groupSignals).toEqual([
      { pgid: 300, signal: 'SIGTERM' },
      { pgid: 300, signal: 'SIGKILL' },
    ]);
    hTinyChild.guard.dispose();
  });

  it('does not wipe consumed swap baseline on backward clock rollback and defaults to monotonic performance.now()', async () => {
    vi.useFakeTimers();

    // Case 1: Injected clock rolls back 100ms + missed direct probe + older 1 GiB heartbeat after consuming 1 -> 6 GiB spike.
    let currentLive: RuntimeLive | null = null;
    let activeTools: ProcessInfo[] = [
      { pid: 500, ppid: 100, pgid: 500, rssBytes: 3.2 * GIB, startTime: 'T500' },
      { pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' },
    ];
    let directProbe: () => HostPressureSample | null = () => ({ pressure: 'normal', swapUsedBytes: 1 * GIB });
    const h = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => currentLive,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        ...activeTools,
      ],
      samplePressure: async () => directProbe(),
    });

    // Poll 1 (t=100_000): 1 GiB baseline.
    await h.guard.tick();
    expect(h.kills).toEqual([]);

    // Poll 2 (t=105_000): 6 GiB spike -> kills tool 1 (500) and consumes 6 GiB baseline.
    h.advanceTime(5_000);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({ reason: 'swap-spike', victimRootPid: 500, swapSpikeBytes: 5 * GIB });

    // Tool 1 exits; healthy tool 2 (600) remains.
    activeTools = [{ pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' }];

    // Poll 3 (t=104_900): clock rolls back 100ms while direct probe fails and heartbeat still holds older 1 GiB reading.
    h.advanceTime(-100);
    currentLive = makeLive([
      makeProc({
        ts: 102_900,
        ageMs: 2_000,
        mem: { swapUsed: 1 * GIB },
      }),
    ]);
    directProbe = () => null;
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);

    // Poll 4 (t=105_650): direct probe recovers and still reports flat 6 GiB -> must NOT kill healthy tool 2 (600)!
    h.advanceTime(750);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);

    // Poll 5 (t=110_650): genuine fresh +4.5 GiB spike above 6 GiB (to 10.5 GiB) still acts on tool 2 (600).
    h.advanceTime(5_000);
    directProbe = () => ({ pressure: 'normal', swapUsedBytes: 10.5 * GIB });
    await h.guard.tick();
    expect(h.kills).toHaveLength(2);
    expect(h.kills[1]).toMatchObject({ reason: 'swap-spike', victimRootPid: 600, swapSpikeBytes: 4.5 * GIB });
    h.guard.dispose();

    // Case 2: Default clock (no `now` injected) uses monotonic performance.now(), ignoring Date.now() rollback.
    let wallNow = 200_000;
    let monoNow = 10_000;
    const dateSpy = vi.spyOn(Date, 'now').mockImplementation(() => wallNow);
    const perfSpy = vi.spyOn(performance, 'now').mockImplementation(() => monoNow);
    try {
      let defaultLive: RuntimeLive | null = null;
      let defaultTools: ProcessInfo[] = [
        { pid: 500, ppid: 100, pgid: 500, rssBytes: 3.2 * GIB, startTime: 'T500' },
        { pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' },
      ];
      let defaultProbe: () => HostPressureSample | null = () => ({ pressure: 'normal', swapUsedBytes: 1 * GIB });
      const defaultKills: MemoryGuardKillEvent[] = [];
      const defaultGuard = new AgentMemoryGuard({
        rootPid: 100,
        selfPid: 10,
        totalMemoryBytes: () => 128 * GIB,
        readLocalLive: async () => defaultLive,
        sampleAllProcs: async () => [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          ...defaultTools,
        ],
        samplePressure: async () => defaultProbe(),
        signalPid: () => {},
        signalGroup: () => {},
        isPidAlive: () => false,
        isGroupAlive: () => false,
        onKill: (event) => defaultKills.push(event),
      });

      await defaultGuard.tick();
      wallNow += 5_000;
      monoNow += 5_000;
      defaultProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
      await defaultGuard.tick();
      expect(defaultKills).toHaveLength(1);
      expect(defaultKills[0]?.victimRootPid).toBe(500);

      defaultTools = [{ pid: 600, ppid: 100, pgid: 600, rssBytes: 2.5 * GIB, startTime: 'T600' }];

      // Wall clock jumps backward by 500ms while monotonic performance.now() moves forward by 750ms.
      wallNow -= 500;
      monoNow += 750;
      defaultLive = makeLive([makeProc({ ts: wallNow - 2_000, ageMs: 2_000, mem: { swapUsed: 1 * GIB } })]);
      defaultProbe = () => null;
      await defaultGuard.tick();
      expect(defaultKills).toHaveLength(1);

      wallNow += 750;
      monoNow += 750;
      defaultProbe = () => ({ pressure: 'normal', swapUsedBytes: 6 * GIB });
      await defaultGuard.tick();
      expect(defaultKills).toHaveLength(1);
      expect(perfSpy).toHaveBeenCalled();
      defaultGuard.dispose();
    } finally {
      dateSpy.mockRestore();
      perfSpy.mockRestore();
    }
  });

  it('abandons 1-poll immediate SIGTERM when fresh scan drops from severe (>1.15x) to mild (1.0x-1.15x) and confirms on poll 2', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 24 GiB engine -> 2 GiB (2048 MiB) budget; 1.15x immediate threshold = 2355.2 MiB.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    const rootRss = 128 * MIB;
    const severeChildRss = 2330 * MIB; // total = 2458 MiB (~2.40 GiB > 2.30 GiB)
    const mildChildRss = 1961 * MIB; // total = 2089 MiB (~2.04 GiB, between 2.00 GiB and 2.30 GiB)

    let scan = 0;
    const h = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        scan += 1;
        // Scan 1 (Poll 1 initial): severe 2.40 GiB -> enters immediate kill path.
        // Scan 2 (Poll 1 pre-SIGTERM fresh scan): drops to mild 2.04 GiB -> must abandon SIGTERM, keeping breach count = 1.
        // Scan 3 (Poll 2 initial) & Scan 4 (Poll 2 pre-SIGTERM fresh scan): mild 2.04 GiB -> confirms on 2nd consecutive poll!
        const childRss = scan === 1 ? severeChildRss : mildChildRss;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: rootRss, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: childRss, startTime: 'T200' },
        ];
      },
    });
    h.aliveGroups.add(200);

    // Poll 1: initial severe, fresh scan mild -> no SIGTERM and no SIGKILL timer scheduled.
    await h.guard.tick();
    expect(scan).toBe(2);
    expect(h.groupSignals).toEqual([]);
    expect(h.pidSignals).toEqual([]);
    expect(h.kills).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(h.groupSignals).toEqual([]);
    expect(h.pidSignals).toEqual([]);

    // Poll 2: stays mildly over budget (2.04 GiB) -> 2nd consecutive breach confirms and sends SIGTERM!
    await h.guard.tick();
    expect(scan).toBe(4);
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      victimPids: [200],
      victimPgids: [200],
      victimBytes: mildChildRss,
    });
    expect(h.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    h.guard.dispose();
  });

  it('re-selects the heaviest eligible child on the pre-SIGTERM fresh scan when sibling RSS swaps between scans', async () => {
    vi.useFakeTimers();

    // Case 1: Trigger A (hard-budget, 2 GiB budget) — child A (200) drops 3 GiB -> 32 MiB while child B (300) grows 32 MiB -> 3 GiB.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);
    let budgetScan = 0;
    const hBudget = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        budgetScan += 1;
        const childARss = budgetScan === 1 ? 3 * GIB : 32 * MIB;
        const childBRss = budgetScan === 1 ? 32 * MIB : 3 * GIB;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: childARss, startTime: 'T200' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: childBRss, startTime: 'T300' },
        ];
      },
    });
    hBudget.aliveGroups.add(200);
    hBudget.aliveGroups.add(300);

    await hBudget.guard.tick();
    expect(budgetScan).toBe(2);
    expect(hBudget.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);
    expect(hBudget.pidSignals).toEqual([]);
    expect(hBudget.kills).toHaveLength(1);
    expect(hBudget.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 300,
      victimPids: [300],
      victimPgids: [300],
      victimBytes: 3 * GIB,
    });

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(hBudget.groupSignals).toEqual([
      { pgid: 300, signal: 'SIGTERM' },
      { pgid: 300, signal: 'SIGKILL' },
    ]);
    expect(hBudget.groupSignals.some((s) => s.pgid === 200)).toBe(false);
    expect(hBudget.pidSignals).toEqual([]);
    hBudget.guard.dispose();

    // Case 2: Trigger B (host-pressure) — sibling swap happens during async samplePressure() before SIGTERM.
    let pressureProcs: ProcessInfo[] = [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
      { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' },
      { pid: 300, ppid: 100, pgid: 300, rssBytes: 32 * MIB, startTime: 'T300' },
    ];
    const hPressure = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () => null,
      sampleAllProcs: async () => pressureProcs,
      samplePressure: async () => {
        pressureProcs = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: 32 * MIB, startTime: 'T200' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' },
        ];
        return { pressure: 'critical', swapUsedBytes: 0 };
      },
    });
    hPressure.aliveGroups.add(200);
    hPressure.aliveGroups.add(300);

    await hPressure.guard.tick();
    expect(hPressure.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);
    expect(hPressure.pidSignals).toEqual([]);
    expect(hPressure.kills).toHaveLength(1);
    expect(hPressure.kills[0]).toMatchObject({
      reason: 'host-pressure',
      target: 'child-subtree',
      victimRootPid: 300,
      victimPids: [300],
      victimPgids: [300],
      victimBytes: 3 * GIB,
    });
    hPressure.guard.dispose();
  });

  it('rejects future-dated heartbeats and expires unchanged (pid, ts) heartbeats monotonically', async () => {
    vi.useFakeTimers();
    const healthyTwoGibProcs = (): ProcessInfo[] => [
      { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
      { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
      { pid: 500, ppid: 100, pgid: 500, rssBytes: 2 * GIB, startTime: 'T500' },
    ];

    // Case 1: Future-dated heartbeat (ageMs < 0 after wall-clock rollback) is rejected when samplePressure returns null.
    let futureAgeMs = -500;
    const hFuture = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            ts: 200_000,
            status: 'running',
            ageMs: futureAgeMs,
            governor: makeGovernor({ hostPressure: 'critical' }),
            mem: { swapUsed: 10 * GIB },
          }),
        ]),
      sampleAllProcs: async () => healthyTwoGibProcs(),
      pressure: () => null,
    });
    await hFuture.guard.tick();
    expect(hFuture.kills).toEqual([]);
    expect(hFuture.groupSignals).toEqual([]);
    expect(hFuture.pidSignals).toEqual([]);

    // Even once wall clock catches up (ageMs >= 0) with the exact same frozen (pid, ts) > HEARTBEAT_MAX_AGE_MS later,
    // monotonic tracking still treats it as stale.
    hFuture.advanceTime(HEARTBEAT_MAX_AGE_MS + 1);
    futureAgeMs = 100;
    await hFuture.guard.tick();
    expect(hFuture.kills).toEqual([]);
    expect(hFuture.groupSignals).toEqual([]);
    hFuture.guard.dispose();

    // Case 2: Unchanged (pid, ts) heartbeat held across > HEARTBEAT_MAX_AGE_MS monotonic time is stale even if ageMs stays small.
    let childRssBytes = 500 * MIB;
    let heartbeatTs = 2_000;
    const hFrozen = setupGuard({
      totalRamBytes: 128 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            ts: heartbeatTs,
            status: 'running',
            ageMs: 100,
            governor: makeGovernor({ hostPressure: 'critical' }),
          }),
        ]),
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        { pid: 500, ppid: 100, pgid: 500, rssBytes: childRssBytes, startTime: 'T500' },
      ],
      pressure: () => null,
    });

    // Poll 1: records (pid=9001, ts=2_000) while child is small (< 2 GiB).
    await hFrozen.guard.tick();
    expect(hFrozen.kills).toEqual([]);

    // Poll 2 (> 10_000 ms monotonic time later): child is now a healthy 2 GiB tool and (pid=9001, ts=2_000) never advanced -> stale!
    hFrozen.advanceTime(HEARTBEAT_MAX_AGE_MS + 1);
    childRssBytes = 2 * GIB;
    await hFrozen.guard.tick();
    expect(hFrozen.kills).toEqual([]);
    expect(hFrozen.groupSignals).toEqual([]);
    expect(hFrozen.pidSignals).toEqual([]);

    // Poll 3: once the engine publishes a genuinely newer ts, the heartbeat is fresh again and Trigger B fires.
    heartbeatTs = 3_000;
    await hFrozen.guard.tick();
    expect(hFrozen.kills).toHaveLength(1);
    expect(hFrozen.kills[0]).toMatchObject({
      reason: 'host-pressure',
      target: 'child-subtree',
      victimRootPid: 500,
    });
    expect(hFrozen.groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);
    hFrozen.guard.dispose();
  });

  it('triggers agent fallback on sustained root breach when a transient child drops below 256 MiB before the fresh scan', async () => {
    vi.useFakeTimers();
    // 32 GiB host with 24 GiB engine -> 2 GiB budget.
    const live = makeLive([makeProc({ mem: { physFootprint: 24 * GIB } })]);

    let scan = 0;
    const h = setupGuard({
      live: () => live,
      sampleAllProcs: async () => {
        scan += 1;
        // Poll 1 (scans 1-2) and Poll 2 (scans 3-4): initial scan sees transient 400 MiB child,
        // fresh scan sees child dropped to 50 MiB (< 256 MiB) while root stays at 3 GiB (> 2 GiB budget).
        // Scan 5 (SIGKILL escalation verification): child 200 still alive at 50 MiB.
        const childRss = scan === 1 || scan === 3 ? 400 * MIB : 50 * MIB;
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 3 * GIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: childRss, startTime: 'T200' },
        ];
      },
    });
    h.aliveGroups.add(200);

    // Poll 1: root breach count is 1 (< 2) -> abandons child kill without tearing down mlx-agent yet.
    await h.guard.tick();
    expect(scan).toBe(2);
    expect(h.agentExceeded).toEqual([]);
    expect(h.kills).toEqual([]);
    expect(h.groupSignals).toEqual([]);
    expect(h.pidSignals).toEqual([]);

    // Poll 2: 2nd consecutive root breach, transient child drops to 50 MiB on fresh scan ->
    // immediately executes agent fallback against that same fresh scan and cleans up the 50 MiB child.
    await h.guard.tick();
    expect(scan).toBe(4);
    expect(h.agentExceeded).toHaveLength(1);
    expect(h.agentExceeded[0]).toMatchObject({
      reason: 'agent-budget',
      target: 'agent',
      victimRootPid: 100,
      victimPids: [200],
      victimPgids: [200],
      victimBytes: 3 * GIB + 50 * MIB,
      totalSubtreeBytes: 3 * GIB + 50 * MIB,
    });
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toEqual(h.agentExceeded[0]);
    expect(h.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    expect(h.pidSignals).toEqual([]);

    // Grace period escalates SIGKILL to the surviving 50 MiB child.
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(h.groupSignals).toEqual([
      { pgid: 200, signal: 'SIGTERM' },
      { pgid: 200, signal: 'SIGKILL' },
    ]);
    h.guard.dispose();
  });

  it('prevents rejected heartbeats from falsely shrinking the watchdog budget while respecting live OS RSS when the PID is running', async () => {
    vi.useFakeTimers();
    // 16 GiB host: 4 GiB OS + 2 GiB app = 6 GiB reserve -> 10 GiB budget with no engine (vs 2 GiB if stale 8 GiB applied).

    // Case 1: Future-dated heartbeat (ageMs < 0) claiming 8 GiB physFootprint with PID 9001 absent from allProcs.
    let futureChildRss = 2.9 * GIB; // total 3 GiB (< 10 GiB real budget, > 2 GiB stale budget).
    const hFutureAbsent = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            status: 'running',
            ageMs: -500,
            mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
          }),
        ]),
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        { pid: 200, ppid: 100, pgid: 200, rssBytes: futureChildRss, startTime: 'T200' },
      ],
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });
    for (let i = 0; i < 3; i += 1) {
      await hFutureAbsent.guard.tick();
    }
    expect(hFutureAbsent.kills).toEqual([]);
    expect(hFutureAbsent.groupSignals).toEqual([]);
    expect(hFutureAbsent.pidSignals).toEqual([]);
    expect(hFutureAbsent.agentExceeded).toEqual([]);
    // Confirm actual budget is 10 GiB (not 2 GiB): exceeding 10 GiB * 1.15 immediately reports budgetBytes = 10 GiB.
    futureChildRss = 11.6 * GIB;
    await hFutureAbsent.guard.tick();
    expect(hFutureAbsent.kills).toHaveLength(1);
    expect(hFutureAbsent.kills[0]).toMatchObject({
      reason: 'hard-budget',
      victimRootPid: 200,
      budgetBytes: 10 * GIB,
    });
    hFutureAbsent.guard.dispose();

    // Case 2: Unchanged (pid, ts) past monotonic expiry claiming 8 GiB physFootprint with PID 9001 absent from allProcs.
    let frozenChildRss = 500 * MIB;
    const hFrozenAbsent = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            ts: 2_000,
            status: 'running',
            ageMs: 100,
            mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
          }),
        ]),
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        { pid: 200, ppid: 100, pgid: 200, rssBytes: frozenChildRss, startTime: 'T200' },
      ],
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });
    // Poll 1: records (pid=9001, ts=2_000) while Work subtree is small (600 MiB <= 2 GiB).
    await hFrozenAbsent.guard.tick();
    expect(hFrozenAbsent.kills).toEqual([]);
    // Expire unchanged (pid, ts) monotonically and grow Work to 3 GiB -> budget stays 10 GiB, zero kills across 3 polls.
    hFrozenAbsent.advanceTime(HEARTBEAT_MAX_AGE_MS + 1);
    frozenChildRss = 2.9 * GIB;
    for (let i = 0; i < 3; i += 1) {
      await hFrozenAbsent.guard.tick();
    }
    expect(hFrozenAbsent.kills).toEqual([]);
    expect(hFrozenAbsent.groupSignals).toEqual([]);
    expect(hFrozenAbsent.pidSignals).toEqual([]);
    expect(hFrozenAbsent.agentExceeded).toEqual([]);
    hFrozenAbsent.guard.dispose();

    // Case 3: Rejected heartbeat (future-dated AND expired unchanged (pid, ts)) with PID 9001 present in allProcs at 1 GiB live OS RSS ->
    // budget uses 1 GiB (9 GiB budget), NOT stale 8 GiB (2 GiB budget) and NOT 0 (10 GiB budget).
    let liveEngineAgeMs = -500;
    let liveEngineChildRss = 2.9 * GIB; // 3 GiB total (< 9 GiB budget, > 2 GiB stale budget).
    const hPresent = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            ts: 2_000,
            status: 'running',
            ageMs: liveEngineAgeMs,
            mem: { physFootprint: 8 * GIB, rss: 8 * GIB, active: 8 * GIB, cache: 0 },
          }),
        ]),
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        { pid: 200, ppid: 100, pgid: 200, rssBytes: liveEngineChildRss, startTime: 'T200' },
        { pid: 9001, ppid: 1, pgid: 9001, rssBytes: 1 * GIB, startTime: 'T9001' },
      ],
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });
    // Future-dated (ageMs < 0): 3 polls at 3 GiB -> zero kills.
    for (let i = 0; i < 3; i += 1) {
      await hPresent.guard.tick();
    }
    expect(hPresent.kills).toEqual([]);

    // Advance past monotonic expiry and let ageMs look small (100ms) with unchanged ts=2_000:
    // still rejected -> still uses live OS RSS 1 GiB (9 GiB budget), so 3 GiB has zero kills across 3 polls.
    hPresent.advanceTime(HEARTBEAT_MAX_AGE_MS + 1);
    liveEngineAgeMs = 100;
    for (let i = 0; i < 3; i += 1) {
      await hPresent.guard.tick();
    }
    expect(hPresent.kills).toEqual([]);

    // Grow Work to 9.5 GiB (above 9 GiB budget with 1 GiB live engine, below 10 GiB zero-engine budget) ->
    // 2 consecutive mild-breach polls confirm kill with exact budgetBytes = 9 GiB.
    liveEngineChildRss = 9.4 * GIB;
    await hPresent.guard.tick();
    expect(hPresent.kills).toEqual([]);
    await hPresent.guard.tick();
    expect(hPresent.kills).toHaveLength(1);
    expect(hPresent.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      budgetBytes: 9 * GIB,
    });
    expect(hPresent.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);
    hPresent.guard.dispose();
  });

  it('still runs Trigger B critical-pressure cleanup on the same poll when Trigger A aborts on fresh scan', async () => {
    vi.useFakeTimers();
    // 16 GiB host, no engine -> 10 GiB budget; critical host pressure.
    // Scan 1: transient sibling A (pid 200, 9 GiB) + persistent tool B (pid 300, 3 GiB) -> total 12.1 GiB > 11.5 GiB (immediate Trigger A).
    // Scan 2+ (fresh scans): A exited, leaving only B at 3 GiB (3.1 GiB <= 10 GiB budget) -> Trigger A aborts ->
    // Trigger B MUST still run on the same poll and send SIGTERM to B with reason 'host-pressure'!
    let scan = 0;
    const h = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () => null,
      sampleAllProcs: async () => {
        scan += 1;
        if (scan === 1) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
            { pid: 200, ppid: 100, pgid: 200, rssBytes: 9 * GIB, startTime: 'T200' },
            { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' },
          ];
        }
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' },
        ];
      },
      samplePressure: async () => ({ pressure: 'critical', swapUsedBytes: 0 }),
    });
    h.aliveGroups.add(300);

    await h.guard.tick();
    expect(scan).toBe(3);
    expect(h.agentExceeded).toEqual([]);
    expect(h.pidSignals).toEqual([]);
    expect(h.groupSignals).toEqual([{ pgid: 300, signal: 'SIGTERM' }]);
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'host-pressure',
      target: 'child-subtree',
      victimRootPid: 300,
      victimPids: [300],
      victimPgids: [300],
      victimBytes: 3 * GIB,
      budgetBytes: 10 * GIB,
      pressure: 'critical',
    });

    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS);
    expect(h.groupSignals).toEqual([
      { pgid: 300, signal: 'SIGTERM' },
      { pgid: 300, signal: 'SIGKILL' },
    ]);
    expect(h.groupSignals.some((s) => s.pgid === 200)).toBe(false);
    h.guard.dispose();
  });

  it('abandons SIGTERM when a local engine exits or critical pressure clears before the pre-SIGTERM verification scan', async () => {
    vi.useFakeTimers();

    // Case 1a (child hard-budget): 16 GiB host (6 GiB reserves -> 10 GiB unloaded, 2 GiB with 8 GiB engine).
    // Scan 1 sees 8 GiB engine (pid 9001) + 3 GiB tool (pid 200) -> 3.1 GiB > 2 GiB * 1.15 triggers hard-budget.
    // Scan 2 (pre-SIGTERM fresh scan): engine 9001 has exited -> fresh budget rises to 10 GiB -> SIGTERM abandoned!
    let budgetScan = 0;
    const hBudget = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            status: 'running',
            ageMs: 100,
            mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
          }),
        ]),
      sampleAllProcs: async () => {
        budgetScan += 1;
        const procs: ProcessInfo[] = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' },
        ];
        if (budgetScan === 1) {
          procs.push({ pid: 9001, ppid: 1, pgid: 9001, rssBytes: 8 * GIB, startTime: 'T9001' });
        }
        return procs;
      },
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });
    hBudget.aliveGroups.add(200);

    await hBudget.guard.tick();
    expect(budgetScan).toBe(2);
    expect(hBudget.kills).toEqual([]);
    expect(hBudget.groupSignals).toEqual([]);
    expect(hBudget.pidSignals).toEqual([]);
    expect(hBudget.agentExceeded).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hBudget.groupSignals).toEqual([]);
    expect(hBudget.pidSignals).toEqual([]);
    hBudget.guard.dispose();

    // Case 1b (agent fallback): root holds 3 GiB with no children; 8 GiB engine exits before pre-fallback fresh scan ->
    // fresh budget rises from 2 GiB to 10 GiB -> agent fallback is abandoned!
    let fallbackScan = 0;
    const hFallback = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () =>
        makeLive([
          makeProc({
            pid: 9001,
            status: 'running',
            ageMs: 100,
            mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
          }),
        ]),
      sampleAllProcs: async () => {
        fallbackScan += 1;
        const procs: ProcessInfo[] = [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 3 * GIB, startTime: 'T100' },
        ];
        if (fallbackScan <= 2) {
          procs.push({ pid: 9001, ppid: 1, pgid: 9001, rssBytes: 8 * GIB, startTime: 'T9001' });
        }
        return procs;
      },
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });

    await hFallback.guard.tick();
    await hFallback.guard.tick();
    expect(fallbackScan).toBe(3);
    expect(hFallback.agentExceeded).toEqual([]);
    expect(hFallback.kills).toEqual([]);
    hFallback.guard.dispose();

    // Case 2 (host-pressure): Trigger A aborts after transient 9 GiB sibling exits; Trigger B re-probes pressure
    // and sees pressure recovered to 'normal' -> SIGTERM is abandoned!
    let pressureScan = 0;
    let pressureCalls = 0;
    const hPressure = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () => null,
      sampleAllProcs: async () => {
        pressureScan += 1;
        if (pressureScan === 1) {
          return [
            { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
            { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
            { pid: 200, ppid: 100, pgid: 200, rssBytes: 9 * GIB, startTime: 'T200' },
            { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' },
          ];
        }
        return [
          { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
          { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
          { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' },
        ];
      },
      samplePressure: async () => {
        pressureCalls += 1;
        return { pressure: pressureCalls === 1 ? 'critical' : 'normal', swapUsedBytes: 0 };
      },
    });
    hPressure.aliveGroups.add(300);

    await hPressure.guard.tick();
    expect(pressureCalls).toBe(2);
    expect(hPressure.kills).toEqual([]);
    expect(hPressure.groupSignals).toEqual([]);
    expect(hPressure.pidSignals).toEqual([]);
    expect(hPressure.agentExceeded).toEqual([]);
    await vi.advanceTimersByTimeAsync(GRACE_KILL_MS * 2);
    expect(hPressure.groupSignals).toEqual([]);
    expect(hPressure.pidSignals).toEqual([]);
    hPressure.guard.dispose();
  });

  it('keeps charging a verified wedged engine OS RSS past 300s dead status and heartbeat removal until exit or PID reuse', async () => {
    vi.useFakeTimers();

    // 16 GiB host (6 GiB reserves -> 10 GiB unloaded, 2 GiB while 8 GiB engine is live).
    let currentLive: RuntimeLive | null = makeLive([
      makeProc({
        pid: 9001,
        ts: 100_000,
        status: 'running',
        ageMs: 100,
        mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
      }),
    ]);
    let engineProc: ProcessInfo | null = {
      pid: 9001,
      ppid: 1,
      pgid: 9001,
      rssBytes: 8 * GIB,
      startTime: 'T9001',
    };
    let toolProc: ProcessInfo = {
      pid: 200,
      ppid: 100,
      pgid: 200,
      rssBytes: 500 * MIB,
      startTime: 'T200',
    };

    const h = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () => currentLive,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        toolProc,
        ...(engineProc === null ? [] : [engineProc]),
      ],
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });

    // Poll 1: fresh 8 GiB engine heartbeat verified in allProcs -> records (9001, 'T9001') in knownEngines.
    await h.guard.tick();
    expect(h.kills).toEqual([]);

    // Poll 2: heartbeat ages to 300_000 ms (status: 'dead') while (9001, 'T9001') stays alive at 8 GiB RSS ->
    // budget STILL charges 8 GiB (2 GiB budget), so a 3 GiB tool triggers hard-budget immediately with budgetBytes = 2 GiB!
    h.advanceTime(300_000);
    currentLive = makeLive([
      makeProc({
        pid: 9001,
        ts: 100_000,
        status: 'dead',
        ageMs: 300_000,
        mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
      }),
    ]);
    toolProc = { pid: 200, ppid: 100, pgid: 200, rssBytes: 3 * GIB, startTime: 'T200' };
    await h.guard.tick();
    expect(h.kills).toHaveLength(1);
    expect(h.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      budgetBytes: 2 * GIB,
    });
    expect(h.groupSignals).toEqual([{ pgid: 200, signal: 'SIGTERM' }]);

    // Poll 3: dead heartbeat file is cleaned up and disappears from localLive.processes completely while (9001, 'T9001')
    // remains alive at 8 GiB RSS -> synthesized OS-RSS entry STILL charges 8 GiB (2 GiB budget)!
    h.advanceTime(60_000);
    currentLive = makeLive([]);
    toolProc = { pid: 300, ppid: 100, pgid: 300, rssBytes: 3 * GIB, startTime: 'T300' };
    await h.guard.tick();
    expect(h.kills).toHaveLength(2);
    expect(h.kills[1]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 300,
      budgetBytes: 2 * GIB,
    });
    expect(h.groupSignals).toEqual([
      { pgid: 200, signal: 'SIGTERM' },
      { pgid: 300, signal: 'SIGTERM' },
    ]);

    // Poll 4a: wedged engine exits -> 8 GiB charge is removed immediately (budget rises to 10 GiB).
    engineProc = null;
    toolProc = { pid: 400, ppid: 100, pgid: 400, rssBytes: 3 * GIB, startTime: 'T400' };
    for (let i = 0; i < 3; i += 1) {
      await h.guard.tick();
    }
    expect(h.kills).toHaveLength(2);
    // Confirm actual budget is now 10 GiB.
    toolProc = { pid: 400, ppid: 100, pgid: 400, rssBytes: 11.6 * GIB, startTime: 'T400' };
    await h.guard.tick();
    expect(h.kills).toHaveLength(3);
    expect(h.kills[2]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 400,
      budgetBytes: 10 * GIB,
    });
    h.guard.dispose();

    // Poll 4b: PID 9001 is recycled with a new startTime at 8 GiB RSS -> 8 GiB charge is removed immediately!
    let recycledLive: RuntimeLive = makeLive([
      makeProc({
        pid: 9001,
        ts: 100_000,
        status: 'running',
        ageMs: 100,
        mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
      }),
    ]);
    let recycledStartTime = 'T9001';
    let recycledToolRss = 500 * MIB;
    const hRecycled = setupGuard({
      totalRamBytes: 16 * GIB,
      live: () => recycledLive,
      sampleAllProcs: async () => [
        { pid: 10, ppid: 1, pgid: 10, rssBytes: 100 * MIB, startTime: 'T10' },
        { pid: 100, ppid: 10, pgid: 10, rssBytes: 100 * MIB, startTime: 'T100' },
        { pid: 200, ppid: 100, pgid: 200, rssBytes: recycledToolRss, startTime: 'T200' },
        { pid: 9001, ppid: 1, pgid: 9001, rssBytes: 8 * GIB, startTime: recycledStartTime },
      ],
      pressure: () => ({ pressure: 'normal', swapUsedBytes: 0 }),
    });

    await hRecycled.guard.tick();
    expect(hRecycled.kills).toEqual([]);

    // Engine exits and PID 9001 is recycled with a different startTime while stale dead heartbeat lingers -> charge dropped!
    hRecycled.advanceTime(300_000);
    recycledStartTime = 'T9001_RECYCLED';
    recycledLive = makeLive([
      makeProc({
        pid: 9001,
        ts: 100_000,
        status: 'dead',
        ageMs: 300_000,
        mem: { physFootprint: 8 * GIB, rss: 8 * GIB },
      }),
    ]);
    recycledToolRss = 3 * GIB;
    for (let i = 0; i < 3; i += 1) {
      await hRecycled.guard.tick();
    }
    expect(hRecycled.kills).toEqual([]);
    recycledToolRss = 11.6 * GIB;
    await hRecycled.guard.tick();
    expect(hRecycled.kills).toHaveLength(1);
    expect(hRecycled.kills[0]).toMatchObject({
      reason: 'hard-budget',
      target: 'child-subtree',
      victimRootPid: 200,
      budgetBytes: 10 * GIB,
    });
    hRecycled.guard.dispose();
  });
});

describe('AgentHost Work memory integration', () => {
  it('injects NODE_OPTIONS heap cap from local live state and toggles/stops the Work memory guard', async () => {
    const capturedEnv: Array<Record<string, string>> = [];
    const activeTransitions: boolean[] = [];
    let guardStarted = 0;
    let guardStopped = 0;
    let createdGuardOpts: AgentMemoryGuardOptions | null = null;

    const { spawnAgent } = await import('../src/chat/acp/process.js');
    const fake = await fakeHost('work-always', {
      mode: 'work',
      env: { NODE_OPTIONS: '--inspect' },
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'done' },
              { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
      spawn: (cmd) => {
        capturedEnv.push({ ...cmd.env });
        return spawnAgent(cmd);
      },
      readLocalLive: async () => makeLive([makeProc({ mem: { physFootprint: 10 * GIB } })]),
      memoryGuard: (options) => {
        createdGuardOpts = options;
        const guard = new AgentMemoryGuard({
          ...options,
          sampleTree: async () => null,
          samplePressure: async () => null,
        });
        const origStart = guard.start.bind(guard);
        const origSetActive = guard.setActive.bind(guard);
        const origStop = guard.stop.bind(guard);
        guard.start = () => {
          guardStarted += 1;
          origStart();
        };
        guard.setActive = (active) => {
          activeTransitions.push(active);
          origSetActive(active);
        };
        guard.stop = () => {
          guardStopped += 1;
          origStop();
        };
        return guard;
      },
    });

    try {
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b', cwd: fake.project });
      expect(capturedEnv).toHaveLength(1);
      const nodeOptions = capturedEnv[0]!.NODE_OPTIONS ?? '';
      const prefix = '--max-old-space-size=';
      expect(nodeOptions.startsWith(prefix)).toBe(true);
      const capText = nodeOptions.slice(prefix.length);
      expect(capText.length).toBeGreaterThan(0);
      expect(Array.from(capText).every((ch) => ch >= '0' && ch <= '9')).toBe(true);
      expect(nodeOptions).not.toContain('--inspect');
      expect(createdGuardOpts).not.toBeNull();
      expect(createdGuardOpts!.rootPid).toBeGreaterThan(1);
      expect(guardStarted).toBe(1);

      const started = fake.host.startTurn(sessionId, 'hi', { modelId: 'qwen3.5-4b', cwd: fake.project });
      expect(activeTransitions).toContain(true);
      await started.done;
      expect(activeTransitions.at(-1)).toBe(false);
    } finally {
      await fake.close();
    }
    expect(guardStopped).toBeGreaterThanOrEqual(1);

    // Future-dated / stale heartbeats must be filtered out before computing initial NODE_OPTIONS.
    const staleCapturedEnv: Array<Record<string, string>> = [];
    const expectedUnloadedMb = computeAgentMemoryBudget({
      totalRamBytes: totalmem(),
      localLive: null,
    }).nodeMaxOldSpaceMb;
    const staleFake = await fakeHost('work-always', {
      mode: 'work',
      spawn: (cmd) => {
        staleCapturedEnv.push({ ...cmd.env });
        return spawnAgent(cmd);
      },
      readLocalLive: async () =>
        makeLive([
          makeProc({ pid: 9001, status: 'running', ageMs: -500, mem: { physFootprint: totalmem() } }),
          makeProc({
            pid: 9002,
            status: 'running',
            ageMs: HEARTBEAT_MAX_AGE_MS + 1,
            mem: { physFootprint: totalmem() },
          }),
        ]),
      memoryGuard: false,
    });
    try {
      await staleFake.host.createSession({ modelId: 'qwen3.5-4b', cwd: staleFake.project });
      expect(staleCapturedEnv).toHaveLength(1);
      expect(expectedUnloadedMb).toBeLessThanOrEqual(COLD_START_MAX_OLD_SPACE_MB);
      expect(staleCapturedEnv[0]!.NODE_OPTIONS).toBe(`--max-old-space-size=${expectedUnloadedMb}`);
    } finally {
      await staleFake.close();
    }
  });

  it('keeps identity-verified descendant SIGKILL alive when killForMemoryLimit() causes early mlx-agent exit', async () => {
    const groupSignals: Array<{ pgid: number; signal: NodeJS.Signals }> = [];
    const pidSignals: Array<{ pid: number; signal: NodeJS.Signals }> = [];
    const created: { guard: AgentMemoryGuard | null } = { guard: null };
    let agentPid = 0;
    let agentExited = false;

    const fake = await fakeHost('work-always', {
      mode: 'work',
      readLocalLive: async () => makeLive([makeProc({ mem: { physFootprint: 30 * GIB } })]),
      memoryGuard: (options) => {
        agentPid = options.rootPid;
        const guard = new AgentMemoryGuard({
          ...options,
          totalMemoryBytes: () => 32 * GIB,
          graceKillMs: 80,
          activePollMs: 60_000,
          idlePollMs: 60_000,
          sampleAllProcs: async () =>
            agentExited
              ? [
                  { pid: process.pid, ppid: 1, pgid: process.pid, rssBytes: 100 * MIB, startTime: 'T0' },
                  // mlx-agent exited; SIGTERM-ignoring descendant 77777 survived and reparented to PID 1.
                  { pid: 77777, ppid: 1, pgid: 77777, rssBytes: 50 * MIB, startTime: 'T_CHILD' },
                ]
              : [
                  { pid: process.pid, ppid: 1, pgid: process.pid, rssBytes: 100 * MIB, startTime: 'T0' },
                  { pid: agentPid, ppid: process.pid, pgid: agentPid, rssBytes: 4 * GIB, startTime: 'T_AGENT' },
                  { pid: 77777, ppid: agentPid, pgid: 77777, rssBytes: 50 * MIB, startTime: 'T_CHILD' },
                ],
          samplePressure: async () => null,
          signalGroup: (pgid, signal) => groupSignals.push({ pgid, signal }),
          signalPid: (pid, signal) => pidSignals.push({ pid, signal }),
          isGroupAlive: (pgid) => pgid === 77777,
          isPidAlive: (pid) => pid === 77777,
        });
        created.guard = guard;
        return guard;
      },
    });

    try {
      await fake.host.createSession({ modelId: 'qwen3.5-4b', cwd: fake.project });
      expect(created.guard).not.toBeNull();
      // 2 consecutive ticks above budget -> terminateAgentFallback -> killForMemoryLimit -> mlx-agent exits.
      await created.guard!.tick();
      expect(groupSignals).toEqual([]);
      await created.guard!.tick();
      expect(groupSignals).toEqual([{ pgid: 77777, signal: 'SIGTERM' }]);
      agentExited = true;

      // Wait for real mlx-agent kill + onExit() (which calls guard.stop()) + 80ms grace escalation.
      await vi.waitFor(
        () => {
          expect(groupSignals).toEqual([
            { pgid: 77777, signal: 'SIGTERM' },
            { pgid: 77777, signal: 'SIGKILL' },
          ]);
        },
        { timeout: 3_000 },
      );
      expect(pidSignals).toEqual([]);
    } finally {
      created.guard?.dispose();
      await fake.close();
    }
  });

  it('uses the guard monotonic clock instead of AgentHost wall clock so a wall-clock rollback still detects a fresh +5 GiB swap spike', async () => {
    let wallNow = 1_000_000;
    let swapUsedBytes = 1 * GIB;
    let capturedOpts: AgentMemoryGuardOptions | null = null;
    const created: { guard: AgentMemoryGuard | null } = { guard: null };
    const kills: MemoryGuardKillEvent[] = [];
    const groupSignals: Array<{ pgid: number; signal: NodeJS.Signals }> = [];

    const fake = await fakeHost('work-always', {
      mode: 'work',
      now: () => wallNow,
      memoryGuard: (options) => {
        capturedOpts = options;
        const guard = new AgentMemoryGuard({
          ...options,
          totalMemoryBytes: () => 128 * GIB,
          activePollMs: 60_000,
          idlePollMs: 60_000,
          sampleAllProcs: async () => [
            { pid: process.pid, ppid: 1, pgid: process.pid, rssBytes: 100 * MIB, startTime: 'T0' },
            { pid: options.rootPid, ppid: process.pid, pgid: options.rootPid, rssBytes: 100 * MIB, startTime: 'TA' },
            { pid: 500, ppid: options.rootPid, pgid: 500, rssBytes: 3 * GIB, startTime: 'T500' },
          ],
          samplePressure: async () => ({ pressure: 'normal', swapUsedBytes }),
          signalGroup: (pgid, signal) => groupSignals.push({ pgid, signal }),
          signalPid: () => {},
          isGroupAlive: () => false,
          isPidAlive: () => false,
          onKill: (event) => kills.push(event),
        });
        created.guard = guard;
        return guard;
      },
    });

    try {
      await fake.host.createSession({ modelId: 'qwen3.5-4b', cwd: fake.project });
      expect(capturedOpts).not.toBeNull();
      expect(capturedOpts!.now).toBeUndefined();
      expect(created.guard).not.toBeNull();

      let monoNow = 10_000;
      const perfSpy = vi.spyOn(performance, 'now').mockImplementation(() => monoNow);
      try {
        // Baseline sample at 1 GiB swap.
        await created.guard!.tick();
        expect(kills).toEqual([]);

        // Wall clock rolls back 5 seconds while monotonic performance.now() moves forward 1 second.
        wallNow -= 5_000;
        monoNow += 1_000;
        swapUsedBytes = 6 * GIB;

        await created.guard!.tick();
        expect(kills).toHaveLength(1);
        expect(kills[0]).toMatchObject({
          reason: 'swap-spike',
          target: 'child-subtree',
          victimRootPid: 500,
          swapSpikeBytes: 5 * GIB,
        });
        expect(groupSignals).toEqual([{ pgid: 500, signal: 'SIGTERM' }]);
        expect(perfSpy).toHaveBeenCalled();
      } finally {
        perfSpy.mockRestore();
      }
    } finally {
      created.guard?.dispose();
      await fake.close();
    }
  });
});
