import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { RuntimeLiveFile as WriterLiveFile } from '../../server/src/runtime-trace.js';
import type { IngestSummary } from '../src/api/context.js';
import {
  classifyProcess,
  createLiveWatcher,
  DEAD_LISTED_MS,
  deriveEngineStatus,
  LIVE_DEAD_AFTER_MS,
  parseLiveFile,
  parseStateCache,
  parseStateNamespaces,
  parseSupervisorFile,
  pidAlive,
  type LiveEvent,
  type LiveWatcher,
} from '../src/live.js';

const T = Date.UTC(2026, 10, 10, 12);

/** Typed against the writer's own type, so a field renamed on either side fails the typecheck. */
function liveFile(pid: number, extra: Partial<WriterLiveFile> = {}): WriterLiveFile {
  return {
    v: 3,
    pid,
    startedAt: T - 60_000,
    ts: T,
    intervalMs: 1000,
    host: 'desktop',
    version: '0.0.21',
    port: 8765,
    formFactor: 'laptop',
    persistPagedCache: true,
    coldCapture: { blocks: 63_125, ms: 10_000 },
    stateCache: { dir: null, limitBytes: null },
    health: 'ok',
    mem: { active: 1, peak: 2, cache: 3, wiredLimit: 4, rss: 5 },
    governor: null,
    work: { ms: { loading: 4000, waiting: 12, prepare: 410, prefill: 1530, decode: 21_700, running: 90 } },
    rates: { windowMs: 10_000, outputTps: 42.5, prefillTps: 1135.4 },
    loading: [],
    counters: { ok: 1, error: 0, cancelled: 0, outputTokens: 100, loads: 1, rejected: 0 },
    models: [
      {
        name: 'Qwen3.6-35B-A3B-4bit',
        modelType: 'qwen3_5_moe',
        ctxWindow: 262144,
        paged: true,
        maxConcurrent: 4,
        loadedAt: T - 50_000,
        loadMs: 4000,
        inFlight: 1,
        queued: 0,
        queueLimit: 32,
        pool: { at: T - 1000, blockCapacity: 100, allocatedBlocks: 10, freeBlocks: 80, reclaimableBlocks: 10 },
        stateNamespace: null,
        experts: null,
        images: true,
      },
    ],
    turns: [
      {
        traceId: 'tr-1',
        model: 'claude-haiku-4-5',
        modelId: 'Qwen3.6-35B-A3B-4bit',
        ctxWindow: 262144,
        startedAt: T - 2000,
        stream: true,
        dispatch: 'start',
        phase: 'decode',
        waitMs: 4,
        slotMs: 0,
        slotReason: null,
        prepareMs: 210,
        prefillElapsedMs: 180,
        prefillOwnMs: null,
        decodeElapsedMs: 1_600,
        promptTokens: 1200,
        cachedTokens: 1000,
        prefillTotal: 200,
        prefillDone: 200,
        generatedTokens: 30,
        clientSession: 'acp-session-1',
      },
    ],
    ...extra,
  };
}

function supervisorFile(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    version: 1,
    writtenAt: T,
    mainPid: 4242,
    state: 'running',
    pid: 777,
    generation: 2,
    streak: 0,
    shortLivedFailures: 0,
    lastExit: { verdict: 'crash', code: null, signal: 'SIGKILL', atMs: T - 9000 },
    healthStatus: 'ok',
    nativeErrorCount: 20,
    nativeErrorsCapped: true,
    lastNativeErrorContext: 'array_eval',
    lastNativeErrorAt: T - 100,
    failureReason: null,
    ...extra,
  };
}

function summary(traces: number, runtime: number): IngestSummary {
  return {
    traces: { files: 0, records: traces, pruned: 0, warnings: [] },
    runtime: { files: 0, records: runtime, pruned: 0, warnings: [] },
  };
}

async function waitFor(check: () => boolean, ms = 3000): Promise<void> {
  const deadline = Date.now() + ms;
  while (!check()) {
    if (Date.now() > deadline) throw new Error('timed out waiting');
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

let base: string;
let runtimeDir: string;
let supervisorPath: string;
let watcher: LiveWatcher | undefined;

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-live-'));
  runtimeDir = join(base, 'runtime');
  mkdirSync(runtimeDir, { recursive: true });
  supervisorPath = join(base, 'desktop', 'supervisor.json');
});

afterEach(() => {
  watcher?.close();
  watcher = undefined;
  rmSync(base, { recursive: true, force: true });
});

function writeLive(pid: number, file: unknown): void {
  const path = join(runtimeDir, `live-${pid}.json`);
  writeFileSync(path, typeof file === 'string' ? file : JSON.stringify(file));
  // A fresh mtime each write: the watcher re-reads a file only when its stat changes.
  const t = (Date.now() + Math.random() * 1000) / 1000;
  utimesSync(path, t, t);
}

describe('live: judging a writer', () => {
  it('classifies running, unresponsive and dead writers', () => {
    const alive = (): boolean => true;
    const dead = (): boolean => false;
    const file = { pid: 1, ts: T, intervalMs: 1000 };
    expect(classifyProcess(file, T + 4500, alive)).toBe('running');
    expect(classifyProcess(file, T + 4501, alive)).toBe('unresponsive');
    expect(classifyProcess({ ...file, intervalMs: 5000 }, T + 16_500, alive)).toBe('running');
    expect(classifyProcess(file, T + 100, dead)).toBe('dead');
  });

  it('a stale file with a live pid turns dead after the hard limit', () => {
    const file = { pid: 1, ts: T, intervalMs: 1000 };
    expect(classifyProcess(file, T + LIVE_DEAD_AFTER_MS - 1, () => true)).toBe('unresponsive');
    expect(classifyProcess(file, T + LIVE_DEAD_AFTER_MS, () => true)).toBe('dead');
  });

  it('derives the headline status in precedence order', () => {
    const run = { status: 'running' as const, health: 'ok' as const };
    const loading = { status: 'running' as const, health: 'loading' as const };
    const stuck = { status: 'unresponsive' as const, health: 'ok' as const };
    const gone = { status: 'dead' as const, health: 'ok' as const };
    expect(deriveEngineStatus({ state: 'lying' }, [loading, run])).toBe('untrusted');
    expect(deriveEngineStatus({ state: 'restarting' }, [run, loading])).toBe('loading');
    expect(deriveEngineStatus({ state: 'failed' }, [run])).toBe('running');
    expect(deriveEngineStatus({ state: 'restarting' }, [stuck])).toBe('restarting');
    expect(deriveEngineStatus({ state: 'starting' }, [])).toBe('starting');
    expect(deriveEngineStatus({ state: 'failed' }, [gone])).toBe('failed');
    expect(deriveEngineStatus(null, [stuck, gone])).toBe('unresponsive');
    expect(deriveEngineStatus({ state: 'stopped' }, [gone])).toBe('stopped');
    expect(deriveEngineStatus(null, [])).toBe('stopped');
  });

  it('ignores a supervisor file whose main pid is dead', async () => {
    expect(parseSupervisorFile(supervisorFile(), () => true)).toMatchObject({
      state: 'running',
      nativeErrorsCapped: true,
      lastExit: { verdict: 'crash', signal: 'SIGKILL' },
    });
    expect(parseSupervisorFile(supervisorFile(), () => false)).toBeNull();
    expect(parseSupervisorFile(supervisorFile({ state: 'zombie' }), () => true)).toBeNull();
    expect(parseSupervisorFile(supervisorFile({ streak: undefined }), () => true)).toBeNull();

    mkdirSync(join(base, 'desktop'), { recursive: true });
    writeFileSync(supervisorPath, JSON.stringify(supervisorFile({ state: 'failed' })));
    const live = (mainAlive: boolean): LiveWatcher =>
      createLiveWatcher({
        runtimeDir,
        supervisorPath,
        ingest: async () => summary(0, 0),
        now: () => T,
        isAlive: (pid) => (pid === 4242 ? mainAlive : true),
      });
    const withMain = live(true);
    const withoutMain = live(false);
    try {
      expect((await withMain.readNow()).status).toBe('failed');
      const snapshot = await withoutMain.readNow();
      expect(snapshot.supervisor).toBeNull();
      expect(snapshot.status).toBe('stopped');
    } finally {
      withMain.close();
      withoutMain.close();
    }
  });

  it('reads the failure reason: a string up to 300 characters, null, or no reason when absent', () => {
    const reason = 'The models folder /h/.mlx-node/models is a link to /Volumes/Disk/models, which is not available.';
    expect(parseSupervisorFile(supervisorFile({ state: 'failed', failureReason: reason }), () => true)).toMatchObject({
      state: 'failed',
      failureReason: reason,
    });
    expect(parseSupervisorFile(supervisorFile(), () => true)?.failureReason).toBeNull();
    expect(parseSupervisorFile(supervisorFile({ failureReason: 'x'.repeat(300) }), () => true)?.failureReason).toBe(
      'x'.repeat(300),
    );
    // Mutation: accept any length → red.
    expect(
      parseSupervisorFile(supervisorFile({ failureReason: 'x'.repeat(301) }), () => true)?.failureReason,
    ).toBeNull();
    const older = supervisorFile({ state: 'failed', streak: 6 });
    delete older.failureReason;
    expect(parseSupervisorFile(older, () => true)).toMatchObject({ state: 'failed', streak: 6, failureReason: null });
    expect(parseSupervisorFile(supervisorFile({ failureReason: 7 }), () => true)).toBeNull();
  });

  it('the default liveness probe does not import the server package', () => {
    const source = readFileSync(new URL('../src/live.ts', import.meta.url), 'utf8');
    const specifiers: string[] = [];
    for (const line of source.split('\n')) {
      if (!line.startsWith('import ')) continue;
      const open = line.lastIndexOf("'", line.length - 3);
      const close = line.lastIndexOf("'");
      if (open >= 0 && close > open) specifiers.push(line.slice(open + 1, close));
    }
    expect(specifiers.length).toBeGreaterThan(0);
    for (const spec of specifiers) expect(spec.startsWith('@mlx-node/')).toBe(false);
    expect(pidAlive(process.pid)).toBe(true);
    expect(pidAlive(2 ** 30)).toBe(false);
  });
});

describe('live: watcher', () => {
  it('reads a heartbeat into a process row', async () => {
    writeLive(31, liveFile(31));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T + 500,
      isAlive: () => true,
    });
    const snapshot = await watcher.readNow();
    expect(snapshot.status).toBe('running');
    expect(snapshot.supervisor).toBeNull();
    expect(snapshot.processes).toHaveLength(1);
    const { v: _v, stateCache: _state, models, ...fields } = liveFile(31);
    const liveModels = models.map(({ stateNamespace: _namespace, ...model }) => model);
    expect(snapshot.processes[0]).toEqual({ ...fields, models: liveModels, status: 'running', ageMs: 500 });
  });

  it('a heartbeat of an older engine (v1, v2) lists no process and breaks nothing', async () => {
    writeLive(31, liveFile(31));
    writeLive(32, { ...liveFile(32), v: 1, loading: null });
    writeLive(33, { ...liveFile(33), v: 2, decodeTps: 42.5 });
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T + 500,
      isAlive: () => true,
    });
    const snapshot = await watcher.readNow();
    expect(snapshot.processes.map((p) => p.pid)).toEqual([31]);
    expect(existsSync(join(runtimeDir, 'live-32.json'))).toBe(true);
  });

  it('reads the three waiting phases and their timers', () => {
    const turn = liveFile(31).turns[0]!;
    const turns = [
      { ...turn, traceId: 'busy', phase: 'queued' as const, waitMs: 75_070, slotMs: null, prepareMs: null },
      { ...turn, traceId: 'slot', phase: 'slot' as const, waitMs: 3, slotMs: 1_500, prepareMs: 0 },
      { ...turn, traceId: 'prep', phase: 'prepare' as const, waitMs: 2, slotMs: 0, prepareMs: 4_000 },
    ];
    const parsed = parseLiveFile(liveFile(31, { turns }));
    expect(parsed?.turns.map((t) => [t.traceId, t.phase, t.waitMs, t.slotMs, t.prepareMs])).toEqual([
      ['busy', 'queued', 75_070, null, null],
      ['slot', 'slot', 3, 1_500, 0],
      ['prep', 'prepare', 2, 0, 4_000],
    ]);
  });

  it('reads prefillOwnMs on live turns and falls back to null when absent or malformed', () => {
    const turn = liveFile(31).turns[0]!;
    const { prefillOwnMs: _own, ...older } = turn;
    const turns = [
      { ...turn, traceId: 'gpu', prefillElapsedMs: 2000, prefillOwnMs: 320 },
      { ...older, traceId: 'older' },
      { ...turn, traceId: 'neg', prefillOwnMs: -5 },
      { ...turn, traceId: 'bad', prefillOwnMs: 'fast' as unknown as number },
    ];
    const parsed = parseLiveFile(liveFile(31, { turns }));
    expect(parsed?.turns.map((t) => [t.traceId, t.prefillElapsedMs, t.prefillOwnMs])).toEqual([
      ['gpu', 2000, 320],
      ['older', 180, null],
      ['neg', 180, null],
      ['bad', 180, null],
    ]);
  });

  it("reads the session a turn's client named; an older engine, a blank or an overlong one reads as none", () => {
    const turn = liveFile(31).turns[0]!;
    const { clientSession: _session, ...older } = turn;
    const turns = [
      turn,
      { ...older, traceId: 'older' },
      { ...turn, traceId: 'blank', clientSession: '' },
      { ...turn, traceId: 'long', clientSession: 'x'.repeat(129) },
      { ...turn, traceId: 'number', clientSession: 7 },
    ];
    const parsed = parseLiveFile({ ...liveFile(31), turns });
    expect(parsed?.turns.map((t) => [t.traceId, t.clientSession])).toEqual([
      ['tr-1', 'acp-session-1'],
      ['older', null],
      ['blank', null],
      ['long', null],
      ['number', null],
    ]);
  });

  it('preserves clientSource delegate and omits absent or unrecognized clientSource values', () => {
    const turn = liveFile(31).turns[0]!;
    const turns = [
      { ...turn, traceId: 'delegate', clientSource: 'delegate' },
      { ...turn, traceId: 'absent' },
      { ...turn, traceId: 'unknown', clientSource: 'agent' },
      { ...turn, traceId: 'blank', clientSource: '' },
      { ...turn, traceId: 'null', clientSource: null },
      { ...turn, traceId: 'number', clientSource: 42 },
    ];
    const parsed = parseLiveFile({ ...liveFile(31), turns });
    expect(parsed).not.toBeNull();
    expect(parsed?.turns.map((t) => [t.traceId, 'clientSource' in t, t.clientSource])).toEqual([
      ['delegate', true, 'delegate'],
      ['absent', false, undefined],
      ['unknown', false, undefined],
      ['blank', false, undefined],
      ['null', false, undefined],
      ['number', false, undefined],
    ]);
  });

  it('reads slotReason defensively; exclusive round-trips while absent or unknown values degrade to null', () => {
    const turn = liveFile(31).turns[0]!;
    const { slotReason: _reason, ...older } = turn;
    const turns = [
      { ...turn, traceId: 'exclusive', phase: 'slot' as const, slotMs: 1_500, slotReason: 'exclusive' as const },
      { ...turn, traceId: 'none', phase: 'slot' as const, slotMs: 500, slotReason: null },
      { ...older, traceId: 'older', phase: 'slot' as const, slotMs: 500 },
      { ...turn, traceId: 'unknown', phase: 'slot' as const, slotMs: 500, slotReason: 'memory' },
      { ...turn, traceId: 'number', phase: 'slot' as const, slotMs: 500, slotReason: 7 },
    ];
    const parsed = parseLiveFile({ ...liveFile(31), turns });
    expect(parsed).not.toBeNull();
    expect(parsed?.turns.map((t) => [t.traceId, t.slotReason])).toEqual([
      ['exclusive', 'exclusive'],
      ['none', null],
      ['older', null],
      ['unknown', null],
      ['number', null],
    ]);
  });

  it('reads the experts a model holds in memory; an older engine or a malformed value reads as none, the model stays', () => {
    const model = liveFile(31).models[0]!;
    const { experts: _experts, ...older } = model;
    const rows = [
      { ...model, name: 'partial', experts: { inMemory: 409, total: 512, streaming: true } },
      { ...model, name: 'direct', experts: { inMemory: 512, total: 512, streaming: false } },
      { ...model, name: 'rows', experts: { inMemory: 0, total: 512, streaming: true } },
      { ...model, name: 'none', experts: null },
      { ...older, name: 'older' },
      { ...model, name: 'over', experts: { inMemory: 513, total: 512, streaming: true } },
      { ...model, name: 'zero', experts: { inMemory: 0, total: 0, streaming: true } },
      { ...model, name: 'half', experts: { inMemory: 4.5, total: 512, streaming: true } },
      { ...model, name: 'text', experts: { inMemory: 409, total: 512, streaming: 'yes' } },
    ];
    const parsed = parseLiveFile({ ...liveFile(31), models: rows });
    expect(parsed?.models.map((m) => [m.name, m.experts])).toEqual([
      ['partial', { inMemory: 409, total: 512, streaming: true }],
      ['direct', { inMemory: 512, total: 512, streaming: false }],
      ['rows', { inMemory: 0, total: 512, streaming: true }],
      ['none', null],
      ['older', null],
      ['over', null],
      ['zero', null],
      ['half', null],
      ['text', null],
    ]);
  });

  it("reads the loaded model's image answer; an older engine or a value that is not a boolean reads as null, the model stays", () => {
    const model = liveFile(31).models[0]!;
    const { images: _images, ...older } = model;
    const rows = [
      { ...model, name: 'sees', images: true },
      { ...model, name: 'blind', images: false },
      { ...older, name: 'older' },
      { ...model, name: 'unknown', images: null },
      { ...model, name: 'text', images: 'yes' },
    ];
    const parsed = parseLiveFile({ ...liveFile(31), models: rows });
    expect(parsed?.models.map((m) => [m.name, m.images])).toEqual([
      ['sees', true],
      ['blind', false],
      ['older', null],
      ['unknown', null],
      ['text', null],
    ]);
  });

  it('rejects an unknown phase, a turn without the timers, and a v1 heartbeat', () => {
    const turn = liveFile(31).turns[0]!;
    expect(parseLiveFile({ ...liveFile(31), turns: [{ ...turn, phase: 'warming' }] })).toBeNull();
    const { waitMs: _wait, ...untimed } = turn;
    expect(parseLiveFile({ ...liveFile(31), turns: [untimed] })).toBeNull();
    const v1 = {
      ...liveFile(31),
      v: 1,
      loading: { model: 'm', startedAt: T },
      turns: [{ ...untimed, slotMs: undefined, prepareMs: undefined }],
    };
    expect(parseLiveFile(v1)).toBeNull();
    expect(parseLiveFile({ ...liveFile(31), v: 1 })).toBeNull();
  });

  it("reads a v3 heartbeat: lane time by state, the window rates and each turn's two elapsed clocks", () => {
    const turn = liveFile(31).turns[0]!;
    const turns = [
      turn,
      { ...turn, traceId: 'tr-2', phase: 'prefill' as const, prefillElapsedMs: 3_000, decodeElapsedMs: null },
      { ...turn, traceId: 'tr-3', phase: 'queued' as const, prefillElapsedMs: null, decodeElapsedMs: null },
    ];
    const parsed = parseLiveFile(liveFile(31, { turns }));
    expect(parsed?.work).toEqual({
      ms: { loading: 4000, waiting: 12, prepare: 410, prefill: 1530, decode: 21_700, running: 90 },
    });
    expect(parsed?.rates).toEqual({ windowMs: 10_000, outputTps: 42.5, prefillTps: 1135.4 });
    expect(parsed?.turns.map((t) => [t.traceId, t.prefillElapsedMs, t.decodeElapsedMs])).toEqual([
      ['tr-1', 180, 1_600],
      ['tr-2', 3_000, null],
      ['tr-3', null, null],
    ]);
    // Mutation: copy the removed process-level `decodeTps` through → red.
    expect(parsed !== null && 'decodeTps' in parsed).toBe(false);
    const quiet = liveFile(31, { rates: { windowMs: 10_000, outputTps: null, prefillTps: null } });
    expect(parseLiveFile(quiet)?.rates).toEqual({ windowMs: 10_000, outputTps: null, prefillTps: null });
  });

  it('rejects a v2 heartbeat, in its own shape or in the v3 shape', () => {
    const { work: _work, rates: _rates, ...rest } = liveFile(31);
    const turns = rest.turns.map(({ prefillElapsedMs: _prefill, decodeElapsedMs: _decode, ...turn }) => turn);
    expect(parseLiveFile({ ...rest, v: 2, decodeTps: 42.5, turns })).toBeNull();
    // Mutation: a version guard that still lets v2 through → red.
    expect(parseLiveFile({ ...liveFile(31), v: 2 })).toBeNull();
    expect(parseLiveFile({ ...liveFile(31), v: 4 })).toBeNull();
  });

  it('rejects a file whose work counters or rates are malformed, or a turn without its elapsed clocks', () => {
    const file = liveFile(31);
    const ms = file.work.ms;
    const { running: _running, ...noRunning } = ms;
    // Mutations: a negative counter, a string, null or a missing member read as a number or as 0 → red.
    for (const bad of [{ ...ms, decode: -1 }, { ...ms, prefill: '1530' }, { ...ms, waiting: null }, noRunning]) {
      expect(parseLiveFile({ ...file, work: { ms: bad } })).toBeNull();
    }
    expect(parseLiveFile({ ...file, work: null })).toBeNull();
    expect(parseLiveFile({ ...file, work: ms })).toBeNull();
    const { work: _work, ...noWork } = file;
    expect(parseLiveFile(noWork)).toBeNull();
    const { rates: _rates, ...noRates } = file;
    expect(parseLiveFile(noRates)).toBeNull();
    // Mutation: accept a rate of 0 (the writer sends null for no time in the window) → red.
    for (const bad of [
      { ...file.rates, outputTps: 0 },
      { ...file.rates, prefillTps: -3 },
      { ...file.rates, outputTps: '42.5' },
      { ...file.rates, windowMs: 0 },
      { windowMs: 10_000, outputTps: 42.5 },
    ]) {
      expect(parseLiveFile({ ...file, rates: bad })).toBeNull();
    }
    // Mutation: an absent elapsed clock read as null → red.
    const { decodeElapsedMs: _decode, ...unclocked } = file.turns[0]!;
    expect(parseLiveFile({ ...file, turns: [unclocked] })).toBeNull();
    expect(parseLiveFile({ ...file, turns: [{ ...file.turns[0]!, prefillElapsedMs: 'soon' }] })).toBeNull();
    expect(parseLiveFile(file)).not.toBeNull();
  });

  it('reads every load in flight, oldest first, with its phase and steps', () => {
    const parsed = parseLiveFile(
      liveFile(31, {
        loading: [
          { model: 'Qwen3.5-4B', startedAt: T - 1000, phase: 'weights', stepsDone: null, steps: null },
          { model: 'Ornith-35B', startedAt: T - 5000, phase: 'kernels', stepsDone: 3, steps: 50 },
        ],
      }),
    );
    expect(parsed?.loading).toEqual([
      { model: 'Ornith-35B', startedAt: T - 5000, phase: 'kernels', stepsDone: 3, steps: 50 },
      { model: 'Qwen3.5-4B', startedAt: T - 1000, phase: 'weights', stepsDone: null, steps: null },
    ]);
    expect(parseLiveFile({ ...liveFile(31), loading: null })).toBeNull();
    const badPhase = { model: 'm', startedAt: T, phase: 'compile', stepsDone: 0, steps: 0 };
    expect(parseLiveFile({ ...liveFile(31), loading: [badPhase] })).toBeNull();
  });

  it('reports whether the engine has the disk cache on, and null when the engine does not say', () => {
    expect(parseLiveFile(liveFile(31))?.persistPagedCache).toBe(true);
    expect(parseLiveFile(liveFile(31, { persistPagedCache: false }))?.persistPagedCache).toBe(false);
    const { persistPagedCache: _omitted, ...older } = liveFile(31);
    expect(parseLiveFile(older)?.persistPagedCache).toBeNull();
  });

  it('reads the form factor, and null off macOS, from an older engine, or for anything else', () => {
    expect(parseLiveFile(liveFile(31))?.formFactor).toBe('laptop');
    expect(parseLiveFile(liveFile(31, { formFactor: 'desktop' }))?.formFactor).toBe('desktop');
    expect(parseLiveFile(liveFile(31, { formFactor: null }))?.formFactor).toBeNull();
    const { formFactor: _omitted, ...older } = liveFile(31);
    expect(parseLiveFile(older)?.formFactor).toBeNull();
    expect(parseLiveFile({ ...liveFile(31), formFactor: 'tablet' })?.formFactor).toBeNull();
  });

  it('reads the capture limit, and null when the cache is off, the engine does not say, or the value is malformed', () => {
    expect(parseLiveFile(liveFile(31))?.coldCapture).toEqual({ blocks: 63_125, ms: 10_000 });
    expect(parseLiveFile(liveFile(31, { coldCapture: null }))?.coldCapture).toBeNull();
    const { coldCapture: _omitted, ...older } = liveFile(31);
    expect(parseLiveFile(older)?.coldCapture).toBeNull();
    expect(parseLiveFile({ ...liveFile(31), coldCapture: { blocks: '128', ms: 250 } })?.coldCapture).toBeNull();
  });

  it('preserves optional physFootprint, peakPhysFootprint, and swapUsed on mem while degrading missing or malformed values safely', () => {
    const base = liveFile(31);
    const withAll = parseLiveFile({
      ...base,
      mem: { ...base.mem, physFootprint: 24_000_000_000, peakPhysFootprint: 28_000_000_000, swapUsed: 512_000_000 },
    });
    expect(withAll?.mem).toEqual({
      active: 1,
      peak: 2,
      cache: 3,
      wiredLimit: 4,
      rss: 5,
      physFootprint: 24_000_000_000,
      peakPhysFootprint: 28_000_000_000,
      swapUsed: 512_000_000,
    });

    // Zero is a valid non-negative reading (e.g. zero host swap).
    const withZero = parseLiveFile({
      ...base,
      mem: { ...base.mem, physFootprint: 0, peakPhysFootprint: 0, swapUsed: 0 },
    });
    expect(withZero?.mem).toEqual({
      active: 1,
      peak: 2,
      cache: 3,
      wiredLimit: 4,
      rss: 5,
      physFootprint: 0,
      peakPhysFootprint: 0,
      swapUsed: 0,
    });

    // Omitted fields from older engines stay absent without dropping the heartbeat.
    const omitted = parseLiveFile(base);
    expect(omitted).not.toBeNull();
    expect('physFootprint' in omitted!.mem).toBe(false);
    expect('peakPhysFootprint' in omitted!.mem).toBe(false);
    expect('swapUsed' in omitted!.mem).toBe(false);

    // Malformed values are stripped individually without dropping the heartbeat or valid sibling fields.
    for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, null, '1024', {}]) {
      const parsed = parseLiveFile({
        ...base,
        mem: {
          ...base.mem,
          kvPool: bad,
          physFootprint: bad,
          peakPhysFootprint: 99,
          swapUsed: bad,
        },
      });
      expect(parsed).not.toBeNull();
      expect('kvPool' in parsed!.mem).toBe(false);
      expect('physFootprint' in parsed!.mem).toBe(false);
      expect(parsed!.mem.peakPhysFootprint).toBe(99);
      expect('swapUsed' in parsed!.mem).toBe(false);
    }

    // Optional kvPool preserves positive bytes and 0, and stays absent when omitted.
    expect('kvPool' in omitted!.mem).toBe(false);
    expect(parseLiveFile({ ...base, mem: { ...base.mem, kvPool: 16_000_000_000 } })?.mem.kvPool).toBe(16_000_000_000);
    expect(parseLiveFile({ ...base, mem: { ...base.mem, kvPool: 0 } })?.mem.kvPool).toBe(0);
  });

  it('preserves hardware fingerprint, extended mem fields, unhealthyModels, and lastLoad while staying backward compatible', () => {
    const base = liveFile(31);
    const rich = parseLiveFile(
      liveFile(31, {
        backend: 'metal',
        gpuName: 'Apple M5 Max',
        gpuCoreCount: 40,
        appleGpuGen: 16,
        metalNax: true,
        cudaSmMajor: 0,
        cudaSmMinor: 0,
        isUnifiedMemory: true,
        mlxVersion: '0.30.1',
        mem: {
          ...base.mem,
          physFootprint: 20_000,
          peakPhysFootprint: 25_000,
          swapUsed: 100,
          swapTotal: 4096,
          diskReadBytes: 8192,
          memorystatusLevel: 68,
          freeVramBytes: 0,
        },
        unhealthyModels: [{ name: 'Qwen4-35B-A3B', reason: 'model thread panicked' }],
        lastLoad: {
          label: 'Qwen4-35B-A3B',
          startedAt: T - 10_000,
          finishedAt: T - 4_000,
          ok: false,
          error: 'out of memory',
        },
      }),
    );
    expect(rich).not.toBeNull();
    expect(rich).toMatchObject({
      backend: 'metal',
      gpuName: 'Apple M5 Max',
      gpuCoreCount: 40,
      appleGpuGen: 16,
      metalNax: true,
      cudaSmMajor: 0,
      cudaSmMinor: 0,
      isUnifiedMemory: true,
      mlxVersion: '0.30.1',
      unhealthyModels: [{ name: 'Qwen4-35B-A3B', reason: 'model thread panicked' }],
      lastLoad: {
        label: 'Qwen4-35B-A3B',
        startedAt: T - 10_000,
        finishedAt: T - 4_000,
        ok: false,
        error: 'out of memory',
      },
    });
    expect(rich!.mem).toEqual({
      active: 1,
      peak: 2,
      cache: 3,
      wiredLimit: 4,
      rss: 5,
      physFootprint: 20_000,
      peakPhysFootprint: 25_000,
      swapUsed: 100,
      swapTotal: 4096,
      diskReadBytes: 8192,
      memorystatusLevel: 68,
      freeVramBytes: 0,
    });

    // Backward compatibility: older heartbeat without any of the new optional fields omits them cleanly.
    const older = parseLiveFile(base);
    expect(older).not.toBeNull();
    for (const key of [
      'backend',
      'gpuName',
      'gpuCoreCount',
      'appleGpuGen',
      'metalNax',
      'cudaSmMajor',
      'cudaSmMinor',
      'isUnifiedMemory',
      'mlxVersion',
      'unhealthyModels',
      'lastLoad',
    ]) {
      expect(key in older!).toBe(false);
    }
    for (const memKey of ['swapTotal', 'diskReadBytes', 'memorystatusLevel', 'freeVramBytes']) {
      expect(memKey in older!.mem).toBe(false);
    }

    // Malformed optional fields are dropped individually without rejecting the heartbeat.
    const messy = parseLiveFile({
      ...base,
      backend: '',
      gpuCoreCount: 0,
      appleGpuGen: -1,
      metalNax: 'yes',
      cudaSmMajor: 1.5,
      isUnifiedMemory: 1,
      mlxVersion: 'x'.repeat(65),
      mem: {
        ...base.mem,
        swapTotal: -1,
        diskReadBytes: 'bad',
        memorystatusLevel: Number.NaN,
        freeVramBytes: -5,
      },
      unhealthyModels: [{ name: '', reason: 'oops' }, { name: 'good', reason: 'panicked' }, 'bad'],
      lastLoad: { label: '', startedAt: T },
    });
    expect(messy).not.toBeNull();
    expect('backend' in messy!).toBe(false);
    expect('gpuCoreCount' in messy!).toBe(false);
    expect('appleGpuGen' in messy!).toBe(false);
    expect('metalNax' in messy!).toBe(false);
    expect('cudaSmMajor' in messy!).toBe(false);
    expect('isUnifiedMemory' in messy!).toBe(false);
    expect('mlxVersion' in messy!).toBe(false);
    expect('lastLoad' in messy!).toBe(false);
    expect(messy!.unhealthyModels).toEqual([{ name: 'good', reason: 'panicked' }]);
    for (const memKey of ['swapTotal', 'diskReadBytes', 'memorystatusLevel', 'freeVramBytes']) {
      expect(memKey in messy!.mem).toBe(false);
    }
  });

  it('reads governor pressure and counters; an older engine or malformed payload degrades to null', () => {
    const valid = {
      pressure: 'warning' as const,
      hostPressure: 'critical' as const,
      growthAllowed: false,
      hostSpareBytes: 2_500_000_000,
      hostSpareReserveBytes: 4_000_000_000,
      hostHeadroomBytes: 0,
      publicationsRefused: 3,
      diskStatePublications: 5,
      deniedReservations: 1,
      metalOutOfMemory: 0,
    };
    expect(parseLiveFile(liveFile(31, { governor: valid }))?.governor).toEqual(valid);
    expect(
      parseLiveFile(liveFile(31, { governor: { ...valid, hostSpareBytes: null, hostHeadroomBytes: null } }))?.governor,
    ).toEqual({ ...valid, hostSpareBytes: null, hostHeadroomBytes: null });
    expect(parseLiveFile(liveFile(31, { governor: null }))?.governor).toBeNull();

    // Backward compatibility: older v3 heartbeat omitting `governor` still parses cleanly.
    const { governor: _omitted, ...older } = liveFile(31);
    const parsedOlder = parseLiveFile(older);
    expect(parsedOlder).not.toBeNull();
    expect(parsedOlder?.governor).toBeNull();

    // Malformed governor values degrade to null without dropping the heartbeat.
    for (const bad of [
      { ...valid, pressure: 'elevated' },
      { ...valid, hostPressure: 'low' },
      { ...valid, growthAllowed: 'no' },
      { ...valid, hostSpareBytes: -1 },
      { ...valid, hostSpareReserveBytes: -10 },
      { ...valid, hostHeadroomBytes: Number.NaN },
      { ...valid, publicationsRefused: -2 },
      { ...valid, diskStatePublications: '5' },
      { ...valid, deniedReservations: null },
      { ...valid, metalOutOfMemory: -1 },
      'warning',
    ]) {
      const parsed = parseLiveFile({ ...liveFile(31), governor: bad });
      expect(parsed).not.toBeNull();
      expect(parsed?.governor).toBeNull();
    }
  });

  it('pushes a runtime update when governor pressure or refused saves change', async () => {
    const baseGov = {
      pressure: 'normal' as const,
      hostPressure: 'normal' as const,
      growthAllowed: true,
      hostSpareBytes: 10_000_000_000,
      hostSpareReserveBytes: 4_000_000_000,
      hostHeadroomBytes: 6_000_000_000,
      publicationsRefused: 0,
      diskStatePublications: 0,
      deniedReservations: 0,
      metalOutOfMemory: 0,
    };
    writeLive(31, liveFile(31, { governor: baseGov }));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T,
      isAlive: () => true,
      pollMs: 10,
    });
    const snapshots: Array<Extract<LiveEvent, { type: 'runtime' }>['snapshot']> = [];
    const stop = watcher.subscribe((e) => {
      if (e.type === 'runtime') snapshots.push(e.snapshot);
    });
    await waitFor(() => snapshots.length === 1);
    expect(snapshots[0]?.processes[0]?.governor?.pressure).toBe('normal');

    writeLive(
      31,
      liveFile(31, {
        governor: { ...baseGov, pressure: 'warning', growthAllowed: false, publicationsRefused: 2 },
      }),
    );
    await waitFor(() => snapshots.length === 2);
    expect(snapshots[1]?.processes[0]?.governor).toMatchObject({
      pressure: 'warning',
      growthAllowed: false,
      publicationsRefused: 2,
    });
    stop();
  });

  it('parseStateCache reads the field, and null from an engine without it', () => {
    expect(parseStateCache(liveFile(31).stateCache)).toEqual({ dir: null, limitBytes: null });
    expect(parseStateCache({ dir: '/Volumes/fast/cache', limitBytes: 123 })).toEqual({
      dir: '/Volumes/fast/cache',
      limitBytes: 123,
    });
    expect(parseStateCache({ dir: null, limitBytes: 0 })).toEqual({ dir: null, limitBytes: null });
    const { stateCache: _omitted, ...older } = liveFile(31) as unknown as Record<string, unknown>;
    expect(parseStateCache(older.stateCache)).toBeNull();
    expect(parseStateCache({ dir: 'relative/cache', limitBytes: 123 })).toBeNull();
    expect(parseStateCache({ dir: '', limitBytes: 123 })).toBeNull();
    expect(parseStateCache({ dir: 7, limitBytes: 123 })).toBeNull();
  });

  it('parseStateNamespaces reads the open state cache of each model that names one', () => {
    const base = liveFile(31).models[0]!;
    const models = [
      { ...base, name: 'a', stateNamespace: '0123456789abcdef0123456789abcdef' },
      { ...base, name: 'b', stateNamespace: null },
      { ...base, name: 'c' },
    ];
    expect(parseStateNamespaces(models)).toEqual([{ model: 'a', namespace: '0123456789abcdef0123456789abcdef' }]);
    expect(parseStateNamespaces(undefined)).toEqual([]);
  });

  it('replays the latest snapshot to a new subscriber', async () => {
    writeLive(31, liveFile(31));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T,
      isAlive: () => true,
      pollMs: 10,
    });
    const first: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => first.push(e));
    await waitFor(() => first.length > 0);
    const late: LiveEvent[] = [];
    const stopLate = watcher.subscribe((e) => late.push(e));
    expect(late).toHaveLength(1);
    expect(late[0]).toMatchObject({ type: 'runtime', snapshot: { status: 'running' } });
    stop();
    stopLate();
  });

  it('does not replay an old snapshot after every subscriber left', async () => {
    writeLive(31, liveFile(31));
    let clock = T;
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => clock,
      isAlive: () => true,
      pollMs: 10,
    });
    const first: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => first.push(e));
    await waitFor(() => first.length > 0);
    stop();

    clock = T + 600_000;
    const late: LiveEvent[] = [];
    const stopLate = watcher.subscribe((e) => late.push(e));
    expect(late).toEqual([]);
    await waitFor(() => late.length > 0);
    expect(late[0]).toMatchObject({ type: 'runtime', snapshot: { now: T + 600_000 } });
    stopLate();
  });

  it('polls only while subscribed', async () => {
    let ingests = 0;
    let counter = 1;
    writeLive(31, liveFile(31));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => {
        ingests++;
        return summary(0, 0);
      },
      now: () => T,
      isAlive: () => true,
      pollMs: 10,
    });
    const bump = (): void => {
      counter++;
      writeLive(
        31,
        liveFile(31, { counters: { ok: counter, error: 0, cancelled: 0, outputTokens: 0, loads: 1, rejected: 0 } }),
      );
    };
    bump();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(ingests).toBe(0);

    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    await waitFor(() => events.length > 0);
    stop();
    const seen = events.length;
    bump();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(events).toHaveLength(seen);
    expect(ingests).toBe(0);
  });

  it('triggers one coalesced ingest when turn counters move', async () => {
    let ingests = 0;
    let counter = 1;
    const write = (): void =>
      writeLive(
        31,
        liveFile(31, { counters: { ok: counter, error: 0, cancelled: 0, outputTokens: 0, loads: 1, rejected: 0 } }),
      );
    write();
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => {
        ingests++;
        return summary(3, 0);
      },
      now: () => Date.now(),
      isAlive: () => true,
      pollMs: 10,
    });
    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    await waitFor(() => events.length > 0);
    expect(ingests).toBe(0);

    for (let i = 0; i < 3; i++) {
      counter++;
      write();
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    await waitFor(() => events.some((e) => e.type === 'data'));
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(ingests).toBe(1);
    expect(events.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: true, runtime: false },
    ]);
    stop();
  });

  it('reports an ingest run by someone else only when it wrote records', () => {
    watcher = createLiveWatcher({ runtimeDir, supervisorPath, ingest: async () => summary(0, 0) });
    const events: LiveEvent[] = [];
    const stop = watcher.subscribe((e) => events.push(e));
    watcher.notifyIngested(summary(0, 0));
    watcher.notifyIngested(summary(0, 2));
    expect(events.filter((e) => e.type === 'data')).toEqual([
      { type: 'data', version: 1, traces: false, runtime: true },
    ]);
    stop();
  });

  it("unlinks a dead writer's file after 60 s", async () => {
    let now = T;
    writeLive(31, liveFile(31));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => now,
      isAlive: () => false,
    });
    const first = await watcher.readNow();
    expect(first.processes.map((p) => p.status)).toEqual(['dead']);
    now = T + DEAD_LISTED_MS - 1;
    expect((await watcher.readNow()).processes).toHaveLength(1);
    now = T + DEAD_LISTED_MS;
    expect((await watcher.readNow()).processes).toHaveLength(0);
    expect(existsSync(join(runtimeDir, 'live-31.json'))).toBe(false);
  });

  it('a file that fails to parse is skipped, not treated as gone', async () => {
    writeLive(31, liveFile(31));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T,
      isAlive: () => true,
    });
    expect((await watcher.readNow()).processes).toHaveLength(1);

    writeLive(31, '{"v":1,"pid":31,"trunc');
    writeLive(32, 'not json');
    writeLive(33, liveFile(33, { host: 'cloud' as never }));
    writeFileSync(join(runtimeDir, 'live-34.json.tmp'), JSON.stringify(liveFile(34)));
    const snapshot = await watcher.readNow();
    expect(snapshot.processes.map((p) => p.pid)).toEqual([31]);
    expect(snapshot.processes[0].counters.ok).toBe(1);
  });

  it('orders running, then unresponsive, then dead; newest first within each', async () => {
    writeLive(1, liveFile(1, { startedAt: T - 3000 }));
    writeLive(2, liveFile(2, { startedAt: T - 1000 }));
    writeLive(3, liveFile(3, { ts: T - 10_000 }));
    writeLive(4, liveFile(4));
    watcher = createLiveWatcher({
      runtimeDir,
      supervisorPath,
      ingest: async () => summary(0, 0),
      now: () => T,
      isAlive: (pid) => pid !== 4,
    });
    const snapshot = await watcher.readNow();
    expect(snapshot.processes.map((p) => [p.pid, p.status])).toEqual([
      [2, 'running'],
      [1, 'running'],
      [3, 'unresponsive'],
      [4, 'dead'],
    ]);
  });
});
